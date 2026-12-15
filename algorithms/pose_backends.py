"""Pose & initial point cloud backends for video_3dgs:
  - VGGT-1B (facebook/VGGT-1B): strong 360° multi-view poses + dense depth
  - COLMAP (pycolmap): classical SIFT + exhaustive loop-closing Bundle Adjustment
"""
from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree

_VGGT_CACHE: dict[str, Any] = {}


def _ensure_vggt_plain_cache(model_id: str = "facebook/VGGT-1B") -> Path:
    models_root = Path(os.environ.get("MODELS_DIR", "/tmp/model_cache/models"))
    slug = model_id.replace("/", "__").replace(".", "_")
    local_dir = models_root / slug
    weights = local_dir / "model.pt"
    if weights.exists() and weights.stat().st_size > 100_000_000:
        return weights

    from huggingface_hub import hf_hub_download

    local_dir.mkdir(parents=True, exist_ok=True)
    src = hf_hub_download(repo_id=model_id, filename="model.pt")
    tmp = weights.with_suffix(".pt.part")
    shutil.copyfile(src, tmp)
    tmp.replace(weights)
    return weights


def get_vggt_model(model_id: str = "facebook/VGGT-1B", device: str = "cuda"):
    if model_id in _VGGT_CACHE:
        return _VGGT_CACHE[model_id]
    vggt_dir = "/app/vendor/vggt"
    if Path(vggt_dir).exists() and vggt_dir not in sys.path:
        sys.path.insert(0, vggt_dir)

    from vggt.models.vggt import VGGT

    t0 = time.perf_counter()
    weights_path = _ensure_vggt_plain_cache(model_id)
    model = VGGT()
    sd = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    print(f"[VGGT] Loaded {model_id} from {weights_path} in {time.perf_counter() - t0:.2f}s", flush=True)
    _VGGT_CACHE[model_id] = model
    return model


def run_vggt_poses_and_depth(
    frame_paths: list[Path],
    model_id: str = "facebook/VGGT-1B",
    device: str = "cuda",
) -> dict[str, Any]:
    """Run VGGT-1B on frame_paths -> extrinsics [V,3,4], intrinsics [V,3,3], depth [V,H,W], conf [V,H,W], images [V,H,W,3]."""
    vggt_dir = "/app/vendor/vggt"
    if Path(vggt_dir).exists() and vggt_dir not in sys.path:
        sys.path.insert(0, vggt_dir)

    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    t0 = time.perf_counter()
    model = get_vggt_model(model_id=model_id, device=device)

    images = load_and_preprocess_images([str(p) for p in frame_paths]).to(device)  # [V, 3, H, W] in [0, 1]
    _, _, H, W = images.shape

    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
        preds = model(images)

    pose_enc = preds["pose_enc"]
    extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, (H, W))
    # Squeeze batch dim if present
    if extrinsic.ndim == 4:
        extrinsic = extrinsic[0]
    if intrinsic.ndim == 4:
        intrinsic = intrinsic[0]

    depth = preds["depth"]
    depth_conf = preds["depth_conf"]
    if depth.ndim == 5:
        depth = depth[0]
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth_conf.ndim == 4:
        depth_conf = depth_conf[0]

    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    proc_imgs = (images.permute(0, 2, 3, 1).clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
    ext_np = extrinsic.float().cpu().numpy()
    int_np = intrinsic.float().cpu().numpy()
    dep_np = depth.float().cpu().numpy()
    cnf_np = depth_conf.float().cpu().numpy()
    print(f"[VGGT] {len(frame_paths)} frames ({W}x{H}) ready in {dt:.2f}s", flush=True)

    return {
        "extrinsics": ext_np,
        "intrinsics": int_np,
        "depth": dep_np,
        "conf": cnf_np,
        "processed_images": proc_imgs,
        "pose_sec": round(dt, 2),
        "frame_paths": frame_paths,
        "extra_stats": {"pose_backend": "vggt", "vggt_hw": [int(H), int(W)]},
    }


def run_colmap_poses_and_points(
    frame_paths: list[Path],
    work_dir: Path,
    recover_missing: bool = False,
) -> dict[str, Any]:
    """Run pycolmap SIFT + exhaustive matching + incremental SfM (360° loop-closing BA)
    with CPU-safe extraction and automatic SLERP+LERP recovery for any unregistered frames.
    """
    import pycolmap
    from scipy.spatial.transform import Rotation as Rot, Slerp

    t0 = time.perf_counter()
    img_dir = work_dir / "colmap_imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    name_to_idx: dict[str, int] = {}
    for i, p in enumerate(frame_paths):
        dst_name = f"img_{i:04d}{p.suffix.lower() or '.jpg'}"
        dst = img_dir / dst_name
        shutil.copyfile(p, dst)
        name_to_idx[dst_name] = i

    db_path = work_dir / "colmap.db"
    sparse_dir = work_dir / "colmap_sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)

    # Extract SIFT features on CPU (avoids headless EGL/SiftGPU crashes) with high sensitivity for smooth walls/bokeh
    reader_opts = pycolmap.ImageReaderOptions()
    reader_opts.camera_model = "SIMPLE_RADIAL"
    ext_opts = pycolmap.FeatureExtractionOptions()
    try:
        ext_opts.sift.peak_threshold = 0.003
        ext_opts.sift.edge_threshold = 15.0
        ext_opts.sift.max_num_features = 16384
    except Exception:
        pass

    pycolmap.extract_features(
        database_path=str(db_path),
        image_path=str(img_dir),
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader_opts,
        extraction_options=ext_opts,
        device=pycolmap.Device.cpu,
    )
    pycolmap.match_exhaustive(
        database_path=str(db_path),
        device=pycolmap.Device.cpu,
    )

    opts = pycolmap.IncrementalPipelineOptions()
    opts.min_num_matches = 10
    maps = pycolmap.incremental_mapping(
        database_path=str(db_path),
        image_path=str(img_dir),
        output_path=str(sparse_dir),
        options=opts,
    )
    if not maps:
        raise RuntimeError("COLMAP incremental_mapping failed to reconstruct any model from these frames")

    # Pick largest registered reconstruction
    recon = max(maps.values(), key=lambda r: r.num_reg_images())

    n_total = len(frame_paths)
    reg_by_idx: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    ref_hw = None
    shared_K = None

    for img_id, img in recon.images.items():
        if not img.has_pose:
            continue
        idx = name_to_idx.get(img.name)
        if idx is None:
            continue
        cam = recon.cameras[img.camera_id]
        w, h = int(cam.width), int(cam.height)
        if ref_hw is None:
            ref_hw = (h, w)
        K = cam.calibration_matrix().astype(np.float32)
        shared_K = K
        pose = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        E = np.zeros((3, 4), dtype=np.float32)
        E[:3, :3] = pose.rotation.matrix().astype(np.float32)
        E[:3, 3] = np.asarray(pose.translation, dtype=np.float32)
        reg_by_idx[idx] = (E, K)

    if len(reg_by_idx) < 4:
        raise RuntimeError(f"COLMAP registered too few frames: {len(reg_by_idx)}/{n_total}")

    # Keep only genuinely COLMAP-registered frames by default (sub-pixel BA accuracy, zero SLERP distortion)
    reg_indices = sorted(reg_by_idx.keys())
    extrinsics = []
    intrinsics = []
    out_frame_paths = []
    pose_opt_mask = []
    recovered_indices = []
    missing_indices = [i for i in range(n_total) if i not in reg_by_idx]

    def _w2c_to_c2w_rt(E_w2c: np.ndarray):
        R_c2w = E_w2c[:3, :3].T
        C = -R_c2w @ E_w2c[:3, 3]
        return R_c2w, C

    for i in range(n_total):
        if i in reg_by_idx:
            E, K = reg_by_idx[i]
            extrinsics.append(E)
            intrinsics.append(K)
            out_frame_paths.append(frame_paths[i])
            pose_opt_mask.append(False)
        elif recover_missing:
            # Find nearest registered frame before and after (circular wrap for 360° loops)
            prev_cands = [r for r in reg_indices if r < i]
            next_cands = [r for r in reg_indices if r > i]
            if prev_cands and next_cands:
                ia, ib = prev_cands[-1], next_cands[0]
                t = (i - ia) / float(ib - ia)
            elif prev_cands:
                ia, ib = prev_cands[-1], reg_indices[0]
                span = (n_total - ia) + ib
                t = (i - ia) / float(max(span, 1))
            else:
                ia, ib = reg_indices[-1], next_cands[0]
                span = (n_total - ia) + ib
                t = ((n_total - ia) + i) / float(max(span, 1))

            Ra, Ca = _w2c_to_c2w_rt(reg_by_idx[ia][0])
            Rb, Cb = _w2c_to_c2w_rt(reg_by_idx[ib][0])
            slerp = Slerp([0.0, 1.0], Rot.from_matrix(np.stack([Ra, Rb], axis=0)))
            Rm = slerp([float(np.clip(t, 0.0, 1.0))]).as_matrix()[0]
            Cm = (1.0 - t) * Ca + t * Cb

            E_rec = np.zeros((3, 4), dtype=np.float32)
            E_rec[:3, :3] = Rm.T.astype(np.float32)
            E_rec[:3, 3] = (-Rm.T @ Cm).astype(np.float32)
            extrinsics.append(E_rec)
            intrinsics.append(shared_K.copy())
            out_frame_paths.append(frame_paths[i])
            pose_opt_mask.append(True)
            recovered_indices.append(i)

    # Extract sparse 3D points
    pts_list = []
    rgb_list = []
    for pt in recon.points3D.values():
        pts_list.append(pt.xyz)
        rgb_list.append(pt.color)
    if len(pts_list) < 100:
        raise RuntimeError(f"COLMAP produced too few 3D points: {len(pts_list)}")

    pts = np.asarray(pts_list, dtype=np.float32)
    rgb = np.asarray(rgb_list, dtype=np.float32) / 255.0

    # Seed coarse surfels in front of SLERP-recovered cameras so 2DGS can immediately grow geometry in blind sectors
    if recovered_indices:
        med_dist = float(np.median(np.linalg.norm(pts - np.median(pts, axis=0), axis=1)))
        rng = np.random.default_rng(123)
        seed_pts = []
        seed_rgb = []
        for idx in recovered_indices:
            img_arr = np.asarray(Image.open(frame_paths[idx]).convert("RGB"), dtype=np.float32) / 255.0
            ih, iw = img_arr.shape[:2]
            E_rec = extrinsics[idx]
            K_rec = intrinsics[idx]
            R_c2w = E_rec[:3, :3].T
            C_w = -R_c2w @ E_rec[:3, 3]
            # Sample 600 rays across 2 depth shells (1.0x and 2.5x median scene radius)
            us = rng.uniform(0, iw - 1, size=600)
            vs = rng.uniform(0, ih - 1, size=600)
            cols = img_arr[vs.astype(int), us.astype(int)]
            fx, fy = K_rec[0, 0] * (iw / float(ref_hw[1])), K_rec[1, 1] * (ih / float(ref_hw[0]))
            cx, cy = K_rec[0, 2] * (iw / float(ref_hw[1])), K_rec[1, 2] * (ih / float(ref_hw[0]))
            dirs_cam = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us)], axis=-1)
            dirs_cam /= np.maximum(np.linalg.norm(dirs_cam, axis=-1, keepdims=True), 1e-6)
            dirs_w = (R_c2w @ dirs_cam.T).T
            for mult in (1.0, 2.5):
                d_s = med_dist * mult * rng.uniform(0.85, 1.15, size=(600, 1))
                seed_pts.append((C_w[None, :] + dirs_w * d_s).astype(np.float32))
                seed_rgb.append(cols.astype(np.float32))
        pts = np.concatenate([pts] + seed_pts, axis=0)
        rgb = np.concatenate([rgb] + seed_rgb, axis=0)

    # Estimate initial Gaussian radii from 3-NN spacing
    tree = cKDTree(pts)
    dists, _ = tree.query(pts, k=min(4, len(pts)), workers=-1)
    nn_dist = np.mean(dists[:, 1:], axis=1) if dists.ndim == 2 and dists.shape[1] > 1 else np.full(len(pts), 0.05)
    radii = np.clip(nn_dist * 0.65, 1e-4, np.percentile(nn_dist, 98)).astype(np.float32)

    dt = time.perf_counter() - t0
    print(
        f"[COLMAP] Registered {len(reg_by_idx)}/{n_total} frames "
        f"(SLERP-recovered {len(recovered_indices)}: {recovered_indices}), "
        f"{len(pts):,} init 3D pts in {dt:.2f}s",
        flush=True,
    )

    return {
        "extrinsics": np.stack(extrinsics, axis=0),
        "intrinsics": np.stack(intrinsics, axis=0),
        "ref_hw": ref_hw,
        "init_pts": pts,
        "init_rgb": rgb,
        "init_radii": radii,
        "pose_sec": round(dt, 2),
        "frame_paths": out_frame_paths,
        "pose_opt_mask": pose_opt_mask if recovered_indices else None,
        "extra_stats": {
            "pose_backend": "colmap",
            "colmap_registered": len(reg_by_idx),
            "colmap_recovered": len(recovered_indices),
            "colmap_missing_indices": missing_indices,
            "colmap_total": n_total,
            "colmap_points": int(len(pts)),
        },
    }
