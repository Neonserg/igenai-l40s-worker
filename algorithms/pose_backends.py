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
) -> dict[str, Any]:
    """Run pycolmap SIFT + exhaustive matching + incremental SfM (360° loop-closing BA)."""
    import pycolmap

    t0 = time.perf_counter()
    img_dir = work_dir / "colmap_imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    name_to_orig: dict[str, Path] = {}
    for i, p in enumerate(frame_paths):
        dst_name = f"img_{i:04d}{p.suffix.lower() or '.jpg'}"
        dst = img_dir / dst_name
        shutil.copyfile(p, dst)
        name_to_orig[dst_name] = p

    db_path = work_dir / "colmap.db"
    sparse_dir = work_dir / "colmap_sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)

    # Extract SIFT features (single shared pinhole/radial camera for video orbit)
    reader_opts = pycolmap.ImageReaderOptions()
    reader_opts.camera_model = "SIMPLE_RADIAL"
    pycolmap.extract_features(
        database_path=str(db_path),
        image_path=str(img_dir),
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader_opts,
    )
    pycolmap.match_exhaustive(database_path=str(db_path))

    opts = pycolmap.IncrementalPipelineOptions()
    opts.min_num_matches = 12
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

    # Sort registered images by original frame order
    reg_items = []
    for img_id, img in recon.images.items():
        if not img.has_pose:
            continue
        orig_p = name_to_orig.get(img.name)
        if orig_p is None:
            continue
        reg_items.append((img.name, img, orig_p))
    reg_items.sort(key=lambda x: x[0])

    if len(reg_items) < 4:
        raise RuntimeError(f"COLMAP registered too few frames: {len(reg_items)}/{len(frame_paths)}")

    extrinsics = []
    intrinsics = []
    reg_paths = []
    ref_hw = None

    for _, img, orig_p in reg_items:
        cam = recon.cameras[img.camera_id]
        w, h = int(cam.width), int(cam.height)
        if ref_hw is None:
            ref_hw = (h, w)
        # Camera intrinsics matrix
        K = cam.calibration_matrix().astype(np.float32)
        # World-to-camera pose
        pose = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        E = np.zeros((3, 4), dtype=np.float32)
        E[:3, :3] = pose.rotation.matrix().astype(np.float32)
        E[:3, 3] = np.asarray(pose.translation, dtype=np.float32)
        extrinsics.append(E)
        intrinsics.append(K)
        reg_paths.append(orig_p)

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

    # Estimate initial Gaussian radii from 3-NN spacing
    tree = cKDTree(pts)
    dists, _ = tree.query(pts, k=min(4, len(pts)), workers=-1)
    nn_dist = np.mean(dists[:, 1:], axis=1) if dists.ndim == 2 and dists.shape[1] > 1 else np.full(len(pts), 0.05)
    radii = np.clip(nn_dist * 0.65, 1e-4, np.percentile(nn_dist, 98)).astype(np.float32)

    dt = time.perf_counter() - t0
    print(
        f"[COLMAP] Registered {len(reg_paths)}/{len(frame_paths)} frames, "
        f"{len(pts):,} sparse 3D pts in {dt:.2f}s",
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
        "frame_paths": reg_paths,
        "extra_stats": {
            "pose_backend": "colmap",
            "colmap_registered": len(reg_paths),
            "colmap_total": len(frame_paths),
            "colmap_points": int(len(pts)),
        },
    }
