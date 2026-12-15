"""End-to-end Video / Multi-View -> Crisp 1080p 3D Gaussian Splatting (.ply) pipeline.

Stage 1: Extract sharp keyframes from video (Laplacian sharpness selection per bin).
Stage 2: Depth-Anything-3 (DA3-LARGE-1.1 or Apache-2.0 DA3-BASE) recovers camera poses
         (extrinsics + intrinsics) and a dense, confidence-filtered 3D point cloud.
Stage 3: Official gsplat CUDA rasterizer optimizes 3D Gaussians against full-res
         frames (1280px / 1920px) with L1 + SSIM loss, AbsGS DefaultStrategy densification,
         and optional 6-DoF camera pose refinement (fixes subtle AI-video camera jitter).
Stage 4: Export standard 3DGS .ply + SparkJS-compatible cameras.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

import imageio.v3 as iio
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from plyfile import PlyData, PlyElement

# Stub unused optional DA3 exporters (colmap/moviepy/trimesh/evo) so we keep container lean
for _mod_name in ("depth_anything_3.utils.export", "depth_anything_3.utils.pose_align"):
    if _mod_name not in sys.modules:
        _m = types.ModuleType(_mod_name)
        _m.export = None
        _m.align_poses_umeyama = None
        _m.batch_align_poses_umeyama = None
        sys.modules[_mod_name] = _m


_DA3_CACHE: dict[str, Any] = {}


def _ensure_da3_plain_cache(model_id: str) -> str:
    """Download DA3 repo files as plain files into MODELS_DIR (avoids symlinks on RunPod Global Volume)."""
    models_root = Path(os.environ.get("MODELS_DIR", "/tmp/model_cache/models"))
    slug = model_id.replace("/", "__").replace(".", "_")
    local_dir = models_root / slug
    cfg_file = local_dir / "config.json"
    weights_file = local_dir / "model.safetensors"
    if cfg_file.exists() and weights_file.exists() and weights_file.stat().st_size > 1_000_000:
        return str(local_dir)
    import shutil
    from huggingface_hub import hf_hub_download
    local_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("config.json", "model.safetensors"):
        dst = local_dir / fname
        if not dst.exists() or dst.stat().st_size < 100:
            src = hf_hub_download(repo_id=model_id, filename=fname)
            tmp = dst.with_suffix(dst.suffix + ".part")
            shutil.copyfile(src, tmp)
            tmp.replace(dst)
    return str(local_dir)


def get_da3_model(model_id: str = "depth-anything/DA3-LARGE-1.1", device: str = "cuda"):
    """Load and cache Depth-Anything-3 model on GPU."""
    if model_id in _DA3_CACHE:
        return _DA3_CACHE[model_id]
    da3_src = "/app/vendor/Depth-Anything-3/src"
    if Path(da3_src).exists() and da3_src not in sys.path:
        sys.path.insert(0, da3_src)
    from depth_anything_3.api import DepthAnything3

    t0 = time.perf_counter()
    local_dir = _ensure_da3_plain_cache(model_id)
    model = DepthAnything3.from_pretrained(local_dir).to(device).eval()
    print(f"[DA3] Loaded {model_id} from {local_dir} in {time.perf_counter() - t0:.2f}s", flush=True)
    _DA3_CACHE[model_id] = model
    return model


def _laplacian_sharpness(rgb: np.ndarray) -> float:
    """Fast grayscale Laplacian variance for frame sharpness scoring."""
    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
    # Downsample 2x for speed
    g = gray[::2, ::2]
    lap = (
        g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1]
    )
    return float(lap.var())


def extract_keyframes(
    video_path: Path,
    out_dir: Path,
    num_frames: int = 24,
    max_width: int = 1280,
) -> list[Path]:
    """Extract N evenly distributed, locally sharpest frames from MP4 video."""
    out_dir.mkdir(parents=True, exist_ok=True)
    all_frames = list(iio.imiter(str(video_path)))
    total = len(all_frames)
    if total == 0:
        raise ValueError(f"Video {video_path} contains 0 frames")

    n = min(num_frames, total)
    edges = np.linspace(0, total, n + 1, dtype=int)
    chosen_paths: list[Path] = []

    for i in range(n):
        lo, hi = int(edges[i]), max(int(edges[i + 1]), int(edges[i]) + 1)
        # Always pin first and last frame for exact start/end coverage
        if i == 0:
            best_idx = 0
        elif i == n - 1:
            best_idx = total - 1
        else:
            best_idx = lo
            best_score = -1.0
            for idx in range(lo, min(hi, total)):
                sc = _laplacian_sharpness(all_frames[idx])
                if sc > best_score:
                    best_score = sc
                    best_idx = idx

        img = Image.fromarray(all_frames[best_idx])
        if max_width > 0 and img.width > max_width:
            new_h = int(round(img.height * (max_width / img.width)))
            # Make even dimensions
            new_h = max(2, new_h - (new_h % 2))
            img = img.resize((max_width, new_h), Image.Resampling.LANCZOS)

        p = out_dir / f"frame_{i:03d}.png"
        img.save(p)
        chosen_paths.append(p)

    print(
        f"[Extract] {total} video frames -> {len(chosen_paths)} keyframes "
        f"({img.width}x{img.height})",
        flush=True,
    )
    return chosen_paths


def _gaussian_window(window_size: int, sigma: float, channels: int, device: torch.device) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    win2d = g[:, None] @ g[None, :]
    return win2d.expand(channels, 1, window_size, window_size).contiguous()


def ssim_loss(pred: torch.Tensor, target: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    """Differentiable 1 - SSIM loss for [1, 3, H, W] tensors in [0, 1]."""
    pad = window.shape[-1] // 2
    mu1 = F.conv2d(pred, window, padding=pad, groups=3)
    mu2 = F.conv2d(target, window, padding=pad, groups=3)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, window, padding=pad, groups=3) - mu1_sq
    sigma2_sq = F.conv2d(target * target, window, padding=pad, groups=3) - mu2_sq
    sigma12 = F.conv2d(pred * target, window, padding=pad, groups=3) - mu1_mu2

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-8
    )
    return 1.0 - ssim_map.mean()


def _so3_exp(w: torch.Tensor) -> torch.Tensor:
    """Rodrigues exponential map: [..., 3] axis-angle -> [..., 3, 3] rotation matrix."""
    theta = torch.linalg.norm(w, dim=-1, keepdim=True).clamp(min=1e-8)
    axis = w / theta
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zero = torch.zeros_like(x)
    K = torch.stack(
        [
            torch.stack([zero, -z, y], dim=-1),
            torch.stack([z, zero, -x], dim=-1),
            torch.stack([-y, x, zero], dim=-1),
        ],
        dim=-2,
    )
    eye = torch.eye(3, device=w.device, dtype=w.dtype).expand_as(K)
    sin_t = torch.sin(theta)[..., None]
    cos_t = torch.cos(theta)[..., None]
    return eye + sin_t * K + (1.0 - cos_t) * (K @ K)


def _rgb_to_sh0(rgb: torch.Tensor) -> torch.Tensor:
    c0 = 0.28209479177387814  # sqrt(1 / (4 * pi))
    return (rgb - 0.5) / c0


def build_initial_point_cloud(
    depth: np.ndarray,
    conf: np.ndarray,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    images_rgb: np.ndarray,
    max_points: int = 250_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unproject high-confidence DA3 multi-view depth pixels into a clean 3D point cloud."""
    n_views, h, w = depth.shape
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    ones = np.ones_like(xx)
    pix = np.stack([xx, yy, ones], axis=-1).reshape(-1, 3)  # [H*W, 3]

    pts_list = []
    rgb_list = []
    scale_list = []

    conf_thresh = float(np.percentile(conf, 8))
    pts_per_view = max(2500, max_points // max(1, n_views))

    for i in range(n_views):
        d = depth[i].reshape(-1)
        c = conf[i].reshape(-1)
        rgb = images_rgb[i].reshape(-1, 3).astype(np.float32) / 255.0

        d_hi = float(np.percentile(d[d > 0], 99.5)) if np.any(d > 0) else 10.0
        valid = (d > 1e-3) & (d <= d_hi) & (c >= conf_thresh)
        valid_idx = np.where(valid)[0]
        if len(valid_idx) == 0:
            continue

        if len(valid_idx) > pts_per_view:
            rng = np.random.default_rng(42 + i)
            valid_idx = rng.choice(valid_idx, size=pts_per_view, replace=False)

        K_inv = np.linalg.inv(intrinsics[i].astype(np.float64))
        rays = (pix[valid_idx] @ K_inv.T).astype(np.float64)
        p_cam = rays * d[valid_idx, None]

        E = np.eye(4, dtype=np.float64)
        E[: extrinsics.shape[1], : extrinsics.shape[2]] = extrinsics[i]
        C2W = np.linalg.inv(E)
        p_world = (p_cam @ C2W[:3, :3].T) + C2W[:3, 3][None, :]

        # Initial isotropic splat radius proportional to pixel footprint at depth d
        fx = float(intrinsics[i, 0, 0])
        px_radius = np.clip((d[valid_idx] / max(fx, 1.0)) * 1.15, 1e-4, 0.5)

        pts_list.append(p_world.astype(np.float32))
        rgb_list.append(rgb[valid_idx].astype(np.float32))
        scale_list.append(px_radius.astype(np.float32))

    pts = np.concatenate(pts_list, axis=0)
    cols = np.concatenate(rgb_list, axis=0)
    radii = np.concatenate(scale_list, axis=0)
    print(f"[Init] Built dense point cloud: {len(pts):,} points from {n_views} views", flush=True)
    return pts, cols, radii


def save_standard_3dgs_ply(
    means: torch.Tensor,
    scales_log: torch.Tensor,
    quats: torch.Tensor,
    opacities_logit: torch.Tensor,
    sh0: torch.Tensor,
    shN: torch.Tensor | None,
    out_path: Path,
) -> int:
    """Export standard 3DGS .ply compatible with SparkJS, SuperSplat, and gsplat."""
    xyz = means.detach().cpu().numpy().astype(np.float32)
    normals = np.zeros_like(xyz)
    f_dc = sh0.detach().cpu().numpy().reshape(-1, 3).astype(np.float32)
    op = opacities_logit.detach().cpu().numpy().reshape(-1, 1).astype(np.float32)
    sc = scales_log.detach().cpu().numpy().astype(np.float32)
    q = F.normalize(quats.detach(), dim=-1).cpu().numpy().astype(np.float32)

    cols_list = [xyz, normals, f_dc]
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]

    if shN is not None and shN.numel() > 0:
        # Standard 3DGS PLY stores f_rest transposed: [N, 3, K] -> flattened
        f_rest = shN.detach().transpose(1, 2).contiguous().cpu().numpy().reshape(len(xyz), -1).astype(np.float32)
        cols_list.append(f_rest)
        names.extend([f"f_rest_{i}" for i in range(f_rest.shape[1])])

    cols_list.extend([op, sc, q])
    names.extend(["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"])

    data = np.concatenate(cols_list, axis=1)
    dtype = [(n, "f4") for n in names]
    el = np.empty(len(xyz), dtype=dtype)
    for idx, n in enumerate(names):
        el[n] = data[:, idx]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(el, "vertex")]).write(str(out_path))
    return len(xyz)


def save_standard_3dgs_splat(
    means: torch.Tensor,
    scales_log: torch.Tensor,
    quats: torch.Tensor,
    opacities_logit: torch.Tensor,
    sh0: torch.Tensor,
    out_path: Path,
) -> int:
    """Export compact Antimatter15/SparkJS 32-byte-per-Gaussian .splat binary file."""
    C0 = 0.28209479177387814
    xyz = means.detach().cpu().numpy().astype(np.float32)
    sc = np.exp(scales_log.detach().clamp(max=2.0).cpu().numpy()).astype(np.float32)
    q = F.normalize(quats.detach(), dim=-1).cpu().numpy().astype(np.float32)  # (w, x, y, z)
    op = torch.sigmoid(opacities_logit.detach()).cpu().numpy().reshape(-1)
    rgb = np.clip(0.5 + C0 * sh0.detach().cpu().numpy().reshape(-1, 3), 0.0, 1.0)

    # Sort descending by visual importance (volume * opacity)
    order = np.argsort(-(sc[:, 0] * sc[:, 1] * sc[:, 2] * op))
    xyz, sc, q, op, rgb = xyz[order], sc[order], q[order], op[order], rgb[order]

    rgba = np.empty((len(xyz), 4), dtype=np.uint8)
    rgba[:, :3] = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    rgba[:, 3] = np.clip(op * 255.0, 0, 255).astype(np.uint8)
    rot_u8 = np.clip(q * 128.0 + 128.0, 0, 255).astype(np.uint8)

    dtype = np.dtype([
        ("pos", "<f4", 3),
        ("scale", "<f4", 3),
        ("rgba", "u1", 4),
        ("rot", "u1", 4),
    ])
    buf = np.empty(len(xyz), dtype=dtype)
    buf["pos"] = xyz
    buf["scale"] = sc
    buf["rgba"] = rgba
    buf["rot"] = rot_u8

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf.tobytes())
    return len(xyz)


def _call_difix_batch(
    difix_url: str,
    rendered_imgs: list[np.ndarray],
    ref_imgs: list[np.ndarray],
    timestep: int = 199,
) -> list[np.ndarray] | None:
    """Call sibling local Difix3D+ daemon to clean novel shifted views in one batch."""
    import base64
    import io
    import urllib.request

    def _enc(arr_u8: np.ndarray) -> str:
        buf = io.BytesIO()
        Image.fromarray(arr_u8).save(buf, format="JPEG", quality=93)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    items = []
    for i, (img, ref) in enumerate(zip(rendered_imgs, ref_imgs)):
        items.append({
            "id": f"novel_{i}",
            "image_b64": _enc(img),
            "ref_image_b64": _enc(ref),
        })

    payload = json.dumps({
        "items": items,
        "prompt": "remove degradation",
        "timestep": timestep,
        "format": "JPEG",
        "quality": 93,
        "return_images": True,
    }).encode("utf-8")

    req = urllib.request.Request(
        difix_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not data.get("ok") or not data.get("results"):
        return None
    out_imgs = []
    for rec, src_img in zip(data["results"], rendered_imgs):
        raw = base64.b64decode(rec["image_b64"])
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        # Difix3D+ (VAE) rounds dimensions to multiples of 8 (e.g. 540 -> 536); restore exact render size
        th, tw = src_img.shape[:2]
        if im.size != (tw, th):
            im = im.resize((tw, th), Image.Resampling.LANCZOS)
        out_imgs.append(np.asarray(im, dtype=np.float32) / 255.0)
    return out_imgs


def train_gsplat_3dgs(
    frame_paths: list[Path],
    extrinsics_w2c: np.ndarray,
    intrinsics_da3: np.ndarray,
    da3_hw: tuple[int, int],
    init_pts: np.ndarray,
    init_rgb: np.ndarray,
    init_radii: np.ndarray,
    out_ply: Path,
    train_steps: int = 2500,
    sh_degree: int = 2,
    pose_opt: bool = True,
    max_gaussians: int = 1_200_000,
    out_splat: Path | None = None,
    # Quality upgrade options (all backwards-compatible with baseline defaults)
    strategy_type: str = "default",          # "default" | "mcmc"
    da3_depth: np.ndarray | None = None,     # [N, da3_h, da3_w]
    da3_conf: np.ndarray | None = None,      # [N, da3_h, da3_w]
    depth_reg_weight: float = 0.0,           # e.g. 0.05
    aniso_reg_weight: float = 0.0,           # e.g. 0.008
    exposure_opt: bool = False,              # per-frame gain/bias compensation
    coarse_to_fine: bool = False,            # 960px -> full res (e.g. 1920px)
    robust_loss: bool = False,               # downweight top 3% dynamic residuals
    difix_in_loop: bool = False,             # Difix3D+ novel-view distillation
    difix_url: str = "http://127.0.0.1:8002/difix",
    difix_num_views: int = 8,
    prune_floaters: bool = False,            # post-training floater/needle pruning
    splat_mode: str = "3dgs",                # "3dgs" | "2dgs"
    out_spz: Path | None = None,
    pose_opt_mask: list[bool] | None = None, # if set, refine poses ONLY for masked (SLERP-recovered) frames
) -> dict[str, Any]:
    """Optimize high-res 3DGS or 2DGS using official gsplat CUDA rasterizer."""
    from gsplat import DefaultStrategy, rasterization, rasterization_2dgs
    from gsplat.strategy import MCMCStrategy

    use_2dgs = (splat_mode.lower() == "2dgs")

    device = torch.device("cuda")
    n_views = len(frame_paths)

    # Load full-resolution training frames to GPU once
    gt_imgs = []
    for p in frame_paths:
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        gt_imgs.append(torch.from_numpy(arr))
    gt_stack = torch.stack(gt_imgs, dim=0).to(device)  # [N, H, W, 3]
    H, W = int(gt_stack.shape[1]), int(gt_stack.shape[2])

    # Rescale DA3 intrinsics from (da3_h, da3_w) -> (H, W)
    da3_h, da3_w = da3_hw
    sx, sy = W / float(da3_w), H / float(da3_h)
    Ks_np = intrinsics_da3.astype(np.float32).copy()
    Ks_np[:, 0, 0] *= sx
    Ks_np[:, 0, 2] *= sx
    Ks_np[:, 1, 1] *= sy
    Ks_np[:, 1, 2] *= sy
    Ks = torch.from_numpy(Ks_np).to(device)  # [N, 3, 3]

    # Optional coarse-to-fine pyramid (960px -> full res)
    use_c2f = bool(coarse_to_fine and W > 960)
    coarse_steps = int(train_steps * 0.35) if use_c2f else 0
    if use_c2f:
        W_c = 960
        H_c = int(round(H * (W_c / float(W))))
        H_c = max(2, H_c - (H_c % 2))
        gt_coarse = F.interpolate(
            gt_stack.permute(0, 3, 1, 2), size=(H_c, W_c), mode="bilinear", align_corners=False
        ).permute(0, 2, 3, 1).contiguous()
        Ks_c = Ks.clone()
        Ks_c[:, 0, 0] *= W_c / float(W)
        Ks_c[:, 0, 2] *= W_c / float(W)
        Ks_c[:, 1, 1] *= H_c / float(H)
        Ks_c[:, 1, 2] *= H_c / float(H)
    else:
        W_c, H_c, gt_coarse, Ks_c = W, H, gt_stack, Ks

    # Optional DA3 depth supervision maps (upsampled to fine & coarse resolutions)
    use_depth_reg = bool(depth_reg_weight > 0.0 and da3_depth is not None and da3_conf is not None)
    depth_fine = conf_fine = depth_coarse = conf_coarse = None
    conf_thresh = 0.0
    if use_depth_reg:
        d_t = torch.from_numpy(da3_depth.astype(np.float32)).to(device).unsqueeze(1)  # [N,1,dh,dw]
        c_t = torch.from_numpy(da3_conf.astype(np.float32)).to(device).unsqueeze(1)
        conf_thresh = float(np.median(da3_conf)) * 0.55
        depth_fine = F.interpolate(d_t, size=(H, W), mode="bilinear", align_corners=False).squeeze(1)
        conf_fine = F.interpolate(c_t, size=(H, W), mode="bilinear", align_corners=False).squeeze(1)
        if use_c2f:
            depth_coarse = F.interpolate(d_t, size=(H_c, W_c), mode="bilinear", align_corners=False).squeeze(1)
            conf_coarse = F.interpolate(c_t, size=(H_c, W_c), mode="bilinear", align_corners=False).squeeze(1)
        else:
            depth_coarse, conf_coarse = depth_fine, conf_fine

    # Build [N, 4, 4] w2c viewmats
    viewmats_np = np.repeat(np.eye(4, dtype=np.float32)[None], n_views, axis=0)
    viewmats_np[:, : extrinsics_w2c.shape[1], : extrinsics_w2c.shape[2]] = extrinsics_w2c.astype(np.float32)
    viewmats = torch.from_numpy(viewmats_np).to(device)

    # Compute scene scale from camera centers
    c2ws = torch.linalg.inv(viewmats)
    cam_centers = c2ws[:, :3, 3]
    cam_extent = float(torch.linalg.norm(cam_centers - cam_centers.mean(dim=0, keepdim=True), dim=-1).max().item())
    pts_extent = float(np.percentile(np.linalg.norm(init_pts - init_pts.mean(0), axis=1), 75))
    scene_scale = max(cam_extent * 1.1, pts_extent * 0.5, 0.5)

    # Initialize Gaussian parameters
    n_pts = len(init_pts)
    means = torch.from_numpy(init_pts).to(device)
    log_scales = torch.log(torch.from_numpy(init_radii)[:, None].repeat(1, 3).clamp(min=1e-5)).to(device)
    quats = torch.zeros((n_pts, 4), device=device, dtype=torch.float32)
    quats[:, 0] = 1.0
    opacities = torch.full((n_pts,), -1.1, device=device, dtype=torch.float32)
    sh0 = _rgb_to_sh0(torch.from_numpy(init_rgb).to(device))[:, None, :]  # [N, 1, 3]
    n_sh_rest = (sh_degree + 1) ** 2 - 1

    param_dict = {
        "means": torch.nn.Parameter(means),
        "scales": torch.nn.Parameter(log_scales),
        "quats": torch.nn.Parameter(quats),
        "opacities": torch.nn.Parameter(opacities),
        "sh0": torch.nn.Parameter(sh0),
    }
    if n_sh_rest > 0:
        param_dict["shN"] = torch.nn.Parameter(torch.zeros((n_pts, n_sh_rest, 3), device=device, dtype=torch.float32))
    params = torch.nn.ParameterDict(param_dict)

    lr_means_init = 1.6e-4 * scene_scale
    lr_means_final = 1.6e-6 * scene_scale
    optimizers = {
        "means": torch.optim.Adam([params["means"]], lr=lr_means_init, eps=1e-15),
        "scales": torch.optim.Adam([params["scales"]], lr=5e-3, eps=1e-15),
        "quats": torch.optim.Adam([params["quats"]], lr=1e-3, eps=1e-15),
        "opacities": torch.optim.Adam([params["opacities"]], lr=5e-2, eps=1e-15),
        "sh0": torch.optim.Adam([params["sh0"]], lr=2.5e-3, eps=1e-15),
    }
    if n_sh_rest > 0:
        optimizers["shN"] = torch.optim.Adam([params["shN"]], lr=2.5e-3 / 20.0, eps=1e-15)

    # Optional 6-DoF per-camera pose refinement (keeps frame 0 anchored; or refines only pose_opt_mask frames)
    has_masked_pose_opt = bool(pose_opt_mask is not None and any(pose_opt_mask))
    enable_pose_opt = bool(pose_opt or has_masked_pose_opt)
    pose_rot = torch.nn.Parameter(torch.zeros((n_views, 3), device=device))
    pose_trans = torch.nn.Parameter(torch.zeros((n_views, 3), device=device))
    pose_lr = 5e-4 if has_masked_pose_opt else 2e-4
    pose_optimizer = torch.optim.Adam([pose_rot, pose_trans], lr=pose_lr) if enable_pose_opt else None

    # Optional per-frame affine exposure compensation (absorbs AI-video brightness/WB flicker)
    exp_gain = torch.nn.Parameter(torch.ones((n_views, 3), device=device))
    exp_bias = torch.nn.Parameter(torch.zeros((n_views, 3), device=device))
    exp_optimizer = torch.optim.Adam([exp_gain, exp_bias], lr=1e-3) if exposure_opt else None

    refine_stop = int(train_steps * 0.78)
    use_mcmc = (strategy_type.lower() == "mcmc")
    if use_mcmc:
        strategy = MCMCStrategy(
            cap_max=max_gaussians,
            noise_lr=5e5,
            refine_start_iter=250,
            refine_stop_iter=refine_stop,
            refine_every=100,
            min_opacity=0.005,
            verbose=False,
        )
        strategy.check_sanity(params, optimizers)
        strategy_state = strategy.initialize_state()
    else:
        strategy = DefaultStrategy(
            prune_opa=0.006,
            grow_grad2d=0.00025 if use_2dgs else 0.00045,
            grow_scale3d=0.01,
            prune_scale3d=0.50,
            refine_start_iter=250,
            refine_stop_iter=refine_stop,
            refine_every=100 if use_2dgs else 120,
            reset_every=1200,
            pause_refine_after_reset=n_views * 2,
            absgrad=(not use_2dgs),
            key_for_gradient="gradient_2dgs" if use_2dgs else "means2d",
            verbose=False,
        )
        strategy.check_sanity(params, optimizers)
        strategy_state = strategy.initialize_state(scene_scale=scene_scale)

    ssim_win = _gaussian_window(11, 1.5, 3, device)
    rng = np.random.default_rng(1234)
    order = rng.permutation(n_views)
    cursor = 0

    # Difix3D+-in-the-loop state
    difix_trigger_step = int(train_steps * 0.60) if difix_in_loop else -1
    difix_imgs = None
    difix_vms = None
    difix_Ks = None
    difix_W, difix_H = W_c, H_c
    difix_sec = 0.0
    difix_views_added = 0

    t_start = time.perf_counter()
    last_psnr = 0.0

    for step in range(train_steps):
        # --- Difix3D+-in-the-loop distillation trigger ---
        if difix_in_loop and step == difix_trigger_step:
            t_dfx = time.perf_counter()
            try:
                with torch.no_grad():
                    colors_d = torch.cat([params["sh0"], params["shN"]], dim=1) if n_sh_rest > 0 else params["sh0"]
                    n_nov = min(difix_num_views, max(2, n_views - 1))
                    base_idxs = np.linspace(0, n_views - 2, n_nov, dtype=int)
                    nov_vms = []
                    nov_Ks = []
                    nov_renders_u8 = []
                    nov_refs_u8 = []
                    for k_i, bi in enumerate(base_idxs):
                        # Refined pose of base view
                        vm_b = viewmats[bi : bi + 1]
                        if pose_opt and bi > 0:
                            dR = _so3_exp(pose_rot[bi : bi + 1])
                            dt = pose_trans[bi : bi + 1] * scene_scale
                            delta = torch.eye(4, device=device).unsqueeze(0).clone()
                            delta[:, :3, :3] = dR
                            delta[:, :3, 3] = dt
                            vm_b = delta @ vm_b
                        c2w_b = torch.linalg.inv(vm_b[0])
                        # Slight lateral/vertical shift to expose holes & needles
                        shift_sign = 1.0 if (k_i % 2 == 0) else -1.0
                        shift_vec = c2w_b[:3, 0] * (shift_sign * 0.06 * scene_scale) + c2w_b[:3, 1] * (-0.03 * scene_scale)
                        c2w_nov = c2w_b.clone()
                        c2w_nov[:3, 3] = c2w_nov[:3, 3] + shift_vec
                        vm_nov = torch.linalg.inv(c2w_nov).unsqueeze(0)
                        K_nov = Ks_c[bi : bi + 1]

                        r_nov, _, _ = rasterization(
                            means=params["means"],
                            quats=F.normalize(params["quats"], dim=-1),
                            scales=torch.exp(params["scales"].clamp(max=2.0)),
                            opacities=torch.sigmoid(params["opacities"]),
                            colors=colors_d,
                            viewmats=vm_nov,
                            Ks=K_nov,
                            width=difix_W,
                            height=difix_H,
                            sh_degree=min(sh_degree, step // 600),
                            packed=False,
                            render_mode="RGB",
                        )
                        r_u8 = (r_nov[0].clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
                        ref_u8 = (gt_coarse[bi].clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
                        nov_vms.append(vm_nov[0])
                        nov_Ks.append(K_nov[0])
                        nov_renders_u8.append(r_u8)
                        nov_refs_u8.append(ref_u8)

                cleaned = _call_difix_batch(difix_url, nov_renders_u8, nov_refs_u8, timestep=199)
                if cleaned:
                    difix_imgs = torch.stack([torch.from_numpy(a) for a in cleaned], dim=0).to(device)
                    difix_vms = torch.stack(nov_vms, dim=0).to(device)
                    difix_Ks = torch.stack(nov_Ks, dim=0).to(device)
                    difix_views_added = len(cleaned)
                    difix_sec = time.perf_counter() - t_dfx
                    print(f"[Difix-in-loop] Cleaned {difix_views_added} novel views in {difix_sec:.2f}s", flush=True)
            except Exception as e:
                difix_sec = time.perf_counter() - t_dfx
                print(f"[Difix-in-loop] Skipped due to error ({difix_sec:.2f}s): {e}", flush=True)

        # Exponential LR decay on means
        frac = step / max(1, train_steps - 1)
        lr_m = lr_means_init * ((lr_means_final / lr_means_init) ** frac)
        optimizers["means"].param_groups[0]["lr"] = lr_m

        active_sh = min(sh_degree, step // 600)

        for opt in optimizers.values():
            opt.zero_grad(set_to_none=True)
        if pose_optimizer is not None:
            pose_optimizer.zero_grad(set_to_none=True)
        if exp_optimizer is not None:
            exp_optimizer.zero_grad(set_to_none=True)

        # Decide whether this step trains on a Difix-cleaned novel view (every 4th step after trigger)
        is_difix_step = (difix_imgs is not None and (step % 4 == 3))
        do_pose_this = False

        if is_difix_step:
            d_idx = int(rng.integers(0, difix_views_added))
            vm = difix_vms[d_idx : d_idx + 1]
            cur_K = difix_Ks[d_idx : d_idx + 1]
            cur_W, cur_H = difix_W, difix_H
            gt_rgb = difix_imgs[d_idx]
            cur_depth_gt = cur_conf_gt = None
            cam_idx = -1
        else:
            if cursor >= n_views:
                order = rng.permutation(n_views)
                cursor = 0
            cam_idx = int(order[cursor])
            cursor += 1

            is_coarse = (step < coarse_steps)
            cur_W, cur_H = (W_c, H_c) if is_coarse else (W, H)
            cur_K = (Ks_c if is_coarse else Ks)[cam_idx : cam_idx + 1]
            gt_rgb = (gt_coarse if is_coarse else gt_stack)[cam_idx]
            if use_depth_reg:
                cur_depth_gt = (depth_coarse if is_coarse else depth_fine)[cam_idx]
                cur_conf_gt = (conf_coarse if is_coarse else conf_fine)[cam_idx]
            else:
                cur_depth_gt = cur_conf_gt = None

            vm = viewmats[cam_idx : cam_idx + 1]
            do_pose_this = (
                (has_masked_pose_opt and pose_opt_mask[cam_idx] and step >= 50)
                or (pose_opt and (not has_masked_pose_opt) and step >= 150 and cam_idx > 0)
            )
            if do_pose_this:
                dR = _so3_exp(pose_rot[cam_idx : cam_idx + 1])
                dt = pose_trans[cam_idx : cam_idx + 1] * scene_scale
                delta = torch.eye(4, device=device).unsqueeze(0).clone()
                delta[:, :3, :3] = dR
                delta[:, :3, 3] = dt
                vm = delta @ vm

        colors = torch.cat([params["sh0"], params["shN"]], dim=1) if n_sh_rest > 0 else params["sh0"]
        r_mode = "RGB+ED" if (cur_depth_gt is not None or (use_2dgs and step >= 300)) else "RGB"
        render_normals = surf_normals = render_distort = None
        if use_2dgs:
            renders, alphas, render_normals, surf_normals, render_distort, _, info = rasterization_2dgs(
                means=params["means"],
                quats=F.normalize(params["quats"], dim=-1),
                scales=torch.exp(params["scales"].clamp(max=2.0)),
                opacities=torch.sigmoid(params["opacities"]),
                colors=colors,
                viewmats=vm,
                Ks=cur_K,
                width=cur_W,
                height=cur_H,
                sh_degree=active_sh,
                absgrad=False,
                packed=False,
                distloss=(step >= 300),
                render_mode=r_mode,
            )
        else:
            renders, alphas, info = rasterization(
                means=params["means"],
                quats=F.normalize(params["quats"], dim=-1),
                scales=torch.exp(params["scales"].clamp(max=2.0)),
                opacities=torch.sigmoid(params["opacities"]),
                colors=colors,
                viewmats=vm,
                Ks=cur_K,
                width=cur_W,
                height=cur_H,
                sh_degree=active_sh,
                absgrad=(not use_mcmc),
                packed=False,
                rasterize_mode="antialiased",
                render_mode=r_mode,
            )

        allow_densify = (not is_difix_step) and (use_mcmc or len(params["means"]) < max_gaussians)
        if allow_densify:
            strategy.step_pre_backward(params, optimizers, strategy_state, step, info)

        pred_rgb = renders[0, :, :, :3].clamp(0.0, 1.0)
        if exposure_opt and (not is_difix_step) and cam_idx > 0:
            pred_rgb_loss = (pred_rgb * exp_gain[cam_idx] + exp_bias[cam_idx]).clamp(0.0, 1.0)
        else:
            pred_rgb_loss = pred_rgb

        if robust_loss and (not is_difix_step) and step >= 600:
            err_pix = (pred_rgb_loss - gt_rgb).abs().mean(dim=-1)
            thr = torch.quantile(err_pix.detach().reshape(-1), 0.97).clamp(min=0.06)
            w_pix = torch.where(err_pix.detach() > thr, 0.25, 1.0)
            l1 = (err_pix * w_pix).mean()
        else:
            l1 = F.l1_loss(pred_rgb_loss, gt_rgb)

        l_ssim = ssim_loss(
            pred_rgb_loss.permute(2, 0, 1).unsqueeze(0),
            gt_rgb.permute(2, 0, 1).unsqueeze(0),
            ssim_win,
        )
        photo_loss = 0.8 * l1 + 0.2 * l_ssim
        if is_difix_step:
            loss = 0.35 * photo_loss
        else:
            loss = photo_loss

            # DA3 depth regularization (suppresses air floaters)
            if cur_depth_gt is not None:
                pred_d = renders[0, :, :, 3]
                valid = (cur_depth_gt > 0.05) & (pred_d > 0.05) & (cur_conf_gt > conf_thresh)
                if valid.sum() > 100:
                    inv_p = 1.0 / (pred_d[valid] + 0.1)
                    inv_g = 1.0 / (cur_depth_gt[valid] + 0.1)
                    d_decay = 1.0 - 0.75 * frac
                    loss = loss + (depth_reg_weight * d_decay) * F.smooth_l1_loss(inv_p, inv_g)

            sc_lin = torch.exp(params["scales"].clamp(max=2.0))
            if use_mcmc:
                # Standard MCMC regularizers
                loss = loss + 0.005 * torch.sigmoid(params["opacities"]).mean()
                loss = loss + 0.005 * sc_lin.mean()
            else:
                loss = loss + 0.002 * sc_lin.mean()

            if aniso_reg_weight > 0.0:
                s_max = sc_lin.max(dim=-1).values
                s_min = sc_lin.min(dim=-1).values.clamp(min=1e-5)
                # Distance-relative scale check so distant buildings/sky are NOT shrunk
                d_cam_cur = torch.linalg.norm(params["means"].detach() - cam_centers[cam_idx], dim=-1).clamp(min=0.1 * scene_scale)
                loss = loss + aniso_reg_weight * (
                    F.relu(s_max / s_min - 9.0).mean()
                    + F.relu(s_max / d_cam_cur - 0.14).mean()
                )

            if exposure_opt and cam_idx > 0:
                loss = loss + 0.02 * ((exp_gain - 1.0) ** 2 + exp_bias ** 2).mean()

            # 2DGS surface normal consistency & depth distortion regularization
            if use_2dgs and step >= 300 and render_normals is not None and surf_normals is not None:
                rn = render_normals[0]  # [H, W, 3]
                sn = surf_normals[0]    # [H, W, 3]
                cos_sim = (rn * sn).sum(dim=-1)
                a_mask = alphas[0, ..., 0].detach().clamp(0.0, 1.0)
                normal_loss = ((1.0 - cos_sim) * a_mask).mean()
                loss = loss + 0.04 * normal_loss
                if render_distort is not None:
                    loss = loss + 0.01 * render_distort.mean()

        loss.backward()

        for opt in optimizers.values():
            opt.step()
        if pose_optimizer is not None and (not is_difix_step) and do_pose_this:
            pose_optimizer.step()
        if exp_optimizer is not None and (not is_difix_step) and cam_idx > 0:
            exp_optimizer.step()

        if allow_densify:
            if use_mcmc:
                strategy.step_post_backward(params, optimizers, strategy_state, step, info, lr=lr_m)
            else:
                strategy.step_post_backward(params, optimizers, strategy_state, step, info, packed=False)

        if step % 250 == 0 or step == train_steps - 1:
            with torch.no_grad():
                mse = F.mse_loss(pred_rgb_loss, gt_rgb).item()
                last_psnr = -10.0 * math.log10(max(mse, 1e-10))
            print(
                f"[gsplat] step {step:4d}/{train_steps} ({cur_W}x{cur_H}) | loss={loss.item():.4f} | "
                f"PSNR={last_psnr:.2f} dB | GS={len(params['means']):,}",
                flush=True,
            )

    torch.cuda.synchronize()
    train_sec = time.perf_counter() - t_start

    # Compute mean PSNR across all training views at full resolution
    psnrs = []
    with torch.no_grad():
        colors = torch.cat([params["sh0"], params["shN"]], dim=1) if n_sh_rest > 0 else params["sh0"]
        for i in range(n_views):
            vm = viewmats[i : i + 1]
            if (has_masked_pose_opt and pose_opt_mask[i]) or (pose_opt and (not has_masked_pose_opt) and i > 0):
                dR = _so3_exp(pose_rot[i : i + 1])
                dt = pose_trans[i : i + 1] * scene_scale
                delta = torch.eye(4, device=device).unsqueeze(0).clone()
                delta[:, :3, :3] = dR
                delta[:, :3, 3] = dt
                vm = delta @ vm
            if use_2dgs:
                r, _, _, _, _, _, _ = rasterization_2dgs(
                    means=params["means"],
                    quats=F.normalize(params["quats"], dim=-1),
                    scales=torch.exp(params["scales"].clamp(max=2.0)),
                    opacities=torch.sigmoid(params["opacities"]),
                    colors=colors,
                    viewmats=vm,
                    Ks=Ks[i : i + 1],
                    width=W,
                    height=H,
                    sh_degree=sh_degree,
                    packed=False,
                    render_mode="RGB",
                )
            else:
                r, _, _ = rasterization(
                    means=params["means"],
                    quats=F.normalize(params["quats"], dim=-1),
                    scales=torch.exp(params["scales"].clamp(max=2.0)),
                    opacities=torch.sigmoid(params["opacities"]),
                    colors=colors,
                    viewmats=vm,
                    Ks=Ks[i : i + 1],
                    width=W,
                    height=H,
                    sh_degree=sh_degree,
                    packed=False,
                    render_mode="RGB",
                )
            mse = F.mse_loss(r[0].clamp(0.0, 1.0), gt_stack[i]).item()
            psnrs.append(-10.0 * math.log10(max(mse, 1e-10)))

    mean_psnr = float(np.mean(psnrs))
    # Final pruning: invisible + optional floater/needle/near-lens pruning
    with torch.no_grad():
        opa = torch.sigmoid(params["opacities"])
        if prune_floaters:
            sc_lin = torch.exp(params["scales"].clamp(max=2.0))
            s_max = sc_lin.max(dim=-1).values
            s_min = sc_lin.min(dim=-1).values.clamp(min=1e-5)
            aspect = s_max / s_min
            # Distance to nearest camera center (angular scale check preserves distant background/sky)
            dists = torch.cdist(params["means"], cam_centers)  # [N, V]
            min_cam_d = dists.min(dim=-1).values.clamp(min=0.05 * scene_scale)
            keep = (
                (opa > 0.01)
                & ((s_max / min_cam_d) < 0.22)
                & ~((aspect > 18.0) & (opa < 0.15))
                & (dists.min(dim=-1).values > 0.03 * scene_scale)
            )
            pruned_count = int((~keep).sum().item())
        else:
            keep = opa > 0.005
            pruned_count = int((~keep).sum().item())

        sc_export_log = params["scales"][keep].clone()
        if use_2dgs:
            # 2DGS uses 2 tangent scales; flatten 3rd axis so SparkJS renders razor-thin flat surfels
            sc_export_log[:, 2] = math.log(max(1e-4 * scene_scale, 1e-6))

        n_saved = save_standard_3dgs_ply(
            params["means"][keep],
            sc_export_log,
            params["quats"][keep],
            params["opacities"][keep],
            params["sh0"][keep],
            params["shN"][keep] if n_sh_rest > 0 else None,
            out_ply,
        )
        if out_splat is not None:
            save_standard_3dgs_splat(
                params["means"][keep],
                sc_export_log,
                params["quats"][keep],
                params["opacities"][keep],
                params["sh0"][keep],
                out_splat,
            )
        if out_spz is not None:
            from pano_gsplat_refine import pack_spz_v2
            C0 = 0.28209479177387814
            xyz_np = params["means"][keep].detach().cpu().numpy().astype(np.float32)
            sc_np = np.exp(sc_export_log.detach().clamp(max=2.0).cpu().numpy()).astype(np.float32)
            q_np = F.normalize(params["quats"][keep].detach(), dim=-1).cpu().numpy().astype(np.float32)
            op_np = torch.sigmoid(params["opacities"][keep].detach()).cpu().numpy().reshape(-1)
            rgb_np = np.clip(0.5 + C0 * params["sh0"][keep].detach().cpu().numpy().reshape(-1, 3), 0.0, 1.0)
            pack_spz_v2(
                xyz=xyz_np,
                scales=sc_np,
                quats_wxyz=q_np,
                rgb_srgb=rgb_np,
                opacities=op_np,
                out_path=out_spz,
                fractional_bits=12,
                compresslevel=4,
            )

    stats = {
        "num_gaussians": n_saved,
        "pruned_gaussians": pruned_count,
        "mean_psnr_db": round(mean_psnr, 2),
        "train_sec": round(train_sec, 2),
        "difix_sec": round(difix_sec, 2),
        "difix_views": difix_views_added,
        "resolution": [W, H],
        "strategy": strategy_type,
        "splat_mode": splat_mode,
        "ply_mb": round(out_ply.stat().st_size / 1e6, 2),
    }
    if out_splat is not None and out_splat.exists():
        stats["splat_mb"] = round(out_splat.stat().st_size / 1e6, 2)
    if out_spz is not None and out_spz.exists():
        stats["spz_mb"] = round(out_spz.stat().st_size / 1e6, 2)
    return stats


def export_cameras_json(
    extrinsics_w2c: np.ndarray,
    intrinsics_da3: np.ndarray,
    da3_hw: tuple[int, int],
    frame_paths: list[Path],
    depth_median: float,
    out_path: Path,
) -> dict[str, Any]:
    """Save SparkJS/Three.js OpenGL camera trajectory for video_viewer.html."""
    cams = []
    for i in range(len(extrinsics_w2c)):
        E = np.eye(4)
        E[: extrinsics_w2c.shape[1], : extrinsics_w2c.shape[2]] = extrinsics_w2c[i]
        C2W = np.linalg.inv(E)
        pos_cv = C2W[:3, 3]
        fwd_cv = C2W[:3, 2]
        cams.append(
            {
                "frame": frame_paths[i].name,
                "pos_gl": [float(pos_cv[0]), float(-pos_cv[1]), float(-pos_cv[2])],
                "fwd_gl": [float(fwd_cv[0]), float(-fwd_cv[1]), float(-fwd_cv[2])],
            }
        )
    meta = {
        "num_frames": len(frame_paths),
        "depth_median": float(depth_median),
        "intrinsics_0": intrinsics_da3[0].tolist(),
        "processed_hw": [int(da3_hw[0]), int(da3_hw[1])],
        "cameras": cams,
    }
    out_path.write_text(json.dumps(meta, indent=2))
    return meta


def reconstruct_video_to_3dgs(
    video_path: Path | None,
    work_dir: Path,
    num_frames: int = 24,
    max_width: int = 1280,
    train_steps: int = 2500,
    sh_degree: int = 0,
    pose_opt: bool = True,
    da3_model: str = "depth-anything/DA3-LARGE-1.1",
    da3_res: int = 504,
    max_gaussians: int = 450_000,
    pre_extracted_frames: list[Path] | None = None,
    export_splat: bool = True,
    strategy_type: str = "default",
    depth_reg_weight: float = 0.0,
    aniso_reg_weight: float = 0.0,
    exposure_opt: bool = False,
    coarse_to_fine: bool = False,
    robust_loss: bool = False,
    difix_in_loop: bool = False,
    difix_url: str = "http://127.0.0.1:8002/difix",
    difix_num_views: int = 8,
    prune_floaters: bool = False,
    pose_backend: str = "da3",               # "da3" | "vggt" | "colmap"
    splat_mode: str = "3dgs",                # "3dgs" | "2dgs"
    export_spz: bool = False,
) -> dict[str, Any]:
    """Full video -> crisp multi-view 3DGS/2DGS .ply/.splat/.spz + cameras.json."""
    t_total = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = work_dir / "frames"

    if pre_extracted_frames:
        frame_paths = list(pre_extracted_frames)
    else:
        assert video_path is not None, "Either video_path or pre_extracted_frames is required"
        frame_paths = extract_keyframes(video_path, frames_dir, num_frames=num_frames, max_width=max_width)

    pb = pose_backend.lower()
    extra_pose_stats: dict[str, Any] = {"pose_backend": pb}
    depth_maps = conf_maps = None
    pose_opt_mask = None

    if pb == "colmap":
        import pose_backends
        cres = pose_backends.run_colmap_poses_and_points(frame_paths, work_dir)
        frame_paths = cres["frame_paths"]
        extrinsics = cres["extrinsics"]
        intrinsics = cres["intrinsics"]
        ref_hw = cres["ref_hw"]
        init_pts = cres["init_pts"]
        init_rgb = cres["init_rgb"]
        init_radii = cres["init_radii"]
        pose_sec = cres["pose_sec"]
        pose_opt_mask = cres.get("pose_opt_mask")
        extra_pose_stats.update(cres["extra_stats"])
        depth_median = float(np.median(np.linalg.norm(init_pts, axis=1)))
    elif pb == "vggt":
        import pose_backends
        vres = pose_backends.run_vggt_poses_and_depth(frame_paths, device="cuda")
        extrinsics = vres["extrinsics"]
        intrinsics = vres["intrinsics"]
        depth_maps = vres["depth"]
        conf_maps = vres["conf"]
        ref_hw = (int(depth_maps.shape[1]), int(depth_maps.shape[2]))
        pose_sec = vres["pose_sec"]
        extra_pose_stats.update(vres["extra_stats"])
        init_pts, init_rgb, init_radii = build_initial_point_cloud(
            depth_maps,
            conf_maps,
            extrinsics,
            intrinsics,
            vres["processed_images"],
            max_points=360_000,
        )
        depth_median = float(np.median(depth_maps))
    else:
        t_da3 = time.perf_counter()
        model = get_da3_model(da3_model, device="cuda")
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = model.inference(
                [str(p) for p in frame_paths],
                process_res=da3_res,
                infer_gs=False,
                ref_view_strategy="first",
            )
        torch.cuda.synchronize()
        pose_sec = round(time.perf_counter() - t_da3, 2)
        print(f"[DA3] Poses & depth ready in {pose_sec:.2f}s | depth shape={pred.depth.shape}", flush=True)
        extrinsics = pred.extrinsics
        intrinsics = pred.intrinsics
        depth_maps = pred.depth
        conf_maps = pred.conf
        ref_hw = (int(depth_maps.shape[1]), int(depth_maps.shape[2]))
        init_pts, init_rgb, init_radii = build_initial_point_cloud(
            depth_maps,
            conf_maps,
            extrinsics,
            intrinsics,
            pred.processed_images,
            max_points=340_000,
        )
        depth_median = float(np.median(depth_maps))

    out_ply = work_dir / "scene.ply"
    out_splat = (work_dir / "scene.splat") if export_splat else None
    out_spz = (work_dir / "scene.spz") if export_spz else None
    out_cams = work_dir / "cameras.json"

    train_stats = train_gsplat_3dgs(
        frame_paths=frame_paths,
        extrinsics_w2c=extrinsics,
        intrinsics_da3=intrinsics,
        da3_hw=ref_hw,
        init_pts=init_pts,
        init_rgb=init_rgb,
        init_radii=init_radii,
        out_ply=out_ply,
        train_steps=train_steps,
        sh_degree=sh_degree,
        pose_opt=pose_opt,
        max_gaussians=max_gaussians,
        out_splat=out_splat,
        strategy_type=strategy_type,
        da3_depth=depth_maps,
        da3_conf=conf_maps,
        depth_reg_weight=depth_reg_weight if depth_maps is not None else 0.0,
        aniso_reg_weight=aniso_reg_weight,
        exposure_opt=exposure_opt,
        coarse_to_fine=coarse_to_fine,
        robust_loss=robust_loss,
        difix_in_loop=difix_in_loop,
        difix_url=difix_url,
        difix_num_views=difix_num_views,
        prune_floaters=prune_floaters,
        splat_mode=splat_mode,
        out_spz=out_spz,
        pose_opt_mask=pose_opt_mask,
    )

    cam_meta = export_cameras_json(
        extrinsics,
        intrinsics,
        ref_hw,
        frame_paths,
        depth_median,
        out_cams,
    )

    total_sec = time.perf_counter() - t_total
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {
        "ply_path": str(out_ply),
        "splat_path": str(out_splat) if out_splat else None,
        "spz_path": str(out_spz) if out_spz else None,
        "cameras_path": str(out_cams),
        "cameras": cam_meta,
        "stats": {
            **train_stats,
            **extra_pose_stats,
            "da3_model": da3_model if pb == "da3" else pb,
            "pose_sec": pose_sec,
            "da3_sec": pose_sec,
            "total_sec": round(total_sec, 2),
            "num_frames": len(frame_paths),
            "gpu": gpu_name,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Video -> High-Res 3DGS (DA3 + gsplat)")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("./output"))
    parser.add_argument("--num_frames", type=int, default=24)
    parser.add_argument("--max_width", type=int, default=1280)
    parser.add_argument("--train_steps", type=int, default=2500)
    parser.add_argument("--sh_degree", type=int, default=2)
    parser.add_argument("--no_pose_opt", action="store_true")
    parser.add_argument("--da3_model", type=str, default=os.environ.get("DA3_MODEL", "depth-anything/DA3-LARGE-1.1"))
    args = parser.parse_args()

    res = reconstruct_video_to_3dgs(
        video_path=args.video,
        work_dir=args.out,
        num_frames=args.num_frames,
        max_width=args.max_width,
        train_steps=args.train_steps,
        sh_degree=args.sh_degree,
        pose_opt=not args.no_pose_opt,
        da3_model=args.da3_model,
    )
    print(json.dumps(res["stats"], indent=2))


if __name__ == "__main__":
    main()
