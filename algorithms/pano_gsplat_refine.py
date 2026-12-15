"""
360-degree Panorama 3DGS Refinement via gsplat 1.5.3 + Difix3D+ distillation + Niantic SPZ v2 export.
Runs inside /opt/venv-v2 (which has gsplat==1.5.3 compiled for L40S SM 8.9).
"""
import gzip
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
import torch
import torch.nn.functional as F
from PIL import Image
from gsplat import rasterization

C0 = 0.28209479177387814


def _ssim_loss(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Fast differentiable SSIM loss on [1, 3, H, W] tensors in [0, 1]."""
    pad = window_size // 2
    mu1 = F.avg_pool2d(img1, window_size, stride=1, padding=pad)
    mu2 = F.avg_pool2d(img2, window_size, stride=1, padding=pad)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = F.avg_pool2d(img1 * img1, window_size, stride=1, padding=pad) - mu1_sq
    sigma2_sq = F.avg_pool2d(img2 * img2, window_size, stride=1, padding=pad) - mu2_sq
    sigma12 = F.avg_pool2d(img1 * img2, window_size, stride=1, padding=pad) - mu1_mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-8
    )
    return 1.0 - ssim_map.mean()


def pack_spz_v2(
    xyz: np.ndarray,
    scales: np.ndarray,
    quats_wxyz: np.ndarray,
    rgb_srgb: np.ndarray,
    opacities: np.ndarray,
    out_path: Path,
    fractional_bits: int = 12,
    compresslevel: int = 4,
) -> tuple[int, int]:
    """
    Export Niantic/Scaniverse SPZ v2 compressed Gaussian Splat file (.spz).
    Compatible with SparkJS (@sparkjsdev/spark) and standard SPZ v2 loaders.
    Returns (num_points, compressed_bytes).
    """
    n = len(xyz)
    # 16-byte SPZ v2 header: magic('NGSP'), version=2, numPoints, shDegree=0, fractionalBits=12, flags=0, reserved=0
    header = struct.pack("<IIIBBBB", 0x5053474E, 2, n, 0, fractional_bits, 0, 0)

    # 1. Positions: 24-bit signed little-endian fixed point (N, 3, 3 bytes)
    scale_fp = float(1 << fractional_bits)
    pos_i32 = np.clip(np.round(xyz.astype(np.float64) * scale_fp), -8388608, 8388607).astype(np.int32)
    pos_u32 = pos_i32.view(np.uint32)
    pos_bytes = np.empty((n, 3, 3), dtype=np.uint8)
    pos_bytes[:, :, 0] = (pos_u32 & 0xFF).astype(np.uint8)
    pos_bytes[:, :, 1] = ((pos_u32 >> 8) & 0xFF).astype(np.uint8)
    pos_bytes[:, :, 2] = ((pos_u32 >> 16) & 0xFF).astype(np.uint8)

    # 2. Alphas: uint8 in [0, 255]
    alphas_u8 = np.clip(np.round(opacities * 255.0), 0, 255).astype(np.uint8)

    # 3. Colors (SH0 DC): colorScale = 0.15
    sh0 = (np.clip(rgb_srgb, 0.0, 1.0) - 0.5) / C0
    colors_u8 = np.clip(np.round((sh0 * 0.15 + 0.5) * 255.0), 0, 255).astype(np.uint8)

    # 4. Scales: log(scale) quantized as (log_scale + 10.0) * 16.0 -> uint8 (supports up to ~378m for outdoor sky)
    log_sc = np.log(np.clip(scales, 1e-6, 300.0))
    scales_u8 = np.clip(np.round((log_sc + 10.0) * 16.0), 0, 255).astype(np.uint8)

    # 5. Rotations (SPZ v2): normalized quaternion with w >= 0, store (x, y, z) as uint8 [0..255]
    q = quats_wxyz.astype(np.float32)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
    neg_w = q[:, 0] < 0
    if np.any(neg_w):
        q[neg_w] = -q[neg_w]
    rot_xyz = q[:, 1:4]
    rot_u8 = np.clip(np.round(rot_xyz * 127.5 + 127.5), 0, 255).astype(np.uint8)

    raw = (
        header
        + pos_bytes.tobytes()
        + alphas_u8.tobytes()
        + colors_u8.tobytes()
        + scales_u8.tobytes()
        + rot_u8.tobytes()
    )
    gz = gzip.compress(raw, compresslevel=compresslevel)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(gz)
    return n, len(gz)


@torch.no_grad()
def render_novel_parallax_views(
    work_dir: Path,
    shift_m: float = 0.30,
    novel_size: int = 768,
    device: str = "cuda",
) -> dict:
    """Render 8 laterally-shifted parallax views from the initial SHARP panorama splat for Difix3D+."""
    t0 = time.perf_counter()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    data = np.load(work_dir / "init_gaussians.npz")
    meta = json.loads((work_dir / "faces_meta.json").read_text(encoding="utf-8"))

    means = torch.from_numpy(data["xyz"]).to(device=device, dtype=torch.float32)
    scales = torch.from_numpy(data["scales"]).to(device=device, dtype=torch.float32)
    quats = F.normalize(torch.from_numpy(data["quats"]).to(device=device, dtype=torch.float32), dim=-1)
    opacities = torch.from_numpy(data["opacities"]).to(device=device, dtype=torch.float32)
    colors = torch.from_numpy(data["rgb"]).to(device=device, dtype=torch.float32)  # [N, 3] in [0,1]

    novel_records = []
    horiz_faces = [f for f in meta["faces"] if f["kind"] == "horiz"]
    for idx, f in enumerate(horiz_faces):
        r_c2w = np.array(f["r_c2w"], dtype=np.float32)
        # Shift camera laterally along camera +x / -x and slightly up to expose disocclusions behind furniture/chandelier
        sign = 1.0 if (idx % 2 == 0) else -1.0
        shift_w = r_c2w[:, 0] * (sign * shift_m) + r_c2w[:, 1] * (-0.04)
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = r_c2w
        c2w[:3, 3] = shift_w
        w2c = np.linalg.inv(c2w).astype(np.float32)

        f_px = (novel_size / 2.0) / math.tan(math.radians(88.0 / 2.0))
        K = np.array([[f_px, 0, novel_size / 2.0], [0, f_px, novel_size / 2.0], [0, 0, 1.0]], dtype=np.float32)

        vm = torch.from_numpy(w2c).to(device).unsqueeze(0)
        Kt = torch.from_numpy(K).to(device).unsqueeze(0)

        renders, _, _ = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=vm,
            Ks=Kt,
            width=novel_size,
            height=novel_size,
            packed=True,
            render_mode="RGB",
        )
        img_u8 = (renders[0].clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
        novel_path = work_dir / f"novel_{idx:02d}.png"
        Image.fromarray(img_u8).save(novel_path)

        novel_records.append({
            "id": f"novel_{idx:02d}",
            "novel_path": str(novel_path),
            "fixed_path": str(work_dir / f"novel_fixed_{idx:02d}.png"),
            "ref_path": f["image_path"],
            "w2c": w2c.tolist(),
            "K": K.tolist(),
            "size": novel_size,
        })

    (work_dir / "novel_meta.json").write_text(json.dumps({"novels": novel_records}, indent=2), encoding="utf-8")

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 3) if device == "cuda" else 0.0
    del means, scales, quats, opacities, colors
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "ok": True,
        "num_novels": len(novel_records),
        "render_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "peak_vram_gb": peak_vram_gb,
    }


def apply_3d_hole_fill(
    xyz: np.ndarray,
    scales: np.ndarray,
    quats: np.ndarray,
    rgb: np.ndarray,
    opacities: np.ndarray,
    tangent_dilate: float = 1.32,
    min_thickness_ratio: float = 0.22,
):
    """
    Server-side deterministic 3DGS hole-closing baked directly into the exported .spz:
      1. Anti-zebra tangent scale dilation (prevents parallel black stripes at grazing angles)
      2. Spherical background-extension layer behind occluders & polar seams
      3. Seamless outer color-matched enclosure shell (0% black void in any 3DGS viewer)
    """
    n_orig = len(xyz)
    r = np.linalg.norm(xyz, axis=-1)
    scales_new = scales.copy()
    order = np.argsort(scales_new, axis=-1)
    rows = np.arange(n_orig)
    s_min_idx, s_mid_idx, s_max_idx = order[:, 0], order[:, 1], order[:, 2]

    # Distance-proportional dilation: NEVER shrink distant sky/mountain splats!
    max_dilate_mid = np.maximum(scales_new[rows, s_mid_idx], np.minimum(scales_new[rows, s_mid_idx] * tangent_dilate, r * 0.08 + 0.05))
    max_dilate_max = np.maximum(scales_new[rows, s_max_idx], np.minimum(scales_new[rows, s_max_idx] * tangent_dilate, r * 0.10 + 0.05))
    scales_new[rows, s_mid_idx] = max_dilate_mid
    scales_new[rows, s_max_idx] = max_dilate_max
    min_floor = np.minimum(scales_new[rows, s_mid_idx] * min_thickness_ratio, r * 0.006 + 0.01)
    scales_new[rows, s_min_idx] = np.maximum(scales_new[rows, s_min_idx], min_floor)

    W_sp, H_sp = 512, 256
    inv_r = 1.0 / np.maximum(r, 1e-6)
    dx, dy, dz = xyz[:, 0] * inv_r, xyz[:, 1] * inv_r, xyz[:, 2] * inv_r
    lon = np.arctan2(dx, dz)
    lat = np.arcsin(np.clip(-dy, -1.0, 1.0))

    ui = np.clip(((lon / (2.0 * np.pi) + 0.5) * W_sp).astype(np.int32), 0, W_sp - 1)
    vi = np.clip(((0.5 - lat / np.pi) * H_sp).astype(np.int32), 0, H_sp - 1)
    bidx = vi * W_sp + ui

    # Include outdoor sky, clouds, mountains, and distant buildings (up to 1500m!)
    vis = (opacities > 0.15) & (r > 0.3) & (r < 1500.0)
    b_vis, r_vis, rgb_vis = bidx[vis], r[vis], rgb[vis]
    sort_ord = np.lexsort((r_vis, b_vis))
    b_s, r_s, rgb_s = b_vis[sort_ord], r_vis[sort_ord], rgb_vis[sort_ord]

    uniq, starts, counts = np.unique(b_s, return_index=True, return_counts=True)
    r_near_map = np.full(H_sp * W_sp, np.nan, dtype=np.float32)
    r_far_map = np.full(H_sp * W_sp, np.nan, dtype=np.float32)
    bg_rgb_map = np.zeros((H_sp * W_sp, 3), dtype=np.float32)
    valid_map = np.zeros(H_sp * W_sp, dtype=bool)

    idx_near = starts + (counts * 0.15).astype(np.int32)
    idx_far = starts + np.minimum(counts - 1, (counts * 0.90).astype(np.int32))
    r_near_map[uniq] = r_s[idx_near]
    r_far_map[uniq] = r_s[idx_far]
    bg_rgb_map[uniq] = rgb_s[idx_far]
    valid_map[uniq] = True

    r_near_2d = r_near_map.reshape(H_sp, W_sp)
    r_far_2d = r_far_map.reshape(H_sp, W_sp)
    bg_rgb_2d = bg_rgb_map.reshape(H_sp, W_sp, 3)
    valid_2d = valid_map.reshape(H_sp, W_sp)

    def smooth_fill_2d(arr, mask, sigma):
        w = mask.astype(np.float32)
        filled = np.where(mask, arr, 0.0).astype(np.float32)
        num = gaussian_filter(filled, sigma=sigma, mode=("nearest", "wrap"))
        den = gaussian_filter(w, sigma=sigma, mode=("nearest", "wrap"))
        return np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)

    # Use log-depth smoothing so 300m sky and 5m buildings blend cleanly without pulling sky forward!
    log_r_far = np.where(valid_2d, np.log(np.maximum(r_far_2d, 0.3)), 0.0).astype(np.float32)
    r_far_filled = np.exp(smooth_fill_2d(log_r_far, valid_2d, sigma=(1.2, 1.2)))
    log_r_near = np.where(valid_2d, np.log(np.maximum(r_near_2d, 0.3)), 0.0).astype(np.float32)
    r_near_filled = np.exp(smooth_fill_2d(log_r_near, valid_2d, sigma=(1.2, 1.2)))
    bg_rgb_filled = np.stack([
        smooth_fill_2d(bg_rgb_2d[:, :, c], valid_2d, sigma=(1.2, 1.2)) for c in range(3)
    ], axis=-1)

    # Strictly place fill layers BEHIND the farthest local depth (never in front of sky/mountains/buildings!)
    local_max_far = maximum_filter(r_far_filled, size=(11, 11), mode=("nearest", "wrap"))
    bg_depth_behind = np.maximum(r_far_filled * 1.08, np.exp(gaussian_filter(np.log(np.maximum(local_max_far, 0.5)), sigma=(3.0, 3.0), mode=("nearest", "wrap"))) * 1.05)

    # Weight background color by log-distance (keeps sky/distant colors clean without blowing up float32)
    bg_weight = np.clip(np.log1p(r_far_filled), 0.2, 8.0) ** 2
    bg_color_ext = np.empty_like(bg_rgb_filled)
    for c in range(3):
        num = gaussian_filter(bg_rgb_filled[:, :, c] * bg_weight, sigma=(4.0, 4.0), mode=("nearest", "wrap"))
        den = gaussian_filter(bg_weight, sigma=(4.0, 4.0), mode=("nearest", "wrap"))
        bg_color_ext[:, :, c] = np.clip(num / np.maximum(den, 1e-6), 0.0, 1.0)

    u_grid = (np.arange(W_sp, dtype=np.float32) + 0.5) / W_sp
    v_grid = (np.arange(H_sp, dtype=np.float32) + 0.5) / H_sp
    lon_g = (u_grid - 0.5) * (2.0 * np.pi)
    lat_g = (0.5 - v_grid) * np.pi
    LON, LAT = np.meshgrid(lon_g, lat_g)
    RAYS = np.stack([np.cos(LAT) * np.sin(LON), -np.sin(LAT), np.cos(LAT) * np.cos(LON)], axis=-1)

    r_layer_a = np.clip(np.maximum(bg_depth_behind, r_far_filled * 1.08 + 0.15), 0.5, 1600.0)
    xyz_a = (RAYS * r_layer_a[:, :, None]).reshape(-1, 3).astype(np.float32)
    cell_arc_a = np.clip((r_layer_a * (2.0 * math.pi / W_sp) * 1.65).reshape(-1, 1), 0.02, 40.0).astype(np.float32)
    sc_a = np.repeat(cell_arc_a, 3, axis=1)
    q_a = np.zeros((len(xyz_a), 4), dtype=np.float32)
    q_a[:, 0] = 1.0
    rgb_a = bg_color_ext.reshape(-1, 3).astype(np.float32)
    op_a = np.full(len(xyz_a), 0.96, dtype=np.float32)

    W_b = W_sp // 2
    r_b = np.clip(r_layer_a[::2, ::2] * 1.22, 0.8, 1900.0)
    xyz_b = (RAYS[::2, ::2] * r_b[:, :, None]).reshape(-1, 3).astype(np.float32)
    cell_arc_b = np.clip((r_b * (2.0 * math.pi / W_b) * 1.8).reshape(-1, 1), 0.05, 60.0).astype(np.float32)
    sc_b = np.repeat(cell_arc_b, 3, axis=1)
    q_b = np.zeros((len(xyz_b), 4), dtype=np.float32)
    q_b[:, 0] = 1.0
    rgb_b = bg_color_ext[::2, ::2].reshape(-1, 3).astype(np.float32)
    op_b = np.full(len(xyz_b), 0.98, dtype=np.float32)

    return (
        np.concatenate([xyz, xyz_a, xyz_b], axis=0),
        np.concatenate([scales_new, sc_a, sc_b], axis=0),
        np.concatenate([quats, q_a, q_b], axis=0),
        np.concatenate([rgb, rgb_a, rgb_b], axis=0),
        np.concatenate([opacities, op_a, op_b], axis=0),
        len(xyz_a) + len(xyz_b),
    )


def refine_pano_gaussians(
    work_dir: Path,
    out_spz_path: Path,
    refine_steps: int = 0,
    novel_weight: float = 0.35,
    min_opacity: float = 0.008,
    fill_holes: bool = True,
    device: str = "cuda",
) -> dict:
    """
    Fine-tune the merged 360-deg SHARP Gaussians with gsplat 1.5.3 against:
      - 10 crisp 4K-upscaled origin views (weight 1.0, heals seams & locks in 4K sharpness)
      - 8 Difix3D+-repaired off-center parallax views (weight 0.35, heals disocclusion streaks)
    Exports ALL surviving Gaussians to Niantic SPZ v2 (.spz).
    """
    t0 = time.perf_counter()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    data = np.load(work_dir / "init_gaussians.npz")
    meta = json.loads((work_dir / "faces_meta.json").read_text(encoding="utf-8"))
    novel_meta_p = work_dir / "novel_meta.json"
    novels = json.loads(novel_meta_p.read_text(encoding="utf-8"))["novels"] if novel_meta_p.exists() else []

    # Load supervision views onto GPU
    origin_views = []
    for f in meta["faces"]:
        arr = np.asarray(Image.open(f["image_path"]).convert("RGB"), dtype=np.float32) / 255.0
        H, W = arr.shape[:2]
        r_c2w = np.array(f["r_c2w"], dtype=np.float32)
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = r_c2w
        w2c = np.linalg.inv(c2w).astype(np.float32)
        f_px = float(f["f_px"])
        K = np.array([[f_px, 0, W / 2.0], [0, f_px, H / 2.0], [0, 0, 1.0]], dtype=np.float32)
        origin_views.append({
            "gt": torch.from_numpy(arr).to(device),
            "vm": torch.from_numpy(w2c).to(device).unsqueeze(0),
            "K": torch.from_numpy(K).to(device).unsqueeze(0),
            "H": H,
            "W": W,
            "weight": 1.0,
        })

    novel_views = []
    for nv in novels:
        fp = Path(nv["fixed_path"])
        if not fp.exists():
            continue
        arr = np.asarray(Image.open(fp).convert("RGB"), dtype=np.float32) / 255.0
        H, W = arr.shape[:2]
        novel_views.append({
            "gt": torch.from_numpy(arr).to(device),
            "vm": torch.tensor(nv["w2c"], dtype=torch.float32, device=device).unsqueeze(0),
            "K": torch.tensor(nv["K"], dtype=torch.float32, device=device).unsqueeze(0),
            "H": H,
            "W": W,
            "weight": novel_weight,
        })

    # Learnable 3DGS parameters initialized directly from Apple ML-SHARP
    xyz_init = torch.from_numpy(data["xyz"]).to(device=device, dtype=torch.float32)
    sc_init = torch.log(torch.from_numpy(np.clip(data["scales"], 1e-5, 200.0)).to(device=device, dtype=torch.float32))
    q_init = F.normalize(torch.from_numpy(data["quats"]).to(device=device, dtype=torch.float32), dim=-1)
    op_clamped = np.clip(data["opacities"], 1e-4, 1.0 - 1e-4)
    op_logit_init = torch.from_numpy(np.log(op_clamped / (1.0 - op_clamped))).to(device=device, dtype=torch.float32)
    rgb_init = torch.from_numpy(np.clip(data["rgb"], 0.0, 1.0)).to(device=device, dtype=torch.float32)

    means = torch.nn.Parameter(xyz_init)
    log_scales = torch.nn.Parameter(sc_init)
    quats = torch.nn.Parameter(q_init)
    op_logits = torch.nn.Parameter(op_logit_init)
    colors = torch.nn.Parameter(rgb_init)

    optimizer = torch.optim.Adam([
        {"params": [means], "lr": 2.0e-5},       # gentle polish: preserves SHARP's 35+ dB metric geometry
        {"params": [log_scales], "lr": 3.0e-4},
        {"params": [quats], "lr": 1.0e-4},
        {"params": [op_logits], "lr": 1.0e-3},
        {"params": [colors], "lr": 3.0e-4},
    ])

    def eval_origin_psnr():
        psnrs = []
        with torch.no_grad():
            sc_c = torch.exp(log_scales.clamp(min=-10.0, max=5.3))
            q_c = F.normalize(quats, dim=-1)
            op_c = torch.sigmoid(op_logits)
            col_c = colors.clamp(0.0, 1.0)
            for v in origin_views[:4]:
                r, _, _ = rasterization(
                    means=means, quats=q_c, scales=sc_c, opacities=op_c, colors=col_c,
                    viewmats=v["vm"], Ks=v["K"], width=v["W"], height=v["H"],
                    packed=True, render_mode="RGB",
                )
                mse = F.mse_loss(r[0].clamp(0.0, 1.0), v["gt"]).item()
                psnrs.append(-10.0 * math.log10(max(mse, 1e-8)))
        return round(float(np.mean(psnrs)), 2)

    psnr_before = eval_origin_psnr()

    t_opt = time.perf_counter()
    n_orig = len(origin_views)
    n_nov = len(novel_views)
    all_params = [means, log_scales, quats, op_logits, colors]
    for step in range(refine_steps):
        # 80% crisp 4K origin views, 20% Difix3D+ parallax views
        if n_nov > 0 and (step % 5 == 4):
            v = novel_views[(step // 5) % n_nov]
        else:
            v = origin_views[step % n_orig]

        optimizer.zero_grad(set_to_none=True)
        sc = torch.exp(log_scales.clamp(min=-10.0, max=5.3))
        q = F.normalize(quats, dim=-1)
        op = torch.sigmoid(op_logits)
        col = colors.clamp(0.0, 1.0)

        renders, _, _ = rasterization(
            means=means, quats=q, scales=sc, opacities=op, colors=col,
            viewmats=v["vm"], Ks=v["K"], width=v["W"], height=v["H"],
            packed=True, render_mode="RGB",
        )
        pred = renders[0].clamp(0.0, 1.0)
        gt = v["gt"]
        l1 = F.l1_loss(pred, gt)
        ssim_l = _ssim_loss(pred.permute(2, 0, 1).unsqueeze(0), gt.permute(2, 0, 1).unsqueeze(0))
        scale_reg = 0.002 * F.relu(sc.max(dim=-1).values - 0.14).mean()
        loss = v["weight"] * (0.8 * l1 + 0.2 * ssim_l) + scale_reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, max_norm=0.1)
        optimizer.step()

    if device == "cuda":
        torch.cuda.synchronize()
    opt_ms = round((time.perf_counter() - t_opt) * 1000.0, 1)
    psnr_after = eval_origin_psnr()

    # Safety guard: if optimization degraded quality vs SHARP's 35+ dB init, revert to init
    reverted = False
    if psnr_after < psnr_before - 0.5:
        reverted = True
        with torch.no_grad():
            means.copy_(torch.from_numpy(data["xyz"]).to(device=device, dtype=torch.float32))
            log_scales.copy_(torch.log(torch.from_numpy(np.clip(data["scales"], 1e-5, 2.0)).to(device=device, dtype=torch.float32)))
            quats.copy_(F.normalize(torch.from_numpy(data["quats"]).to(device=device, dtype=torch.float32), dim=-1))
            op_logits.copy_(torch.from_numpy(np.log(op_clamped / (1.0 - op_clamped))).to(device=device, dtype=torch.float32))
            colors.copy_(torch.from_numpy(np.clip(data["rgb"], 0.0, 1.0)).to(device=device, dtype=torch.float32))
        psnr_after = eval_origin_psnr()

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 3) if device == "cuda" else 0.0

    # Extract final refined Gaussians & filter dead splats / stretched needles
    t_exp = time.perf_counter()
    with torch.no_grad():
        xyz_f = means.detach().cpu().numpy().astype(np.float32)
        sc_f = torch.exp(log_scales.detach().clamp(min=-10.0, max=5.3)).cpu().numpy().astype(np.float32)
        q_f = F.normalize(quats.detach(), dim=-1).cpu().numpy().astype(np.float32)
        op_f = torch.sigmoid(op_logits.detach()).cpu().numpy().astype(np.float32)
        rgb_f = colors.detach().clamp(0.0, 1.0).cpu().numpy().astype(np.float32)

    s_sorted = np.sort(sc_f, axis=-1)
    r_f = np.linalg.norm(xyz_f, axis=-1)
    is_needle = (r_f < 25.0) & (s_sorted[:, 2] > 0.35) & ((s_sorted[:, 2] / np.maximum(s_sorted[:, 1], 1e-6)) > 12.0)
    keep = (
        (op_f >= min_opacity)
        & (~is_needle)
        & np.all(np.isfinite(xyz_f), axis=-1)
        & np.all(np.isfinite(sc_f), axis=-1)
    )
    xyz_f, sc_f, q_f, op_f, rgb_f = xyz_f[keep], sc_f[keep], q_f[keep], op_f[keep], rgb_f[keep]

    t_hf = time.perf_counter()
    added_fill = 0
    if fill_holes:
        xyz_f, sc_f, q_f, rgb_f, op_f, added_fill = apply_3d_hole_fill(xyz_f, sc_f, q_f, rgb_f, op_f)
    hole_fill_ms = round((time.perf_counter() - t_hf) * 1000.0, 1)

    num_exported, spz_bytes = pack_spz_v2(xyz_f, sc_f, q_f, rgb_f, op_f, out_spz_path)
    export_ms = round((time.perf_counter() - t_exp) * 1000.0, 1)

    del means, log_scales, quats, op_logits, colors, origin_views, novel_views, optimizer
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "ok": True,
        "refine_steps": refine_steps,
        "origin_views": n_orig,
        "novel_views": n_nov,
        "psnr_before_db": psnr_before,
        "psnr_after_db": psnr_after,
        "reverted_to_init": reverted,
        "input_gaussians": int(len(data["xyz"])),
        "hole_fill_added": added_fill,
        "hole_fill_ms": hole_fill_ms,
        "exported_gaussians": num_exported,
        "spz_bytes": spz_bytes,
        "refine_ms": opt_ms,
        "export_spz_ms": export_ms,
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "peak_vram_gb": peak_vram_gb,
    }
