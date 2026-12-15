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

    # 4. Scales: log(scale) quantized as (log_scale + 10.0) * 16.0 -> uint8
    log_sc = np.log(np.clip(scales, 1e-6, 10.0))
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


def refine_pano_gaussians(
    work_dir: Path,
    out_spz_path: Path,
    refine_steps: int = 300,
    novel_weight: float = 0.35,
    min_opacity: float = 0.008,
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
    sc_init = torch.log(torch.from_numpy(np.clip(data["scales"], 1e-5, 2.0)).to(device=device, dtype=torch.float32))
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
            sc_c = torch.exp(log_scales.clamp(min=-10.0, max=0.7))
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
        sc = torch.exp(log_scales.clamp(min=-10.0, max=0.7))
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
        sc_f = torch.exp(log_scales.detach().clamp(min=-10.0, max=0.7)).cpu().numpy().astype(np.float32)
        q_f = F.normalize(quats.detach(), dim=-1).cpu().numpy().astype(np.float32)
        op_f = torch.sigmoid(op_logits.detach()).cpu().numpy().astype(np.float32)
        rgb_f = colors.detach().clamp(0.0, 1.0).cpu().numpy().astype(np.float32)

    s_sorted = np.sort(sc_f, axis=-1)
    is_needle = (s_sorted[:, 2] > 0.35) & ((s_sorted[:, 2] / np.maximum(s_sorted[:, 1], 1e-6)) > 12.0)
    keep = (
        (op_f >= min_opacity)
        & (~is_needle)
        & np.all(np.isfinite(xyz_f), axis=-1)
        & np.all(np.isfinite(sc_f), axis=-1)
    )
    xyz_f, sc_f, q_f, op_f, rgb_f = xyz_f[keep], sc_f[keep], q_f[keep], op_f[keep], rgb_f[keep]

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
        "exported_gaussians": num_exported,
        "spz_bytes": spz_bytes,
        "refine_ms": opt_ms,
        "export_spz_ms": export_ms,
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "peak_vram_gb": peak_vram_gb,
    }
