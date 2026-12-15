"""AnySplat (Feed-forward Multi-View 3DGS) inference pipeline for RunPod L40S.

Takes N uncalibrated frames (e.g. 16-36 frames from a 360° video), runs
InternRobotics/AnySplat (lhjiang/anysplat) in a single feed-forward pass (~2-5s on L40S),
and exports compact .splat + SparkJS-compatible cameras.json.
"""
from __future__ import annotations

import os
import shutil
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def _install_shims():
    """Install pure-PyTorch torch_scatter shim and stub unused diff_gaussian_rasterization."""
    if "torch_scatter" not in sys.modules:
        ts = types.ModuleType("torch_scatter")

        def scatter_max(src: torch.Tensor, index: torch.Tensor, dim: int = 0, dim_size: int | None = None):
            assert dim == 0
            n = int(index.max().item()) + 1 if dim_size is None else int(dim_size)
            out = torch.full((n,) + src.shape[1:], -torch.inf, dtype=src.dtype, device=src.device)
            idx = index.view((-1,) + (1,) * (src.ndim - 1)).expand_as(src)
            out.scatter_reduce_(0, idx, src, reduce="amax", include_self=True)
            return out, None

        def scatter_add(src: torch.Tensor, index: torch.Tensor, dim: int = 0, dim_size: int | None = None):
            assert dim == 0
            n = int(index.max().item()) + 1 if dim_size is None else int(dim_size)
            out = torch.zeros((n,) + src.shape[1:], dtype=src.dtype, device=src.device)
            out.index_add_(0, index, src)
            return out

        ts.scatter_max = scatter_max
        ts.scatter_add = scatter_add
        sys.modules["torch_scatter"] = ts

    if "diff_gaussian_rasterization" not in sys.modules:
        dgr = types.ModuleType("diff_gaussian_rasterization")
        dgr.GaussianRasterizationSettings = object
        dgr.GaussianRasterizer = object
        sys.modules["diff_gaussian_rasterization"] = dgr

    # Stub unused training/eval-only packages that AnySplat's __init__.py eagerly imports
    for mod_name in (
        "lightning",
        "lightning.pytorch",
        "lightning.pytorch.utilities",
        "wandb",
        "moviepy",
        "moviepy.editor",
        "open3d",
        "viser",
        "nerfview",
        "trimesh",
        "pycolmap",
        "skvideo",
        "skvideo.io",
        "xformers",
        "xformers.ops",
    ):
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.LightningModule = object
            m.rank_zero_only = lambda fn: fn
            sys.modules[mod_name] = m


_MODEL_CACHE: dict[str, Any] = {}


def _ensure_plain_cache(model_id: str = "lhjiang/anysplat") -> str:
    """Download AnySplat weights as plain files into MODELS_DIR (avoids symlinks on Global Volume)."""
    models_root = Path(os.environ.get("MODELS_DIR", "/tmp/model_cache/models"))
    slug = model_id.replace("/", "__").replace(".", "_")
    local_dir = models_root / slug
    cfg_file = local_dir / "config.json"
    weights_file = local_dir / "model.safetensors"
    if cfg_file.exists() and weights_file.exists() and weights_file.stat().st_size > 10_000_000:
        return str(local_dir)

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


def get_anysplat_model(model_id: str = "lhjiang/anysplat", device: str = "cuda"):
    if model_id in _MODEL_CACHE:
        return _MODEL_CACHE[model_id]

    _install_shims()
    vendor_dir = "/app/vendor/AnySplat"
    if Path(vendor_dir).exists() and vendor_dir not in sys.path:
        sys.path.insert(0, vendor_dir)

    from src.model.model.anysplat import AnySplat

    t0 = time.perf_counter()
    local_dir = _ensure_plain_cache(model_id)
    model = AnySplat.from_pretrained(local_dir).to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    print(f"[AnySplat] Loaded {model_id} from {local_dir} in {time.perf_counter() - t0:.2f}s", flush=True)
    _MODEL_CACHE[model_id] = model
    return model


def save_anysplat_output(
    means: torch.Tensor,       # [N, 3]
    scales: torch.Tensor,      # [N, 3] linear scale
    rotations: torch.Tensor,   # [N, 4] xyzw quaternion
    harmonics: torch.Tensor,   # [N, 3, d_sh]
    opacities: torch.Tensor,   # [N] linear opacity in [0, 1]
    out_path: Path,
    out_format: str = "spz",
    max_gaussians: int = 1_600_000,
    min_opacity: float = 0.01,
) -> dict[str, Any]:
    """Export AnySplat Gaussians to SPZ v2 (.spz) or .splat with depth-fair uniform subsampling."""
    C0 = 0.28209479177387814
    xyz = means.detach().float().cpu().numpy().astype(np.float32)
    sc = scales.detach().float().cpu().numpy().astype(np.float32)
    q_xyzw = F.normalize(rotations.detach().float(), dim=-1).cpu().numpy().astype(np.float32)
    # AnySplat rotations are (x, y, z, w) -> SPZ/.splat expect (w, x, y, z)
    q_wxyz = np.stack([q_xyzw[:, 3], q_xyzw[:, 0], q_xyzw[:, 1], q_xyzw[:, 2]], axis=-1)
    op = opacities.detach().float().cpu().numpy().reshape(-1).clip(0.0, 1.0)
    f_dc = harmonics[..., 0].detach().float().cpu().numpy().reshape(-1, 3)
    rgb = np.clip(0.5 + C0 * f_dc, 0.0, 1.0)

    n_raw = len(xyz)
    keep = (op >= min_opacity) & np.isfinite(xyz).all(axis=1) & np.isfinite(sc).all(axis=1)
    xyz, sc, q_wxyz, op, rgb = xyz[keep], sc[keep], q_wxyz[keep], op[keep], rgb[keep]

    # Uniform deterministic subsampling preserves BOTH tiny foreground splats and large background splats equally!
    if max_gaussians > 0 and len(xyz) > max_gaussians:
        rng = np.random.default_rng(42)
        sel = rng.choice(len(xyz), size=max_gaussians, replace=False)
        sel.sort()
        xyz, sc, q_wxyz, op, rgb = xyz[sel], sc[sel], q_wxyz[sel], op[sel], rgb[sel]

    if out_format == "spz":
        from pano_gsplat_refine import pack_spz_v2
        n_pts, sz_bytes = pack_spz_v2(
            xyz=xyz,
            scales=sc,
            quats_wxyz=q_wxyz,
            rgb_srgb=rgb,
            opacities=op,
            out_path=out_path,
            fractional_bits=12,
            compresslevel=4,
        )
        return {
            "raw_gaussians": int(n_raw),
            "saved_gaussians": int(n_pts),
            "format": "spz",
            "file_mb": round(sz_bytes / 1e6, 2),
        }

    rgba = np.empty((len(xyz), 4), dtype=np.uint8)
    rgba[:, :3] = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    rgba[:, 3] = np.clip(op * 255.0, 0, 255).astype(np.uint8)
    rot_u8 = np.clip(q_wxyz * 128.0 + 128.0, 0, 255).astype(np.uint8)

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
    return {
        "raw_gaussians": int(n_raw),
        "saved_gaussians": int(len(xyz)),
        "format": "splat",
        "file_mb": round(out_path.stat().st_size / 1e6, 2),
    }


def run_anysplat_from_frames(
    frame_paths: list[Path],
    work_dir: Path,
    out_format: str = "spz",
    max_gaussians: int = 1_600_000,
    min_opacity: float = 0.01,
    model_id: str = "lhjiang/anysplat",
) -> dict[str, Any]:
    """Run feed-forward AnySplat on a list of frame paths -> .spz/.splat + cameras.json."""
    t_total = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t_load0 = time.perf_counter()
    was_warm = model_id in _MODEL_CACHE
    model = get_anysplat_model(model_id=model_id, device=str(device))
    load_s = round(time.perf_counter() - t_load0, 2)

    from src.utils.image import process_image

    imgs = [process_image(str(p)) for p in frame_paths]
    images = torch.stack(imgs, dim=0).unsqueeze(0).to(device)  # [1, V, 3, H, W] in [-1, 1]
    _, v, _, h, w = images.shape

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_inf0 = time.perf_counter()
    with torch.no_grad():
        gaussians, pred_context_pose = model.inference((images + 1.0) * 0.5)
    if device.type == "cuda":
        torch.cuda.synchronize()
    inf_s = round(time.perf_counter() - t_inf0, 2)

    ext_name = "spz" if out_format == "spz" else "splat"
    out_file = work_dir / f"anysplat.{ext_name}"
    exp_stats = save_anysplat_output(
        gaussians.means[0],
        gaussians.scales[0],
        gaussians.rotations[0],
        gaussians.harmonics[0],
        gaussians.opacities[0],
        out_file,
        out_format=out_format,
        max_gaussians=max_gaussians,
        min_opacity=min_opacity,
    )

    # Convert predicted camera poses (AnySplat extrinsic is C2W [1, V, 4, 4] in OpenCV coords)
    ext = pred_context_pose["extrinsic"][0].detach().float().cpu().numpy()  # [V, 4, 4]
    intr = pred_context_pose["intrinsic"][0].detach().float().cpu().numpy()  # [V, 3, 3]
    cams = []
    for i in range(len(ext)):
        C2W = ext[i]
        pos_cv = C2W[:3, 3]
        fwd_cv = C2W[:3, 2]
        cams.append({
            "frame": frame_paths[i].name,
            "pos_gl": [float(pos_cv[0]), float(-pos_cv[1]), float(-pos_cv[2])],
            "fwd_gl": [float(fwd_cv[0]), float(-fwd_cv[1]), float(-fwd_cv[2])],
        })

    cam_meta = {
        "num_frames": len(frame_paths),
        "processed_hw": [int(h), int(w)],
        "intrinsics_0": intr[0].tolist(),
        "cameras": cams,
    }

    return {
        "out_path": str(out_file),
        "out_format": ext_name,
        "cameras": cam_meta,
        "stats": {
            **exp_stats,
            "was_warm": was_warm,
            "model_load_s": load_s,
            "inference_s": inf_s,
            "total_s": round(time.perf_counter() - t_total, 2),
            "num_frames": int(v),
            "input_hw": [int(h), int(w)],
            "model_id": model_id,
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        },
    }
