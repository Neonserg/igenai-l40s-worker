"""
Persistent Warm GPU Daemon #2 (runs inside /opt/venv-sharp, port 8002):
  - Apple ML-SHARP (single photo -> 3D Gaussian Splat .ply)
  - NVIDIA Difix3D+ (nvidia/difix_ref, 1-step novel-view restoration with reference image)
Models are lazy-loaded on first request (or /warmup) and kept resident in VRAM on L40S.
"""
import base64
import gzip
import io
import json
import math
import os
import sys
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, "/app/vendor/Difix3D/src")

import numpy as np
import psutil
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial.transform import Rotation

import diffusers.loaders
if not hasattr(diffusers.loaders, "FromOriginalVAEMixin"):
    diffusers.loaders.FromOriginalVAEMixin = diffusers.loaders.FromOriginalModelMixin

from pipeline_difix import DifixPipeline
from sharp.models import PredictorParams, create_predictor
from sharp.utils import color_space as sharp_cs
from sharp.utils import io as sharp_io
from sharp.utils.gaussians import save_ply, unproject_gaussians

DEFAULT_MODEL_URL = "https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt"


@torch.no_grad()
def predict_image(predictor, image: np.ndarray, f_px: float, device: torch.device):
    """Predict metric 3D Gaussians from an RGB image (without importing sharp.cli.render / gsplat)."""
    internal_shape = (1536, 1536)
    image_pt = torch.from_numpy(image.copy()).float().to(device).permute(2, 0, 1) / 255.0
    _, height, width = image_pt.shape
    disparity_factor = torch.tensor([f_px / width], device=device, dtype=torch.float32)
    image_resized_pt = F.interpolate(
        image_pt[None],
        size=(internal_shape[1], internal_shape[0]),
        mode="bilinear",
        align_corners=True,
    )
    gaussians_ndc = predictor(image_resized_pt, disparity_factor)
    intrinsics = torch.tensor(
        [[f_px, 0, width / 2, 0], [0, f_px, height / 2, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        dtype=torch.float32,
        device=device,
    )
    intrinsics_resized = intrinsics.clone()
    intrinsics_resized[0] *= internal_shape[0] / width
    intrinsics_resized[1] *= internal_shape[1] / height
    return unproject_gaussians(gaussians_ndc, torch.eye(4, device=device), intrinsics_resized, internal_shape)

PORT = int(os.environ.get("SHARP_PORT", "8002"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MODELS_DIR = Path(os.environ.get("MODELS_DIR", "/tmp/model_cache/models"))
MODELS_DIR.mkdir(parents=True, exist_ok=True)

LOCK = threading.Lock()
STATE = {
    "sharp": None,
    "difix": None,
}


def get_vram_gb():
    if not torch.cuda.is_available():
        return {"allocated_gb": 0.0, "reserved_gb": 0.0}
    return {
        "allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 3),
        "reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 3),
    }


def get_system_resources():
    proc = psutil.Process(os.getpid())
    vm = psutil.virtual_memory()
    return {
        "proc_rss_gb": round(proc.memory_info().rss / 1e9, 3),
        "sys_ram_used_gb": round(vm.used / 1e9, 3),
        "sys_ram_total_gb": round(vm.total / 1e9, 3),
        "cpu_count": os.cpu_count() or 1,
    }


# 6 cubemap faces in OpenCV world coordinates (+x right, +y down, +z forward).
# Columns of R_c2w are [cam_x_in_world, cam_y_in_world, cam_z_in_world], all det=+1.
CUBEMAP_FACES = [
    ("front", np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)),
    ("right", np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.float32)),
    ("back",  np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=np.float32)),
    ("left",  np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], dtype=np.float32)),
    ("up",    np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float32)),
    ("down",  np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32)),
]


def equirect_to_cubemap_faces(equirect_np: np.ndarray, face_size: int = 768, face_fov_deg: float = 104.0):
    """Project a 2:1 equirectangular RGB uint8 image into 6 overlapping perspective cubemap faces."""
    f_px = (face_size / 2.0) / math.tan(math.radians(face_fov_deg / 2.0))
    dev = torch.device(DEV)
    eq_t = torch.from_numpy(equirect_np).to(dev, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0

    # Pixel grid in face camera frame (+x right, +y down, +z = f_px)
    lin = torch.linspace(0.5 - face_size / 2.0, face_size / 2.0 - 0.5, face_size, device=dev)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    zz = torch.full_like(xx, f_px)
    rays_cam = torch.stack([xx, yy, zz], dim=-1)
    rays_cam = F.normalize(rays_cam, dim=-1)  # (S, S, 3)

    faces = []
    for name, r_c2w_np in CUBEMAP_FACES:
        r_c2w = torch.from_numpy(r_c2w_np).to(dev)
        # world_ray = rays_cam @ R_c2w.T
        rays_w = rays_cam @ r_c2w.T
        dx, dy, dz = rays_w[..., 0], rays_w[..., 1], rays_w[..., 2]
        lon = torch.atan2(dx, dz)  # [-pi, pi]
        lat = torch.asin(torch.clamp(-dy, -1.0, 1.0))  # [-pi/2, pi/2]
        grid_x = lon / math.pi
        grid_y = -lat / (math.pi / 2.0)
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)  # (1, S, S, 2)
        sampled = F.grid_sample(eq_t, grid, mode="bilinear", padding_mode="border", align_corners=False)
        face_np = (sampled[0].permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
        faces.append((name, r_c2w_np, face_np))
    return faces, f_px


def quat_mul_wxyz(q1_wxyz: np.ndarray, q2_wxyz: np.ndarray) -> np.ndarray:
    """Multiply quaternion q1 (4,) with array of quaternions q2 (N, 4) in (w, x, y, z) order."""
    w1, x1, y1, z1 = q1_wxyz[0], q1_wxyz[1], q1_wxyz[2], q1_wxyz[3]
    w2, x2, y2, z2 = q2_wxyz[:, 0], q2_wxyz[:, 1], q2_wxyz[:, 2], q2_wxyz[:, 3]
    out = np.empty_like(q2_wxyz, dtype=np.float32)
    out[:, 0] = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    out[:, 1] = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    out[:, 2] = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    out[:, 3] = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    norm = np.linalg.norm(out, axis=-1, keepdims=True)
    return out / np.maximum(norm, 1e-8)


def align_face_scales(face_records: list[dict]) -> list[float]:
    """Solve per-face metric scale factors via overlapping spherical angular bins."""
    n_faces = len(face_records)
    lon_bins, lat_bins = 180, 90
    total_bins = lon_bins * lat_bins
    face_bin_med = []

    for rec in face_records:
        pts_w = rec["xyz_cam"] @ rec["r_c2w"].T
        op = rec["opacities"]
        z_cam = rec["xyz_cam"][:, 2]
        mask = (op > 0.15) & (z_cam > 0.15)
        pts_w = pts_w[mask]
        if len(pts_w) == 0:
            face_bin_med.append({})
            continue
        r = np.linalg.norm(pts_w, axis=-1)
        inv_r = 1.0 / np.maximum(r, 1e-6)
        dx, dy, dz = pts_w[:, 0] * inv_r, pts_w[:, 1] * inv_r, pts_w[:, 2] * inv_r
        lon = np.arctan2(dx, dz)  # [-pi, pi]
        lat = np.arcsin(np.clip(-dy, -1.0, 1.0))  # [-pi/2, pi/2]
        bi = np.clip(((lon / (2.0 * np.pi) + 0.5) * lon_bins).astype(np.int32), 0, lon_bins - 1)
        bj = np.clip(((0.5 - lat / np.pi) * lat_bins).astype(np.int32), 0, lat_bins - 1)
        bidx = bj * lon_bins + bi

        # Fast per-bin median via sorting by bin index
        order = np.argsort(bidx)
        b_sorted = bidx[order]
        r_sorted = r[order]
        uniq, starts, counts = np.unique(b_sorted, return_index=True, return_counts=True)
        meds = {}
        for u, s, c in zip(uniq, starts, counts):
            if c >= 3:
                meds[int(u)] = float(np.median(r_sorted[s : s + c]))
        face_bin_med.append(meds)

    # Weighted least-squares: log(s_i) - log(s_j) = median(log(r_j) - log(r_i))
    rows = []
    rhs = []
    for i in range(n_faces):
        mi = face_bin_med[i]
        if not mi:
            continue
        for j in range(i + 1, n_faces):
            mj = face_bin_med[j]
            if not mj:
                continue
            shared = mi.keys() & mj.keys()
            if len(shared) < 10:
                continue
            diffs = np.array([math.log(mj[k]) - math.log(mi[k]) for k in shared], dtype=np.float64)
            delta = float(np.median(diffs))
            w = math.sqrt(len(shared))
            row = np.zeros(n_faces, dtype=np.float64)
            row[i] = w
            row[j] = -w
            rows.append(row)
            rhs.append(w * delta)

    if not rows:
        return [1.0] * n_faces

    # Soft anchor: sum(log_s) = 0 (preserves SHARP's average metric scale)
    rows.append(np.ones(n_faces, dtype=np.float64) * 5.0)
    rhs.append(0.0)
    A = np.vstack(rows)
    b = np.array(rhs, dtype=np.float64)
    log_s, *_ = np.linalg.lstsq(A, b, rcond=None)
    scales = [round(float(np.clip(math.exp(x), 0.6, 1.65)), 4) for x in log_s]
    return scales


def pack_splat_bytes(
    xyz: np.ndarray,
    scales: np.ndarray,
    quats_wxyz: np.ndarray,
    rgb_srgb: np.ndarray,
    opacities: np.ndarray,
    max_gaussians: int = 450_000,
    min_opacity: float = 0.02,
) -> tuple[bytes, int]:
    """Filter, rank by surface-area importance, and pack into Antimatter15/SparkJS 32-byte .splat format."""
    keep = (opacities >= min_opacity) & np.all(np.isfinite(xyz), axis=-1) & np.all(np.isfinite(scales), axis=-1)
    xyz = xyz[keep]
    scales = np.clip(scales[keep], 1e-6, 10.0)
    quats_wxyz = quats_wxyz[keep]
    rgb_srgb = np.clip(rgb_srgb[keep], 0.0, 1.0)
    opacities = np.clip(opacities[keep], 0.0, 1.0)

    # Importance = opacity * (largest_scale * middle_scale) so flat wall/floor splats are preserved
    s_sorted = np.sort(scales, axis=-1)
    importance = opacities * (s_sorted[:, 2] * s_sorted[:, 1])

    if max_gaussians and len(xyz) > max_gaussians:
        top_idx = np.argpartition(-importance, max_gaussians)[:max_gaussians]
        order = top_idx[np.argsort(-importance[top_idx])]
    else:
        order = np.argsort(-importance)

    xyz = xyz[order].astype(np.float32)
    scales = scales[order].astype(np.float32)
    q = quats_wxyz[order].astype(np.float32)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
    rgb = rgb_srgb[order]
    op = opacities[order]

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
    buf["scale"] = scales
    buf["rgba"] = rgba
    buf["rot"] = rot_u8
    return buf.tobytes(), len(xyz)


def ensure_sharp():
    if STATE["sharp"] is None:
        t0 = time.perf_counter()
        ckpt_dir = MODELS_DIR / "sharp"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / "sharp_2572gikvuh.pt"
        if not ckpt_path.exists():
            print(f"[worker_sharp] Downloading SHARP checkpoint to {ckpt_path}...", flush=True)
            tmp_path = ckpt_path.with_suffix(".pt.part")
            torch.hub.download_url_to_file(DEFAULT_MODEL_URL, str(tmp_path), progress=False)
            tmp_path.replace(ckpt_path)
        print(f"[worker_sharp] Loading SHARP from {ckpt_path} onto {DEV}...", flush=True)
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        predictor = create_predictor(PredictorParams())
        predictor.load_state_dict(sd)
        predictor.eval().to(DEV)
        STATE["sharp"] = predictor
        print(f"[worker_sharp] SHARP ready in {time.perf_counter() - t0:.2f}s | VRAM={get_vram_gb()}", flush=True)
    return STATE["sharp"]


def ensure_difix():
    if STATE["difix"] is None:
        t0 = time.perf_counter()
        difix_dir = MODELS_DIR / "difix_ref"
        idx_file = difix_dir / "model_index.json"
        if not (idx_file.exists() and idx_file.stat().st_size > 10):
            from huggingface_hub import snapshot_download
            print(f"[worker_sharp] Downloading nvidia/difix_ref (plain files, no symlinks) to {difix_dir}...", flush=True)
            difix_dir.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                repo_id="nvidia/difix_ref",
                local_dir=str(difix_dir),
                local_dir_use_symlinks=False,
            )
        print(f"[worker_sharp] Loading nvidia/difix_ref from {difix_dir} onto {DEV}...", flush=True)
        pipe = DifixPipeline.from_pretrained(
            str(difix_dir),
            torch_dtype=torch.float16 if DEV == "cuda" else torch.float32,
            trust_remote_code=True,
            local_files_only=True,
        )
        pipe.to(DEV)
        STATE["difix"] = pipe
        print(f"[worker_sharp] Difix3D+ ready in {time.perf_counter() - t0:.2f}s | VRAM={get_vram_gb()}", flush=True)
    return STATE["difix"]


def decode_pil(b64_str):
    raw = base64.b64decode(b64_str)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def encode_pil(img, fmt="PNG", quality=92):
    buf = io.BytesIO()
    if fmt.upper() in ("JPG", "JPEG"):
        img.save(buf, format="JPEG", quality=quality)
    else:
        img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, obj):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {
                "ok": True,
                "device": DEV,
                "sharp_loaded": STATE["sharp"] is not None,
                "difix_loaded": STATE["difix"] is not None,
                "vram": get_vram_gb(),
                "models_dir": str(MODELS_DIR),
            })
            return
        self._send(404, {"error": "Not found"})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

            if self.path == "/warmup":
                targets = body.get("models", ["sharp", "difix"])
                res = {}
                with LOCK:
                    if "sharp" in targets:
                        was = STATE["sharp"] is not None
                        t0 = time.perf_counter()
                        ensure_sharp()
                        res["sharp"] = {"was_loaded": was, "load_s": round(time.perf_counter() - t0, 2)}
                    if "difix" in targets:
                        was = STATE["difix"] is not None
                        t0 = time.perf_counter()
                        ensure_difix()
                        res["difix"] = {"was_loaded": was, "load_s": round(time.perf_counter() - t0, 2)}
                self._send(200, {"ok": True, "loaded": res, "vram": get_vram_gb()})
                return

            if self.path == "/sharp":
                image_b64 = body["image_b64"]
                focal_px_override = body.get("focal_px")
                return_ply = bool(body.get("return_ply", False))
                return_format = str(body.get("return_format", "ply" if return_ply else "none")).lower()
                gzip_ply = bool(body.get("gzip_ply", True))
                max_gaussians = int(body.get("max_gaussians", 450_000))
                min_opacity = float(body.get("min_opacity", 0.02))

                with LOCK:
                    t_req = time.perf_counter()
                    if DEV == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                    was_warm = STATE["sharp"] is not None
                    t_l0 = time.perf_counter()
                    predictor = ensure_sharp()
                    load_s = round(time.perf_counter() - t_l0, 3)

                    with tempfile.TemporaryDirectory(prefix="sharp_") as tmp:
                        tmp_dir = Path(tmp)
                        img_path = tmp_dir / "input.jpg"
                        img_path.write_bytes(base64.b64decode(image_b64))
                        image, _, f_px = sharp_io.load_rgb(img_path)
                        if focal_px_override:
                            f_px = float(focal_px_override)
                        height, width = image.shape[:2]

                        if DEV == "cuda":
                            torch.cuda.synchronize()
                        t_inf = time.perf_counter()
                        gaussians = predict_image(predictor, image, f_px, torch.device(DEV))
                        if DEV == "cuda":
                            torch.cuda.synchronize()
                        inf_ms = round((time.perf_counter() - t_inf) * 1000.0, 1)

                        peak_vram_gb = (
                            round(torch.cuda.max_memory_allocated() / 1e9, 3)
                            if DEV == "cuda"
                            else 0.0
                        )

                        num_gaussians = int(gaussians.mean_vectors.shape[1]) if gaussians.mean_vectors.ndim == 3 else int(gaussians.mean_vectors.shape[0])

                        resp = {
                            "ok": True,
                            "was_warm": was_warm,
                            "model_load_s": load_s,
                            "image_size": [width, height],
                            "focal_px": round(float(f_px), 2),
                            "num_gaussians": num_gaussians,
                            "inference_ms": inf_ms,
                            "peak_vram_gb": peak_vram_gb,
                            "vram": get_vram_gb(),
                            "resources": get_system_resources(),
                        }

                        if return_format == "splat":
                            t_save = time.perf_counter()
                            xyz = gaussians.mean_vectors.flatten(0, 1).detach().cpu().numpy()
                            sc = gaussians.singular_values.flatten(0, 1).detach().cpu().numpy()
                            q = gaussians.quaternions.flatten(0, 1).detach().cpu().numpy()
                            rgb_srgb = sharp_cs.linearRGB2sRGB(gaussians.colors.flatten(0, 1)).detach().cpu().numpy()
                            op = gaussians.opacities.flatten(0, 1).detach().cpu().numpy()
                            splat_bytes, exported_n = pack_splat_bytes(
                                xyz, sc, q, rgb_srgb, op,
                                max_gaussians=max_gaussians,
                                min_opacity=min_opacity,
                            )
                            gz = gzip.compress(splat_bytes, compresslevel=6)
                            resp["save_splat_ms"] = round((time.perf_counter() - t_save) * 1000.0, 1)
                            resp["exported_gaussians"] = exported_n
                            resp["splat_bytes"] = len(splat_bytes)
                            resp["splat_gzip_bytes"] = len(gz)
                            resp["splat_gzip_b64"] = base64.b64encode(gz).decode("ascii")
                        else:
                            t_save = time.perf_counter()
                            ply_path = tmp_dir / "out.ply"
                            save_ply(gaussians, f_px, (height, width), ply_path)
                            ply_bytes = ply_path.read_bytes()
                            resp["save_ply_ms"] = round((time.perf_counter() - t_save) * 1000.0, 1)
                            resp["ply_bytes"] = len(ply_bytes)
                            if return_ply or return_format == "ply":
                                if gzip_ply:
                                    gz = gzip.compress(ply_bytes, compresslevel=3)
                                    resp["ply_gzip_b64"] = base64.b64encode(gz).decode("ascii")
                                    resp["ply_gzip_bytes"] = len(gz)
                                else:
                                    resp["ply_b64"] = base64.b64encode(ply_bytes).decode("ascii")

                        resp["wall_s"] = round(time.perf_counter() - t_req, 3)
                self._send(200, resp)
                return

            if self.path == "/sharp_pano":
                image_b64 = body["image_b64"]
                face_size = int(body.get("face_size", 768))
                face_fov_deg = float(body.get("face_fov_deg", 104.0))
                frustum_eps = float(body.get("frustum_eps", 0.015))
                align_scales = bool(body.get("align_scales", True))
                max_gaussians = int(body.get("max_gaussians", 450_000))
                min_opacity = float(body.get("min_opacity", 0.02))
                return_splat = bool(body.get("return_splat", True))

                with LOCK:
                    t_req = time.perf_counter()
                    if DEV == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                    res_before = get_system_resources()
                    vram_before = get_vram_gb()
                    was_warm = STATE["sharp"] is not None

                    t_l0 = time.perf_counter()
                    predictor = ensure_sharp()
                    load_s = round(time.perf_counter() - t_l0, 3)
                    vram_after_load = get_vram_gb()

                    # 1. Decode equirectangular panorama & project to 6 overlapping cubemap faces
                    t_proj = time.perf_counter()
                    pano_pil = decode_pil(image_b64)
                    pano_w, pano_h = pano_pil.size
                    pano_np = np.asarray(pano_pil, dtype=np.uint8)
                    faces, f_px = equirect_to_cubemap_faces(pano_np, face_size=face_size, face_fov_deg=face_fov_deg)
                    if DEV == "cuda":
                        torch.cuda.synchronize()
                    proj_ms = round((time.perf_counter() - t_proj) * 1000.0, 1)

                    # 2. Run Apple ML-SHARP on all 6 faces
                    face_records = []
                    per_face_ms = {}
                    raw_total_gaussians = 0
                    t_inf_all = time.perf_counter()
                    for fname, r_c2w, face_np in faces:
                        if DEV == "cuda":
                            torch.cuda.synchronize()
                        tf = time.perf_counter()
                        g = predict_image(predictor, face_np, f_px, torch.device(DEV))
                        if DEV == "cuda":
                            torch.cuda.synchronize()
                        per_face_ms[fname] = round((time.perf_counter() - tf) * 1000.0, 1)

                        xyz_cam = g.mean_vectors.flatten(0, 1).detach().cpu().numpy().astype(np.float32)
                        sc = g.singular_values.flatten(0, 1).detach().cpu().numpy().astype(np.float32)
                        q = g.quaternions.flatten(0, 1).detach().cpu().numpy().astype(np.float32)
                        rgb_srgb = sharp_cs.linearRGB2sRGB(g.colors.flatten(0, 1)).detach().cpu().numpy().astype(np.float32)
                        op = g.opacities.flatten(0, 1).detach().cpu().numpy().astype(np.float32)
                        raw_total_gaussians += len(xyz_cam)
                        face_records.append({
                            "name": fname,
                            "r_c2w": r_c2w,
                            "xyz_cam": xyz_cam,
                            "scales": sc,
                            "quats": q,
                            "rgb": rgb_srgb,
                            "opacities": op,
                        })
                    total_inf_ms = round((time.perf_counter() - t_inf_all) * 1000.0, 1)

                    peak_vram_gb = (
                        round(torch.cuda.max_memory_allocated() / 1e9, 3)
                        if DEV == "cuda"
                        else 0.0
                    )

                    # 3. Metric depth-scale alignment across overlapping face borders + frustum clip + world transform
                    t_merge = time.perf_counter()
                    scale_factors = align_face_scales(face_records) if align_scales else [1.0] * len(face_records)
                    face_scale_map = {rec["name"]: s for rec, s in zip(face_records, scale_factors)}

                    all_xyz, all_sc, all_q, all_rgb, all_op = [], [], [], [], []
                    frustum_limit = 1.0 + frustum_eps
                    for rec, sf in zip(face_records, scale_factors):
                        xyz_c = rec["xyz_cam"]
                        z = xyz_c[:, 2]
                        # Clip to inner 90-deg cube face frustum (discards noisy outer border of 104-deg view)
                        in_frustum = (
                            (z > 0.1)
                            & (np.abs(xyz_c[:, 0]) <= z * frustum_limit)
                            & (np.abs(xyz_c[:, 1]) <= z * frustum_limit)
                        )
                        xyz_c = xyz_c[in_frustum] * sf
                        sc = rec["scales"][in_frustum] * sf
                        q = rec["quats"][in_frustum]
                        rgb = rec["rgb"][in_frustum]
                        op = rec["opacities"][in_frustum]

                        # Rotate into unified 360-degree world space
                        r_c2w = rec["r_c2w"]
                        xyz_w = xyz_c @ r_c2w.T
                        q_xyzw = Rotation.from_matrix(r_c2w).as_quat()
                        q_c2w_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float32)
                        q_w = quat_mul_wxyz(q_c2w_wxyz, q)

                        all_xyz.append(xyz_w)
                        all_sc.append(sc)
                        all_q.append(q_w)
                        all_rgb.append(rgb)
                        all_op.append(op)

                    merged_xyz = np.concatenate(all_xyz, axis=0)
                    merged_sc = np.concatenate(all_sc, axis=0)
                    merged_q = np.concatenate(all_q, axis=0)
                    merged_rgb = np.concatenate(all_rgb, axis=0)
                    merged_op = np.concatenate(all_op, axis=0)
                    clipped_gaussians = len(merged_xyz)
                    merge_ms = round((time.perf_counter() - t_merge) * 1000.0, 1)

                    # 4. Pack compact .splat + gzip
                    t_pack = time.perf_counter()
                    splat_bytes, exported_n = pack_splat_bytes(
                        merged_xyz, merged_sc, merged_q, merged_rgb, merged_op,
                        max_gaussians=max_gaussians,
                        min_opacity=min_opacity,
                    )
                    gz = gzip.compress(splat_bytes, compresslevel=6)
                    pack_ms = round((time.perf_counter() - t_pack) * 1000.0, 1)

                    if DEV == "cuda":
                        torch.cuda.empty_cache()

                    res_after = get_system_resources()
                    resp = {
                        "ok": True,
                        "was_warm": was_warm,
                        "model_load_s": load_s,
                        "pano_size": [pano_w, pano_h],
                        "face_size": face_size,
                        "face_fov_deg": face_fov_deg,
                        "focal_px": round(float(f_px), 2),
                        "num_faces": len(faces),
                        "face_scales": face_scale_map,
                        "raw_gaussians": raw_total_gaussians,
                        "clipped_gaussians": clipped_gaussians,
                        "exported_gaussians": exported_n,
                        "timings_ms": {
                            "equirect_to_cubemap_ms": proj_ms,
                            "sharp_inference_total_ms": total_inf_ms,
                            "sharp_per_face_ms": per_face_ms,
                            "align_merge_ms": merge_ms,
                            "pack_gzip_splat_ms": pack_ms,
                        },
                        "wall_s": round(time.perf_counter() - t_req, 3),
                        "peak_vram_gb": peak_vram_gb,
                        "vram_before": vram_before,
                        "vram_after_load": vram_after_load,
                        "vram": get_vram_gb(),
                        "resources_before": res_before,
                        "resources_after": res_after,
                        "splat_bytes": len(splat_bytes),
                        "splat_gzip_bytes": len(gz),
                    }
                    if return_splat:
                        resp["splat_gzip_b64"] = base64.b64encode(gz).decode("ascii")
                self._send(200, resp)
                return

            if self.path == "/difix":
                # Supports single item (image_b64 + ref_image_b64) OR batch items: [{id, image_b64, ref_image_b64}]
                prompt = body.get("prompt", "remove degradation")
                timestep = int(body.get("timestep", 199))
                out_format = body.get("format", "JPEG")
                quality = int(body.get("quality", 92))
                return_images = bool(body.get("return_images", True))

                if "items" in body:
                    items = body["items"]
                else:
                    items = [{
                        "id": body.get("id", "frame_0"),
                        "image_b64": body["image_b64"],
                        "ref_image_b64": body.get("ref_image_b64"),
                    }]

                with LOCK:
                    t_req = time.perf_counter()
                    was_warm = STATE["difix"] is not None
                    t_l0 = time.perf_counter()
                    pipe = ensure_difix()
                    load_s = round(time.perf_counter() - t_l0, 3)

                    results = []
                    total_inf_ms = 0.0
                    for idx, item in enumerate(items):
                        inp = decode_pil(item["image_b64"])
                        ref_b64 = item.get("ref_image_b64") or body.get("ref_image_b64")
                        ref = decode_pil(ref_b64).resize(inp.size, Image.Resampling.LANCZOS) if ref_b64 else None

                        if DEV == "cuda":
                            torch.cuda.synchronize()
                        ts = time.perf_counter()
                        with torch.inference_mode():
                            kwargs = dict(
                                image=inp,
                                num_inference_steps=1,
                                timesteps=[timestep],
                                guidance_scale=0.0,
                            )
                            if ref is not None:
                                kwargs["ref_image"] = ref
                            out_img = pipe(prompt, **kwargs).images[0]
                        if DEV == "cuda":
                            torch.cuda.synchronize()
                        dt_ms = round((time.perf_counter() - ts) * 1000.0, 1)
                        total_inf_ms += dt_ms

                        rec = {
                            "id": item.get("id", f"frame_{idx}"),
                            "size": list(out_img.size),
                            "inference_ms": dt_ms,
                        }
                        if return_images:
                            rec["image_b64"] = encode_pil(out_img, fmt=out_format, quality=quality)
                            rec["format"] = out_format
                        results.append(rec)

                    wall_s = round(time.perf_counter() - t_req, 3)
                    resp = {
                        "ok": True,
                        "was_warm": was_warm,
                        "model_load_s": load_s,
                        "count": len(results),
                        "total_inference_ms": round(total_inf_ms, 1),
                        "avg_inference_ms": round(total_inf_ms / max(len(results), 1), 1),
                        "wall_s": wall_s,
                        "results": results,
                        "vram": get_vram_gb(),
                    }
                self._send(200, resp)
                return

            self._send(404, {"error": f"Unknown path {self.path}"})
        except Exception as e:
            traceback.print_exc()
            self._send(500, {"ok": False, "error": str(e), "traceback": traceback.format_exc()[-1500:]})


if __name__ == "__main__":
    print(f"[worker_sharp] Listening on http://127.0.0.1:{PORT} | device={DEV} | MODELS_DIR={MODELS_DIR}", flush=True)
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    srv.serve_forever()
