"""
Persistent Warm GPU Daemon #1 (runs inside /opt/venv-v2, port 8001):
  - DA3METRIC-LARGE + GeoCalib + SAM 2.1 + KeypointRCNN + fit_fixed (v2 Scene)
Models are lazy-loaded on first request (or /warmup) and kept resident in VRAM on L40S.
Weights are cached on /runpod-volume/models (when mounted) so cold starts stay fast.
"""
import base64
import gzip
import json
import os
import sys
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "algorithms"))

import torch
import run_v2_live

PORT = int(os.environ.get("V2_PORT", "8001"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"

LOCK = threading.Lock()
MODELS = {}  # keyed by sam_size -> warm models dict


def get_vram_gb():
    if not torch.cuda.is_available():
        return {"allocated_gb": 0.0, "reserved_gb": 0.0}
    return {
        "allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 3),
        "reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 3),
    }


def ensure_models(sam_size="small"):
    if sam_size not in MODELS:
        t0 = time.perf_counter()
        print(f"[worker_v2] Loading warm models onto {DEV} (sam={sam_size})...", flush=True)
        m = run_v2_live.load_warm_models(target_dev=DEV, sam_size=sam_size)
        m["wall_load_s"] = round(time.perf_counter() - t0, 2)
        MODELS[sam_size] = m
        print(f"[worker_v2] Loaded sam={sam_size} in {m['wall_load_s']}s | VRAM={get_vram_gb()}", flush=True)
    return MODELS[sam_size]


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
                "loaded_sam": list(MODELS.keys()),
                "vram": get_vram_gb(),
                "models_dir": str(run_v2_live.MODELS_DIR),
            })
            return
        self._send(404, {"error": "Not found"})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

            if self.path == "/warmup":
                sam = body.get("sam", "small")
                with LOCK:
                    was_loaded = sam in MODELS
                    t0 = time.perf_counter()
                    m = ensure_models(sam)
                    dt = round(time.perf_counter() - t0, 2)
                self._send(200, {
                    "ok": True,
                    "was_loaded": was_loaded,
                    "load_s": dt,
                    "sam": sam,
                    "pose_loaded": m.get("pose_model") is not None,
                    "vram": get_vram_gb(),
                })
                return

            if self.path == "/v2_scene":
                sam = body.get("sam", "small")
                expanded = body["expanded"]
                image_b64 = body["image_b64"]
                return_fit = bool(body.get("return_fit", True))
                force_cloud = bool(body.get("force_cloud", True))

                with LOCK:
                    t_req = time.perf_counter()
                    was_loaded = sam in MODELS
                    t_load0 = time.perf_counter()
                    m = ensure_models(sam)
                    load_s = round(time.perf_counter() - t_load0, 3)

                    with tempfile.TemporaryDirectory(prefix="v2_scene_") as tmp:
                        tmp_dir = Path(tmp)
                        img_bytes = base64.b64decode(image_b64)
                        (tmp_dir / "original.jpg").write_bytes(img_bytes)
                        out_fit = tmp_dir / "fit.json"

                        summary = run_v2_live.process_scene(
                            str(tmp_dir),
                            expanded,
                            str(out_fit),
                            target_dev=DEV,
                            sam_size=sam,
                            force_cloud=force_cloud,
                            models=m,
                        )
                        fit_data = json.loads(out_fit.read_text(encoding="utf-8")) if return_fit else None

                    wall_s = round(time.perf_counter() - t_req, 3)
                    resp = {
                        "ok": True,
                        "was_warm": was_loaded,
                        "model_load_s": load_s,
                        "wall_s": wall_s,
                        "summary": summary,
                        "vram": get_vram_gb(),
                    }
                    if return_fit:
                        resp["fit"] = fit_data
                self._send(200, resp)
                return

            if self.path == "/video_3dgs":
                import video_3dgs_pipeline as v3d

                quality_mode = str(body.get("quality_mode", "baseline")).lower()
                is_enh = (quality_mode == "enhanced")

                num_frames = int(body.get("num_frames", 24))
                max_width = int(body.get("max_width", 1920 if is_enh else 1280))
                train_steps = int(body.get("train_steps", 3000 if is_enh else 2500))
                sh_degree = int(body.get("sh_degree", 1 if is_enh else 0))
                pose_opt = bool(body.get("pose_opt", True))
                da3_model = body.get("da3_model", "depth-anything/DA3-LARGE-1.1")
                da3_res = int(body.get("da3_res", 504))
                max_gaussians = int(body.get("max_gaussians", 450_000 if is_enh else 400_000))
                return_format = str(body.get("return_format", "splat")).lower()
                upload_url = body.get("upload_url")

                strategy_type = str(body.get("strategy_type", "mcmc" if is_enh else "default"))
                depth_reg_weight = float(body.get("depth_reg_weight", 0.05 if is_enh else 0.0))
                aniso_reg_weight = float(body.get("aniso_reg_weight", 0.008 if is_enh else 0.0))
                exposure_opt = bool(body.get("exposure_opt", is_enh))
                coarse_to_fine = bool(body.get("coarse_to_fine", is_enh))
                robust_loss = bool(body.get("robust_loss", is_enh))
                difix_in_loop = bool(body.get("difix_in_loop", is_enh))
                difix_num_views = int(body.get("difix_num_views", 8))
                prune_floaters = bool(body.get("prune_floaters", is_enh))
                pose_backend = str(body.get("pose_backend", "da3")).lower()
                splat_mode = str(body.get("splat_mode", "3dgs")).lower()
                out_export_path = body.get("out_export_path")

                with LOCK:
                    t_req = time.perf_counter()
                    if DEV == "cuda":
                        torch.cuda.reset_peak_memory_stats()

                    with tempfile.TemporaryDirectory(prefix="video_3dgs_") as tmp:
                        tmp_dir = Path(tmp)
                        video_path = None
                        pre_frames = None

                        if body.get("frames_b64"):
                            fdir = tmp_dir / "in_frames"
                            fdir.mkdir(parents=True, exist_ok=True)
                            pre_frames = []
                            for idx, fb64 in enumerate(body["frames_b64"]):
                                fp = fdir / f"frame_{idx:03d}.jpg"
                                fp.write_bytes(base64.b64decode(fb64))
                                pre_frames.append(fp)
                        elif body.get("video_b64"):
                            video_path = tmp_dir / "input.mp4"
                            video_path.write_bytes(base64.b64decode(body["video_b64"]))
                        else:
                            self._send(400, {"ok": False, "error": "Provide video_b64 or frames_b64"})
                            return

                        res = v3d.reconstruct_video_to_3dgs(
                            video_path=video_path,
                            work_dir=tmp_dir / "work",
                            num_frames=num_frames,
                            max_width=max_width,
                            train_steps=train_steps,
                            sh_degree=sh_degree,
                            pose_opt=pose_opt,
                            da3_model=da3_model,
                            da3_res=da3_res,
                            max_gaussians=max_gaussians,
                            pre_extracted_frames=pre_frames,
                            export_splat=(return_format == "splat"),
                            strategy_type=strategy_type,
                            depth_reg_weight=depth_reg_weight,
                            aniso_reg_weight=aniso_reg_weight,
                            exposure_opt=exposure_opt,
                            coarse_to_fine=coarse_to_fine,
                            robust_loss=robust_loss,
                            difix_in_loop=difix_in_loop,
                            difix_num_views=difix_num_views,
                            prune_floaters=prune_floaters,
                            pose_backend=pose_backend,
                            splat_mode=splat_mode,
                            export_spz=(return_format == "spz"),
                        )

                        peak_vram_gb = (
                            round(torch.cuda.max_memory_allocated() / 1e9, 3)
                            if DEV == "cuda"
                            else 0.0
                        )

                        resp = {
                            "ok": True,
                            "wall_s": round(time.perf_counter() - t_req, 2),
                            "stats": res["stats"],
                            "cameras": res["cameras"],
                            "peak_vram_gb": peak_vram_gb,
                            "vram": get_vram_gb(),
                        }

                        if upload_url:
                            import urllib.request
                            ply_bytes = Path(res["ply_path"]).read_bytes()
                            req = urllib.request.Request(
                                upload_url,
                                data=ply_bytes,
                                method="PUT",
                                headers={"Content-Type": "application/octet-stream"},
                            )
                            with urllib.request.urlopen(req, timeout=120) as uresp:
                                resp["upload_status"] = uresp.status
                        elif return_format == "spz" and res.get("spz_path"):
                            spz_file = Path(res["spz_path"])
                            if out_export_path:
                                import shutil as _shutil
                                dst = Path(out_export_path)
                                dst.parent.mkdir(parents=True, exist_ok=True)
                                _shutil.copyfile(spz_file, dst)
                                resp["spz_bytes"] = dst.stat().st_size
                                resp["export_path"] = str(dst)
                            else:
                                raw = spz_file.read_bytes()
                                resp["spz_bytes"] = len(raw)
                                resp["spz_b64"] = base64.b64encode(raw).decode("ascii")
                        elif return_format == "splat" and res.get("splat_path"):
                            raw = Path(res["splat_path"]).read_bytes()
                            gz = gzip.compress(raw, compresslevel=6)
                            resp["splat_bytes"] = len(raw)
                            resp["splat_gzip_bytes"] = len(gz)
                            resp["splat_gzip_b64"] = base64.b64encode(gz).decode("ascii")
                        elif return_format == "ply":
                            raw = Path(res["ply_path"]).read_bytes()
                            gz = gzip.compress(raw, compresslevel=3)
                            resp["ply_bytes"] = len(raw)
                            resp["ply_gzip_bytes"] = len(gz)
                            resp["ply_gzip_b64"] = base64.b64encode(gz).decode("ascii")

                    if DEV == "cuda":
                        torch.cuda.empty_cache()

                self._send(200, resp)
                return

            if self.path == "/anysplat":
                import anysplat_pipeline as asp

                out_format = str(body.get("out_format", "spz")).lower()
                default_cap = 0 if out_format == "spz" else 440_000
                max_gaussians = int(body.get("max_gaussians", default_cap))
                min_opacity = float(body.get("min_opacity", 0.01))
                model_id = body.get("model_id", "lhjiang/anysplat")
                return_splat = bool(body.get("return_splat", True))
                out_export_path = body.get("out_export_path")

                with LOCK:
                    t_req = time.perf_counter()
                    if DEV == "cuda":
                        torch.cuda.reset_peak_memory_stats()

                    with tempfile.TemporaryDirectory(prefix="anysplat_") as tmp:
                        tmp_dir = Path(tmp)
                        fdir = tmp_dir / "frames"
                        fdir.mkdir(parents=True, exist_ok=True)
                        if not body.get("frames_b64"):
                            self._send(400, {"ok": False, "error": "Provide frames_b64 list"})
                            return
                        frame_paths = []
                        for idx, fb64 in enumerate(body["frames_b64"]):
                            fp = fdir / f"frame_{idx:03d}.jpg"
                            fp.write_bytes(base64.b64decode(fb64))
                            frame_paths.append(fp)

                        res = asp.run_anysplat_from_frames(
                            frame_paths=frame_paths,
                            work_dir=tmp_dir / "work",
                            out_format=out_format,
                            max_gaussians=max_gaussians,
                            min_opacity=min_opacity,
                            model_id=model_id,
                        )
                        peak_vram_gb = (
                            round(torch.cuda.max_memory_allocated() / 1e9, 3)
                            if DEV == "cuda"
                            else 0.0
                        )
                        resp = {
                            "ok": True,
                            "wall_s": round(time.perf_counter() - t_req, 2),
                            "stats": res["stats"],
                            "cameras": res["cameras"],
                            "peak_vram_gb": peak_vram_gb,
                            "vram": get_vram_gb(),
                        }
                        out_file = Path(res["out_path"])
                        if out_export_path:
                            import shutil as _shutil
                            dst = Path(out_export_path)
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            _shutil.copyfile(out_file, dst)
                            resp["spz_bytes"] = dst.stat().st_size
                            resp["export_path"] = str(dst)
                        elif return_splat:
                            raw = out_file.read_bytes()
                            if res["out_format"] == "spz":
                                resp["spz_bytes"] = len(raw)
                                resp["spz_b64"] = base64.b64encode(raw).decode("ascii")
                            else:
                                gz = gzip.compress(raw, compresslevel=6)
                                resp["splat_bytes"] = len(raw)
                                resp["splat_gzip_bytes"] = len(gz)
                                resp["splat_gzip_b64"] = base64.b64encode(gz).decode("ascii")

                    if DEV == "cuda":
                        torch.cuda.empty_cache()

                self._send(200, resp)
                return

            if self.path == "/pano_gsplat_render_novel":
                import pano_gsplat_refine as pgr
                work_dir = Path(body["work_dir"])
                shift_m = float(body.get("shift_m", 0.30))
                novel_size = int(body.get("novel_size", 768))
                with LOCK:
                    res = pgr.render_novel_parallax_views(
                        work_dir=work_dir,
                        shift_m=shift_m,
                        novel_size=novel_size,
                        device=DEV,
                    )
                self._send(200, res)
                return

            if self.path == "/pano_gsplat_refine":
                import pano_gsplat_refine as pgr
                work_dir = Path(body["work_dir"])
                out_spz_path = Path(body["out_spz_path"])
                refine_steps = int(body.get("refine_steps", 0))
                novel_weight = float(body.get("novel_weight", 0.35))
                min_opacity = float(body.get("min_opacity", 0.008))
                fill_holes = bool(body.get("fill_holes", True))
                with LOCK:
                    res = pgr.refine_pano_gaussians(
                        work_dir=work_dir,
                        out_spz_path=out_spz_path,
                        refine_steps=refine_steps,
                        novel_weight=novel_weight,
                        min_opacity=min_opacity,
                        fill_holes=fill_holes,
                        device=DEV,
                    )
                self._send(200, res)
                return

            self._send(404, {"error": f"Unknown path {self.path}"})
        except Exception as e:
            traceback.print_exc()
            self._send(500, {"ok": False, "error": str(e), "traceback": traceback.format_exc()[-1500:]})


if __name__ == "__main__":
    print(f"[worker_v2] Listening on http://127.0.0.1:{PORT} | device={DEV} | MODELS_DIR={run_v2_live.MODELS_DIR}", flush=True)
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    srv.serve_forever()
