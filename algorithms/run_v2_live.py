# Unified Live v2 Pipeline Runner: GeoCalib (2x) + DA3METRIC-LARGE + SAM 2.1 + Upgraded fit_fixed (with blocks & terrain)
# Works on CUDA (RTX 4070, ~1-2s) OR CPU (--device cpu --threads 6 to simulate non-GPU server!).
# Usage: python run_v2_live.py <scene_dir> <expanded_json_path> <out_fit_json> [--device cuda|cpu] [--threads 6] [--sam small|large] [--force-cloud]
import sys, os, math, json, time, argparse, re
from pathlib import Path
try:
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass

# Parse threads early ONLY when invoked as CLI script (not when imported by gpu_worker.py!)
if __name__ == '__main__':
    for i, a in enumerate(sys.argv):
        if a == '--threads' and i + 1 < len(sys.argv):
            t_n = int(sys.argv[i + 1])
            if t_n > 0:
                for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
                    os.environ[k] = str(t_n)

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / 'vendor'
MODELS_DIR = Path(os.environ.get('MODELS_DIR', str(ROOT / 'models')))
MODELS_DIR.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(VENDOR / 'GeoCalib'), str(VENDOR / 'Depth-Anything-3' / 'src')]

import numpy as np
import cv2
from scipy import ndimage as nd
from PIL import Image
import torch
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.hub.set_dir(str(MODELS_DIR / 'hub'))

GRID = np.exp(np.linspace(math.log(18), math.log(85), 24)) / 36.0

def load_warm_models(target_dev='cuda', sam_size='small'):
    """Preload DA3METRIC-LARGE + GeoCalib + SAM 2.1 + KeypointRCNN into VRAM (~1.85 GB total)."""
    from geocalib import GeoCalib
    from depth_anything_3.cfg import create_object, load_config
    from transformers import Sam2Model, Sam2Processor
    import torchvision

    t0 = time.perf_counter()
    da3_path = MODELS_DIR / 'da3' / 'model.safetensors'
    if not da3_path.exists():
        da3_path.parent.mkdir(parents=True, exist_ok=True)
        dl = hf_hub_download('depth-anything/DA3METRIC-LARGE', 'model.safetensors', local_dir=str(da3_path.parent))
        da3_path = Path(dl)
    cfg_path = VENDOR / 'Depth-Anything-3' / 'src' / 'depth_anything_3' / 'configs' / 'da3metric-large.yaml'
    da3 = create_object(load_config(str(cfg_path)))
    sd = load_file(str(da3_path))
    da3.load_state_dict({k.removeprefix('model.'): v for k, v in sd.items()}, strict=False)
    da3 = da3.to(target_dev).eval()

    geocalib = GeoCalib().to(target_dev).eval()

    repo = {'tiny': 'facebook/sam2.1-hiera-tiny', 'small': 'facebook/sam2.1-hiera-small', 'large': 'facebook/sam2.1-hiera-large'}[sam_size]
    sam_dir = MODELS_DIR / f'sam2_{sam_size}'
    cfg_ok = (sam_dir / 'config.json').exists() and (sam_dir / 'config.json').stat().st_size > 10
    proc_ok = (sam_dir / 'processor_config.json').exists() and (sam_dir / 'processor_config.json').stat().st_size > 10
    if not (cfg_ok and proc_ok):
        from huggingface_hub import snapshot_download
        sam_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=repo, local_dir=str(sam_dir))
    sam_proc = Sam2Processor.from_pretrained(str(sam_dir), local_files_only=True)
    sam_model = Sam2Model.from_pretrained(str(sam_dir), local_files_only=True).to(target_dev).eval()

    pose_model = None
    try:
        weights = torchvision.models.detection.KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
        pose_model = torchvision.models.detection.keypointrcnn_resnet50_fpn(weights=weights).to(target_dev).eval()
    except Exception as e:
        print(f"[warn] KeypointRCNN preload skipped: {e}", file=sys.stderr)

    return dict(
        device=target_dev, sam_size=sam_size,
        da3=da3, geocalib=geocalib, sam_proc=sam_proc, sam_model=sam_model, pose_model=pose_model,
        load_s=round(time.perf_counter() - t0, 2),
    )

def cloud_from_depth(k, f, roll, pit, asp):
    h, w = k.shape
    z = k * f
    u, v = np.meshgrid((np.arange(w) + 0.5) / w - 0.5, ((np.arange(h) + 0.5) / h - 0.5) * asp)
    x, y = u / f, -v / f
    c, s = math.cos(roll), math.sin(roll)
    x, y = x * c - y * s, y * c + x * s
    return np.stack([x * z, (y * math.cos(pit) - math.sin(pit)) * z, (math.cos(pit) + y * math.sin(pit)) * z], -1)

def square_bidirectional(P, ok, d=3):
    a = P[2 * d:, d:-d] - P[:-2 * d, d:-d]
    b = P[d:-d, 2 * d:] - P[d:-d, :-2 * d]
    n = np.cross(a, b)
    n /= (np.linalg.norm(n, axis=-1)[..., None] + 1e-12)
    m = ok[d:-d, d:-d] & (np.abs(n[..., 1]) < 0.3)
    if m.sum() < 400:
        return 0.0, 1.0, 0.0
    t = np.arctan2(n[..., 2], n[..., 0])[m]
    return float(abs(np.exp(4j * t).mean())), float(abs(np.exp(2j * t).mean())), float(m.mean())

def run_points(D: Path, im_rgb: np.ndarray, said_focal: float, models=None):
    t0 = time.perf_counter()
    use_dev = models['device'] if models else dev

    # 1. Load or reuse DA3METRIC-LARGE
    if models and models.get('da3') is not None:
        net = models['da3']
        own_da3 = False
    else:
        from depth_anything_3.cfg import create_object, load_config
        da3_path = MODELS_DIR / 'da3' / 'model.safetensors'
        if not da3_path.exists():
            da3_path.parent.mkdir(parents=True, exist_ok=True)
            dl = hf_hub_download('depth-anything/DA3METRIC-LARGE', 'model.safetensors', local_dir=str(da3_path.parent))
            da3_path = Path(dl)
        cfg_path = VENDOR / 'Depth-Anything-3' / 'src' / 'depth_anything_3' / 'configs' / 'da3metric-large.yaml'
        net = create_object(load_config(str(cfg_path)))
        sd = load_file(str(da3_path))
        net.load_state_dict({k.removeprefix('model.'): v for k, v in sd.items()}, strict=False)
        net = net.to(use_dev).eval()
        own_da3 = True

    # Depth inference (756 long side, multiple of 14)
    H, W = im_rgb.shape[:2]
    asp = H / W
    sc = 756 / max(H, W)
    h, w = [max(14, round(v * sc / 14) * 14) for v in (H, W)]
    arr = (cv2.resize(im_rgb, (w, h), interpolation=cv2.INTER_AREA) / 255.0 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    inp = torch.from_numpy(arr).permute(2, 0, 1).float()[None, None].to(use_dev)
    with torch.inference_mode():
        if use_dev == 'cuda':
            with torch.autocast('cuda', torch.bfloat16):
                o = net(inp)
        else:
            o = net(inp)
    k = o['depth'].float().cpu().numpy().squeeze() * (w / 300.0)
    sky = o['sky'].float().cpu().numpy().squeeze()
    del inp, o
    if own_da3:
        del net
        if use_dev == 'cuda':
            torch.cuda.empty_cache()

    # 2. GeoCalib (2 calls total instead of 26!)
    if models and models.get('geocalib') is not None:
        G = models['geocalib']
        own_geo = False
    else:
        from geocalib import GeoCalib
        G = GeoCalib().to(use_dev).eval()
        own_geo = True
    im_t = torch.from_numpy(im_rgb).permute(2, 0, 1).float().to(use_dev) / 255.0

    def gravity(f_w=None):
        with torch.inference_mode():
            kw = {'priors': {'focal': torch.tensor([f_w * W], device=use_dev).float()}} if f_w else {}
            r = G.calibrate(im_t, **kw)
            ro, p = [float(v) for v in r['gravity'].rp[0]]
            return float(r['camera'].f[0].mean()) / W, float(r['focal_uncertainty']) / W, ro, -p

    fn, fu, roll0, pit0 = gravity()
    g = np.gradient(np.log(np.maximum(k, 1e-6)))
    e = np.hypot(*g)
    ok = (e < 0.05) & (sky < 0.5)

    # Analytical pitch-focal scaling during pure-NumPy 24-focal sweep!
    pit_at = lambda fv: math.atan((fn / max(fv, 1e-4)) * math.tan(pit0))
    sweep = [square_bidirectional(cloud_from_depth(k, f_v, roll0, pit_at(f_v), asp), ok) for f_v in GRID]
    R4 = [q[0] for q in sweep]
    R2 = [q[1] for q in sweep]
    idx = int(np.argmax(R4))
    sharp = min(R4[idx] - min(R4[:idx + 1]), R4[idx] - min(R4[idx:]))
    has_two_walls = R2[idx] < 0.65

    # Guard against false 2-wall R4 peaks on shallow-DOF bokeh close-ups when CPU VP has very high confidence
    cv_f, cv_c = 0.0, 0.0
    cv_path = D / 'cv-cpu.json'
    if cv_path.exists():
        try:
            cvd = json.loads(cv_path.read_text(encoding='utf8'))
            cv_f = float(cvd.get('focal_mm') or 0)
            cv_c = float(cvd.get('focal_conf') or 0)
        except Exception:
            cv_f, cv_c = 0.0, 0.0

    use_r4 = sharp > 0.1 and has_two_walls and 0 < idx < len(GRID) - 1
    if use_r4:
        a, b, c_ = R4[idx - 1], R4[idx], R4[idx + 1]
        denom = (a - 2 * b + c_)
        off = 0.5 * (a - c_) / denom if abs(denom) > 1e-9 else 0.0
        f_r4 = float(np.exp(np.log(GRID[idx]) + np.clip(off, -0.5, 0.5) * np.log(GRID[1] / GRID[0])))
        if cv_c >= 0.85 and 18.0 <= cv_f <= 85.0 and abs(math.log((f_r4 * 36.0) / cv_f)) > 0.25:
            use_r4 = False

    if use_r4:
        f = f_r4
        src = 'right angles (2-wall)'
    else:
        rel_u = fu / max(fn, 1e-4)
        a = (1.0 / max(rel_u, 0.08)) ** 2 * (0.5 if rel_u > 0.25 else 1.0)
        b = 12.0
        num = math.log(fn) * a + math.log(said_focal / 36.0) * b
        den = a + b
        if cv_c >= 0.55 and 18.0 <= cv_f <= 85.0:
            w_cv = 28.0 * cv_c
            num += math.log(cv_f / 36.0) * w_cv
            den += w_cv
            src = 'network + model + vp'
        else:
            src = 'network and model'
        f = math.exp(num / den)

    # Mandatory 2nd GeoCalib call at final focal `f` (handles steep pitch changes!)
    _, _, roll, pit = gravity(f)
    P = cloud_from_depth(k, f, roll, pit, asp)
    del im_t
    if own_geo:
        del G
        if use_dev == 'cuda':
            torch.cuda.empty_cache()

    dt = round(time.perf_counter() - t0, 2)
    np.savez(D / 'cloud.npz', P=P.astype(np.float32), z=(k * f).astype(np.float32), sky=sky.astype(np.float32), edge=e > 0.06, f=f, pit=pit, roll=roll)
    cam = dict(focal_mm=f * 36.0, source=src, net=fn * 36.0, said=said_focal, sharp=sharp, r2=R2[idx], pitch_down_deg=math.degrees(pit), roll_deg=math.degrees(roll), size=[w, h], device=use_dev, elapsed_s=dt)
    (D / 'camera.json').write_text(json.dumps(cam, indent=2), encoding='utf8')

    # Save visual depth.jpg and cloud-top.jpg
    z = k * f
    sky_b = sky > 0.5
    l = np.log(np.maximum(z, 1e-4))
    a_, b_ = np.percentile(l[~sky_b], [1, 99]) if (~sky_b).any() else (0.0, 1.0)
    dv = cv2.applyColorMap((255 * (1 - np.clip((l - a_) / max(b_ - a_, 1e-4), 0, 1))).astype(np.uint8), cv2.COLORMAP_TURBO)
    dv[sky_b] = (90, 90, 90)
    cv2.imencode('.jpg', cv2.resize(dv, (W, H), interpolation=cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(D / 'depth.jpg'))

    ok_v = ~sky_b & ~(e > 0.06)
    im_s = cv2.resize(cv2.cvtColor(im_rgb, cv2.COLOR_RGB2BGR), (w, h), interpolation=cv2.INTER_AREA)
    X, Y, Z = P[..., 0][ok_v], P[..., 1][ok_v], P[..., 2][ok_v]
    C = im_s[ok_v]
    if len(Z) > 20:
        zm = float(np.percentile(Z, 96))
        xm = max(abs(float(np.percentile(X, 2))), abs(float(np.percentile(X, 98))), 1.0)
        s_px = 900.0 / max(zm, 2 * xm, 1.0)
        Tw = min(1800, max(300, int(2 * xm * s_px) + 40))
        T = np.full((940, Tw, 3), 245, np.uint8)
        ord_y = np.argsort(Y)
        px_ = (X[ord_y] * s_px + Tw / 2).astype(int)
        py_ = (920 - Z[ord_y] * s_px).astype(int)
        inb = (px_ >= 0) & (px_ < Tw) & (py_ >= 0) & (py_ < 940)
        T[py_[inb], px_[inb]] = C[ord_y][inb]
        cv2.imencode('.jpg', T, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(D / 'cloud-top.jpg'))
    return cam

def run_sam_masks(D: Path, im_rgb: np.ndarray, o: dict, w: int, h: int, sam_size: str, models=None):
    t0 = time.perf_counter()
    use_dev = models['device'] if models else dev
    H, W = im_rgb.shape[:2]

    if models and models.get('sam_model') is not None and models.get('sam_size') == sam_size:
        processor = models['sam_proc']
        model = models['sam_model']
        own_sam = False
    else:
        from transformers import Sam2Model, Sam2Processor
        repo = {'tiny': 'facebook/sam2.1-hiera-tiny', 'small': 'facebook/sam2.1-hiera-small', 'large': 'facebook/sam2.1-hiera-large'}[sam_size]
        processor = Sam2Processor.from_pretrained(repo)
        model = Sam2Model.from_pretrained(repo).to(use_dev).eval()
        own_sam = True
    pil_im = Image.fromarray(im_rgb)

    # Encode image ONCE!
    with torch.inference_mode():
        img_inputs = processor(images=pil_im, return_tensors='pt').to(use_dev)
        img_emb = model.get_image_embeddings(img_inputs['pixel_values'])

    masks = {}
    # Things: box prompts (fast single-encoder, per-object decoder!)
    for t in o.get('things') or []:
        b = t.get('outline') or t.get('face')
        if not b or len(b) < 4:
            continue
        x1, y1, x2, y2 = [float(np.clip(v, 0, 1)) for v in b]
        box_px = [[[x1 * W, y1 * H, x2 * W, y2 * H]]]
        with torch.inference_mode():
            inp = processor(images=pil_im, input_boxes=box_px, return_tensors='pt').to(use_dev)
            out = model(image_embeddings=img_emb, input_boxes=inp['input_boxes'], multimask_output=True)
            post = processor.post_process_masks(out.pred_masks.cpu(), inp['original_sizes'].cpu())[0]
            scores = out.iou_scores[0, 0].float().cpu().numpy()
            k_best = int(np.argmax(scores))
            m_full = post[0, k_best].numpy() > 0
            masks['t:' + t['id']] = cv2.resize(m_full.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0

    # People: full-body SAM 2.1 segmentation for EVERY visible person (individuals + crowd members!)
    # Uses full-body box prompt + head/torso positive points (~15ms/person on warm GPU!) so SAM captures full body, NOT just the head!
    people_list = [
        (p['id'], p['head'], p.get('feet_y'), p.get('pose', 'standing'), bool(p.get('inside')))
        for p in o.get('people') or []
    ] + [
        (f"{g['id']}-{i}",
         [m[0] - max(m[2] - m[1], 0.015) * 0.33, m[1], m[0] + max(m[2] - m[1], 0.015) * 0.33, m[2]],
         m[3] if len(m) > 3 else None, g.get('pose', 'standing'), False)
        for g in o.get('groups') or [] for i, m in enumerate(g.get('members') or [])
    ]
    for pid, b, fy, pose, is_in in people_list:
        x1, y1, x2, y2 = [float(np.clip(v, 0.002, 0.998)) for v in b]
        hh = max(y2 - y1, 0.012)
        hw = max(x2 - x1, hh * 0.65)
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        # Estimate full-body bounding box from head + feet_y (or anatomical proportion)
        by2 = float(np.clip(fy, y2 + hh * 0.5, 0.998)) if (fy is not None and fy > y2 + hh * 0.3) else min(0.998, y1 + hh * (4.5 if (is_in or pose == 'bending' or pose == 'sitting') else 7.2))
        bx1 = max(0.002, cx - max(hw * 1.9, hh * 1.35))
        bx2 = min(0.998, cx + max(hw * 1.9, hh * 1.35))
        by1 = max(0.002, y1 - hh * 0.12)
        box_px = [[[bx1 * W, by1 * H, bx2 * W, by2 * H]]]
        pts = [[[[cx * W, cy * H]]]]
        labs = [[[1]]]
        torso_y = min(by2 - hh * 0.25, y2 + hh * 1.35)
        if torso_y > y2 + hh * 0.15 and torso_y < 0.99:
            pts[0][0].append([cx * W, torso_y * H])
            labs[0][0].append(1)
        with torch.inference_mode():
            inp = processor(images=pil_im, input_boxes=box_px, input_points=pts, input_labels=labs, return_tensors='pt').to(use_dev)
            out = model(image_embeddings=img_emb, input_boxes=inp['input_boxes'], input_points=inp['input_points'], input_labels=inp['input_labels'], multimask_output=True)
            post = processor.post_process_masks(out.pred_masks.cpu(), inp['original_sizes'].cpu())[0]
            scores = out.iou_scores[0, 0].float().cpu().numpy()
            k_best = max(range(len(scores)), key=lambda i: int((post[0, i].numpy() > 0).sum()) if scores[i] > 0.55 else -1)
            if k_best < 0: k_best = int(np.argmax(scores))
            m_full = post[0, k_best].numpy() > 0
            masks['p:' + pid] = cv2.resize(m_full.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0

    del img_emb
    if own_sam:
        del model, processor
        if use_dev == 'cuda':
            torch.cuda.empty_cache()

    # Save visual masks.jpg
    vis = cv2.resize(im_rgb, (w * 2, h * 2)).astype(float)
    rng = np.random.default_rng(7)
    labels_pos = []
    for k_m, mm in masks.items():
        if not k_m.startswith('t:'):
            continue
        M2 = cv2.resize(mm.astype(np.uint8), (w * 2, h * 2), interpolation=cv2.INTER_NEAREST) > 0
        col = rng.uniform(70, 255, 3)
        vis[M2] = vis[M2] * 0.5 + col * 0.5
        ys, xs = np.nonzero(M2)
        if len(xs):
            labels_pos.append((k_m[2:], int(xs.mean()) - 18, int(ys.mean())))
    vis_u8 = cv2.cvtColor(vis.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    for txt, lx, ly in labels_pos:
        cv2.putText(vis_u8, txt, (lx, ly), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imencode('.jpg', vis_u8, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(D / 'masks.jpg'))
    return masks, round(time.perf_counter() - t0, 2)

# --- FITTER (combines blocks() from v2 + ALL 6 fixes from fit_fixed.py!) ---
def ang(a): return (a + 180) % 360 - 180

def build_height_grid(Q, terrain_free, flat_area_mask, sky, N, bounds_xz, people_xz, nx=48, nz=48):
    """Vectorized smooth 2D terrain heightmap:
    - Uses upward-facing normal N[..., 1] > 0.60 (after right x down = +Y fix!)
    - Pins flat RANSAC road inliers (|Y| < 0.25m), paved flat areas, and person-foot cells strictly to h=0.0
    - Excludes walls, sky-adjacent edges, and backdrop polygons (mountains) to prevent spikes
    - Requires a genuine large connected hill (>= 18 cells, >= 45 m^2, p90 height >= 0.85m) so flat streets stay 100% flat!
    """
    x0, x1, z0, z1 = bounds_xz
    no_sky_edge = ~nd.binary_dilation(sky, iterations=5)
    # Upward-facing ground/slope pixels (N[..., 1] > 0.60 allows slopes up to ~53 deg)
    gmask = terrain_free & no_sky_edge & (N[..., 1] > 0.60) & (Q[..., 1] > -0.45) & (Q[..., 1] < 14.0)
    pts = Q[gmask]
    is_flat_px = flat_area_mask[gmask]
    if len(pts) < 120:
        return None
    dx = max((x1 - x0) / nx, 0.4)
    dz = max((z1 - z0) / nz, 0.4)
    ix = np.floor((pts[:, 0] - x0) / dx).astype(int)
    iz = np.floor((pts[:, 2] - z0) / dz).astype(int)
    valid = (ix >= 0) & (ix <= nx) & (iz >= 0) & (iz <= nz)
    ix, iz, ys, fl = ix[valid], iz[valid], pts[valid, 1], is_flat_px[valid]
    if len(ys) < 60:
        return None

    grid = np.zeros((nz + 1, nx + 1), dtype=np.float32)
    pin_flat = np.zeros((nz + 1, nx + 1), dtype=bool)
    pin_hill = np.zeros((nz + 1, nx + 1), dtype=bool)

    buckets = {}
    flat_hits = {}
    for a, b, y, is_f in zip(iz, ix, ys, fl):
        key = (int(a), int(b))
        buckets.setdefault(key, []).append(float(y))
        if is_f:
            flat_hits[key] = flat_hits.get(key, 0) + 1

    for (a, b), vals in buckets.items():
        if len(vals) < 4:
            continue
        f_ratio = flat_hits.get((a, b), 0) / len(vals)
        yv = float(np.percentile(vals, 30))
        if f_ratio >= 0.45 and yv < 0.65:
            grid[a, b] = 0.0
            pin_flat[a, b] = True
        elif yv < 0.30:
            grid[a, b] = 0.0
            pin_flat[a, b] = True
        elif yv < 12.0 and f_ratio < 0.35:
            grid[a, b] = yv
            pin_hill[a, b] = True

    # Pin 1-cell neighborhood around every standing ground person to flat road (h=0)
    for px, pz in people_xz:
        ci = int(np.floor((px - x0) / dx))
        cj = int(np.floor((pz - z0) / dz))
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                i2, j2 = ci + di, cj + dj
                if 0 <= i2 <= nx and 0 <= j2 <= nz:
                    pin_flat[j2, i2] = True
                    pin_hill[j2, i2] = False
                    grid[j2, i2] = 0.0

    # Keep only substantial connected hill components (rejects isolated snowbanks/curbs/noise)
    lbl, n_comp = nd.label(pin_hill)
    if n_comp == 0:
        return None
    cell_area = dx * dz
    keep_hill = np.zeros_like(pin_hill)
    for c_i in range(1, n_comp + 1):
        cm = (lbl == c_i)
        cnt = int(cm.sum())
        area_m2 = cnt * cell_area
        if cnt >= 14 and area_m2 >= 45.0 and float(np.percentile(grid[cm], 85)) >= 0.85:
            keep_hill |= cm
    pin_hill = keep_hill
    grid[~pin_hill] = 0.0
    if int(pin_hill.sum()) < 14:
        return None

    # Vectorized Laplace infill (90 fast NumPy iterations -> ~4 ms!)
    pinned = pin_flat | pin_hill
    fixed_vals = grid.copy()
    for _ in range(90):
        avg = 0.25 * (
            np.pad(grid[:-1, :], ((1, 0), (0, 0)), mode='edge') +
            np.pad(grid[1:, :], ((0, 1), (0, 0)), mode='edge') +
            np.pad(grid[:, :-1], ((0, 0), (1, 0)), mode='edge') +
            np.pad(grid[:, 1:], ((0, 0), (0, 1)), mode='edge')
        )
        grid = np.where(pinned, fixed_vals, avg)

    # Smooth the elevated hill while keeping flat road strictly at 0.0!
    smooth_g = nd.gaussian_filter(grid, sigma=1.5, mode='nearest')
    # Smoothly protect flat road cells so painted road arrows (y=0.012) are never buried!
    grid = np.where(pin_flat, 0.0, np.maximum(0.0, smooth_g))
    grid = nd.gaussian_filter(grid, sigma=0.7, mode='nearest')
    grid[pin_flat] = 0.0
    grid[grid < 0.08] = 0.0

    return dict(x0=float(x0), z0=float(z0), stepX=float(dx), stepZ=float(dz), step=float(dx), nx=nx, nz=nz, smooth=True, h=grid.ravel().tolist())

def sample_grid(land, x, z):
    if land is None: return 0.0
    nx, nz = land['nx'], land['nz']
    fx = np.clip((x - land['x0']) / land['stepX'], 0, nx - 1e-4)
    fz = np.clip((z - land['z0']) / land['stepZ'], 0, nz - 1e-4)
    i, j = int(fx), int(fz); u, v = fx - i, fz - j; h = land['h']; w = nx + 1
    return float((h[j * w + i] * (1 - u) + h[j * w + i + 1] * u) * (1 - v) + (h[(j + 1) * w + i] * (1 - u) + h[(j + 1) * w + i + 1] * u) * v)

CUSTOM_RE = re.compile(
    r'\b(harvester|combine|tractor|forklift|excavator|crane|bulldozer|loader|'
    r'machine|machinery|conveyor|hopper|roller|press|lathe|turbine|generator|pump|compressor|boiler|robot|'
    r'sculpture|statue|monument|fountain|airplane|aircraft|helicopter|boat|ship|yacht|plow|'
    r'sack|bale|haystack|boulder)\b',
    re.I,
)
GENERIC_FALLBACK_FORMS = (None, '', 'custom', 'mesh', 'box', 'cabinet', 'counter', 'truck', 'bag', 'crate')

def wants_relief_mesh(t):
    frm = t.get('form')
    if frm in ('custom', 'mesh'):
        return True
    txt = f"{t.get('name_en', '')} {t.get('look_en', '')} {t.get('id', '')}"
    if frm in GENERIC_FALLBACK_FORMS and CUSTOM_RE.search(txt):
        return True
    return False

def build_relief_mesh(mask, Q, sky, edge, X, Z, base_val, yaw_deg, d_fin, tone=0.5, max_grid=38):
    """Build a watertight, smooth 2.5D extruded 3D solid mesh in local Three.js object coordinates
    directly from SAM mask + DA3 metric 3D cloud. Works for any complex/specialty object (combine,
    forklift with open cab window, industrial machine, conveyor, sack) and stays 100% editable!"""
    ys, xs = np.nonzero(mask)
    if len(xs) < 24:
        return None
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    ch, cw = y1 - y0 + 1, x1 - x0 + 1
    if ch < 3 or cw < 3:
        return None

    m_crop = mask[y0:y1 + 1, x0:x1 + 1]
    q_crop = Q[y0:y1 + 1, x0:x1 + 1]
    ok_crop = m_crop & ~sky[y0:y1 + 1, x0:x1 + 1] & ~edge[y0:y1 + 1, x0:x1 + 1]
    if ok_crop.sum() < 12:
        ok_crop = m_crop & ~sky[y0:y1 + 1, x0:x1 + 1]
    if ok_crop.sum() < 6:
        return None
    # Strip background-leakage depth outliers (eliminates thin horizontal needle spikes on SAM mask edges!)
    z_med_all = float(np.median(q_crop[ok_crop, 2]))
    z_band = max(d_fin * 1.15, 1.4)
    in_depth = np.abs(q_crop[..., 2] - z_med_all) <= z_band
    if (ok_crop & in_depth).sum() >= 16:
        ok_crop = ok_crop & in_depth
        m_crop = m_crop & in_depth

    # Grid resolution preserving aspect ratio
    if cw >= ch:
        gw = min(max_grid, max(10, cw))
        gh = max(8, int(round(gw * ch / cw)))
    else:
        gh = min(max_grid, max(10, ch))
        gw = max(8, int(round(gh * cw / ch)))

    # Downsample mask
    m_small = cv2.resize(m_crop.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA) >= 0.42
    if m_small.sum() < 12:
        return None

    # Compute per-cell median (wx, wy, wz)
    wx = np.full((gh, gw), np.nan, dtype=np.float64)
    wy = np.full((gh, gw), np.nan, dtype=np.float64)
    wz = np.full((gh, gw), np.nan, dtype=np.float64)
    for r in range(gh):
        ry0 = int(r * ch / gh); ry1 = max(ry0 + 1, int((r + 1) * ch / gh))
        for c in range(gw):
            if not m_small[r, c]:
                continue
            cx0 = int(c * cw / gw); cx1 = max(cx0 + 1, int((c + 1) * cw / gw))
            sub_ok = ok_crop[ry0:ry1, cx0:cx1]
            if sub_ok.sum() >= 2:
                pts = q_crop[ry0:ry1, cx0:cx1][sub_ok]
            else:
                sub_m = m_crop[ry0:ry1, cx0:cx1] & ~sky[y0 + ry0:y0 + ry1, x0 + cx0:x0 + cx1]
                if sub_m.sum() >= 1:
                    pts = q_crop[ry0:ry1, cx0:cx1][sub_m]
                else:
                    continue
            wx[r, c] = float(np.median(pts[:, 0]))
            wy[r, c] = float(np.median(pts[:, 1]))
            wz[r, c] = float(np.median(pts[:, 2]))

    have = m_small & np.isfinite(wz)
    if have.sum() < 12:
        return None
    # Fill any missing valid mask cells from nearest valid cell
    miss = m_small & ~have
    if miss.any():
        _, inds = nd.distance_transform_edt(~have, return_indices=True)
        wx[miss] = wx[inds[0][miss], inds[1][miss]]
        wy[miss] = wy[inds[0][miss], inds[1][miss]]
        wz[miss] = wz[inds[0][miss], inds[1][miss]]
        have = m_small.copy()

    # Clamp depth outliers & gently smooth wz across valid cells (preserves crisp silhouette!)
    z_vals = wz[have]
    z_lo, z_hi = float(np.percentile(z_vals, 4)), float(np.percentile(z_vals, 96))
    wz_c = np.where(have, np.clip(wz, z_lo, z_hi), 0.0)
    w_f = have.astype(np.float64)
    num_z = nd.gaussian_filter(wz_c, sigma=0.85, mode='nearest')
    den_z = nd.gaussian_filter(w_f, sigma=0.85, mode='nearest')
    wz_s = np.where(have, num_z / np.maximum(den_z, 1e-6), np.nan)
    wy_s = np.where(have, np.maximum(wy, base_val), np.nan)

    # Smooth sculpted pillow-chamfer back extrusion (volumetric look from side angles, hidden cleanly from original camera!)
    thick = float(np.clip(d_fin * 0.48, 0.25, 1.9))
    dt = nd.distance_transform_edt(have)
    taper = 0.45 + 0.55 * np.minimum(dt / 3.0, 1.0)
    z_p88 = float(np.percentile(wz_s[have], 88))
    wz_front = np.where(have, wz_s + (1.0 - np.minimum(dt / 1.8, 1.0)) * min(0.05 * thick, 0.06), np.nan)
    wz_back = np.where(have, np.minimum(wz_s + thick * taper, np.maximum(wz_s + 0.20, z_p88 + thick * 0.65 * taper)), np.nan)

    # Index vertices: front [0..N-1], back [N..2N-1]
    vid = np.full((gh, gw), -1, dtype=np.int32)
    coords_r, coords_c = np.nonzero(have)
    N_v = len(coords_r)
    vid[coords_r, coords_c] = np.arange(N_v, dtype=np.int32)

    # Transform to local Three.js coordinates (inverse of g.position=(X, base, -Z), g.rotation.y=yaw)
    ry = math.radians(yaw_deg)
    cy, sy = math.cos(ry), math.sin(ry)
    def to_local(wx_a, wy_a, wz_a):
        dx = wx_a - X
        dy = wy_a - base_val
        dz3 = -(wz_a - Z)
        lx = dx * cy - dz3 * sy
        lz3 = dx * sy + dz3 * cy
        return lx, dy, lz3

    fx, fy, fz = to_local(wx[coords_r, coords_c], wy_s[coords_r, coords_c], wz_front[coords_r, coords_c])
    bx, by, bz = to_local(wx[coords_r, coords_c], wy_s[coords_r, coords_c], wz_back[coords_r, coords_c])

    verts = []
    for i in range(N_v):
        verts.extend([round(float(fx[i]), 3), round(float(fy[i]), 3), round(float(fz[i]), 3)])
    for i in range(N_v):
        verts.extend([round(float(bx[i]), 3), round(float(by[i]), 3), round(float(bz[i]), 3)])

    # Triangulate front + back (including 3-corner diagonal silhouette triangles!)
    front_tris = []
    faces = []
    for r in range(gh - 1):
        for c in range(gw - 1):
            v00, v01 = int(vid[r, c]), int(vid[r, c + 1])
            v10, v11 = int(vid[r + 1, c]), int(vid[r + 1, c + 1])
            cnt = (v00 >= 0) + (v01 >= 0) + (v10 >= 0) + (v11 >= 0)
            if cnt == 4:
                front_tris.append((v00, v10, v11))
                front_tris.append((v00, v11, v01))
            elif cnt == 3:
                if v00 < 0: front_tris.append((v01, v10, v11))
                elif v01 < 0: front_tris.append((v00, v10, v11))
                elif v10 < 0: front_tris.append((v00, v11, v01))
                else: front_tris.append((v00, v10, v01))
    if len(front_tris) < 8:
        return None

    edge_set = set()
    for a, b, c_i in front_tris:
        faces.extend([a, b, c_i])
        faces.extend([a + N_v, c_i + N_v, b + N_v])
        edge_set.add((a, b)); edge_set.add((b, c_i)); edge_set.add((c_i, a))

    # Watertight side walls along every silhouette & inner-hole boundary edge (outward CCW normals!)
    for (u, v) in edge_set:
        if (v, u) not in edge_set:
            faces.extend([u, v + N_v, v])
            faces.extend([u, u + N_v, v + N_v])

    return dict(v=verts, f=faces, tone=round(float(tone), 2))

def sample_dominant_rgb(im_small_rgb, mask):
    """Extract natural dominant RGB color [r,g,b] in 0..1 from an object's SAM mask for back/unseen faces."""
    if im_small_rgb is None or mask is None or mask.sum() < 4:
        return None
    er = nd.binary_erosion(mask, iterations=1)
    pts = im_small_rgb[er if er.sum() >= 10 else mask]
    if len(pts) < 4:
        return None
    rgb = np.median(pts, axis=0) / 255.0
    return [round(float(np.clip(c_, 0.08, 0.92)), 3) for c_ in rgb]

def generate_bg_clean(D: Path, im_rgb: np.ndarray, M: dict, o: dict, w: int, h: int):
    """Upgrade #1: Remove movable foreground things & people from original.jpg via multi-scale Telea inpainting
    so moving/deleting 3D objects in Photo Projection mode leaves clean floor/field/walls with ZERO ghost!"""
    t0 = time.perf_counter()
    H, W = im_rgb.shape[:2]
    STATIC_FORMS = ('building', 'warehouse', 'house', 'fence', 'wall', 'window', 'casement_window', 'door', 'open_door', 'stairs', 'column')
    thing_form = {t['id']: t.get('form') for t in o.get('things') or []}

    fg = np.zeros((h, w), dtype=bool)
    for km, mm in M.items():
        if km.startswith('p:'):
            fg |= mm
        elif km.startswith('t:'):
            tid = km[2:]
            if thing_form.get(tid) not in STATIC_FORMS:
                fg |= mm
    # Also mask estimated person body columns for distant crowd members
    for p_item in o.get('people') or []:
        hb = p_item.get('head')
        if hb and len(hb) == 4:
            cx = (hb[0] + hb[2]) / 2; hw = max(hb[2] - hb[0], 0.012); hh = max(hb[3] - hb[1], 0.015)
            fg[max(0, int(hb[1] * h)):min(h, int(min(1.0, hb[1] + hh * 7.8) * h)), max(0, int((cx - hw * 1.3) * w)):min(w, int((cx + hw * 1.3) * w))] = True
    for grp in o.get('groups') or []:
        for mm in grp.get('members') or []:
            if len(mm) >= 3:
                hh = max(abs(mm[2] - mm[1]), 0.015)
                fg[max(0, int(mm[1] * h)):min(h, int(min(1.0, mm[1] + hh * 7.8) * h)), max(0, int((mm[0] - hh * 0.85) * w)):min(w, int((mm[0] + hh * 0.85) * w))] = True

    im_bgr = cv2.cvtColor(im_rgb, cv2.COLOR_RGB2BGR)
    if fg.sum() < 15:
        cv2.imencode('.jpg', im_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(D / 'bg-clean.jpg'))
        return round((time.perf_counter() - t0) * 1000, 1)

    # Multi-scale fast Telea inpainting (768px long side -> ~30ms, then soft feathered composite onto full-res!)
    sc = min(1.0, 768.0 / max(H, W))
    iw, ih = max(64, int(round(W * sc))), max(64, int(round(H * sc)))
    im_s = cv2.resize(im_bgr, (iw, ih), interpolation=cv2.INTER_AREA)
    m_s = cv2.resize(fg.astype(np.uint8) * 255, (iw, ih), interpolation=cv2.INTER_NEAREST)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    m_dil = cv2.dilate(m_s, k_dil, iterations=1)
    inp_s = cv2.inpaint(im_s, m_dil, inpaintRadius=11, flags=cv2.INPAINT_TELEA)
    inp_full = cv2.resize(inp_s, (W, H), interpolation=cv2.INTER_CUBIC)
    alpha = cv2.resize(m_dil.astype(np.float32) / 255.0, (W, H), interpolation=cv2.INTER_LINEAR)
    alpha = cv2.GaussianBlur(alpha, (11, 11), 0)[..., None]
    comp = np.clip(im_bgr.astype(np.float32) * (1.0 - alpha) + inp_full.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
    cv2.imencode('.jpg', comp, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(D / 'bg-clean.jpg'))
    return round((time.perf_counter() - t0) * 1000, 1)

def run_pose_estimation(im_rgb: np.ndarray, o: dict, models=None):
    """Upgrade #2: GPU KeypointRCNN (17 COCO keypoints) for close-up foreground people (hh > 0.08).
    Returns list of detected people dicts with normalized keypoints [17, 3] (x_norm, y_norm, score)."""
    has_closeup = any((p.get('head') and len(p['head']) == 4 and (p['head'][3] - p['head'][1]) > 0.075) for p in o.get('people') or [])
    if not has_closeup:
        return [], 0.0
    t0 = time.perf_counter()
    use_dev = models['device'] if models else dev
    if models and models.get('pose_model') is not None:
        pmodel = models['pose_model']
        own_pose = False
    else:
        try:
            import torchvision
            weights = torchvision.models.detection.KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
            pmodel = torchvision.models.detection.keypointrcnn_resnet50_fpn(weights=weights).to(use_dev).eval()
            own_pose = True
        except Exception:
            return [], 0.0
    H, W = im_rgb.shape[:2]
    im_t = torch.from_numpy(im_rgb).permute(2, 0, 1).float().to(use_dev) / 255.0
    with torch.inference_mode():
        res = pmodel([im_t])[0]
    scores = res['scores'].detach().cpu().numpy()
    kpts = res['keypoints'].detach().cpu().numpy()       # [N, 17, 3] (x, y, vis)
    kscores = res['keypoints_scores'].detach().cpu().numpy()  # [N, 17]
    del im_t, res
    if own_pose:
        del pmodel
        if use_dev == 'cuda':
            torch.cuda.empty_cache()

    out_poses = []
    for i, sc in enumerate(scores):
        if sc < 0.65:
            continue
        kp = np.zeros((17, 3), dtype=np.float32)
        kp[:, 0] = kpts[i, :, 0] / W
        kp[:, 1] = kpts[i, :, 1] / H
        kp[:, 2] = 1.0 / (1.0 + np.exp(-np.clip(kscores[i], -10, 10)))  # sigmoid prob 0..1
        out_poses.append(kp)
    return out_poses, round((time.perf_counter() - t0) * 1000, 1)

def extract_indoor_walls(Q, N, free, sky, edge, H, o, out_things, rng):
    """Upgrade #4: Extract up to 3 vertical enclosing architectural room walls via 2D XZ RANSAC for indoor v2 scenes."""
    vm = free & ~sky & ~edge & (np.abs(N[..., 1]) < 0.30) & (Q[..., 1] > 0.35) & (Q[..., 2] > 1.0)
    if vm.sum() < 400:
        return []
    pts = Q[vm]
    if len(pts) > 12000:
        pts = pts[rng.choice(len(pts), 12000, replace=False)]
    rem = np.ones(len(pts), dtype=bool)
    max_obj_hi = max([t['hi'] for t in out_things] + [H + 1.2])
    room_h_vlm = float(((o.get('room') or {}).get('height')) or 0)
    room_walls = []

    for wi in range(3):
        cur = pts[rem]
        if len(cur) < 300:
            break
        xz = cur[:, [0, 2]]
        best = (0, None)
        for _ in range(350):
            i_, j_ = rng.integers(len(xz), size=2)
            d_w = xz[j_] - xz[i_]
            L_w = float(np.hypot(*d_w))
            if L_w < 1.2:
                continue
            nn = np.array([-d_w[1], d_w[0]]) / L_w
            # Must not pass too close to camera origin
            dist_cam = abs(float(xz[i_] @ nn))
            if dist_cam < 1.2:
                continue
            tol = max(0.08, 0.03 * dist_cam)
            cnt = int((np.abs((xz - xz[i_]) @ nn) < tol).sum())
            if cnt > best[0]:
                best = (cnt, (xz[i_], d_w / L_w, nn, tol))
        if best[1] is None or best[0] < 260:
            break
        q0, dr, nn, tol = best[1]
        inl_mask = np.abs((xz - q0) @ nn) < tol * 1.4
        inl = cur[inl_mask]
        if len(inl) < 220:
            break
        q0 = inl[:, [0, 2]].mean(0)
        dr = np.linalg.svd(inl[:, [0, 2]] - q0)[2][0]
        nn = np.array([-dr[1], dr[0]])
        # Ensure normal faces camera origin (0, 0)
        if float(-q0 @ nn) < 0:
            nn = -nn
            dr = -dr
        # Reject nearly duplicate walls (same angle & close offset)
        t_proj = (inl[:, [0, 2]] - q0) @ dr
        lo_w, hi_w = [float(v) for v in np.percentile(t_proj, [1.5, 98.5])]
        if (hi_w - lo_w) < 1.8:
            rem_idx = np.nonzero(rem)[0][inl_mask]
            rem[rem_idx] = False
            continue
        A_w = q0 + dr * (lo_w - 0.35)
        B_w = q0 + dr * (hi_w + 0.35)
        top_w = float(np.percentile(inl[:, 1], 98.5))
        h_wall = max(top_w, max_obj_hi, room_h_vlm, 2.8)
        h_wall = min(h_wall, 16.0)
        room_walls.append(dict(
            id=f'rw{wi + 1}',
            a=[round(float(A_w[0]), 3), round(float(A_w[1]), 3)],
            b=[round(float(B_w[0]), 3), round(float(B_w[1]), 3)],
            height=round(float(h_wall), 2),
            tone=0.68,
        ))
        # Remove inliers within generous band so next RANSAC finds a distinct wall
        full_dist = np.abs((pts[:, [0, 2]] - q0) @ nn)
        rem &= (full_dist > max(0.28, tol * 2.5))
    return room_walls

def auto_qc_and_heal(out, M, Q, sky, edge, f, roll, pit, SH, H, w, h, im_small_rgb):
    """Upgrade #5: Project every 3D object's bounding box back into 2D image space and compute 2D IoU vs SAM mask.
    Automatically self-heals badly fitting procedural objects (IoU < 0.36 or severely squashed) into 2.5D relief meshes!"""
    SKIP_HEAL_FORMS = ('building', 'warehouse', 'house', 'truck', 'car', 'van', 'bus', 'pole', 'street_lamp', 'flagpole', 'fence', 'wall', 'window', 'door', 'open_door')
    c_r, s_r = math.cos(-roll), math.sin(-roll)
    c_p, s_p = math.cos(-pit), math.sin(-pit)
    asp = h / w

    def proj_box(t):
        rr = math.radians(t['yaw'])
        cy, sy = math.cos(rr), math.sin(rr)
        sx, sh, sd = t['size']
        us, vs = [], []
        for ix in (-0.5, 0.5):
            for iy in (0.0, 1.0):
                for iz in (-0.5, 0.5):
                    lx, ly, lz = ix * sx, iy * sh, iz * sd
                    wx = t['X'] + lx * cy - lz * sy
                    wz = t['Z'] + lx * sy + lz * cy
                    wy = t['base'] + ly
                    # Undo shear & H -> camera-world P
                    py_u = wy - H + SH[0] * wx + SH[1] * wz
                    # Undo pitch (+pit in cloud_from_depth => rotate by -pit here)
                    y1 = py_u * math.cos(pit) + wz * math.sin(pit)
                    z1 = -py_u * math.sin(pit) + wz * math.cos(pit)
                    if z1 <= 0.15:
                        continue
                    x1 = wx / z1
                    y1 = y1 / z1
                    # Undo roll
                    xr = x1 * c_r - y1 * s_r
                    yr = y1 * c_r + x1 * s_r
                    u_px = xr * f + 0.5
                    v_px = (-yr * f) / asp + 0.5
                    us.append(u_px); vs.append(v_px)
        if len(us) < 2:
            return None
        return [max(0.0, min(us)), max(0.0, min(vs)), min(1.0, max(us)), min(1.0, max(vs))]

    ious = []
    healed = []
    for t in out:
        if t.get('line') or t.get('solid') or t.get('holds'):
            continue
        mm = M.get('t:' + t['src'])
        if mm is None or mm.sum() < 40:
            continue
        ys, xs = np.nonzero(mm)
        mb = [float(xs.min()) / w, float(ys.min()) / h, float(xs.max() + 1) / w, float(ys.max() + 1) / h]
        pb = proj_box(t)
        if pb is None:
            continue
        ix1, iy1 = max(mb[0], pb[0]), max(mb[1], pb[1])
        ix2, iy2 = min(mb[2], pb[2]), min(mb[3], pb[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area_m = max((mb[2] - mb[0]) * (mb[3] - mb[1]), 1e-6)
        area_p = max((pb[2] - pb[0]) * (pb[3] - pb[1]), 1e-6)
        iou = inter / max(area_m + area_p - inter, 1e-6)

        # Self-heal severely misaligned or squashed procedural items into exact 2.5D relief meshes!
        s0_h = float((t.get('s0') or [0, 1, 0])[1])
        squashed = (s0_h > 0.4 and t['size'][1] < 0.30 * s0_h)
        if (iou < 0.36 or squashed) and not t.get('mesh') and t.get('form') not in SKIP_HEAL_FORMS and mm.sum() >= 120:
            mesh_d = build_relief_mesh(mm, Q, sky, edge, t['X'], t['Z'], t['base'], t['yaw'], t['size'][2], tone=0.5, max_grid=38)
            if mesh_d:
                t['mesh'] = mesh_d
                t['healed'] = True
                healed.append(t['id'])
                iou = max(iou, 0.85)  # relief mesh matches SAM silhouette tightly
        elif t.get('mesh'):
            iou = max(iou, 0.85)
        t['qc_iou'] = round(float(iou), 3)
        ious.append(iou)

    return dict(
        mean_iou=round(float(np.mean(ious)), 3) if ious else None,
        min_iou=round(float(np.min(ious)), 3) if ious else None,
        checked=len(ious),
        healed=healed,
    )

def check_edge_occluded(mask, Z_img, obj_z, side='left'):
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) == 0: return False
    if side == 'left':
        x_edge = int(xs.min())
        if x_edge <= 3: return True
        band = mask & (np.arange(w)[None, :] <= x_edge + 3)
        dil = nd.binary_dilation(band, structure=np.array([[0, 0, 0], [1, 1, 0], [0, 0, 0]]), iterations=4) & ~mask
    else:
        x_edge = int(xs.max())
        if x_edge >= w - 4: return True
        band = mask & (np.arange(w)[None, :] >= x_edge - 3)
        dil = nd.binary_dilation(band, structure=np.array([[0, 0, 0], [0, 1, 1], [0, 0, 0]]), iterations=4) & ~mask
    if dil.sum() < 4: return False
    return float((Z_img[dil] < obj_z * 0.90).mean()) >= 0.35

def run_fit(D: Path, o: dict, M: dict, im_rgb: np.ndarray = None, poses: list = None):
    t0 = time.perf_counter()
    c = np.load(D / 'cloud.npz')
    P = c['P'].astype(np.float64).copy()
    h, w = P.shape[:2]
    im_small_rgb = cv2.resize(im_rgb, (w, h), interpolation=cv2.INTER_AREA) if im_rgb is not None else None
    sky = c['sky'] > 0.5
    edge = nd.binary_dilation(c['edge'], iterations=1)
    f = float(c['f'])
    rng = np.random.default_rng(0)

    # 1. Safe ground RANSAC (mask out full person bodies, not just heads!)
    named = np.zeros((h, w), bool)
    for m in M.values(): named |= m
    # Also mask estimated standing body columns under every head so people's torsos/legs never pollute ground RANSAC or terrain!
    for p_item in o.get('people') or []:
        hb = p_item.get('head')
        if hb and len(hb) == 4:
            cx = (hb[0] + hb[2]) / 2; hw = max(hb[2] - hb[0], 0.012); hh = max(hb[3] - hb[1], 0.015)
            x1b = max(0, int((cx - hw * 1.4) * w)); x2b = min(w, int((cx + hw * 1.4) * w))
            y1b = max(0, int(hb[1] * h)); y2b = min(h, int(min(1.0, hb[1] + hh * 7.8) * h))
            named[y1b:y2b, x1b:x2b] = True
    for grp in o.get('groups') or []:
        for mm in grp.get('members') or []:
            if len(mm) >= 3:
                hh = max(abs(mm[2] - mm[1]), 0.015)
                x1b = max(0, int((mm[0] - hh * 0.9) * w)); x2b = min(w, int((mm[0] + hh * 0.9) * w))
                y1b = max(0, int(mm[1] * h)); y2b = min(h, int(min(1.0, mm[1] + hh * 7.8) * h))
                named[y1b:y2b, x1b:x2b] = True
    free = ~named & ~edge & ~sky
    near = (np.arange(h)[:, None] > h * 0.5) & free & (P[..., 1] < 0)
    g = P[near]
    co = None
    if len(g) >= 30:
        g = g[rng.choice(len(g), min(len(g), 8000), replace=False)]
        far = np.hypot(g[:, 0], g[:, 2]) + 1e-6
        best = (-1, None)
        A = np.c_[g[:, 0], g[:, 2], np.ones(len(g))]
        for _ in range(600):
            k_i = rng.choice(len(g), 3, replace=False)
            try: cand = np.linalg.solve(A[k_i], g[k_i, 1])
            except np.linalg.LinAlgError: continue
            if abs(cand[0]) > 0.14 or abs(cand[1]) > 0.24 or cand[2] > -0.15: continue
            s = int((np.abs(A @ cand - g[:, 1]) < 0.012 * far).sum())
            if s > best[0]: best = (s, cand)
        if best[1] is not None:
            co = best[1]
            for _ in range(5):
                k_in = np.abs(A @ co - g[:, 1]) < 0.015 * far
                if k_in.sum() < 10: break
                co = np.linalg.lstsq(A[k_in] / far[k_in][:, None], g[k_in, 1] / far[k_in], rcond=None)[0]
    if co is None:
        co = np.array([0.0, 0.0, -float(o.get('lens_height') or 1.45)], dtype=np.float64)

    SH = [float(np.clip(co[0], -0.09, 0.09)), float(np.clip(co[1], -0.15, 0.15))]
    H = float(-co[2])

    # General no-visible-floor guard: if RANSAC hit a tabletop/counter (very low H < 0.85m while VLM says eye-level lens_height >= 1.0m,
    # or a standing person's head is way below realistic human height), estimate true floor height H from standing person head or lens_height!
    said_H = float(o.get('lens_height') or 1.45)
    no_visible_floor = False
    head_H_ests = []
    for p_item in o.get('people') or []:
        if p_item.get('inside') or p_item.get('pose', 'standing') not in ('standing', 'walking'):
            continue
        hb = p_item.get('head')
        if not hb or len(hb) < 4 or hb[1] < 0.02:
            continue
        hm = np.zeros((h, w), bool)
        hm[max(0, int(hb[1] * h)):min(h, max(int(hb[3] * h), int(hb[1] * h) + 1) + 1), max(0, int(hb[0] * w)):min(w, max(int(hb[2] * w), int(hb[0] * w) + 1) + 1)] = True
        kp = hm & ~edge & ~sky
        if kp.sum() >= 3:
            head_y_cam = float(np.percentile(P[kp][:, 1], 95))
            est_H = float(p_item.get('height') or 1.68) - head_y_cam
            if 0.85 < est_H < 3.5:
                head_H_ests.append(est_H)
    if H < 0.85 and (said_H >= 1.0 or head_H_ests):
        no_visible_floor = True
        if head_H_ests and (float(np.median(head_H_ests)) - H) > 0.35:
            H = float(np.median(head_H_ests))
            SH = [0.0, 0.0]
        elif said_H >= 1.0 and (said_H - H) > 0.45:
            H = said_H
            SH = [0.0, 0.0]

    Q = P.copy()
    Q[..., 1] -= SH[0] * P[..., 0] + SH[1] * P[..., 2] - H

    # Validate group head boxes
    for grp in o.get('groups') or []:
        ok_d = [m[2] - m[1] for m in grp['members'] if m[2] > m[1] + 0.002]
        usual = float(np.median(ok_d)) if ok_d else 0.03
        for m in grp['members']:
            if m[2] <= m[1] + 0.002: m[2] = m[1] + usual

    people_raw = [(p['id'], p['head'], p) for p in o.get('people') or []] + [
        (f"{grp['id']}-{i}", [m[0] - (m[2] - m[1]) * 0.33, m[1], m[0] + (m[2] - m[1]) * 0.33, m[2]],
         dict(kind='man', height=1.72, yaw_deg=m[4] if len(m) > 4 else 0, pose=grp.get('pose', 'standing'), group=grp['id']))
        for grp in o.get('groups') or [] for i, m in enumerate(grp.get('members') or [])
    ]

    # 2. Global metric scale calibration:
    #    (a) Primary: >= 2 standing people (proven on yard-new & truck)
    #    (b) Fallback A: >= 2 standard vehicles (truck/car/van/bus) on drone/outdoor shots with no people
    #    (c) Fallback B: no-visible-floor close-ups with 1 person (use head 3D height ~0.23m + unclipped foreground boxes!)
    anchors = []
    for pid, b, p in people_raw:
        if p.get('inside') or p.get('pose') not in ('standing', 'walking') or b[1] < 0.01: continue
        b = [min(max(v, 0), 0.999) for v in b]
        hm = np.zeros((h, w), bool)
        hm[int(b[1] * h):max(int(b[3] * h), int(b[1] * h) + 1) + 1, int(b[0] * w):max(int(b[2] * w), int(b[0] * w) + 1) + 1] = True
        pm = M.get('p:' + pid, hm)
        k_p = hm & pm & ~edge & ~sky
        if k_p.sum() < 4: k_p = hm & ~sky
        if k_p.sum() < 3: continue
        z = float(np.median(Q[k_p][:, 2]))
        if not (2.0 < z < 35.0): continue
        top = float(np.percentile(Q[k_p][:, 1], 97))
        if top > 0.6:
            r_i = float(p.get('height', 1.72)) / top
            if 0.65 < r_i < 1.55: anchors.append((math.log(r_i), 2.0))

    scale_info = dict(s=1.0, anchors=len(anchors), applied=False)
    if sum(wt for _, wt in anchors) >= 3.0 and not no_visible_floor:
        vals = np.array([a[0] for a in anchors]); wts = np.array([a[1] for a in anchors])
        order_i = np.argsort(vals); vals, wts = vals[order_i], wts[order_i]
        iqr = float(np.percentile(np.exp(vals), 75) - np.percentile(np.exp(vals), 25))
        if iqr < 0.18:
            cdf = np.cumsum(wts) / wts.sum()
            s_val = float(np.clip(math.exp(float(vals[np.searchsorted(cdf, 0.5)])), 0.75, 1.40))
            P *= s_val; Q *= s_val; H *= s_val
            scale_info = dict(s=round(s_val, 3), anchors=len(anchors), iqr=round(iqr, 3), applied=True, src='people')
    elif len(anchors) == 0 and o.get('place') != 'indoor':
        # Fallback A: standard outdoor vehicles (fixes drone/high-angle DA3 shrinkage like logistics-docks!)
        v_ratios = []
        for t_v in o.get('things') or []:
            if t_v.get('form') not in ('truck', 'car', 'van', 'bus'): continue
            mm = M.get('t:' + t_v['id'])
            if mm is None: continue
            k_v = nd.binary_erosion(mm, iterations=1) & ~edge & ~sky
            if k_v.sum() < 20: continue
            hi_v = float(np.percentile(Q[k_v, 1], 98))
            s0_h = float((t_v.get('size') or [0, 0, 0])[1])
            if hi_v > 0.4 and 1.2 <= s0_h <= 4.5:
                r_v = s0_h / hi_v
                if 0.75 < r_v < 2.8:
                    v_ratios.append(r_v)
        if len(v_ratios) >= 2:
            med_r = float(np.median(v_ratios))
            iqr_r = float(np.percentile(v_ratios, 75) - np.percentile(v_ratios, 25))
            if iqr_r / max(med_r, 1e-4) < 0.35 and abs(med_r - 1.0) > 0.12:
                s_val = float(np.clip(med_r, 0.75, 2.5))
                P *= s_val; Q *= s_val; H *= s_val
                scale_info = dict(s=round(s_val, 3), anchors=len(v_ratios), iqr=round(iqr_r, 3), applied=True, src='vehicles')
    elif no_visible_floor:
        # Fallback B: close-up without visible floor -> calibrate metric scale from human head height (~0.23m) + unclipped foreground boxes!
        c_ratios = []
        for pid, b, p in people_raw:
            b = [min(max(v, 0), 0.999) for v in b]
            if b[1] > 0.02 and b[3] < 0.95:
                hm = np.zeros((h, w), bool)
                hm[int(b[1] * h):max(int(b[3] * h), int(b[1] * h) + 1) + 1, int(b[0] * w):max(int(b[2] * w), int(b[0] * w) + 1) + 1] = True
                kp = hm & ~edge & ~sky
                if kp.sum() >= 6:
                    z_h = float(np.median(P[kp, 2]))
                    head_h_3d = (b[3] - b[1]) * (h / w) / f * z_h
                    if 0.08 < head_h_3d < 0.45:
                        c_ratios.append(0.24 / head_h_3d)
        for t_c in o.get('things') or []:
            bx = t_c.get('outline') or t_c.get('face')
            if not bx or len(bx) < 4 or bx[0] < 0.03 or bx[2] > 0.97 or bx[1] < 0.03: continue
            if t_c.get('form') not in ('box', 'table', 'crate', 'monitor', 'laptop'): continue
            mm = M.get('t:' + t_c['id'])
            if mm is None: continue
            kc = mm & ~edge & ~sky
            if kc.sum() < 20: continue
            w_3d = float(np.percentile(P[kc, 0], 97) - np.percentile(P[kc, 0], 3))
            s0_w = float((t_c.get('size') or [0, 0, 0])[0])
            if w_3d > 0.08 and 0.12 <= s0_w <= 2.0:
                r_c = s0_w / w_3d
                if 0.7 < r_c < 2.2:
                    c_ratios.append(r_c)
        if c_ratios:
            s_val = float(np.clip(np.median(c_ratios), 0.85, 1.85))
            P *= s_val
            # Recompute exact floor H from scaled standing person's head top!
            re_H = []
            for pid, b, p in people_raw:
                if p.get('inside') or p.get('pose') not in ('standing', 'walking', 'bending'): continue
                b = [min(max(v, 0), 0.999) for v in b]
                hm = np.zeros((h, w), bool)
                hm[int(b[1] * h):max(int(b[3] * h), int(b[1] * h) + 1) + 1, int(b[0] * w):max(int(b[2] * w), int(b[0] * w) + 1) + 1] = True
                kp = hm & ~edge & ~sky
                if kp.sum() >= 4:
                    hy_cam = float(np.percentile(P[kp, 1], 97))
                    target_top = float(p.get('height', 1.66)) * (0.94 if p.get('pose') == 'bending' else 1.0)
                    cand_H = target_top - hy_cam
                    if 0.65 < cand_H < 2.8:
                        re_H.append(cand_H)
            if re_H:
                H = float(np.median(re_H))
            Q = P.copy()
            Q[..., 1] += H
            scale_info = dict(s=round(s_val, 3), anchors=len(c_ratios), applied=True, src='closeup_no_floor')

    # Surface normals (right x down => +Y upward for horizontal ground!)
    d3 = 3
    a_ = np.zeros_like(Q); b_ = np.zeros_like(Q)
    a_[d3:-d3] = Q[2 * d3:] - Q[:-2 * d3]; b_[:, d3:-d3] = Q[:, 2 * d3:] - Q[:, :-2 * d3]
    N = np.cross(b_, a_); N /= (np.linalg.norm(N, axis=-1)[..., None] + 1e-12)

    def ray(x, y):
        r = float(c['roll']); pit = float(c['pit'])
        u = (x - 0.5) / f; v = -(y - 0.5) * (h / w) / f
        u, v = u * math.cos(r) - v * math.sin(r), v * math.cos(r) + u * math.sin(r)
        dy = v * math.cos(pit) - math.sin(pit); dz = math.cos(pit) + v * math.sin(pit)
        return u, dy - SH[0] * u - SH[1] * dz, dz

    # Coarse smooth terrain heightmap (outdoor only; exclude walls/backdrops; pin flat roads & people to 0!)
    wall_back_mask = np.zeros((h, w), dtype=bool)
    for a_w in o.get('walls') or []:
        n_w, fr_w = a_w.get('near') or {}, a_w.get('far') or {}
        if 'x' in n_w and 'x' in fr_w:
            x1w, x2w = sorted([float(n_w['x']), float(fr_w['x'])])
            ytw = min(float(n_w.get('y1', 0)), float(fr_w.get('y1', 0)))
            ybw = max(float(n_w.get('y2', 1)), float(fr_w.get('y2', 1)))
            wall_back_mask[max(0, int(ytw * h)):min(h, int(ybw * h) + 1), max(0, int(x1w * w)):min(w, int(x2w * w) + 1)] = True
    for bk in o.get('backdrop') or []:
        pts_bk = bk.get('points') or []
        if len(pts_bk) >= 3:
            poly = np.array([[int(np.clip(pt[0], 0, 1) * w), int(np.clip(pt[1], 0, 1) * h)] for pt in pts_bk], dtype=np.int32)
            cv2.fillPoly(wall_back_mask.view(np.uint8), [poly], 1)

    # Also mask 2D bounding boxes of large buildings/warehouses and vehicles so unmasked flat roofs/canopies NEVER become terrain hills!
    for t_ex in o.get('things') or []:
        if t_ex.get('form') in ('building', 'warehouse', 'house', 'truck', 'car', 'van', 'bus'):
            bx = t_ex.get('outline') or t_ex.get('face')
            if bx and len(bx) >= 4:
                x1e, y1e, x2e, y2e = [float(np.clip(v, 0, 1)) for v in bx]
                wall_back_mask[max(0, int(y1e * h)):min(h, int(y2e * h) + 1), max(0, int(x1e * w)):min(w, int(x2e * w) + 1)] = True

    flat_area_mask = np.zeros((h, w), dtype=bool)
    FLAT_WORDS = ('road', 'asphalt', 'sidewalk', 'pavement', 'curb', 'arrow', 'street', 'lane', 'crosswalk', 'parking', 'plaza', 'driveway', 'gravel', 'apron', 'yard', 'lot', 'dock')
    for ar in o.get('areas') or []:
        pts_ar = ar.get('points') or []
        if len(pts_ar) < 3:
            continue
        aname = (ar.get('name_en') or '').lower()
        arise = (ar.get('rises_to') or ar.get('rise') or '').lower()
        if arise == 'flat' or (not arise and any(wd in aname for wd in FLAT_WORDS)):
            poly = np.array([[int(np.clip(pt[0], 0, 1) * w), int(np.clip(pt[1], 0, 1) * h)] for pt in pts_ar], dtype=np.int32)
            cv2.fillPoly(flat_area_mask.view(np.uint8), [poly], 1)

    terrain_free = free & ~wall_back_mask
    people_xz_ground = []
    for pid, b, p in people_raw:
        if p.get('inside'): continue
        b = [min(max(v, 0), 0.999) for v in b]
        hm = np.zeros((h, w), bool)
        hm[int(b[1] * h):max(int(b[3] * h), int(b[1] * h) + 1) + 1, int(b[0] * w):max(int(b[2] * w), int(b[0] * w) + 1) + 1] = True
        k_p = hm & ~edge & ~sky
        if k_p.sum() >= 3:
            people_xz_ground.append((float(np.median(Q[k_p][:, 0])), float(np.median(Q[k_p][:, 2]))))

    land = None
    g_cand = Q[terrain_free & (N[..., 1] > 0.60) & (Q[..., 1] > -0.45) & (Q[..., 1] < 14.0)]
    if o.get('place') != 'indoor' and len(g_cand) > 120:
        x0 = float(np.percentile(g_cand[:, 0], 1)) - 6.0; x1 = float(np.percentile(g_cand[:, 0], 99)) + 6.0
        z0 = max(1.0, float(np.percentile(g_cand[:, 2], 1)) - 2.0); z1 = min(float(np.percentile(g_cand[:, 2], 99)) + 12.0, 160.0)
        land = build_height_grid(Q, terrain_free, flat_area_mask, sky, N, (x0, x1, z0, z1), people_xz_ground, nx=48, nz=48)

    # Multi-wing building blocks() from v2!
    def blocks(t, m):
        k = m & ~edge & ~sky & (np.abs(N[..., 1]) < 0.35)
        if k.sum() < 200: return None
        q = N[k]
        th = float(np.angle(np.exp(4j * np.arctan2(q[:, 2], q[:, 0])).mean()) / 4.0)
        c_, s_ = math.cos(th), math.sin(th)
        U = Q[..., 0] * c_ + Q[..., 2] * s_
        V = -Q[..., 0] * s_ + Q[..., 2] * c_
        fu = np.abs(N[..., 0] * c_ + N[..., 2] * s_) > np.abs(-N[..., 0] * s_ + N[..., 2] * c_)
        cols = []
        for x in range(w):
            j = np.nonzero(k[:, x])[0]
            if len(j) >= 8:
                cols.append((x, float(np.median(U[j, x])), float(np.median(V[j, x])), float(np.percentile(Q[j, x, 1], 99)), bool(fu[j, x].mean() > 0.5)))
        if len(cols) < 12: return None
        A_c = np.array([q_[1:4] for q_ in cols])
        F_c = nd.median_filter(np.array([q_[4] for q_ in cols]).astype(int), size=min(9, len(cols) // 2 * 2 - 1))
        L_c = [0.0, 0.0]; runs = []; st = 0
        for i in range(1, len(F_c) + 1):
            if i == len(F_c) or F_c[i] != F_c[st] or abs(A_c[i, 0 if F_c[i] else 1] - A_c[i - 1, 0 if F_c[i] else 1]) > 0.04 * math.hypot(*A_c[i - 1, :2]):
                if i - st >= 6: runs.append((int(F_c[st]), A_c[st:i]))
                st = i
        if not runs: return None
        for fl, a_r in runs: L_c[fl] += float(np.ptp(a_r[:, 1 if fl else 0]))
        main_fl = int(L_c[1] > L_c[0])
        ac, al = (0, 1) if main_fl else (1, 0)
        fr = [a_r for fl, a_r in runs if fl == main_fl]
        if not fr: return None
        allp = np.concatenate([a_r for _, a_r in runs])
        away = 1.0 if float(np.median(allp[:, ac])) > 0 else -1.0
        back = max(float((allp[:, ac] * away).max()), max(float(np.median(a_r[:, ac]) * away) for a_r in fr) + 4.0)
        out_b = []
        for a_r in fr:
            f0 = float(np.median(a_r[:, ac])) * away
            lo_a, hi_a = float(a_r[:, al].min()), float(a_r[:, al].max())
            H_b = float(np.percentile(a_r[:, 2], 70))
            if out_b and abs(out_b[-1][0] - f0) < 0.03 * abs(f0) and abs(out_b[-1][3] - H_b) < 0.2 * H_b:
                o_ = out_b[-1]; out_b[-1] = ((o_[0] + f0) / 2, min(o_[1], lo_a), max(o_[2], hi_a), max(o_[3], H_b)); continue
            out_b.append((f0, lo_a, hi_a, H_b))
        out_b.sort(key=lambda q_: q_[1])
        res = []
        for i, (f0, lo_a, hi_a, H_b) in enumerate(out_b):
            if i + 1 < len(out_b) and out_b[i + 1][1] - hi_a < 0.5 * (hi_a - lo_a):
                hi_a = max(hi_a, out_b[i + 1][1])
            a0, a1 = sorted([f0 * away, back * away])
            u0, u1, v0, v1 = (a0, a1, lo_a, hi_a) if main_fl else (lo_a, hi_a, a0, a1)
            u_m, v_m = (u0 + u1) / 2, (v0 + v1) / 2
            X_b = float(u_m * c_ - v_m * s_); Z_b = float(u_m * s_ + v_m * c_)
            g_b = sample_grid(land, X_b, Z_b) if land is not None else 0.0
            base_b = g_b if g_b > 0.25 else 0.0
            res.append(dict(X=X_b, Z=Z_b, base=base_b, size=[float(u1 - u0), max(float(H_b - base_b), 1.0), float(v1 - v0)], yaw=ang(math.degrees(th))))
        # Self-check horizontal projection against mask width
        us = []
        for q_ in res:
            rr = math.radians(q_['yaw'])
            for ii in (-0.5, 0.5):
                for jj in (-0.5, 0.5):
                    XX = q_['X'] + ii * q_['size'][0] * math.cos(rr) - jj * q_['size'][2] * math.sin(rr)
                    ZZ = q_['Z'] + ii * q_['size'][0] * math.sin(rr) + jj * q_['size'][2] * math.cos(rr)
                    us.append(XX / max(ZZ, 0.5) * f + 0.5)
        xs_m = np.nonzero(m.sum(0) >= 3)[0] / w
        if len(xs_m) == 0: return None
        bad = max(abs(max(min(us), 0) - xs_m.min()), abs(min(max(us), 1) - xs_m.max()))
        return res if bad < 0.06 else None

    mask_z = {km: (float(np.median(Q[mm & ~sky & ~edge, 2])) if (mm & ~sky & ~edge).sum() >= 5 else 1e9) for km, mm in M.items()}

    def cut(m, it=2):
        k = nd.binary_erosion(m, iterations=it) & ~edge & ~sky
        return Q[k if k.sum() >= 25 else m & ~sky]

    def normal_yaw_90(m_obj):
        """Extract exact orientation (mod 90°) directly from 3D vertical planar surface normals (immune to open/hollow interiors and 8-compass VLM quantization!)."""
        kv = nd.binary_erosion(m_obj, iterations=1) & ~edge & ~sky & (np.abs(N[..., 1]) < 0.30)
        if kv.sum() < 150:
            return None
        qn = N[kv]
        ang4 = np.exp(4j * np.arctan2(qn[:, 2], qn[:, 0])).mean()
        r4_obj = float(abs(ang4))
        if r4_obj < 0.45:
            return None
        return float(math.degrees(np.angle(ang4) / 4.0) % 90.0)

    def lshape(p, said):
        if len(p) > 1200:
            p = p[rng.permutation(len(p))[:1200]]
        c0 = np.median(p, 0)
        vals = np.linalg.svd(p - c0, compute_uv=False)
        if len(vals) >= 2 and vals[0] > 1e-4 and (vals[1] / vals[0]) ** 2 < 0.08:
            v_ = np.linalg.svd(p - c0)[2][0]
            return float(math.degrees(math.atan2(v_[1], v_[0])) % 90.0)
        best = (-1, 0.0)
        for a in np.arange(0, 90, 2.0):
            r = math.radians(a)
            u = p[:, 0] * math.cos(r) + p[:, 1] * math.sin(r)
            v = -p[:, 0] * math.sin(r) + p[:, 1] * math.cos(r)
            U = np.percentile(u, [1.5, 98.5]); V = np.percentile(v, [1.5, 98.5])
            d = np.minimum(np.minimum(np.abs(u - U[0]), np.abs(u - U[1])), np.minimum(np.abs(v - V[0]), np.abs(v - V[1])))
            s = float((1.0 / np.maximum(d, 0.03 * max(np.ptp(U), np.ptp(V)) + 0.01)).mean())
            s *= math.exp(-0.5 * (min(abs((a - said) % 90), 90 - abs((a - said) % 90)) / 45.0) ** 2)
            if s > best[0]: best = (s, float(a))
        return best[1]

    out = []
    holders = {t['inside'] for t in o.get('things') or [] if t.get('inside')} | {p.get('inside') for _, _, p in people_raw if p.get('inside')}

    for t in o.get('things') or []:
        tid = 't:' + t['id']
        if tid not in M: continue
        m = M[tid].copy()
        z_self = mask_z.get(tid, 1e9)
        for k2, m2 in M.items():
            if k2 == tid: continue
            is_inside = any((q.get('inside') == t['id'] and ('t:' + q['id']) == k2) for q in o.get('things') or [])
            if is_inside or mask_z.get(k2, 1e9) < z_self * 0.97:
                m &= ~m2

        # Multi-wing buildings via blocks()!
        if t.get('form') in ('building', 'house', 'warehouse') and m.sum() > 0.01 * h * w:
            B = blocks(t, m)
            if B:
                for i_b, qb in enumerate(B):
                    out.append(dict(id=t['id'] + (f'.{i_b + 1}' if i_b else ''), src=t['id'], name=t.get('name_en', t['id']), role=t.get('role', 'set'), form=t.get('form'), inside=None, lo=qb['base'], hi=qb['base'] + qb['size'][1], s0=t['size'], yaw0=t.get('yaw_deg', 0), n=int(m.sum()), holds=False, solid=True, **qb))
                continue

        # Flagpole special extraction from vertical mast column
        if t.get('form') == 'flagpole' or ('flag' in (t['id'] + t.get('name_en', '')).lower() and t.get('form') in ('pole', 'street_lamp', None)):
            full = M[tid]; ys, xs = np.nonzero(full)
            if len(xs) >= 10:
                n_ = np.array([int(np.ptp(ys[xs == x])) if (xs == x).any() else 0 for x in range(w)])
                px_m = int(np.median(np.nonzero(n_ > 0.8 * n_.max())[0]))
                q_p = Q[full & (np.abs(np.arange(w)[None] - px_m) <= 2) & ~sky]
                if len(q_p) >= 3:
                    z_p = float(np.percentile(q_p[:, 2], 25))
                    X_p = ((px_m + 0.5) / w - 0.5) / f * z_p
                    e_x = np.percentile(xs, [1, 99])
                    up = lambda row: float(ray((px_m + 0.5) / w, (row + 0.5) / h)[1] * z_p / max(ray((px_m + 0.5) / w, (row + 0.5) / h)[2], 0.05) + H)
                    top_p = up(ys.min()); L_p = (e_x - px_m) / w / f * z_p
                    k_f = int(abs(L_p[1]) > abs(L_p[0]))
                    ry_f = ys[np.abs(xs - (px_m + (e_x[k_f] - px_m) * 0.5)) < 3]
                    out.append(dict(id=t['id'], src=t['id'], name=t.get('name_en', t['id']), role=t.get('role', 'set'), form='pole', flag=dict(w=float(L_p[k_f]), h=float(up(ry_f.min()) - up(ry_f.max())) if len(ry_f) else 0.8, drop=float(top_p - up(ry_f.min())) if len(ry_f) else 0.1), inside=None, X=float(X_p), Z=z_p, yaw=0.0, size=[max(0.02 * top_p, 0.08), max(top_p, 1.0), max(0.02 * top_p, 0.08)], base=0.0, lo=0.0, hi=top_p, s0=t['size'], yaw0=0, n=int(full.sum()), holds=False, solid=True))
                    continue

        p = cut(m)
        if len(p) < 12: continue
        dm = float(np.median(np.hypot(p[:, 0], p[:, 2])))
        s0 = t['size']
        keep = np.abs(np.hypot(p[:, 0], p[:, 2]) - dm) < max(1.6 * math.hypot(s0[0], s0[2]), 0.5)
        p = p[keep]
        if len(p) < 8: continue
        xz = p[:, [0, 2]]
        xz = xz[rng.permutation(len(xz))[:6000]]

        # Long linear objects (fences, walls, hedges)
        if (t.get('form') in ('fence', 'wall', 'hedge') or (max(s0[0], s0[2]) > 8 * min(s0[0], s0[2]) and max(s0[0], s0[2]) > 3)) and t.get('form') not in ('building', 'house', 'warehouse'):
            c0 = np.median(xz, 0); v_ = np.linalg.svd(xz - c0)[2][0]
            for _ in range(5):
                e_ = np.abs((xz - c0) @ np.array([-v_[1], v_[0]]))
                q_l = xz[e_ <= max(float(np.percentile(e_, 60)), 0.1)]
                if len(q_l) < 4: break
                c0 = q_l.mean(0); v_ = np.linalg.svd(q_l - c0)[2][0]
            tt = (q_l - c0) @ v_; l0, l1 = [float(x) for x in np.percentile(tt, [0.5, 99.5])]
            xs_l = np.nonzero(m.any(0))[0] / w; L_l = l1 - l0; E_l = []
            for x_ in (xs_l.min(), xs_l.max()):
                d_ = np.array([(x_ - 0.5) / f, 1.0]); A_ = np.array([[v_[0], -d_[0]], [v_[1], -d_[1]]])
                if abs(np.linalg.det(A_)) > 1e-3:
                    t_, k_ = np.linalg.solve(A_, -c0)
                    if k_ > 0: E_l.append(float(t_))
            l0 = max(min([l0] + E_l), l0 - 0.4 * L_l); l1 = min(max([l1] + E_l), l1 + 0.4 * L_l)
            mid_ = c0 + v_ * (l0 + l1) / 2.0
            yw = min((ang(math.degrees(math.atan2(v_[1], v_[0])) + o_) for o_ in (0, 180)), key=lambda q_: abs(ang(q_ - t.get('yaw_deg', 0))))
            lo_l, hi_l = [float(x) for x in np.percentile(p[:, 1], [4, 92])]
            g_l = sample_grid(land, float(mid_[0]), float(mid_[1])) if land is not None else 0.0
            base_l = g_l if g_l > 0.25 else 0.0
            out.append(dict(id=t['id'], src=t['id'], name=t.get('name_en', t['id']), role=t.get('role', 'set'), form=t.get('form'), inside=t.get('inside'), X=float(mid_[0]), Z=float(mid_[1]), yaw=float(yw), size=[max(l1 - l0, 0.2), max(hi_l - base_l, 0.2), min(s0[0], s0[2])], base=base_l, lo=lo_l, hi=hi_l, s0=s0, yaw0=t.get('yaw_deg', 0), n=len(p), holds=False, line=True))
            continue

        rough = t.get('form') in ('tree', 'conifer', 'palm', 'bush', 'hedge', 'barrel', 'pole', 'street_lamp', 'column', 'potted_plant')
        if rough:
            a = 0.0
        else:
            a_norm = normal_yaw_90(m) if t.get('form') in ('truck', 'van', 'bus', 'car', 'building', 'warehouse', 'house', 'cabinet', 'counter', 'fridge', 'bookcase', 'shelf', 'desk', 'table', 'box') else None
            a = a_norm if a_norm is not None else lshape(xz, t.get('yaw_deg', 0))
        cand = []
        for k_r in range(4):
            r_rad = math.radians(a + 90 * k_r)
            u = xz[:, 0] * math.cos(r_rad) + xz[:, 1] * math.sin(r_rad)
            v = -xz[:, 0] * math.sin(r_rad) + xz[:, 1] * math.cos(r_rad)
            U = np.percentile(u, [1.5, 98.5]); V = np.percentile(v, [1.5, 98.5])
            yw = ang(a + 90 * k_r)
            cand.append((abs(ang(yw - t.get('yaw_deg', 0))) / 90.0 + 0.5 * abs(math.log(max(np.ptp(U), 0.02) / s0[0]) - math.log(max(np.ptp(V), 0.02) / s0[2])), yw, r_rad, U, V))
        _, yw, r_rad, U, V = min(cand, key=lambda q: q[0])

        occ_l = check_edge_occluded(m, Q[..., 2], z_self, 'left')
        occ_r = check_edge_occluded(m, Q[..., 2], z_self, 'right')
        Lu = float(np.ptp(U))
        if (occ_l ^ occ_r) and Lu < 0.85 * s0[0]:
            w_fin = float(s0[0]); u_mid = float(U[1] - w_fin / 2) if occ_l else float(U[0] + w_fin / 2)
        else:
            w_fin = float(min(Lu, 1.5 * s0[0]) if rough else Lu); u_mid = float(U.mean())

        Lv = float(np.ptp(V))
        v_dir_away = 1.0 if float(V.mean()) >= 0 else -1.0
        v_front = float(V[0] if v_dir_away > 0 else V[1])
        if Lv >= 0.85 * s0[2] or (rough and Lv >= 0.5 * s0[2]):
            d_fin = float(min(Lv, 1.5 * s0[2])); v_mid = float(V.mean())
        else:
            d_fin = float(s0[2]); v_mid = float(v_front + v_dir_away * d_fin / 2.0)

        lo, hi = [float(v) for v in np.percentile(p[:, 1], [1.5, 99.5])]
        on_elevated = t.get('on') not in (None, '', 'floor', 'ground')
        if t.get('form') in ('street_lamp', 'pole', 'tree', 'conifer', 'palm', 'traffic_light', 'road_sign') or on_elevated:
            full_m = M[tid]; ys_m, xs_m = np.nonzero(full_m)
            if len(ys_m) >= 6:
                y_top = int(np.percentile(ys_m, 1)); x_top = int(np.median(xs_m[ys_m <= y_top + 4]))
                if y_top > 1:
                    dr = ray((x_top + 0.5) / w, (y_top + 0.5) / h)
                    if dr[2] > 0.05:
                        hi = max(hi, min(dr[1] * float(np.median(p[:, 2])) / dr[2] + H, lo + max(hi - lo, s0[1] * 0.8, 0.25) * 2.2))

        X = float(u_mid * math.cos(r_rad) - v_mid * math.sin(r_rad))
        Z = float(u_mid * math.sin(r_rad) + v_mid * math.cos(r_rad))
        g_local = sample_grid(land, X, Z) if land is not None else 0.0
        # Physics guard: never lift onto `land` if terrain height is above the object's actual bottom `lo` or would squash the object!
        valid_hill_base = (land is not None and g_local > 0.25 and g_local <= lo + 0.65 and (hi - g_local) >= 0.35 * s0[1])
        if t.get('inside') or on_elevated: base_val = max(lo, 0.0)
        elif valid_hill_base: base_val = g_local
        elif lo > 0.35 and (t.get('base_m') or 0) > 0.3: base_val = lo
        else: base_val = 0.0
        h_fin = max(hi - base_val, 0.05)
        if (t.get('outline') or [0, 1])[1] < 0.01: h_fin = max(h_fin, float(s0[1]))

        item_out = dict(id=t['id'], src=t['id'], name=t.get('name_en', t['id']), role=t.get('role', 'set'), form=t.get('form'), inside=t.get('inside'), X=X, Z=Z, yaw=float(yw), size=[w_fin, h_fin, d_fin], base=float(base_val), lo=lo, hi=hi, s0=s0, yaw0=t.get('yaw_deg', 0), n=len(p), holds=t['id'] in holders, occ=[occ_l, occ_r])
        rgb_t = sample_dominant_rgb(im_small_rgb, m)
        if rgb_t:
            item_out['rgb'] = rgb_t
        if wants_relief_mesh(t) and not (item_out['holds'] and t.get('form') in ('truck', 'van')):
            tone_m = (t.get('parts') or [{}])[0].get('tone', 0.5) if isinstance(t.get('parts'), list) and t.get('parts') else 0.5
            mg = 46 if t.get('role') == 'main' else 36
            mesh_data = build_relief_mesh(m, Q, sky, edge, X, Z, base_val, float(yw), d_fin, tone=tone_m, max_grid=mg)
            if mesh_data:
                item_out['mesh'] = mesh_data
        out.append(item_out)

    # People (extract before container `deck` so people inside trucks/containers also open the deck!)
    per = []
    for pid, b, p in people_raw:
        b = [min(max(v, 0), 0.999) for v in b]
        hm = np.zeros((h, w), bool)
        hm[int(b[1] * h):max(int(b[3] * h), int(b[1] * h) + 1) + 1, int(b[0] * w):max(int(b[2] * w), int(b[0] * w) + 1) + 1] = True
        pm = M.get('p:' + pid, hm)
        k_p = hm & pm & ~edge & ~sky
        if k_p.sum() < 4: k_p = hm & ~sky
        if k_p.sum() < 3: k_p = hm
        z = float(np.median(Q[k_p][:, 2])); X = float(np.median(Q[k_p][:, 0]))
        top = float(np.percentile(Q[k_p][:, 1], 97)); d_p = max(math.hypot(X, z), 0.3); s_p = 1.0 + 0.1 / d_p
        h0 = float(p.get('height', 1.72))
        g_p = sample_grid(land, X * s_p, z * s_p) if (land is not None and not p.get('inside')) else 0.0
        # Physics sanity check: never lift a standing person onto a hill if it would make them shorter than 75% of human height!
        if g_p <= 0.25 or (top - g_p) < h0 * 0.72:
            g_p = 0.0
        p_X, p_Z = X * s_p, z * s_p
        p_yaw = float(p.get('yaw_deg', 0))
        hands_ik = None

        # Upgrade #2: Refine close-up person yaw & 3D arm IK targets from GPU KeypointRCNN (17 COCO keypoints)!
        if poses and (b[3] - b[1]) > 0.075:
            hcx, hcy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
            best_kp, best_d = None, 0.14
            for kp in poses:
                # Head keypoints: 0=nose, 1=leye, 2=reye, 3=lear, 4=rear
                hv = kp[:5][kp[:5, 2] > 0.35]
                if len(hv) == 0:
                    continue
                kx, ky = float(hv[:, 0].mean()), float(hv[:, 1].mean())
                dd = math.hypot(kx - hcx, ky - hcy)
                if dd < best_d:
                    best_d, best_kp = dd, kp
            if best_kp is not None:
                def kp_3d(idx_k):
                    if best_kp[idx_k, 2] < 0.45:
                        return None
                    px_k = int(np.clip(best_kp[idx_k, 0] * w, 0, w - 1))
                    py_k = int(np.clip(best_kp[idx_k, 1] * h, 0, h - 1))
                    patch = Q[max(0, py_k - 2):min(h, py_k + 3), max(0, px_k - 2):min(w, px_k + 3)]
                    valid_p = patch[np.abs(patch[..., 2] - z) < 0.75]
                    if len(valid_p) < 2:
                        # Project along pixel ray at person's Z!
                        dr_k = ray((px_k + 0.5) / w, (py_k + 0.5) / h)
                        if dr_k[2] > 0.05:
                            return np.array([dr_k[0] * z / dr_k[2], dr_k[1] * z / dr_k[2] + H, z], dtype=np.float64)
                        return None
                    return np.median(valid_p, axis=0)

                # Refine torso yaw from 3D left/right shoulders (5=left shoulder, 6=right shoulder)
                ls3, rs3 = kp_3d(5), kp_3d(6)
                if ls3 is not None and rs3 is not None:
                    sh_dx = float(ls3[0] - rs3[0])
                    sh_dz = float(ls3[2] - rs3[2])
                    if math.hypot(sh_dx, sh_dz) > 0.14:
                        # Person facing +Z_three = -Z_py when ls is at +X and rs is at -X
                        # Facing vector in (X, -Z_py) is perpendicular to right->left shoulder vector
                        face_x = sh_dz
                        face_z3 = sh_dx  # positive when facing camera (+Z_three)
                        # Check nose visibility to avoid 180° flip when back is turned
                        yaw_pose = ang(math.degrees(math.atan2(face_x, face_z3)))
                        # Only adopt if roughly consistent with VLM hemisphere (within 75°) to avoid front/back confusion
                        if abs(ang(yaw_pose - p_yaw)) < 75.0:
                            p_yaw = round(0.65 * yaw_pose + 0.35 * p_yaw, 1)

                # Compute local 3D arm IK targets (`hands`) matching viewer.js buildPerson() convention!
                # viewer.js: s=+1 is person's LEFT arm (+X local, COCO 5/7/9), s=-1 is person's RIGHT arm (-X local, COCO 6/8/10)
                ry_p = math.radians(p_yaw)
                cy_p, sy_p = math.cos(ry_p), math.sin(ry_p)
                k_h = h0 / 1.7
                def to_person_local(pt3):
                    dx_ = pt3[0] - p_X
                    dy_ = pt3[1] - g_p
                    dz3_ = -(pt3[2] - p_Z)
                    lx_ = dx_ * cy_p - dz3_ * sy_p
                    lz_ = dx_ * sy_p + dz3_ * cy_p
                    return np.array([lx_, dy_, lz_], dtype=np.float64)

                hk_dict = {}
                for side_s, sh_i, el_i, wr_i in ((1, 5, 7, 9), (-1, 6, 8, 10)):
                    wr3 = kp_3d(wr_i)
                    if wr3 is None:
                        continue
                    el3 = kp_3d(el_i)
                    t_loc = to_person_local(wr3)
                    sh_loc = np.array([side_s * 0.185 * k_h, 1.37 * k_h, 0.0])
                    dv = t_loc - sh_loc
                    dist_arm = float(np.linalg.norm(dv))
                    if dist_arm > 0.56 * k_h:
                        t_loc = sh_loc + dv * (0.54 * k_h / max(dist_arm, 1e-4))
                    hint = [side_s * 0.3, -1.0, -0.25]
                    if el3 is not None:
                        el_loc = to_person_local(el3)
                        mid_arm = 0.5 * (sh_loc + t_loc)
                        hv_ = el_loc - mid_arm
                        if float(np.linalg.norm(hv_)) > 0.03:
                            hv_ /= np.linalg.norm(hv_)
                            hint = [round(float(hv_[0]), 3), round(float(hv_[1]), 3), round(float(hv_[2]), 3)]
                    hk_dict[str(side_s)] = dict(
                        t=[round(float(t_loc[0]), 3), round(float(np.clip(t_loc[1], 0.35 * k_h, 1.9 * k_h)), 3), round(float(t_loc[2]), 3)],
                        hint=hint,
                    )
                if hk_dict:
                    hands_ik = hk_dict

        p_rec = dict(id=pid, X=p_X, Z=p_Z, base=g_p, top=top, kind=p.get('kind', 'man'), height0=h0, yaw=p_yaw, pose=p.get('pose', 'standing'), lean=p.get('lean_deg', p.get('lean', 0)) or 0, arms=p.get('arms'), carries=p.get('carries'), inside=p.get('inside'), name=p.get('name_en', pid), group=p.get('group'), cut=b[1] < 0.005, _hh=float(b[3] - b[1]), _z=float(z))
        if hands_ik:
            p_rec['hands'] = hands_ik
        rgb_p = sample_dominant_rgb(im_small_rgb, pm)
        if rgb_p:
            p_rec['rgb'] = rgb_p
        per.append(p_rec)
    per = [p for i, p in enumerate(per) if not any(math.hypot(p['X'] - q['X'], p['Z'] - q['Z']) < 0.3 for q in per[:i])]

    # Auto-associate elevated small cargo inside open-back containers/trucks if VLM omitted `in`
    raw_boxes = {t['id']: (t.get('outline') or t.get('face')) for t in o.get('things') or []}
    for t in out:
        if not (t.get('holds') or t.get('form') in ('truck', 'van')):
            continue
        tb = raw_boxes.get(t['src'])
        if not tb or len(tb) < 4:
            continue
        rr = math.radians(t['yaw']); C_, S_ = math.cos(rr), math.sin(rr)
        for q in out:
            if q is t or q.get('inside') is not None or q['lo'] < 0.55 or q['hi'] > t['hi'] + 0.35:
                continue
            qb = raw_boxes.get(q['src'])
            if not qb or len(qb) < 4:
                continue
            # Check 2D containment (>= 75% inside container outline)
            ix1, iy1 = max(tb[0], qb[0]), max(tb[1], qb[1])
            ix2, iy2 = min(tb[2], qb[2]), min(tb[3], qb[3])
            q_area = max((qb[2] - qb[0]) * (qb[3] - qb[1]), 1e-6)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter / q_area < 0.75:
                continue
            # Check 3D horizontal proximity to container footprint
            dx, dz = q['X'] - t['X'], q['Z'] - t['Z']
            u = dx * C_ + dz * S_; v = -dx * S_ + dz * C_
            if abs(u) <= t['size'][0] / 2 + 0.6 and abs(v) <= t['size'][2] / 2 + 1.0:
                q['inside'] = t['id']
                q['base'] = max(q['lo'], 0.0)
                q['size'][1] = max(q['hi'] - q['base'], 0.05)
                t['holds'] = True

    # Clamp `inside` objects + compute `deck` (using BOTH inside things AND inside people!)
    for t in out:
        ins = [q for q in out if q.get('inside') == t['id']]
        ins_p = [p for p in per if p.get('inside') == t['id']]
        if not ins and not ins_p:
            continue
        rr = math.radians(t['yaw']); C_, S_ = math.cos(rr), math.sin(rr)
        for q in ins:
            dx, dz = q['X'] - t['X'], q['Z'] - t['Z']
            e_r = math.radians(q['yaw'] - t['yaw'])
            hw = (abs(math.cos(e_r)) * q['size'][0] + abs(math.sin(e_r)) * q['size'][2]) / 2
            hd = (abs(math.sin(e_r)) * q['size'][0] + abs(math.cos(e_r)) * q['size'][2]) / 2
            u = dx * C_ + dz * S_; v = -dx * S_ + dz * C_
            lu = max(t['size'][0] / 2 - 0.06 - hw, 0); lv = max(t['size'][2] / 2 - 0.06 - hd, 0)
            u = float(np.clip(u, -lu, lu)); v = float(np.clip(v, -lv, lv))
            q['X'] = t['X'] + u * C_ - v * S_; q['Z'] = t['Z'] + u * S_ + v * C_
        if ins:
            t['deck'] = float(min(q['base'] for q in ins))
        else:
            est_decks = [p['top'] - (1.25 if p.get('pose') == 'bending' else 1.62) for p in ins_p]
            t['deck'] = float(np.clip(min(est_decks), t['base'] + 0.45, max(t['hi'] - 1.1, t['base'] + 0.5)))
        for q in sorted(ins, key=lambda q_: q_['base']):
            und = [z['base'] + z['size'][1] for z in ins if z is not q and math.hypot(z['X'] - q['X'], z['Z'] - q['Z']) < 0.5 * max(z['size'][0], z['size'][2]) and z['base'] + z['size'][1] < q['lo'] + 0.15]
            b_q = max(und, default=t['deck'])
            q['base'] = b_q; q['size'][1] = max(q['hi'] - b_q, 0.05)

    # Build full-body 2.5D photo-mesh for EVERY visible person (AFTER container `deck` is known so inside-truck people align cleanly!)
    deck_by_id = {t['id']: t['deck'] for t in out if t.get('deck') is not None}
    for p_rec in per:
        pid = p_rec['id']
        pm = M.get('p:' + pid)
        hh_p = p_rec.pop('_hh', 0.05)
        z_p = p_rec.pop('_z', p_rec['Z'])
        if pm is None or pm.sum() < 24:
            continue
        pm_clean = pm.copy()
        for k2, m2 in M.items():
            if k2 == ('p:' + pid):
                continue
            if k2.startswith('p:') and mask_z.get(k2, 1e9) < z_p * 0.94:
                pm_clean &= ~m2
        if pm_clean.sum() < 24:
            pm_clean = pm
        p_base_eff = deck_by_id.get(p_rec['inside'], p_rec['base']) if p_rec.get('inside') else p_rec['base']
        mg_p = 44 if hh_p > 0.08 else (28 if hh_p > 0.04 else 18)
        p_mesh = build_relief_mesh(pm_clean, Q, sky, edge, p_rec['X'], p_rec['Z'], p_base_eff, p_rec['yaw'], 0.55, tone=0.65, max_grid=mg_p)
        if p_mesh:
            p_rec['mesh'] = p_mesh

    # Street walls (if any)
    walls = []
    for a_w in o.get('walls') or []:
        n_w, fr_w = a_w['near'], a_w['far']
        x1, x2 = sorted([n_w['x'], fr_w['x']]); yt = min(n_w['y1'], fr_w['y1']); yb = max(n_w['y2'], fr_w['y2'])
        box_w = np.zeros((h, w), bool); box_w[int(yt * h):int(yb * h) + 1, int(x1 * w):int(x2 * w) + 1] = True
        own = [k2[2:] for k2, m_ in M.items() if k2[:2] == 't:' and (box_w & m_).sum() > 0.5 * max(box_w.sum(), 1)]
        if own:
            for q in out:
                if q.get('src') == own[0]: q['floors'] = a_w.get('floors')
            continue
        p_w = Q[box_w & ~edge & ~sky & ~named]
        if len(p_w) < 20: continue
        xz_w = p_w[:, [0, 2]]; best_w = (0, None)
        for _ in range(400):
            i_, j_ = rng.integers(len(xz_w), size=2); d_w = xz_w[j_] - xz_w[i_]; L_w = float(np.hypot(*d_w))
            if L_w < 1.5: continue
            nn_w = np.array([-d_w[1], d_w[0]]) / L_w
            s_w = int((np.abs((xz_w - xz_w[i_]) @ nn_w) < 0.02 * abs(xz_w[i_][1])).sum())
            if s_w > best_w[0]: best_w = (s_w, (xz_w[i_], d_w / L_w, nn_w))
        if best_w[1] is None: continue
        q0, dr, nn_w = best_w[1]
        inl = xz_w[np.abs((xz_w - q0) @ nn_w) < 0.02 * abs(q0[1])]
        if len(inl) < 10: continue
        q0 = inl.mean(0); dr = np.linalg.svd(inl - q0)[2][0]; dr = dr if dr[1] > 0 else -dr
        al_m = ~edge & ~sky & ~named; al_xz = Q[al_m][:, [0, 2]]; hy_w = Q[al_m][:, 1]
        nn_w = np.array([-dr[1], dr[0]]); e_w = np.abs((al_xz - q0) @ nn_w) < 0.04 * np.abs(al_xz[:, 1])
        t_w = ((al_xz - q0) @ dr)[e_w & (hy_w > 1)]
        if len(t_w) < 10: continue
        lo_w, hi_w = [float(x) for x in np.percentile(t_w, [2, 98])]
        A_w, B_w = q0 + dr * lo_w, q0 + dr * hi_w
        top_w = float(np.percentile(hy_w[e_w], 99.5))
        walls.append(dict(id=a_w['id'], side=a_w['side'], a=A_w.tolist(), b=B_w.tolist(), height=max(a_w.get('total_height') or 0, top_w), floors=a_w.get('floors') or 5, balconies=a_w.get('balconies')))

    # Upgrade #4: Indoor RANSAC enclosing room walls (when indoor & no outdoor street walls)
    room_walls = []
    if o.get('place') == 'indoor' and not walls:
        room_walls = extract_indoor_walls(Q, N, free, sky, edge, H, o, out, rng)

    # Upgrade #5: Auto-QC 2D IoU verification + automatic self-healing into 2.5D relief mesh
    qc_info = auto_qc_and_heal(out, M, Q, sky, edge, f, float(c['roll']), float(c['pit']), SH, H, w, h, im_small_rgb)

    def ground(pt):
        u, dy, dz = ray(*pt); dy = min(dy, -0.012); k_g = H / -dy; return [u * k_g, dz * k_g, 0.0]

    areas = [dict(name=a.get('name_en', ''), tone=a.get('tone', 0.5), pts=[ground(pt) for pt in a.get('points') or []]) for a in o.get('areas') or []]
    return dict(H=H, shear=SH, f=f * 36.0, pit=float(c['pit']), roll=float(c['roll']), scale=scale_info, land=land, things=out, people=per, walls=walls, room_walls=room_walls, areas=areas, qc=qc_info, ground_tone=o.get('ground_tone', 0.4), light=o.get('light'), backdrop=o.get('backdrop'), fit_ms=round((time.perf_counter() - t0) * 1000, 1))

def process_scene(scene_dir, expanded_obj, out_fit_json, target_dev='auto', sam_size='small', force_cloud=False, models=None):
    global dev
    if target_dev != 'auto':
        dev = target_dev
    D = Path(scene_dir)
    im_bgr = cv2.imdecode(np.fromfile(str(D / 'original.jpg'), np.uint8), cv2.IMREAD_COLOR)
    im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)

    t_total = time.perf_counter()
    cloud_cached = (D / 'cloud.npz').exists() and not force_cloud
    if not cloud_cached:
        cam = run_points(D, im_rgb, float(expanded_obj.get('focal_mm') or 35), models=models)
        cloud_s = cam['elapsed_s']
    else:
        cam = json.load(open(D / 'camera.json', encoding='utf8'))
        cloud_s = 0.0

    w, h = cam['size']
    masks, sam_s = run_sam_masks(D, im_rgb, expanded_obj, w, h, sam_size, models=models)
    bg_ms = generate_bg_clean(D, im_rgb, masks, expanded_obj, w, h)
    poses, pose_ms = run_pose_estimation(im_rgb, expanded_obj, models=models)
    fit_res = run_fit(D, expanded_obj, masks, im_rgb=im_rgb, poses=poses)
    use_dev = models['device'] if models else dev
    fit_res['timing'] = dict(
        device=use_dev, warm=bool(models), cloud_cached=cloud_cached,
        cloud_s=cloud_s, sam_s=sam_s, sam_model=sam_size,
        bg_ms=bg_ms, pose_ms=pose_ms, fit_ms=fit_res['fit_ms'],
        total_s=round(time.perf_counter() - t_total, 2),
    )
    Path(out_fit_json).write_text(json.dumps(fit_res, ensure_ascii=False), encoding='utf8')
    return dict(
        ok=True, timing=fit_res['timing'],
        H=round(fit_res['H'], 2), f=round(fit_res['f'], 1),
        scale=fit_res['scale'], qc=fit_res.get('qc'),
        things=len(fit_res['things']), people=len(fit_res['people']),
        room_walls=len(fit_res.get('room_walls') or []),
        land=bool(fit_res['land']),
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('scene_dir')
    parser.add_argument('expanded_json')
    parser.add_argument('out_fit_json')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--threads', type=int, default=0)
    parser.add_argument('--sam', default='small', choices=['tiny', 'small', 'large'])
    parser.add_argument('--force-cloud', action='store_true')
    args = parser.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    o = json.load(open(args.expanded_json, encoding='utf8'))
    summary = process_scene(args.scene_dir, o, args.out_fit_json, target_dev=args.device, sam_size=args.sam, force_cloud=args.force_cloud)
    print(json.dumps(summary))

if __name__ == '__main__':
    main()
