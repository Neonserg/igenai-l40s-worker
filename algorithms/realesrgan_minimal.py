"""
Minimal zero-dependency PyTorch implementation of RealESRGAN_x4plus (RRDBNet)
with 360-degree equirectangular horizontal wrap-around tiling (zero seam at u=0/W).
"""
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REALESRGAN_X4_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
)


class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4):
        super().__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out


def load_realesrgan_x4(models_dir: Path, device: str = "cuda") -> RRDBNet:
    ckpt_dir = models_dir / "esrgan"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "RealESRGAN_x4plus.pth"
    if not ckpt_path.exists():
        print(f"[realesrgan] Downloading RealESRGAN_x4plus.pth to {ckpt_path}...", flush=True)
        tmp = ckpt_path.with_suffix(".pth.part")
        torch.hub.download_url_to_file(REALESRGAN_X4_URL, str(tmp), progress=False)
        tmp.replace(ckpt_path)

    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
    loadnet = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    sd = loadnet.get("params_ema") or loadnet.get("params") or loadnet
    model.load_state_dict(sd, strict=True)
    model.eval()
    if device == "cuda":
        model = model.to(device=device, dtype=torch.float16)
    else:
        model = model.to(device=device)
    return model


@torch.no_grad()
def upscale_panorama_4x(
    model: RRDBNet,
    pano_rgb_u8: np.ndarray,
    device: str = "cuda",
    tile: int = 512,
    tile_pad: int = 32,
) -> np.ndarray:
    """
    4x AI upscale of a 360-degree equirectangular RGB uint8 image.
    Uses circular horizontal padding so the 360-degree wrap seam (u=0 / u=W) is seamless.
    """
    h, w = pano_rgb_u8.shape[:2]
    scale = 4
    dtype = torch.float16 if device == "cuda" else torch.float32

    img_t = torch.from_numpy(pano_rgb_u8).to(device=device, dtype=dtype).permute(2, 0, 1).unsqueeze(0) / 255.0
    # Circular pad left/right by tile_pad so 360-deg wrap seam has full context
    wrap = min(tile_pad, w // 4)
    img_wrap = torch.cat([img_t[:, :, :, -wrap:], img_t, img_t[:, :, :, :wrap]], dim=3)
    _, _, hw, ww = img_wrap.shape

    out_wrap = torch.zeros((1, 3, hw * scale, ww * scale), device=device, dtype=dtype)
    tiles_x = (ww + tile - 1) // tile
    tiles_y = (hw + tile - 1) // tile

    for y in range(tiles_y):
        for x in range(tiles_x):
            ofs_x = x * tile
            ofs_y = y * tile
            in_x0 = max(ofs_x - tile_pad, 0)
            in_x1 = min(ofs_x + tile + tile_pad, ww)
            in_y0 = max(ofs_y - tile_pad, 0)
            in_y1 = min(ofs_y + tile + tile_pad, hw)

            patch = img_wrap[:, :, in_y0:in_y1, in_x0:in_x1]
            pred = model(patch)

            out_x0 = ofs_x * scale
            out_x1 = min(ofs_x + tile, ww) * scale
            out_y0 = ofs_y * scale
            out_y1 = min(ofs_y + tile, hw) * scale

            crop_x0 = (ofs_x - in_x0) * scale
            crop_x1 = crop_x0 + (out_x1 - out_x0)
            crop_y0 = (ofs_y - in_y0) * scale
            crop_y1 = crop_y0 + (out_y1 - out_y0)

            out_wrap[:, :, out_y0:out_y1, out_x0:out_x1] = pred[:, :, crop_y0:crop_y1, crop_x0:crop_x1]

    # Strip circular wrap padding
    w_pad = wrap * scale
    out_t = out_wrap[:, :, :, w_pad : w_pad + w * scale]
    out_np = (out_t[0].float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return out_np
