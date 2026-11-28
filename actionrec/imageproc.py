"""Classic image processing behind the models, made visible for the dashboard.

Each function returns plain images (uint8 RGB arrays) and numbers, so they can
be tested without a model and shown in the browser:

- preprocessing_steps(): the exact steps a frame goes through before a model
  (colour conversion, resize, centre crop, normalisation) with histograms.
- edge_maps():           grey level, Sobel x/y, gradient magnitude and Canny.
- motion_maps():         frame difference, motion energy and optical flow.
- filter_grid():         a convolution layer's learned kernels as image tiles.
- feature_maps():        what the first layer of I3D responds to in a frame.
"""

import cv2
import numpy as np
import torch

from .analysis import crop_box

SOBEL_X = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
SOBEL_Y = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]


def to_uint8(x: np.ndarray) -> np.ndarray:
    """Min-max scale any array to 0..255 for display."""
    x = x.astype(np.float32)
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.zeros(x.shape, np.uint8)
    return ((x - lo) / (hi - lo) * 255).round().astype(np.uint8)


def colormap(gray: np.ndarray, cmap=cv2.COLORMAP_INFERNO) -> np.ndarray:
    """Single-channel 0..255 image -> RGB heat map."""
    return cv2.cvtColor(cv2.applyColorMap(gray, cmap), cv2.COLOR_BGR2RGB)


def histogram(values: np.ndarray, lo: float, hi: float, bins: int = 32) -> list[float]:
    """Share of pixels per bin (sums to 1)."""
    h, _ = np.histogram(values, bins=bins, range=(lo, hi))
    return (h / max(1, h.sum())).tolist()


# ----------------------------------------------------------------------------
# Preprocessing, step by step
# ----------------------------------------------------------------------------


def preprocessing_steps(frame_rgb: np.ndarray, spec) -> dict:
    """The steps of actionrec.preprocess.frames_to_clip, applied to one frame.

    Uses the same arithmetic (bilinear resize of the short side, centre crop,
    per-channel (x - mean) / std) so the pictures match what the model gets.
    """
    h, w = frame_rgb.shape[:2]
    bgr_as_read = frame_rgb[..., ::-1].copy()        # what OpenCV hands over
    scale = spec.short_side / min(h, w)
    new_h, new_w = round(h * scale), round(w * scale)
    resized = cv2.resize(frame_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, left = (new_h - spec.crop_size) // 2, (new_w - spec.crop_size) // 2
    crop = resized[top:top + spec.crop_size, left:left + spec.crop_size]
    boxed = resized.copy()
    cv2.rectangle(boxed, (left, top), (left + spec.crop_size - 1, top + spec.crop_size - 1),
                  (255, 255, 255), max(2, new_w // 200))

    x = crop.astype(np.float32) / 255.0
    mean, std = np.array(spec.mean, np.float32), np.array(spec.std, np.float32)
    norm = (x - mean) / std
    # For display: each channel mapped from [-2.5, 2.5] to 0..255, 0 -> mid grey.
    norm_vis = np.clip((norm + 2.5) / 5 * 255, 0, 255).astype(np.uint8)

    return {
        "size": {"original": [w, h], "resized": [new_w, new_h], "crop": spec.crop_size},
        "scale": scale,
        "crop_box": crop_box(h, w, spec.short_side, spec.crop_size),
        "images": {"bgr": bgr_as_read, "rgb": frame_rgb, "resized": boxed,
                   "crop": crop, "normalized": norm_vis},
        "hist_before": [histogram(x[..., c], 0, 1) for c in range(3)],
        "hist_after": [histogram(norm[..., c], -2.5, 2.5) for c in range(3)],
        "stats_before": {"mean": x.reshape(-1, 3).mean(0).tolist(),
                         "std": x.reshape(-1, 3).std(0).tolist()},
        "stats_after": {"mean": norm.reshape(-1, 3).mean(0).tolist(),
                        "std": norm.reshape(-1, 3).std(0).tolist()},
        "mean": list(spec.mean), "std": list(spec.std),
    }


# ----------------------------------------------------------------------------
# Edges
# ----------------------------------------------------------------------------


def edge_maps(rgb: np.ndarray) -> dict:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    canny = cv2.Canny(smooth, 60, 150)
    return {
        "images": {
            "gray": gray,
            # Signed responses: mid grey = 0, bright = positive, dark = negative.
            "sobel_x": np.clip(128 + gx / 4, 0, 255).astype(np.uint8),
            "sobel_y": np.clip(128 + gy / 4, 0, 255).astype(np.uint8),
            "magnitude": colormap(to_uint8(np.sqrt(mag))),
            "canny": canny,
        },
        "edge_share": float((canny > 0).mean()),
        "kernels": {"sobel_x": SOBEL_X, "sobel_y": SOBEL_Y},
    }


# ----------------------------------------------------------------------------
# Motion
# ----------------------------------------------------------------------------


def flow_to_rgb(flow: np.ndarray, max_mag: float | None = None) -> np.ndarray:
    """Optical flow as colour: hue = direction, brightness = speed."""
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    max_mag = max_mag or max(float(np.percentile(mag, 99)), 1e-6)
    hsv = np.zeros((*mag.shape, 3), np.uint8)
    hsv[..., 0] = (ang * 180 / np.pi / 2).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag / max_mag * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def flow_wheel(size: int = 96) -> np.ndarray:
    """The colour key for flow_to_rgb: direction around, speed outwards."""
    yy, xx = np.mgrid[-1:1:size * 1j, -1:1:size * 1j]
    flow = np.stack([xx, yy], -1).astype(np.float32)
    img = flow_to_rgb(flow, max_mag=1.0)
    img[np.hypot(xx, yy) > 1] = 255
    return img


def busiest_frame(frames: np.ndarray, step: int = 2, margin: float = 0.1) -> int:
    """Index of the frame with the most change to the next one (on small grey
    copies), ignoring the first and last 10% of the video."""
    n = len(frames)
    if n <= step + 1:
        return 0
    small = np.stack([cv2.cvtColor(cv2.resize(f, (64, 48), interpolation=cv2.INTER_AREA),
                                   cv2.COLOR_RGB2GRAY) for f in frames]).astype(np.float32)
    change = np.abs(small[step:] - small[:-step]).mean(axis=(1, 2))
    lo, hi = int(n * margin), max(int(n * margin) + 1, int(len(change) - n * margin))
    return lo + int(change[lo:hi].argmax())


def motion_maps(frames: np.ndarray, t: int, step: int = 2, energy_span: int = 30) -> dict:
    """Pixel-level motion around frame t.

    difference: |frame t+step - frame t| in grey levels
    energy:     mean absolute difference over about ±1 s (where things move)
    flow:       dense Farneback optical flow between t and t+step
    """
    n = len(frames)
    t = int(np.clip(t, 0, n - 1 - step)) if n > step else 0
    t2 = min(n - 1, t + step)
    g1 = cv2.cvtColor(frames[t], cv2.COLOR_RGB2GRAY)
    g2 = cv2.cvtColor(frames[t2], cv2.COLOR_RGB2GRAY)
    diff = cv2.absdiff(g2, g1)

    lo, hi = max(0, t - energy_span), min(n - 1, t + energy_span)
    idx = np.arange(lo, hi + 1, step)
    grays = np.stack([cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY) for i in idx]).astype(np.float32)
    energy = np.abs(np.diff(grays, axis=0)).mean(0) if len(grays) > 1 else np.zeros_like(g1, np.float32)

    flow = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    mag = np.hypot(flow[..., 0], flow[..., 1])
    return {
        "frames": [t, t2],
        "images": {
            "a": frames[t], "b": frames[t2],
            "difference": colormap(to_uint8(diff)),
            "energy": colormap(to_uint8(energy)),
            "flow": flow_to_rgb(flow),
            "wheel": flow_wheel(),
        },
        "moving_share": float((diff > 25).mean()),
        "mean_flow_px": float(mag.mean()),
        "max_flow_px": float(np.percentile(mag, 99)),
    }


# ----------------------------------------------------------------------------
# Learned filters and feature maps
# ----------------------------------------------------------------------------


def filter_tiles(weight: torch.Tensor, count: int, t_index: int | None = None,
                 tile: int = 42) -> list[np.ndarray]:
    """Conv3d weights (out, 3, T, k, k) -> list of RGB tiles, each scaled to its own range.

    With t_index the tile is that time slice; otherwise all time slices of a
    filter are laid side by side (shows how the filter changes over time).
    """
    w = weight.detach().float().cpu().numpy()[:count]
    tiles = []
    for f in w:
        slices = [f[:, t_index]] if t_index is not None else [f[:, i] for i in range(f.shape[1])]
        lo, hi = f.min(), f.max()
        parts = []
        for s in slices:
            img = ((s.transpose(1, 2, 0) - lo) / max(hi - lo, 1e-12) * 255).astype(np.uint8)
            parts.append(cv2.resize(img, (tile, tile), interpolation=cv2.INTER_NEAREST))
        sep = np.full((tile, 3, 3), 255, np.uint8)
        row = parts[0]
        for p in parts[1:]:
            row = np.concatenate([row, sep, p], 1)
        tiles.append(row)
    return tiles


def grid(tiles: list[np.ndarray], cols: int, gap: int = 3) -> np.ndarray:
    """Lay equal-sized tiles out in a grid on a white background."""
    th, tw = tiles[0].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    out = np.full((rows * (th + gap) - gap, cols * (tw + gap) - gap, 3), 255, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        out[r * (th + gap):r * (th + gap) + th, c * (tw + gap):c * (tw + gap) + tw] = t
    return out


def temporal_profile(weight: torch.Tensor) -> dict:
    """How each 3D filter uses time, from its weights (out, 3, T, k, k).

    spread:      share of the filter's energy outside the middle time slice
                 (0 = it only looks at one frame, like a 2D image filter)
    consistency: mean cosine similarity between consecutive time slices
                 (1 = the same pattern in every frame, i.e. no motion sensitivity)
    motion:      spread x (1 - consistency): high only for filters whose
                 pattern really changes across frames, i.e. motion detectors
    """
    w = weight.detach().float().cpu()
    out = w.shape[0]
    if w.shape[2] == 1:
        zeros = np.zeros(out)
        return {"spread": zeros, "consistency": np.ones(out), "motion": zeros}
    mid = w.shape[2] // 2
    energy = (w ** 2).sum(dim=(1, 3, 4))                            # out, T
    spread = 1 - energy[:, mid] / energy.sum(1).clamp_min(1e-12)
    flat = w.permute(0, 2, 1, 3, 4).reshape(out, w.shape[2], -1)    # out, T, 3*k*k
    cos = torch.nn.functional.cosine_similarity(flat[:, 1:], flat[:, :-1], dim=-1, eps=1e-8)
    consistency = cos.mean(1)
    motion = spread * (1 - consistency).clamp(min=0)
    return {"spread": spread.numpy(), "consistency": consistency.numpy(), "motion": motion.numpy()}


@torch.inference_mode()
def feature_maps(stem, clip: torch.Tensor, count: int = 8, size: int = 112) -> list[dict]:
    """Run a ResNet stem (conv -> BN -> ReLU) on a (C, T, H, W) clip and return
    the most active channels at the middle time step as heat maps."""
    x = clip.unsqueeze(0)
    y = stem.activation(stem.norm(stem.conv(x)))[0]          # C, T, H, W
    mid = y[:, y.shape[1] // 2]
    strength = mid.mean(dim=(1, 2))
    order = strength.argsort(descending=True)[:count].tolist()
    out = []
    for c in order:
        m = mid[c].float().cpu().numpy()
        img = cv2.resize(to_uint8(m), (size, size), interpolation=cv2.INTER_LINEAR)
        out.append({"channel": int(c), "mean": float(strength[c]), "image": colormap(img, cv2.COLORMAP_VIRIDIS)})
    return out
