"""Analyses behind the web dashboard. Each answers a question about the models:

- timeline():          what does each model predict at each moment of the video?
- temporal_test():     does the model use motion, or only what a single frame shows?
- occlusion_map():     which part of the picture does the prediction depend on?
- evaluation_stats():  how accurate, how well calibrated and how similar are the
                       models on the Kinetics-400 validation videos?

The functions that do not need a model (window positions, frame orders, masks,
statistics) are kept separate so the tests can run without weights.
"""

import math

import cv2
import numpy as np
import torch

from .preprocess import frames_to_clip, to_model_input
from .video import clip_indices

# ----------------------------------------------------------------------------
# Batched forward pass
# ----------------------------------------------------------------------------


def stack_inputs(items):
    """Join single-clip model inputs (batch 1) into one batch."""
    first = items[0]
    if isinstance(first, dict):
        return {k: torch.cat([it[k] for it in items]) for k in first}
    if isinstance(first, list):
        return [torch.cat([it[i] for it in items]) for i in range(len(first))]
    return torch.cat(items)


@torch.inference_mode()
def batched_logits(rec, clips: list[torch.Tensor], batch_size: int | None = None) -> torch.Tensor:
    """Raw class scores for several (C, T, H, W) clips, shape (N, classes)."""
    # Keep activation memory roughly constant: SlowFast's 32 frames get batch 2.
    batch_size = batch_size or max(2, 64 // rec.spec.num_frames)
    out = []
    for i in range(0, len(clips), batch_size):
        inputs = stack_inputs([to_model_input(c, rec.spec) for c in clips[i:i + batch_size]])
        logits = rec.model(**inputs).logits if isinstance(inputs, dict) else rec.model(inputs)
        out.append(logits.float())
    return torch.cat(out)


def batched_probs(rec, clips: list[torch.Tensor], batch_size: int | None = None) -> torch.Tensor:
    """Softmax probabilities for several clips, shape (N, classes)."""
    return batched_logits(rec, clips, batch_size).softmax(-1)


def _clip(rec, frames: np.ndarray) -> torch.Tensor:
    """Exactly num_frames frames in -> preprocessed clip using all of them."""
    return frames_to_clip(frames, rec.spec, rec.device).to(rec.dtype)


# ----------------------------------------------------------------------------
# Timeline: sliding window over the whole video
# ----------------------------------------------------------------------------


def window_starts(total_frames: int, span: int, max_windows: int = 40,
                  min_step: int = 8) -> list[int]:
    """Start frames of windows of `span` frames that cover the video evenly."""
    if total_frames <= span:
        return [0]
    last = total_frames - span
    step = max(min_step, math.ceil(last / (max_windows - 1)))
    starts = list(range(0, last + 1, step))
    if starts[-1] != last:
        starts.append(last)
    return starts


def timeline(rec, frames: np.ndarray, fps: float, max_windows: int = 40) -> dict:
    """Top-1 class and the whole probability vector for windows across the video."""
    spec = rec.spec
    span = spec.num_frames * spec.sampling_rate
    clips, centres = [], []
    for s in window_starts(len(frames), span, max_windows):
        if len(frames) >= span:
            idx = s + np.arange(spec.num_frames) * spec.sampling_rate
        else:
            idx = clip_indices(len(frames), spec.num_frames, spec.sampling_rate)
        clips.append(_clip(rec, frames[idx]))
        centres.append(float((idx[0] + idx[-1]) / 2 / fps))
    probs = batched_probs(rec, clips)
    conf, top = probs.max(-1)
    return {
        "span_s": span / fps,
        "times": centres,
        "labels": [rec.labels[i] for i in top.tolist()],
        "probs": conf.tolist(),
        "full": probs.cpu(),
    }


# ----------------------------------------------------------------------------
# Temporal test: does the model care about frame order and motion?
# ----------------------------------------------------------------------------

TEMPORAL_VARIANTS = ("original", "reversed", "shuffled", "static")


def temporal_orders(num_frames: int, seed: int = 0) -> dict[str, np.ndarray]:
    """Frame orders for the temporal test, as indices into the sampled clip.

    reversed: the action played backwards (same frames, opposite motion)
    shuffled: the same frames in random order (motion destroyed, content kept)
    static:   the middle frame repeated (no motion at all, a single image)
    """
    rng = np.random.default_rng(seed)
    shuffled = np.arange(num_frames)
    while num_frames > 1 and np.array_equal(shuffled, np.arange(num_frames)):
        shuffled = rng.permutation(num_frames)
    return {
        "original": np.arange(num_frames),
        "reversed": np.arange(num_frames)[::-1].copy(),
        "shuffled": shuffled,
        "static": np.full(num_frames, num_frames // 2),
    }


def temporal_test(rec, frames: np.ndarray, top_k: int = 3) -> dict:
    spec = rec.spec
    sampled = frames[clip_indices(len(frames), spec.num_frames, spec.sampling_rate)]
    orders = temporal_orders(spec.num_frames)
    probs = batched_probs(rec, [_clip(rec, sampled[orders[v]]) for v in TEMPORAL_VARIANTS])
    ref = int(probs[0].argmax())
    out = {"reference_label": rec.labels[ref], "variants": {}}
    for v, p in zip(TEMPORAL_VARIANTS, probs):
        values, idx = p.topk(top_k)
        out["variants"][v] = {
            "labels": [rec.labels[i] for i in idx.tolist()],
            "probs": values.tolist(),
            "reference_prob": float(p[ref]),
            # Total variation distance to the original prediction, 0 = identical.
            "change": float(0.5 * (p - probs[0]).abs().sum()),
        }
    return out


# ----------------------------------------------------------------------------
# Occlusion sensitivity: hide one patch at a time, see how much the score drops
# ----------------------------------------------------------------------------


def occlusion_masks(size: int, grid: int) -> list[tuple[int, int, int, int]]:
    """(top, left, bottom, right) of a grid x grid tiling of a size x size crop."""
    edges = np.linspace(0, size, grid + 1).round().astype(int)
    return [(edges[r], edges[c], edges[r + 1], edges[c + 1])
            for r in range(grid) for c in range(grid)]


def occlusion_map(rec, frames: np.ndarray, grid: int = 7) -> dict:
    """Model-agnostic saliency: hide one patch (in every frame) at a time with the
    dataset mean (0 after normalisation) and see how the top-1 class suffers.
    Works the same for CNNs and transformers, unlike gradient-based maps.

    The map uses the drop in the logit margin (top-1 score minus the best other
    class) rather than in the probability: a confident model sits at p = 1.00,
    where hiding a patch barely moves p (in float32 not at all), while the margin
    still shrinks, so the map stays informative.
    """
    spec = rec.spec
    sampled = frames[clip_indices(len(frames), spec.num_frames, spec.sampling_rate)]
    clip = _clip(rec, sampled)
    base_logits = batched_logits(rec, [clip])[0]
    target = int(base_logits.argmax())
    occluded = []
    for top, left, bottom, right in occlusion_masks(spec.crop_size, grid):
        c = clip.clone()
        c[:, :, top:bottom, left:right] = 0
        occluded.append(c)
    logits = batched_logits(rec, occluded)

    def margin(z):
        others = z.clone()
        others[..., target] = float("-inf")
        return z[..., target] - others.max(-1).values

    score = (margin(base_logits) - margin(logits)).clamp(min=0).view(grid, grid)
    base = base_logits.log_softmax(-1)
    logp = logits.log_softmax(-1)
    prob_drop = (base[target].exp() - logp[:, target].exp()).clamp(min=0).view(grid, grid)
    flips = (logp.argmax(-1) != target).view(grid, grid)
    return {
        "label": rec.labels[target],
        "prob": float(base[target].exp()),
        "score": score.tolist(),               # fall in logit margin per cell
        "drop": prob_drop.tolist(),            # fall in probability per cell
        "flips": flips.tolist(),               # hiding this cell changes the top-1
        "max_score": float(score.max()),
        "max_drop": float(prob_drop.max()),
        "crop": model_view(sampled[len(sampled) // 2], spec),
    }


def crop_box(h: int, w: int, short_side: int, crop: int) -> tuple[float, float, float, float]:
    """The centre-crop region in original pixel coordinates (x0, y0, x1, y1)."""
    scale = short_side / min(h, w)
    new_h, new_w = round(h * scale), round(w * scale)
    top, left = (new_h - crop) // 2, (new_w - crop) // 2
    return (left / scale, top / scale, (left + crop) / scale, (top + crop) / scale)


def model_view(frame: np.ndarray, spec) -> np.ndarray:
    """The frame as the model sees it after resize and centre crop (uint8 RGB)."""
    x0, y0, x1, y1 = crop_box(*frame.shape[:2], spec.short_side, spec.crop_size)
    region = frame[int(round(y0)):int(round(y1)), int(round(x0)):int(round(x1))]
    return cv2.resize(region, (spec.crop_size, spec.crop_size), interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------------------
# Evaluation statistics from evaluate.py's per-video probabilities
# ----------------------------------------------------------------------------


def wilson_interval(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval of a proportion (Wilson score), in [0, 1]."""
    if n == 0:
        return (0.0, 1.0)
    p = hits / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def calibration(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> dict:
    """Reliability diagram and expected calibration error (ECE)."""
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    rows, ece = [], 0.0
    for b in range(bins):
        m = which == b
        n = int(m.sum())
        acc = float(correct[m].mean()) if n else None
        mean_conf = float(conf[m].mean()) if n else None
        if n:
            ece += n / len(conf) * abs(acc - mean_conf)
        rows.append({"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": n,
                     "accuracy": acc, "confidence": mean_conf})
    return {"bins": rows, "ece": ece, "mean_confidence": float(conf.mean()),
            "accuracy": float(correct.mean())}


def mcnemar(a_correct: np.ndarray, b_correct: np.ndarray) -> dict:
    """Exact McNemar test: are two models' top-1 accuracies different on the
    same videos? Only the videos where exactly one of them is right count."""
    b = int((a_correct & ~b_correct).sum())
    c = int((~a_correct & b_correct).sum())
    n = b + c
    if n == 0:
        return {"only_a": b, "only_b": c, "p": 1.0}
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return {"only_a": b, "only_b": c, "p": min(1.0, 2 * tail)}


def evaluation_stats(classes, labels, probs: dict[str, np.ndarray], names: dict[str, str],
                     paths=None) -> dict:
    """Everything the accuracy page shows, from (N, C) probabilities per model."""
    labels = np.asarray(labels)
    n = len(labels)
    keys = list(probs)
    probs = {k: np.asarray(v, dtype=np.float32) for k, v in probs.items()}
    probs["ensemble"] = np.mean([probs[k] for k in keys], axis=0)
    names = {**names, "ensemble": "Ensemble (mean)"}

    top1 = {k: p.argmax(1) for k, p in probs.items()}
    top5 = {k: np.argsort(-p, 1)[:, :5] for k, p in probs.items()}
    correct = {k: top1[k] == labels for k in probs}

    models = {}
    for k, p in probs.items():
        h1, h5 = int(correct[k].sum()), int((top5[k] == labels[:, None]).any(1).sum())
        models[k] = {
            "name": names[k],
            "top1": h1 / n, "top5": h5 / n,
            "top1_ci": wilson_interval(h1, n), "top5_ci": wilson_interval(h5, n),
            "calibration": calibration(p.max(1), correct[k]),
        }

    any_right = np.any([correct[k] for k in keys], axis=0)
    all_right = np.all([correct[k] for k in keys], axis=0)
    agreement = [[float((top1[a] == top1[b]).mean()) for b in keys] for a in keys]
    significance = {f"{a}|{b}": mcnemar(correct[a], correct[b])
                    for i, a in enumerate(keys) for b in keys[i + 1:]}

    # Per-class accuracy (only classes present in the subset).
    per_class = []
    for c in np.unique(labels):
        m = labels == c
        per_class.append({"class": str(classes[c]), "n": int(m.sum()),
                          **{k: float(correct[k][m].mean()) for k in probs}})

    # Most frequent mistakes, pooled over the four models.
    confusions: dict[tuple[int, int], int] = {}
    for k in keys:
        for t, p in zip(labels[~correct[k]], top1[k][~correct[k]]):
            confusions[(int(t), int(p))] = confusions.get((int(t), int(p)), 0) + 1
    top_confusions = [{"true": str(classes[t]), "predicted": str(classes[p]), "count": c}
                      for (t, p), c in sorted(confusions.items(), key=lambda x: -x[1])[:15]]

    # Videos every model got wrong, with what each one said.
    hard = []
    for i in np.flatnonzero(~any_right)[:60]:
        hard.append({"path": str(paths[i]) if paths is not None else None,
                     "true": str(classes[labels[i]]),
                     "predictions": {k: [str(classes[top1[k][i]]), float(probs[k][i].max())]
                                     for k in keys}})

    return {
        "n": n, "num_classes": int(len(np.unique(labels))), "keys": keys,
        "models": models,
        "oracle_top1": float(any_right.mean()),     # at least one model right
        "all_right": float(all_right.mean()),
        "agreement": agreement,
        "significance": significance,
        "per_class": per_class,
        "confusions": top_confusions,
        "hard_examples": hard,
    }
