"""Checks for the dashboard's analyses; no model weights needed."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from actionrec import analysis
from actionrec.config import MODELS


def test_window_starts_cover_video_and_end_at_last_window():
    starts = analysis.window_starts(total_frames=300, span=64, max_windows=40)
    assert starts[0] == 0 and starts[-1] == 300 - 64
    assert len(starts) <= 41
    assert all(b > a for a, b in zip(starts, starts[1:]))


def test_window_starts_short_video_gives_one_window():
    assert analysis.window_starts(total_frames=50, span=256) == [0]


def test_temporal_orders():
    orders = analysis.temporal_orders(8)
    assert list(orders["original"]) == list(range(8))
    assert list(orders["reversed"]) == list(range(7, -1, -1))
    assert sorted(orders["shuffled"]) == list(range(8))
    assert list(orders["shuffled"]) != list(range(8))
    assert set(orders["static"]) == {4}


def test_occlusion_masks_tile_the_crop_exactly():
    masks = analysis.occlusion_masks(size=224, grid=7)
    assert len(masks) == 49
    cover = np.zeros((224, 224), int)
    for top, left, bottom, right in masks:
        cover[top:bottom, left:right] += 1
    assert (cover == 1).all()


@pytest.mark.parametrize("h,w", [(240, 320), (360, 640), (640, 360)])
def test_crop_box_is_centred_square(h, w):
    spec = MODELS["videomae"]
    x0, y0, x1, y1 = analysis.crop_box(h, w, spec.short_side, spec.crop_size)
    assert x1 - x0 == pytest.approx(y1 - y0)
    assert x0 == pytest.approx(w - x1, abs=1) and y0 == pytest.approx(h - y1, abs=1)
    view = analysis.model_view(np.zeros((h, w, 3), np.uint8), spec)
    assert view.shape == (224, 224, 3)


def test_stack_inputs_for_every_layout():
    a, b = torch.zeros(1, 3), torch.ones(1, 3)
    assert analysis.stack_inputs([a, b]).shape == (2, 3)
    assert analysis.stack_inputs([[a, a], [b, b]])[1].shape == (2, 3)
    assert analysis.stack_inputs([{"pixel_values": a}, {"pixel_values": b}])["pixel_values"].shape == (2, 3)


def test_wilson_interval():
    lo, hi = analysis.wilson_interval(770, 1000)
    assert lo < 0.77 < hi
    assert hi - lo == pytest.approx(0.052, abs=0.003)   # about ±2.6 points at n=1000
    assert analysis.wilson_interval(0, 10)[0] == 0.0


def test_calibration_perfect_and_overconfident():
    conf = np.full(100, 0.9)
    perfect = analysis.calibration(conf, np.arange(100) < 90)
    assert perfect["ece"] == pytest.approx(0.0, abs=1e-9)
    over = analysis.calibration(conf, np.arange(100) < 50)
    assert over["ece"] == pytest.approx(0.4)


def test_mcnemar():
    a = np.array([True] * 30 + [False] * 10)
    assert analysis.mcnemar(a, a)["p"] == 1.0
    b = np.array([False] * 30 + [True] * 10)
    res = analysis.mcnemar(a, b)
    assert res["only_a"] == 30 and res["only_b"] == 10
    expected = 2 * sum(math.comb(40, i) for i in range(11)) / 2 ** 40
    assert res["p"] == pytest.approx(expected)


def test_evaluation_stats_on_synthetic_probabilities():
    rng = np.random.default_rng(0)
    n, c = 200, 10
    labels = rng.integers(0, c, n)
    good = np.full((n, c), 0.01)
    good[np.arange(n), labels] = 0.91          # always right
    bad = rng.dirichlet(np.ones(c), n)          # random
    stats = analysis.evaluation_stats([f"c{i}" for i in range(c)], labels,
                                      {"good": good, "bad": bad}, {"good": "G", "bad": "B"},
                                      [f"v{i}.mp4" for i in range(n)])
    assert stats["models"]["good"]["top1"] == 1.0
    assert stats["models"]["bad"]["top1"] < 0.3
    assert stats["oracle_top1"] == 1.0
    assert stats["agreement"][0][0] == 1.0
    assert stats["significance"]["good|bad"]["p"] < 1e-6
    assert stats["hard_examples"] == []
    assert sum(r["n"] for r in stats["per_class"]) == n


class _FakeModel(torch.nn.Module):
    """Scores class 0 by the mean brightness of the top-left quarter of the clip."""

    def forward(self, x):
        q = x[..., : x.shape[-2] // 2, : x.shape[-1] // 2].mean(dim=(1, 2, 3, 4))
        return torch.stack([10 * q, torch.zeros_like(q)], -1)


def test_occlusion_map_points_at_the_region_the_model_uses():
    spec = MODELS["i3d"]
    rec = SimpleNamespace(spec=spec, device="cpu", dtype=torch.float32,
                          model=_FakeModel(), labels=["bright", "dark"])
    frames = np.full((80, 120, 160, 3), 255, np.uint8)
    res = analysis.occlusion_map(rec, frames, grid=4)
    score = np.array(res["score"])
    assert res["label"] == "bright"
    assert score[:2, :2].min() > 0          # hiding the top-left hurts
    assert score[2:, :].max() < 0.01 and score[:, 2:].max() < 0.01   # resize blur only
