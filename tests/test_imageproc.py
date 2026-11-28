"""Checks for the image-processing page; no model weights needed."""

import numpy as np
import pytest
import torch

from actionrec import imageproc
from actionrec.config import MODELS
from actionrec.preprocess import frames_to_clip


def gradient_frame(h=240, w=320):
    x = np.linspace(0, 255, w, dtype=np.float32)
    img = np.stack([np.tile(x, (h, 1)), np.full((h, w), 100.0), np.tile(x[::-1], (h, 1))], -1)
    return img.astype(np.uint8)


@pytest.mark.parametrize("key", ["slowfast", "videomae", "i3d"])
def test_preprocessing_steps_match_the_real_pipeline(key):
    spec = MODELS[key]
    frame = gradient_frame()
    res = imageproc.preprocessing_steps(frame, spec)
    assert res["images"]["crop"].shape == (spec.crop_size, spec.crop_size, 3)
    assert (res["images"]["bgr"] == frame[..., ::-1]).all()
    # The normalised statistics agree with frames_to_clip (same resize/crop/normalise).
    clip = frames_to_clip(frame[None].repeat(spec.num_frames, 0), spec)   # C, T, H, W
    real_mean = clip[:, 0].mean(dim=(1, 2)).numpy()
    assert np.allclose(res["stats_after"]["mean"], real_mean, atol=0.05)
    for h in res["hist_before"] + res["hist_after"]:
        assert sum(h) == pytest.approx(1.0)


def test_sobel_finds_a_vertical_edge():
    img = np.zeros((64, 64, 3), np.uint8)
    img[:, 32:] = 255
    res = imageproc.edge_maps(img)
    sx = res["images"]["sobel_x"].astype(int) - 128
    sy = res["images"]["sobel_y"].astype(int) - 128
    assert sx[:, 30:34].max() > 50          # strong horizontal derivative at the edge
    assert abs(sy).max() < 5                # no vertical derivative anywhere
    assert res["edge_share"] > 0


def test_motion_maps_follow_a_moving_square():
    frames = np.zeros((20, 80, 80, 3), np.uint8)
    for i in range(20):
        frames[i, 30:50, 10 + 2 * i:30 + 2 * i] = 255     # moves right by 2 px a frame
    res = imageproc.motion_maps(frames, t=5, step=2)
    assert res["frames"] == [5, 7]
    assert 0 < res["moving_share"] < 0.2
    assert res["max_flow_px"] > 1


def test_filter_tiles_and_grid():
    w = torch.randn(8, 3, 5, 7, 7)
    one_slice = imageproc.filter_tiles(w, 4, t_index=2, tile=14)
    assert len(one_slice) == 4 and one_slice[0].shape == (14, 14, 3)
    over_time = imageproc.filter_tiles(w, 1, tile=14)[0]
    assert over_time.shape == (14, 5 * 14 + 4 * 3, 3)
    g = imageproc.grid(one_slice, cols=2, gap=3)
    assert g.shape == (2 * 14 + 3, 2 * 14 + 3, 3)


def test_temporal_profile_tells_the_three_kinds_apart():
    base = torch.randn(1, 3, 1, 7, 7)
    single = torch.zeros(1, 3, 5, 7, 7)
    single[:, :, 2] = base[:, :, 0]                       # middle frame only
    constant = base.repeat(1, 1, 5, 1, 1)                 # same pattern every frame
    moving = torch.stack([torch.roll(base[:, :, 0], i, dims=-1) for i in range(5)], 2)  # shifts
    prof = imageproc.temporal_profile(torch.cat([single, constant, moving]))
    assert prof["spread"][0] == pytest.approx(0, abs=1e-6)
    assert prof["consistency"][1] == pytest.approx(1, abs=1e-5)
    assert prof["motion"][2] > prof["motion"][1] and prof["motion"][2] > prof["motion"][0]
    flat2d = imageproc.temporal_profile(torch.randn(4, 3, 1, 7, 7))
    assert (flat2d["motion"] == 0).all()


def test_feature_maps_on_a_tiny_stem():
    class Stem(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv3d(3, 6, (3, 3, 3), padding=1)
            self.norm = torch.nn.Identity()
            self.activation = torch.nn.ReLU()

    maps = imageproc.feature_maps(Stem(), torch.randn(3, 4, 32, 32), count=3, size=16)
    assert len(maps) == 3 and maps[0]["image"].shape == (16, 16, 3)
    assert maps[0]["mean"] >= maps[-1]["mean"]


def test_busiest_frame_finds_the_burst_of_motion():
    frames = np.zeros((60, 48, 64, 3), np.uint8)
    for i in range(30, 36):                       # something moves only here
        frames[i, 10:30, 2 * i - 50:2 * i - 30] = 255
    assert 28 <= imageproc.busiest_frame(frames) <= 36
