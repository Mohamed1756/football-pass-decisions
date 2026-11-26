"""Unit tests for broadcast line detection (synthetic pitches, hand geometry)."""

import numpy as np

from src.video.detection import detect_lines, line_intersections, white_mask

W = H = 200


def _flat():
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:, :] = (60, 120, 60)
    return img


def _striped():
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:, :] = (60, 120, 60)
    img[:, 100:] = (70, 140, 70)
    return img


def _lines(img):
    out = img.copy()
    out[99:102, :] = (255, 255, 255)
    out[:, 49:52] = (255, 255, 255)
    return out


def test_white_mask_rejects_green_keeps_white():
    m = white_mask(_lines(_flat()))
    assert m[100, 10] and m[50, 50]
    assert not m[10, 10]
    assert m.sum() > 1000


def test_hough_finds_cross_on_flat():
    lines = detect_lines(_lines(_flat()))
    assert len(lines) == 2
    pts = line_intersections(lines, W, H)
    assert len(pts) == 1
    assert abs(pts[0][0] - 50.0) <= 3.0 and abs(pts[0][1] - 100.0) <= 3.0


def test_hough_survives_mow_stripes():
    lines = detect_lines(_lines(_striped()))
    assert len(lines) == 2
    ((x, y),) = line_intersections(lines, W, H)
    assert abs(x - 50.0) <= 3.0 and abs(y - 100.0) <= 3.0


def test_blank_green_returns_nothing():
    assert detect_lines(_flat()) == []
    assert line_intersections([], W, H) == []


def test_noisy_gradient_still_found():
    rng = np.random.default_rng(11)
    img = _lines(_flat()).astype(np.int16)
    img += rng.integers(-25, 26, size=img.shape)
    img += np.linspace(0, 30, W, dtype=np.int16)[None, :, None]
    img = np.clip(img, 0, 255).astype(np.uint8)
    lines = detect_lines(img)
    assert len(lines) == 2


def _stadium():
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:, :] = (60, 120, 60)
    img[0:50, :] = (40, 40, 40)
    img[10:40, 20:180] = (255, 255, 255)
    out = img.copy()
    out[99:102, :] = (255, 255, 255)
    out[:, 49:52] = (255, 255, 255)
    return out


def test_boards_rejected_but_lines_kept():
    from src.video.detection import grass_mask, near_grass

    img = _stadium()
    g = grass_mask(img)
    assert not g[25, 100]
    assert g[150, 150]
    lines = detect_lines(img)
    assert len(lines) == 2
    (x, y), = line_intersections(lines, W, H)
    assert abs(x - 50.0) <= 3.0 and abs(y - 100.0) <= 3.0


def test_kit_blobs_dont_form_lines():
    img = _lines(_flat())
    img[140:150, 140:150] = (255, 255, 255)
    assert len(detect_lines(img)) == 2


def test_gate_disabled_returns_clutter():
    assert len(detect_lines(_stadium(), grass_radius_px=None)) > 2
