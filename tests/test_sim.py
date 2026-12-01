"""Verification tests for Disaster Assessment Base simulation outputs."""

from pathlib import Path
import sys

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config


def test_scene_and_ground_truth():
    img = cv2.imread(str(config.SCENE_PATH))
    assert img is not None
    assert img.shape == (config.SCENE_H_PX, config.SCENE_W_PX, 3)

    gt = pd.read_csv(config.GROUND_TRUTH_PATH)
    assert list(gt.columns) == ["id", "class", "x_m", "y_m", "lat", "lon"]
    counts = gt["class"].value_counts().to_dict()
    if config.BUILDINGS_GEOJSON_PATH.exists():
        assert counts["building"] >= 10
    else:
        assert counts["building"] == config.NUM_BUILDINGS
    assert counts["person"] == config.NUM_PEOPLE
    assert counts["vehicle"] == config.NUM_VEHICLES
    assert gt["lat"].between(13.08, 13.09).all()
    assert gt["lon"].between(80.27, 80.28).all()


def test_video_and_telemetry_sync():
    tel_true = pd.read_csv(config.TELEMETRY_TRUE_PATH)
    tel_noisy = pd.read_csv(config.TELEMETRY_NOISY_PATH)
    expected_cols = ["frame_idx", "timestamp", "lat", "lon", "alt_agl", "yaw", "pitch", "roll"]
    assert list(tel_true.columns) == expected_cols
    assert list(tel_noisy.columns) == expected_cols
    assert len(tel_true) == config.NUM_FRAMES
    assert len(tel_noisy) == config.NUM_FRAMES

    cap = cv2.VideoCapture(str(config.VIDEO_PATH))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(tel_true)
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == config.FRAME_W
    assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == config.FRAME_H
    cap.release()

    # Check noise was applied realistically
    assert tel_noisy["alt_agl"].std() > 0.5
    assert (tel_true["alt_agl"] == config.ALT_AGL_M).all()


def test_gt_boxes_and_debug_frames():
    boxes = pd.read_csv(config.GT_BOXES_PATH)
    assert list(boxes.columns) == ["frame_idx", "id", "class", "x1", "y1", "x2", "y2"]
    assert len(boxes) > 0
    assert (boxes["x1"] >= 0).all() and (boxes["x2"] <= config.FRAME_W).all()
    assert (boxes["y1"] >= 0).all() and (boxes["y2"] <= config.FRAME_H).all()
    assert (boxes["x2"] > boxes["x1"]).all() and (boxes["y2"] > boxes["y1"]).all()

    debug_frames = sorted(config.DEBUG_DIR.glob("frame_*.png"))
    assert len(debug_frames) == 3
    for p in debug_frames:
        img = cv2.imread(str(p))
        assert img is not None and img.shape == (config.FRAME_H, config.FRAME_W, 3)
        fidx = int(p.stem.split("_")[1])
        assert (boxes["frame_idx"] == fidx).any()
