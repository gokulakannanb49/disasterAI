"""Unit and integration tests for ray-casting georeferencing."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from georef.diagnose import run_diagnosis
from georef.project import project_pixel_to_latlon


def _dist_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    e1, n1 = config.latlon_to_utm(lat1, lon1)
    e2, n2 = config.latlon_to_utm(lat2, lon2)
    return float(np.hypot(e1 - e2, n1 - n2))


def test_nadir_center_maps_under_uav():
    """Image center on a nadir camera (pitch=0, roll=0) maps directly under the UAV."""
    uav_lat, uav_lon = 13.0845, 80.2731
    for yaw in (0.0, 90.0, 180.0, 270.0):
        glat, glon = project_pixel_to_latlon(
            config.FRAME_W / 2.0, config.FRAME_H / 2.0, uav_lat, uav_lon, config.ALT_AGL_M, yaw, 0.0, 0.0
        )
        assert _dist_m(glat, glon, uav_lat, uav_lon) < 1e-6


def test_true_telemetry_box_centers_under_1m():
    """With true telemetry, projecting GT box centers matches ground truth within 1 m."""
    gt = pd.read_csv(config.GROUND_TRUTH_PATH).set_index("id")
    boxes = pd.read_csv(config.GT_BOXES_PATH)
    tel_true = pd.read_csv(config.TELEMETRY_TRUE_PATH)
    merged = boxes.merge(tel_true, on="frame_idx")

    # Select unclipped detections fully inside frame bounds so box center == object center
    inside = merged[
        (merged["x1"] > 2.0) & (merged["x2"] < config.FRAME_W - 2.0)
        & (merged["y1"] > 2.0) & (merged["y2"] < config.FRAME_H - 2.0)
    ]
    assert len(inside) > 50
    errors = []
    for row in inside.to_dict("records"):
        u = 0.5 * (row["x1"] + row["x2"])
        v = 0.5 * (row["y1"] + row["y2"])
        glat, glon = project_pixel_to_latlon(u, v, row["lat"], row["lon"], row["alt_agl"], row["yaw"], row["pitch"], row["roll"])
        obj = gt.loc[row["id"]]
        errors.append(_dist_m(glat, glon, obj["lat"], obj["lon"]))
    assert float(np.mean(errors)) < 1.0
    assert float(np.max(errors)) < 1.0


def test_georef_outputs_and_metrics_target():
    """Verify georef CSV, GeoJSON, and metrics target (mean error <= 10 m)."""
    geo_csv = pd.read_csv(config.DETECTIONS_GEOREF_CSV)
    assert list(geo_csv.columns) == ["track_id", "class", "lat", "lon", "n_frames", "first_seen", "last_seen"]
    assert len(geo_csv) > 0

    geojson = json.loads(config.DETECTIONS_GEOREF_GEOJSON.read_text())
    assert geojson["type"] == "FeatureCollection"
    assert len(geojson["features"]) == len(geo_csv)

    metrics = json.loads(config.METRICS_PATH.read_text())
    assert metrics["noisy_telemetry"]["mean_m"] <= 10.0
    assert metrics["true_telemetry"]["mean_m"] < 1.0
    assert metrics["target_met"] is True


def test_true_telemetry_no_jitter_error_bounds():
    """With true telemetry and no jitter/dropout, mean error < 1 m and max < 2 m."""
    res = run_diagnosis()
    assert res["mean_err_m"] < 1.0
    assert res["max_err_m"] < 2.0
