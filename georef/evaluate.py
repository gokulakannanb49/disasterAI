"""Evaluate georeferencing accuracy against ground truth for noisy and true telemetry."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from georef.project import georeference_detections


def per_track_errors(geo_df: pd.DataFrame, gt_df: pd.DataFrame) -> pd.DataFrame:
    """Match each track to the nearest same-class GT object and return per-track errors (m)."""
    gt_e, gt_n = config.latlon_to_utm(gt_df["lat"].to_numpy(), gt_df["lon"].to_numpy())
    gt_xy = np.column_stack([gt_e, gt_n])
    gt_cls = gt_df["class"].to_numpy()
    gt_ids = gt_df["id"].to_numpy()

    tr_e, tr_n = config.latlon_to_utm(geo_df["lat"].to_numpy(), geo_df["lon"].to_numpy())
    rows = []
    for i, row in enumerate(geo_df.to_dict("records")):
        mask = gt_cls == row["class"]
        if not np.any(mask):
            continue
        dists = np.hypot(gt_xy[mask, 0] - tr_e[i], gt_xy[mask, 1] - tr_n[i])
        best_idx = int(np.argmin(dists))
        rows.append({
            "track_id": int(row["track_id"]),
            "class": row["class"],
            "nearest_gt_id": str(gt_ids[mask][best_idx]),
            "error_m": round(float(dists[best_idx]), 3),
            "n_frames": int(row["n_frames"]),
        })
    return pd.DataFrame(rows)


def evaluate_tracks(geo_df: pd.DataFrame, gt_df: pd.DataFrame) -> dict:
    """Compute summary error statistics (m) across matched tracks."""
    err_df = per_track_errors(geo_df, gt_df)
    arr = err_df["error_m"].to_numpy(dtype=np.float64)
    return {
        "n_tracks": int(len(arr)),
        "mean_m": round(float(arr.mean()), 3),
        "median_m": round(float(np.median(arr)), 3),
        "p90_m": round(float(np.percentile(arr, 90)), 3),
        "max_m": round(float(arr.max()), 3),
        "pct_within_10m": round(float(100.0 * np.mean(arr <= 10.0)), 2),
    }


def main() -> None:
    gt_df = pd.read_csv(config.GROUND_TRUTH_PATH)
    geo_noisy = pd.read_csv(config.DETECTIONS_GEOREF_CSV)
    det_df = pd.read_csv(config.DETECTIONS_PIXEL_PATH)
    tel_true = pd.read_csv(config.TELEMETRY_TRUE_PATH)
    geo_true = georeference_detections(det_df, tel_true)

    metrics = {
        "n_frames": int(len(tel_true)),
        "noisy_telemetry": evaluate_tracks(geo_noisy, gt_df),
        "true_telemetry": evaluate_tracks(geo_true, gt_df),
        "target_mean_m": 10.0,
        "target_met": False,
    }
    metrics["target_met"] = metrics["noisy_telemetry"]["mean_m"] <= 10.0
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    n = metrics["noisy_telemetry"]
    t = metrics["true_telemetry"]
    print(
        f"Noisy ({n['n_tracks']} tracks): mean={n['mean_m']}m, median={n['median_m']}m, "
        f"p90={n['p90_m']}m, max={n['max_m']}m, <=10m={n['pct_within_10m']}%"
    )
    print(
        f"True  ({t['n_tracks']} tracks): mean={t['mean_m']}m, median={t['median_m']}m, "
        f"p90={t['p90_m']}m, max={t['max_m']}m, <=10m={t['pct_within_10m']}%"
    )
    if not metrics["target_met"]:
        raise RuntimeError(f"Target mean <= 10.0 m not met: {n['mean_m']} m")


if __name__ == "__main__":
    main()
