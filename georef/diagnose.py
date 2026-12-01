"""Diagnose systematic georeferencing error using true telemetry and GT boxes."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from georef.project import georeference_detections


def _assign_pass_tracks(boxes: pd.DataFrame) -> pd.DataFrame:
    """Split each GT object into contiguous visibility tracks (no jitter/dropout)."""
    df = boxes.sort_values(["id", "frame_idx"]).copy()
    new_seg = (df["id"] != df["id"].shift(1)) | (df["frame_idx"] - df["frame_idx"].shift(1) > 5)
    df["track_id"] = new_seg.cumsum()
    df["timestamp"] = df["frame_idx"] / config.FPS
    return df


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _plot_error_vectors(dx: np.ndarray, dy: np.ndarray, yaws: np.ndarray, out_path: Path) -> None:
    """Render scatter plot of (dx_east, dy_north) error vectors with OpenCV."""
    size = 640
    img = np.full((size, size, 3), 248, dtype=np.uint8)
    lim = max(12.0, float(np.max(np.abs(np.concatenate([dx, dy])))) * 1.15)
    c = size // 2
    scale = (size * 0.42) / lim

    cv2.line(img, (20, c), (size - 20, c), (190, 190, 190), 1)
    cv2.line(img, (c, 20), (c, size - 20), (190, 190, 190), 1)
    for r_m in (1.0, 5.0, 10.0):
        if r_m < lim:
            cv2.circle(img, (c, c), int(round(r_m * scale)), (215, 225, 215), 1)

    yaw_colors = {90: (220, 90, 40), 180: (40, 160, 40), 270: (40, 60, 220)}
    for x, y, yw in zip(dx, dy, yaws):
        px = int(round(c + x * scale))
        py = int(round(c - y * scale))
        col = yaw_colors.get(int(round(yw / 90.0) * 90) % 360, (120, 40, 160))
        cv2.circle(img, (px, py), 4, col, -1)

    cv2.putText(img, f"Error vectors (lim +/-{lim:.1f}m) | True Telemetry", (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(img, "+East", (size - 65, c - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1)
    cv2.putText(img, "+North", (c + 8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1)
    cv2.putText(img, "Yaw: 90E(blue) 180S(green) 270W(red)", (16, size - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def run_diagnosis() -> dict:
    gt = pd.read_csv(config.GROUND_TRUTH_PATH).set_index("id")
    boxes = _assign_pass_tracks(pd.read_csv(config.GT_BOXES_PATH))
    tel_true = pd.read_csv(config.TELEMETRY_TRUE_PATH)
    geo = georeference_detections(boxes, tel_true)

    boxes["u_px"] = 0.5 * (boxes["x1"] + boxes["x2"])
    boxes["v_px"] = 0.5 * (boxes["y1"] + boxes["y2"])
    meta = boxes.merge(tel_true[["frame_idx", "yaw"]], on="frame_idx").groupby("track_id", as_index=False).agg(
        gt_id=("id", "first"), u_px=("u_px", "mean"), v_px=("v_px", "mean"), yaw=("yaw", "median")
    )
    df = geo.merge(meta, on="track_id")

    pe, pn = config.latlon_to_utm(df["lat"].to_numpy(), df["lon"].to_numpy())
    ge, gn = config.latlon_to_utm(gt.loc[df["gt_id"], "lat"].to_numpy(), gt.loc[df["gt_id"], "lon"].to_numpy())
    dx, dy = pe - ge, pn - gn
    err = np.hypot(dx, dy)
    r_px = np.hypot(df["u_px"] - config.FRAME_W / 2.0, df["v_px"] - config.FRAME_H / 2.0)

    out_plot = config.DEBUG_DIR / "error_vectors.png"
    _plot_error_vectors(dx, dy, df["yaw"].to_numpy(), out_plot)

    print(f"Tracks: {len(df)} | Mean error mag: {err.mean():.3f} m (max {err.max():.3f} m)")
    print(f"Mean vector: (dx_east={dx.mean():.3f} m, dy_north={dy.mean():.3f} m)")
    print(f"Std  vector: (dx_east={dx.std():.3f} m, dy_north={dy.std():.3f} m)")
    print(
        f"Corr w/ frame pos: r(err,u)={_corr(err, df['u_px']):.3f}, "
        f"r(err,v)={_corr(err, df['v_px']):.3f}, r(err,r_center)={_corr(err, r_px):.3f}"
    )
    print(
        f"Corr w/ heading:   r(dx,sin_yaw)={_corr(dx, np.sin(np.deg2rad(df['yaw']))):.3f}, "
        f"r(dy,cos_yaw)={_corr(dy, np.cos(np.deg2rad(df['yaw']))):.3f}"
    )
    print(f"Saved scatter plot -> {out_plot}")
    return {"mean_err_m": float(err.mean()), "max_err_m": float(err.max())}


if __name__ == "__main__":
    run_diagnosis()
