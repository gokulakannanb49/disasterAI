"""Simulate a nadir UAV lawnmower flight, video with subtle shake/blur, telemetry, and GT boxes."""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from sim.make_scene import generate_objects

WAYPOINTS_M = np.array(
    [[95, 505], [505, 505], [505, 365], [95, 365], [95, 225], [505, 225], [505, 95], [95, 95]],
    dtype=np.float64,
)


def _lawnmower_path(n_frames: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    diffs = np.diff(WAYPOINTS_M, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    s_vals = np.linspace(0.0, cum[-1], n_frames)
    x_m = np.interp(s_vals, cum, WAYPOINTS_M[:, 0])
    y_m = np.interp(s_vals, cum, WAYPOINTS_M[:, 1])
    seg_yaws = (np.degrees(np.arctan2(diffs[:, 0], diffs[:, 1])) + 360.0) % 360.0
    idx = np.clip(np.searchsorted(cum, s_vals, side="right") - 1, 0, len(seg_yaws) - 1)
    return x_m, y_m, seg_yaws[idx]


def _frame_footprint_px() -> tuple[float, float]:
    ground_w_m = 2.0 * config.ALT_AGL_M * np.tan(np.deg2rad(config.FOV_DEG / 2.0))
    ground_h_m = ground_w_m * (config.FRAME_H / config.FRAME_W)
    return ground_w_m / config.M_PER_PX, ground_h_m / config.M_PER_PX


def _render_frame(scene: np.ndarray, uav_px: float, uav_py: float, yaw_deg: float, crop_w: float) -> np.ndarray:
    """Crop, rotate by yaw, and apply mild aerial motion blur."""
    scale = crop_w / config.FRAME_W
    cx_f, cy_f = config.FRAME_W / 2.0, config.FRAME_H / 2.0
    theta = np.deg2rad(yaw_deg)
    a, b = scale * np.cos(theta), scale * np.sin(theta)
    m_inv = np.array([[a, -b, uav_px - a * cx_f + b * cy_f], [b, a, uav_py - b * cx_f - a * cy_f]], dtype=np.float32)
    frame = cv2.warpAffine(scene, m_inv, (config.FRAME_W, config.FRAME_H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    kernel = np.array([[0, 0.12, 0], [0, 0.76, 0], [0, 0.12, 0]], dtype=np.float32)
    return cv2.filter2D(frame, -1, kernel)


def _visible_boxes(frame_idx: int, uav_px: float, uav_py: float, yaw_deg: float, crop_w: float, objs: list[dict]) -> list[dict]:
    scale = crop_w / config.FRAME_W
    cx_f, cy_f = config.FRAME_W / 2.0, config.FRAME_H / 2.0
    theta = np.deg2rad(yaw_deg)
    c, s = np.cos(theta), np.sin(theta)
    rows = []
    for obj in objs:
        cx, cy = config.local_m_to_px(obj["x_m"], obj["y_m"])
        hw, hh = (obj["w_m"] / 2.0) / config.M_PER_PX, (obj["h_m"] / 2.0) / config.M_PER_PX
        corners = np.array([[cx - hw, cy - hh], [cx + hw, cy - hh], [cx + hw, cy + hh], [cx - hw, cy + hh]])
        dpx, dpy = corners[:, 0] - uav_px, corners[:, 1] - uav_py
        fx = np.clip(cx_f + (dpx * c + dpy * s) / scale, 0.0, config.FRAME_W)
        fy = np.clip(cy_f + (-dpx * s + dpy * c) / scale, 0.0, config.FRAME_H)
        x1, y1, x2, y2 = float(fx.min()), float(fy.min()), float(fx.max()), float(fy.max())
        if x2 - x1 >= 2.0 and y2 - y1 >= 2.0:
            rows.append({"frame_idx": frame_idx, "id": obj["id"], "class": obj["class"], "x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1)})
    return rows


def _encode_h264(raw_path: Path, out_path: Path) -> None:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ffmpeg, "-y", "-i", str(raw_path), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    raw_path.unlink(missing_ok=True)


def main() -> None:
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config.DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    for old in config.DEBUG_DIR.glob("frame_*.png"):
        old.unlink()
    scene = cv2.imread(str(config.SCENE_PATH))
    if scene is None:
        raise FileNotFoundError(f"Scene image missing: {config.SCENE_PATH}")

    objs = json.loads(config.SCENE_OBJECTS_META_PATH.read_text()) if config.SCENE_OBJECTS_META_PATH.exists() else generate_objects()
    crop_w, _ = _frame_footprint_px()
    x_m, y_m, yaw_deg = _lawnmower_path(config.NUM_FRAMES)
    rng = np.random.default_rng(config.SEED)

    raw_video = config.OUTPUT_DIR / "_raw_sim.mp4"
    writer = cv2.VideoWriter(str(raw_video), cv2.VideoWriter_fourcc(*"mp4v"), config.FPS, (config.FRAME_W, config.FRAME_H))

    true_rows, noisy_rows, box_rows = [], [], []
    sample_indices = {0, 250, 355}
    dx_n = rng.normal(0.0, config.GNSS_SIGMA_M, config.NUM_FRAMES)
    dy_n = rng.normal(0.0, config.GNSS_SIGMA_M, config.NUM_FRAMES)
    alt_n = config.ALT_AGL_M + rng.normal(0.0, config.ALT_SIGMA_M, config.NUM_FRAMES)
    att_n = rng.normal(0.0, config.ATTITUDE_SIGMA_DEG, (config.NUM_FRAMES, 3))
    shake_xy = rng.normal(0.0, 0.15, (config.NUM_FRAMES, 2))
    shake_yaw = rng.normal(0.0, 0.12, config.NUM_FRAMES)

    for i in range(config.NUM_FRAMES):
        ts = round(i / config.FPS, 2)
        sx, sy, syaw = float(x_m[i] + shake_xy[i, 0]), float(y_m[i] + shake_xy[i, 1]), float((yaw_deg[i] + shake_yaw[i]) % 360.0)
        uav_px, uav_py = config.local_m_to_px(sx, sy)
        frame = _render_frame(scene, uav_px, uav_py, syaw, crop_w)
        writer.write(frame)
        if i in sample_indices:
            cv2.imwrite(str(config.DEBUG_DIR / f"frame_{i:03d}.png"), frame)

        lat_t, lon_t = config.local_m_to_latlon(float(x_m[i]), float(y_m[i]))
        lat_n, lon_n = config.local_m_to_latlon(float(x_m[i] + dx_n[i]), float(y_m[i] + dy_n[i]))
        true_rows.append({"frame_idx": i, "timestamp": ts, "lat": round(lat_t, 7), "lon": round(lon_t, 7), "alt_agl": config.ALT_AGL_M, "yaw": round(float(yaw_deg[i]), 2), "pitch": 0.0, "roll": 0.0})
        noisy_rows.append({"frame_idx": i, "timestamp": ts, "lat": round(lat_n, 7), "lon": round(lon_n, 7), "alt_agl": round(float(alt_n[i]), 2), "yaw": round(float((yaw_deg[i] + att_n[i, 0]) % 360.0), 2), "pitch": round(float(att_n[i, 1]), 2), "roll": round(float(att_n[i, 2]), 2)})
        uav_true_px, uav_true_py = config.local_m_to_px(float(x_m[i]), float(y_m[i]))
        box_rows.extend(_visible_boxes(i, uav_true_px, uav_true_py, float(yaw_deg[i]), crop_w, objs))

    writer.release()
    _encode_h264(raw_video, config.VIDEO_PATH)
    pd.DataFrame(true_rows).to_csv(config.TELEMETRY_TRUE_PATH, index=False)
    pd.DataFrame(noisy_rows).to_csv(config.TELEMETRY_NOISY_PATH, index=False)
    pd.DataFrame(box_rows).to_csv(config.GT_BOXES_PATH, index=False)

    cap = cv2.VideoCapture(str(config.VIDEO_PATH))
    v_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert v_frames == len(true_rows) == len(noisy_rows)
    print(f"Video {v_frames} frames, {len(box_rows)} GT boxes saved; 3 debug frames in {config.DEBUG_DIR}")


if __name__ == "__main__":
    main()
