"""SIMULATED "oracle" object detector + simple IoU tracker.

NOTE: This is a SIMULATED detector that perturbs ground-truth boxes with
pixel jitter, drops 5% of detections, and assigns track IDs via IoU matching.
"""

import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

CLASS_COLORS = {"building": (0, 220, 255), "person": (0, 140, 255), "vehicle": (60, 60, 255)}


def _iou(a: np.ndarray, b: np.ndarray, pad: float = 18.0) -> float:
    ax1, ay1, ax2, ay2 = a[0] - pad, a[1] - pad, a[2] + pad, a[3] + pad
    bx1, by1, bx2, by2 = b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad
    x1, y1 = max(ax1, bx1), max(ay1, by1)
    x2, y2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter + 1e-9)


def simulate_detections(gt_df: pd.DataFrame, ts_map: dict[int, float]) -> pd.DataFrame:
    """Apply drop/jitter to GT boxes and assign track_ids with IoU tracking."""
    rng = np.random.default_rng(config.SEED)
    keep = rng.random(len(gt_df)) >= 0.05
    df = gt_df[keep].copy().reset_index(drop=True)
    raw_boxes = df[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)
    at_border = np.column_stack([
        raw_boxes[:, 0] <= 0.1, raw_boxes[:, 1] <= 0.1,
        raw_boxes[:, 2] >= config.FRAME_W - 0.1, raw_boxes[:, 3] >= config.FRAME_H - 0.1,
    ])
    jitter = rng.normal(0.0, 2.0, size=(len(df), 4))
    jitter[at_border] = 0.0
    boxes = raw_boxes + jitter
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, config.FRAME_W)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, config.FRAME_H)
    df[["x1", "y1", "x2", "y2"]] = np.round(boxes, 1)
    df = df[(df["x2"] - df["x1"] >= 2.0) & (df["y2"] - df["y1"] >= 2.0)].copy()
    df["conf"] = np.round(rng.uniform(0.75, 0.99, size=len(df)), 3)

    tracks: dict[int, dict] = {}
    next_id = 1
    out_rows = []
    for frame_idx, grp in df.groupby("frame_idx", sort=True):
        fidx = int(frame_idx)
        for k in [tid for tid, t in tracks.items() if fidx - t["last_frame"] > 3]:
            del tracks[k]

        used_tids: set[int] = set()
        for row in grp.to_dict("records"):
            box = np.array([row["x1"], row["y1"], row["x2"], row["y2"]], dtype=np.float64)
            cls = row["class"]
            best_tid, best_iou = None, 0.15
            for tid, trk in tracks.items():
                if tid in used_tids or trk["class"] != cls:
                    continue
                score = _iou(box, trk["box"])
                if score > best_iou:
                    best_iou, best_tid = score, tid

            if best_tid is None:
                best_tid = next_id
                next_id += 1
            tracks[best_tid] = {"class": cls, "box": box, "last_frame": fidx}
            used_tids.add(best_tid)
            out_rows.append({
                "frame_idx": fidx,
                "timestamp": ts_map[fidx],
                "track_id": best_tid,
                "class": cls,
                "conf": row["conf"],
                "x1": row["x1"],
                "y1": row["y1"],
                "x2": row["x2"],
                "y2": row["y2"],
            })
    return pd.DataFrame(out_rows)


def render_annotated_video(det_df: pd.DataFrame, tel_df: pd.DataFrame) -> None:
    """Draw detections and telemetry HUD onto sim_video.mp4 and encode H.264."""
    cap = cv2.VideoCapture(str(config.VIDEO_PATH))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {config.VIDEO_PATH}")

    raw_out = config.OUTPUT_DIR / "_raw_annot.mp4"
    writer = cv2.VideoWriter(str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), config.FPS, (config.FRAME_W, config.FRAME_H))
    by_frame = {int(k): g for k, g in det_df.groupby("frame_idx")}
    tel_map = tel_df.set_index("frame_idx").to_dict("index")

    fidx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fidx in by_frame:
            for d in by_frame[fidx].to_dict("records"):
                col = CLASS_COLORS.get(d["class"], (255, 255, 255))
                p1, p2 = (int(round(d["x1"])), int(round(d["y1"]))), (int(round(d["x2"])), int(round(d["y2"])))
                cv2.rectangle(frame, p1, p2, col, 2)
                lbl = f"{d['class']} #{d['track_id']} {d['conf']:.2f}"
                cv2.putText(frame, lbl, (p1[0], max(14, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

        t = tel_map.get(fidx, {"lat": 0.0, "lon": 0.0, "alt_agl": 0.0})
        hud = f"SIMULATED DET | F:{fidx:03d} | {t['lat']:.5f},{t['lon']:.5f} | {t['alt_agl']:.1f}m"
        cv2.rectangle(frame, (0, 0), (config.FRAME_W, 24), (20, 20, 20), -1)
        cv2.putText(frame, hud, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 235, 235), 1, cv2.LINE_AA)
        writer.write(frame)
        fidx += 1

    cap.release()
    writer.release()
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ffmpeg, "-y", "-i", str(raw_out), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(config.ANNOTATED_VIDEO_PATH)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    raw_out.unlink(missing_ok=True)


def main() -> None:
    gt_df = pd.read_csv(config.GT_BOXES_PATH)
    tel_df = pd.read_csv(config.TELEMETRY_NOISY_PATH)
    ts_map = dict(zip(tel_df["frame_idx"].astype(int), tel_df["timestamp"]))
    det_df = simulate_detections(gt_df, ts_map)
    det_df.to_csv(config.DETECTIONS_PIXEL_PATH, index=False)
    render_annotated_video(det_df, tel_df)
    print(f"[SIMULATED DETECTOR] Saved {len(det_df)} detections ({det_df['track_id'].nunique()} tracks) -> {config.DETECTIONS_PIXEL_PATH}")


if __name__ == "__main__":
    main()
