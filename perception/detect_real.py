"""Real drone footage detector using Ultralytics YOLO11n + ByteTrack (with 2x2 slicing)."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}
TARGET_CLASSES = [0, 2, 3, 5, 7, 8]  # person, car, motorcycle, bus, truck, boat
CLASS_COLORS = {"person": (0, 150, 255), "car": (40, 60, 255), "truck": (0, 220, 255), "bus": (255, 180, 0), "motorcycle": (180, 80, 255), "boat": (80, 255, 120)}


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.5) -> list[int]:
    if len(boxes) == 0:
        return []
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        a_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        a_o = (boxes[order[1:], 2] - boxes[order[1:], 0]) * (boxes[order[1:], 3] - boxes[order[1:], 1])
        iou = inter / (a_i + a_o - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def _sliced_predict(model, frame: np.ndarray, device: str) -> list[dict]:
    """2x2 overlapping tiled inference merged with NMS for tiny aerial targets."""
    h, w = frame.shape[:2]
    mw, mh = int(w * 0.58), int(h * 0.58)
    tiles = [(0, 0, mw, mh), (w - mw, 0, w, mh), (0, h - mh, mw, h), (w - mw, h - mh, w, h)]
    all_b, all_s, all_c = [], [], []
    for x0, y0, x1, y1 in tiles:
        res = model.predict(frame[y0:y1, x0:x1], imgsz=960, classes=TARGET_CLASSES, device=device, verbose=False)[0]
        if len(res.boxes) == 0:
            continue
        xyxy = res.boxes.xyxy.cpu().numpy()
        xyxy[:, [0, 2]] += x0
        xyxy[:, [1, 3]] += y0
        all_b.append(xyxy)
        all_s.append(res.boxes.conf.cpu().numpy())
        all_c.append(res.boxes.cls.cpu().numpy().astype(int))
    if not all_b:
        return []
    boxes = np.vstack(all_b)
    scores = np.concatenate(all_s)
    classes = np.concatenate(all_c)
    dets = []
    for cls_id in np.unique(classes):
        idx = np.where(classes == cls_id)[0]
        for k in _nms(boxes[idx], scores[idx]):
            b = boxes[idx][k]
            dets.append({"class": model.names[int(cls_id)], "conf": float(scores[idx][k]), "box": b})
    return dets


def _process_clip(clip_path: Path, model, device: str) -> None:
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        print(f"[WARN] Cannot open {clip_path}")
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sliced = max(w, h) >= 1280
    stem = clip_path.stem

    raw_out = config.REAL_OUTPUT_DIR / f"_{stem}_raw.mp4"
    writer = cv2.VideoWriter(str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    rows, latencies = [], []
    tracks: dict[int, dict] = {}
    next_tid, fidx = 1, 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        frame_dets = []
        if sliced:
            for d in _sliced_predict(model, frame, device):
                best_tid, best_iou = None, 0.2
                for tid, tr in tracks.items():
                    if fidx - tr["last"] <= 5 and tr["class"] == d["class"]:
                        sc = _iou(d["box"], tr["box"])
                        if sc > best_iou:
                            best_iou, best_tid = sc, tid
                if best_tid is None:
                    best_tid = next_tid
                    next_tid += 1
                tracks[best_tid] = {"class": d["class"], "box": d["box"], "last": fidx}
                frame_dets.append({"tid": best_tid, "class": d["class"], "conf": d["conf"], "box": d["box"]})
        else:
            res = model.track(frame, persist=True, tracker="bytetrack.yaml", imgsz=960, classes=TARGET_CLASSES, device=device, verbose=False)[0]
            if res.boxes is not None and len(res.boxes) > 0:
                ids = res.boxes.id.int().cpu().tolist() if res.boxes.id is not None else list(range(len(res.boxes)))
                for b, c_id, conf, tid in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.int().cpu().tolist(), res.boxes.conf.cpu().tolist(), ids):
                    frame_dets.append({"tid": int(tid), "class": model.names[c_id], "conf": float(conf), "box": b})

        latencies.append((time.perf_counter() - t0) * 1000.0)
        for d in frame_dets:
            x1, y1, x2, y2 = [round(float(v), 1) for v in d["box"]]
            rows.append({"frame_idx": fidx, "timestamp": round(fidx / fps, 3), "track_id": d["tid"], "class": d["class"], "conf": round(d["conf"], 3), "x1": x1, "y1": y1, "x2": x2, "y2": y2})
            col = CLASS_COLORS.get(d["class"], (255, 255, 255))
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
            cv2.putText(frame, f"{d['class']} #{d['tid']} {d['conf']:.2f}", (int(x1), max(16, int(y1) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        writer.write(frame)
        fidx += 1

    cap.release()
    writer.release()
    out_mp4 = config.REAL_OUTPUT_DIR / f"{stem}_annotated.mp4"
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ffmpeg, "-y", "-i", str(raw_out), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    raw_out.unlink(missing_ok=True)

    pd.DataFrame(rows, columns=["frame_idx", "timestamp", "track_id", "class", "conf", "x1", "y1", "x2", "y2"]).to_csv(config.REAL_OUTPUT_DIR / f"{stem}_detections.csv", index=False)
    mean_lat = float(np.mean(latencies)) if latencies else 0.0
    perf = {"clip": clip_path.name, "device": device, "frames": fidx, "fps": round(1000.0 / mean_lat, 2) if mean_lat > 0 else 0.0, "mean_latency_ms": round(mean_lat, 2), "sliced": sliced}
    (config.REAL_OUTPUT_DIR / f"{stem}_perf.json").write_text(json.dumps(perf, indent=2))
    print(f"Processed {clip_path.name}: {fidx} frames, {len(rows)} detections, {perf['fps']} FPS on {device}")


def main() -> None:
    config.REAL_CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    clips = sorted(p for p in config.REAL_CLIPS_DIR.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    if not clips:
        print(f"No video clips found in {config.REAL_CLIPS_DIR}. Skipping real-footage detection.")
        return

    import torch
    from ultralytics import YOLO

    config.REAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = YOLO("yolo11n.pt")
    for clip in clips:
        _process_clip(clip, model, device)


if __name__ == "__main__":
    main()
