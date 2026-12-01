"""Georeference real drone footage detections using assumed config or DJI SRT telemetry."""

import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from georef.project import project_pixel_to_latlon, write_geojson

ASSUMED_LABEL = "ASSUMED TELEMETRY, not validated"


def parse_dji_srt(srt_path: Path) -> dict[int, tuple[float, float, float]]:
    """Parse per-frame (lat, lon, alt_agl) from a DJI .SRT subtitle file."""
    text = srt_path.read_text(errors="ignore")
    blocks = re.split(r"\n\s*\n", text.strip())
    out: dict[int, tuple[float, float, float]] = {}
    for idx, blk in enumerate(blocks):
        lat_m = re.search(r"latitude[:\s]+([+-]?\d+\.\d+)", blk, re.I)
        lon_m = re.search(r"longitude[:\s]+([+-]?\d+\.\d+)", blk, re.I)
        alt_m = re.search(r"(?:rel_alt|altitude)[:\s]+([+-]?\d+(?:\.\d+)?)", blk, re.I)
        if lat_m and lon_m:
            alt = float(alt_m.group(1)) if alt_m else 80.0
            out[idx] = (float(lat_m.group(1)), float(lon_m.group(1)), alt)
    return out


def _assumed_pose(row: dict, cfg: dict) -> tuple[float, float, float, float, float]:
    e0, n0 = config.latlon_to_utm(cfg["lat"], cfg["lon"])
    dist = float(row["timestamp"]) * float(cfg.get("speed_mps", 0.0))
    hdg_r = np.deg2rad(float(cfg["heading_deg"]))
    lat, lon = config.utm_to_latlon(e0 + dist * np.sin(hdg_r), n0 + dist * np.cos(hdg_r))
    return lat, lon, float(cfg["altitude_agl"]), float(cfg["heading_deg"]), float(cfg["gimbal_pitch_deg"]) + 90.0


def project_clip(det_path: Path, cfg: dict) -> None:
    stem = det_path.stem.replace("_detections", "")
    det_df = pd.read_csv(det_path)
    out_geojson = config.REAL_OUTPUT_DIR / f"{stem}_georef.geojson"
    if det_df.empty:
        out_geojson.write_text(json.dumps({"type": "FeatureCollection", "features": [], "note": ASSUMED_LABEL}, indent=2))
        return

    clip_path = next((p for p in config.REAL_CLIPS_DIR.glob(f"{stem}.*") if p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}), None)
    w, h = config.FRAME_W, config.FRAME_H
    if clip_path is not None:
        cap = cv2.VideoCapture(str(clip_path))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or w
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or h
        cap.release()

    srt_path = next((p for p in config.REAL_CLIPS_DIR.glob(f"{stem}.*") if p.suffix.lower() == ".srt"), None)
    srt_map = parse_dji_srt(srt_path) if srt_path else {}
    source_note = f"DJI SRT ({ASSUMED_LABEL})" if srt_map else ASSUMED_LABEL

    # Temporarily scale intrinsics to clip dimensions & hfov
    orig_w, orig_h, orig_fov = config.FRAME_W, config.FRAME_H, config.FOV_DEG
    config.FRAME_W, config.FRAME_H, config.FOV_DEG = w, h, float(cfg.get("hfov_deg", 78.0))
    try:
        lats, lons = [], []
        for row in det_df.to_dict("records"):
            fidx = int(row["frame_idx"])
            if fidx in srt_map:
                ulat, ulon, ualt = srt_map[fidx]
                yaw, pitch = float(cfg["heading_deg"]), float(cfg["gimbal_pitch_deg"]) + 90.0
            else:
                ulat, ulon, ualt, yaw, pitch = _assumed_pose(row, cfg)
            v_px = 0.5 * (row["y1"] + row["y2"]) if abs(pitch) < 10.0 else row["y2"]
            glat, glon = project_pixel_to_latlon(0.5 * (row["x1"] + row["x2"]), v_px, ulat, ulon, ualt, yaw, pitch, 0.0)
            lats.append(glat)
            lons.append(glon)
    finally:
        config.FRAME_W, config.FRAME_H, config.FOV_DEG = orig_w, orig_h, orig_fov

    det_df["proj_lat"], det_df["proj_lon"] = lats, lons
    agg = det_df.groupby(["track_id", "class"], as_index=False).agg(
        lat=("proj_lat", "median"), lon=("proj_lon", "median"),
        n_frames=("frame_idx", "count"), first_seen=("timestamp", "min"), last_seen=("timestamp", "max"),
    )
    write_geojson(agg, out_geojson)
    fc = json.loads(out_geojson.read_text())
    fc["note"] = ASSUMED_LABEL
    for feat in fc["features"]:
        feat["properties"]["telemetry_source"] = source_note
        feat["properties"]["validated"] = False
    out_geojson.write_text(json.dumps(fc, indent=2))
    print(f"Georeferenced {len(agg)} real tracks -> {out_geojson} [{source_note}]")


def main() -> None:
    if not config.REAL_OUTPUT_DIR.exists():
        print("No real detections found. Skipping real-footage georeferencing.")
        return
    det_files = sorted(config.REAL_OUTPUT_DIR.glob("*_detections.csv"))
    if not det_files:
        print("No real detections found. Skipping real-footage georeferencing.")
        return
    cfg = json.loads(config.REAL_FLIGHT_CONFIG_PATH.read_text())
    for det_path in det_files:
        project_clip(det_path, cfg)


if __name__ == "__main__":
    main()
