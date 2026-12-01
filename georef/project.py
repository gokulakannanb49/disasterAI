"""Ray-casting georeferencing from pixel detections and UAV telemetry.

Angle and Axis Convention
-------------------------
- World frame (ENU): +X = East, +Y = North, +Z = Up (right-handed).
- Camera frame: +X_cam = image right, +Y_cam = image down, +Z_cam = optical axis.
- Base nadir alignment (yaw=0, pitch=0, roll=0; image top = North):
  R_0 = diag(1, -1, -1) maps (X_cam, Y_cam, Z_cam) -> (East, -North, -Up).
- Attitude angles (degrees):
  * yaw: clockwise heading from North (0=N, 90=E, 180=S, 270=W), i.e., R_z(-yaw).
  * pitch: nose-up positive around local +East axis, i.e., R_x(+pitch).
  * roll: right-wing-down positive around local +North axis, i.e., R_y(+roll).
- Full rotation: R = R_z(-yaw) @ R_y(roll) @ R_x(pitch) @ R_0.
- Ray intersection with ground plane Z = 0 from (0, 0, alt_agl):
  t = -alt_agl / d_up  (with d_up < 0), ground offset = (d_east * t, d_north * t).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config


def camera_intrinsics() -> tuple[float, float, float, float]:
    """Return (fx, fy, cx, cy) in pixels from configured FOV and resolution."""
    fx = (config.FRAME_W / 2.0) / np.tan(np.deg2rad(config.FOV_DEG / 2.0))
    return float(fx), float(fx), config.FRAME_W / 2.0, config.FRAME_H / 2.0


def rotation_cam_to_enu(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Build 3x3 rotation matrix from camera frame to world ENU frame."""
    y = np.deg2rad(-yaw_deg)
    p = np.deg2rad(pitch_deg)
    r = np.deg2rad(roll_deg)
    rz = np.array([[np.cos(y), -np.sin(y), 0.0], [np.sin(y), np.cos(y), 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[np.cos(r), 0.0, np.sin(r)], [0.0, 1.0, 0.0], [-np.sin(r), 0.0, np.cos(r)]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(p), -np.sin(p)], [0.0, np.sin(p), np.cos(p)]])
    r0 = np.diag([1.0, -1.0, -1.0])
    return rz @ ry @ rx @ r0


def project_pixel_to_latlon(
    u: float, v: float, lat: float, lon: float, alt_agl: float, yaw: float, pitch: float, roll: float
) -> tuple[float, float]:
    """Project image pixel (u, v) to ground (lat, lon) via ground-plane ray intersection."""
    fx, fy, cx, cy = camera_intrinsics()
    ray_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)
    ray_enu = rotation_cam_to_enu(yaw, pitch, roll) @ ray_cam
    if ray_enu[2] >= -1e-6:
        raise ValueError(f"Camera ray does not intersect ground plane (d_up={ray_enu[2]:.4f})")
    t = -alt_agl / ray_enu[2]
    d_east, d_north = float(ray_enu[0] * t), float(ray_enu[1] * t)
    uav_e, uav_n = config.latlon_to_utm(lat, lon)
    return config.utm_to_latlon(uav_e + d_east, uav_n + d_north)


def georeference_detections(det_df: pd.DataFrame, tel_df: pd.DataFrame) -> pd.DataFrame:
    """Project box-center pixels (top-down nadir view) and take median lat/lon per track."""
    interior = det_df[
        (det_df["x1"] > 3.0)
        & (det_df["y1"] > 3.0)
        & (det_df["x2"] < config.FRAME_W - 3.0)
        & (det_df["y2"] < config.FRAME_H - 3.0)
    ]
    merged = interior.merge(tel_df, on="frame_idx", suffixes=("", "_tel"))
    lats, lons = [], []
    for row in merged.to_dict("records"):
        u = 0.5 * (row["x1"] + row["x2"])
        v = 0.5 * (row["y1"] + row["y2"])
        glat, glon = project_pixel_to_latlon(
            u, v, row["lat"], row["lon"], row["alt_agl"], row["yaw"], row["pitch"], row["roll"]
        )
        lats.append(glat)
        lons.append(glon)
    merged["proj_lat"] = lats
    merged["proj_lon"] = lons

    agg = (
        merged.groupby(["track_id", "class"], as_index=False)
        .agg(
            lat=("proj_lat", "median"),
            lon=("proj_lon", "median"),
            n_frames=("frame_idx", "count"),
            first_seen=("timestamp", "min"),
            last_seen=("timestamp", "max"),
        )
        .sort_values("track_id")
        .reset_index(drop=True)
    )
    agg["lat"] = agg["lat"].round(7)
    agg["lon"] = agg["lon"].round(7)
    return agg


def write_geojson(df: pd.DataFrame, path: Path) -> None:
    """Write track georeferencing table to a GeoJSON FeatureCollection."""
    features = []
    for row in df.to_dict("records"):
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [float(row["lon"]), float(row["lat"])]},
            "properties": {
                "track_id": int(row["track_id"]),
                "class": row["class"],
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "n_frames": int(row["n_frames"]),
                "first_seen": float(row["first_seen"]),
                "last_seen": float(row["last_seen"]),
            },
        })
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}, indent=2))


def main() -> None:
    det_df = pd.read_csv(config.DETECTIONS_PIXEL_PATH)
    tel_noisy = pd.read_csv(config.TELEMETRY_NOISY_PATH)
    geo_df = georeference_detections(det_df, tel_noisy)
    geo_df.to_csv(config.DETECTIONS_GEOREF_CSV, index=False)
    write_geojson(geo_df, config.DETECTIONS_GEOREF_GEOJSON)
    print(f"Georeferenced {len(geo_df)} tracks -> {config.DETECTIONS_GEOREF_CSV} & {config.DETECTIONS_GEOREF_GEOJSON}")


if __name__ == "__main__":
    main()
