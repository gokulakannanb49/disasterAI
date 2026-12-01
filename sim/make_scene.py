"""Build flood assessment scene from real Esri basemap + OSM buildings (or fallback)."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from shapely.geometry import Point, Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

FLOOD_POLY_M = np.array(
    [[240, 20], [585, 20], [585, 450], [460, 415], [370, 335], [305, 235], [255, 130]],
    dtype=np.float32,
)
ROAD_CENTERS = (180.0, 420.0)


def _poly_px(poly_m: np.ndarray) -> np.ndarray:
    pts = [config.local_m_to_px(float(x), float(y)) for x, y in poly_m]
    return np.array(pts, dtype=np.int32)


def _load_osm_buildings() -> tuple[list[dict], list[Polygon]]:
    if not config.BUILDINGS_GEOJSON_PATH.exists():
        return [], []
    fc = json.loads(config.BUILDINGS_GEOJSON_PATH.read_text())
    objs, polys = [], []
    for idx, feat in enumerate(fc.get("features", [])):
        coords = feat.get("geometry", {}).get("coordinates", [[]])[0]
        if len(coords) < 4:
            continue
        pts_m = [config.latlon_to_local_m(lat, lon) for lon, lat in coords]
        poly = Polygon(pts_m)
        if not poly.is_valid or poly.area < 16.0:
            continue
        minx, miny, maxx, maxy = poly.bounds
        cx, cy = poly.centroid.x, poly.centroid.y
        w_m, h_m = maxx - minx, maxy - miny
        if 20.0 <= cx <= config.SCENE_W_M - 20.0 and 20.0 <= cy <= config.SCENE_H_M - 20.0 and w_m <= 120.0 and h_m <= 120.0:
            objs.append({
                "id": f"building_{len(objs):03d}", "class": "building",
                "x_m": float(cx), "y_m": float(cy), "w_m": float(w_m), "h_m": float(h_m),
                "poly_m": pts_m,
            })
            polys.append(poly)
    return objs, polys


def _fallback_buildings(rng: np.random.Generator) -> tuple[list[dict], list[Polygon]]:
    objs, polys = [], []
    for i in range(config.NUM_BUILDINGS):
        for _ in range(400):
            w_m, h_m = float(rng.uniform(14.0, 26.0)), float(rng.uniform(12.0, 22.0))
            x_m = float(rng.uniform(35.0, config.SCENE_W_M - 35.0))
            y_m = float(rng.uniform(35.0, config.SCENE_H_M - 35.0))
            if any(abs(x_m - r) < 18 or abs(y_m - r) < 18 for r in ROAD_CENTERS):
                continue
            cand = Polygon([(x_m - w_m / 2, y_m - h_m / 2), (x_m + w_m / 2, y_m - h_m / 2), (x_m + w_m / 2, y_m + h_m / 2), (x_m - w_m / 2, y_m + h_m / 2)])
            if any(cand.buffer(4.0).intersects(p) for p in polys):
                continue
            objs.append({"id": f"building_{i:03d}", "class": "building", "x_m": x_m, "y_m": y_m, "w_m": w_m, "h_m": h_m, "poly_m": list(cand.exterior.coords)})
            polys.append(cand)
            break
    return objs, polys


def generate_objects() -> list[dict]:
    """Load real OSM buildings (or fallback) and plant seeded people and vehicles."""
    rng = np.random.default_rng(config.SEED)
    objs, polys = _load_osm_buildings()
    using_osm = len(objs) >= 10
    if not using_osm:
        objs, polys = _fallback_buildings(rng)

    # Plant 10 people in open areas outside buildings
    for i in range(config.NUM_PEOPLE):
        for _ in range(500):
            x_m = float(rng.uniform(45.0, config.SCENE_W_M - 45.0))
            y_m = float(rng.uniform(45.0, config.SCENE_H_M - 45.0))
            pt = Point(x_m, y_m).buffer(3.0)
            if not any(pt.intersects(p) for p in polys):
                objs.append({"id": f"person_{i:02d}", "class": "person", "x_m": x_m, "y_m": y_m, "w_m": 3.0, "h_m": 3.0})
                polys.append(pt)
                break

    # Plant 6 vehicles in open spaces outside buildings
    for i in range(config.NUM_VEHICLES):
        for _ in range(500):
            horiz = bool(i % 2 == 0)
            w_m, h_m = (4.8, 2.6) if horiz else (2.6, 4.8)
            x_m = float(rng.uniform(55.0, config.SCENE_W_M - 55.0))
            y_m = float(rng.uniform(55.0, config.SCENE_H_M - 55.0))
            veh = Polygon([(x_m - w_m / 2, y_m - h_m / 2), (x_m + w_m / 2, y_m - h_m / 2), (x_m + w_m / 2, y_m + h_m / 2), (x_m - w_m / 2, y_m + h_m / 2)])
            if not any(veh.buffer(2.0).intersects(p) for p in polys):
                objs.append({"id": f"vehicle_{i:02d}", "class": "vehicle", "x_m": x_m, "y_m": y_m, "w_m": w_m, "h_m": h_m})
                polys.append(veh)
                break
    return objs


def _fallback_bg() -> np.ndarray:
    img = np.full((config.SCENE_H_PX, config.SCENE_W_PX, 3), (58, 128, 58), dtype=np.uint8)
    for r_m in ROAD_CENTERS:
        px_c, py_c = config.local_m_to_px(r_m, r_m)
        cv2.rectangle(img, (0, int(py_c) - 12), (config.SCENE_W_PX, int(py_c) + 12), (115, 115, 115), -1)
        cv2.rectangle(img, (int(px_c) - 12, 0), (int(px_c) + 12, config.SCENE_H_PX), (115, 115, 115), -1)
    return img


def render_scene(objs: list[dict]) -> np.ndarray:
    """Render satellite basemap (or fallback), soft flood overlay, and planted targets."""
    has_sat = config.BASEMAP_PATH.exists()
    img = cv2.imread(str(config.BASEMAP_PATH)) if has_sat else _fallback_bg()
    if img is None:
        has_sat, img = False, _fallback_bg()

    # Soft-edged semi-transparent simulated flood overlay
    mask = np.zeros((config.SCENE_H_PX, config.SCENE_W_PX), dtype=np.float32)
    cv2.fillPoly(mask, [_poly_px(FLOOD_POLY_M)], 0.56)
    mask = cv2.GaussianBlur(mask, (45, 45), 14.0)[..., None]
    flood_bgr = np.full_like(img, (110, 88, 48), dtype=np.float32)
    img = np.clip(img.astype(np.float32) * (1.0 - mask) + flood_bgr * mask, 0, 255).astype(np.uint8)

    for obj in objs:
        cx, cy = config.local_m_to_px(obj["x_m"], obj["y_m"])
        if obj["class"] == "building":
            poly = _poly_px(np.array(obj["poly_m"], dtype=np.float32))
            if not has_sat:
                cv2.fillPoly(img, [poly], (145, 145, 155))
            cv2.polylines(img, [poly], True, (220, 235, 245) if has_sat else (35, 35, 35), 1, cv2.LINE_AA)
        elif obj["class"] == "person":
            pt = (int(round(cx)), int(round(cy)))
            cv2.circle(img, (pt[0] + 2, pt[1] + 2), 3, (25, 25, 25), -1)
            cv2.circle(img, pt, 3, (0, 150, 255), -1)
            cv2.circle(img, pt, 3, (20, 50, 110), 1, cv2.LINE_AA)
        elif obj["class"] == "vehicle":
            hw, hh = (obj["w_m"] / 2) / config.M_PER_PX, (obj["h_m"] / 2) / config.M_PER_PX
            p1, p2 = (int(round(cx - hw)), int(round(cy - hh))), (int(round(cx + hw)), int(round(cy + hh)))
            cv2.rectangle(img, (p1[0] + 2, p1[1] + 2), (p2[0] + 2, p2[1] + 2), (25, 25, 25), -1)
            cv2.rectangle(img, p1, p2, (40, 45, 230), -1)
            cv2.rectangle(img, p1, p2, (20, 20, 40), 1)
    return img


def main() -> None:
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    objs = generate_objects()
    cv2.imwrite(str(config.SCENE_PATH), render_scene(objs))

    meta = [{k: obj[k] for k in ("id", "class", "x_m", "y_m", "w_m", "h_m")} for obj in objs]
    config.SCENE_OBJECTS_META_PATH.write_text(json.dumps(meta, indent=2))

    rows = []
    for obj in meta:
        lat, lon = config.local_m_to_latlon(obj["x_m"], obj["y_m"])
        rows.append({"id": obj["id"], "class": obj["class"], "x_m": round(obj["x_m"], 2), "y_m": round(obj["y_m"], 2), "lat": round(lat, 7), "lon": round(lon, 7)})
    pd.DataFrame(rows).to_csv(config.GROUND_TRUTH_PATH, index=False)
    print(f"Saved {config.SCENE_PATH} and {len(rows)} ground-truth objects -> {config.GROUND_TRUTH_PATH}")


if __name__ == "__main__":
    main()
