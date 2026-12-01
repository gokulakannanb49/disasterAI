"""Fetch and cache Esri World Imagery basemap tiles and OSM building footprints."""

import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image
from shapely.geometry import Polygon, mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

ESRI_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
HEADERS = {"User-Agent": "AEGIS-Disaster-Prototype/1.0"}


def _latlon_to_tile_xy(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    n = 2**zoom
    x = (lon + 180.0) / 360.0 * n
    lat_r = math.radians(lat)
    y = (1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n
    return x, y


def _scene_geo_bounds() -> tuple[float, float, float, float]:
    lat_sw, lon_sw = config.local_m_to_latlon(0.0, 0.0)
    lat_ne, lon_ne = config.local_m_to_latlon(config.SCENE_W_M, config.SCENE_H_M)
    return float(lat_sw), float(lon_sw), float(lat_ne), float(lon_ne)


def _fetch_one_tile(args: tuple[int, int, int]) -> tuple[int, int, bytes | None]:
    zoom, ty, tx = args
    cache = config.TILES_DIR / f"{zoom}_{ty}_{tx}.jpg"
    if cache.exists():
        return ty, tx, cache.read_bytes()
    for _ in range(3):
        try:
            resp = requests.get(ESRI_URL.format(z=zoom, y=ty, x=tx), headers=HEADERS, timeout=10)
            resp.raise_for_status()
            cache.write_bytes(resp.content)
            return ty, tx, resp.content
        except Exception:
            continue
    return ty, tx, None


def fetch_esri_basemap(zoom: int = config.BASEMAP_ZOOM) -> bool:
    """Download/cache Esri z19 tiles and resample onto the 1200x1200 UTM scene grid."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.TILES_DIR.mkdir(parents=True, exist_ok=True)
    lat_s, lon_w, lat_n, lon_e = _scene_geo_bounds()

    x0_f, y1_f = _latlon_to_tile_xy(lat_s, lon_w, zoom)
    x1_f, y0_f = _latlon_to_tile_xy(lat_n, lon_e, zoom)
    tx_min, tx_max = int(math.floor(x0_f)), int(math.floor(x1_f))
    ty_min, ty_max = int(math.floor(y0_f)), int(math.floor(y1_f))

    nx, ny = tx_max - tx_min + 1, ty_max - ty_min + 1
    coords = [(zoom, ty, tx) for ty in range(ty_min, ty_max + 1) for tx in range(tx_min, tx_max + 1)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_fetch_one_tile, coords))

    stitched = np.zeros((ny * 256, nx * 256, 3), dtype=np.uint8)
    for ty, tx, raw in results:
        if raw is None:
            print(f"[WARN] Tile {zoom}/{ty}/{tx} fetch failed; offline fallback.")
            return config.BASEMAP_PATH.exists()
        tile_rgb = np.array(Image.open(BytesIO(raw)).convert("RGB"))
        r0, c0 = (ty - ty_min) * 256, (tx - tx_min) * 256
        stitched[r0 : r0 + 256, c0 : c0 + 256] = cv2.cvtColor(tile_rgb, cv2.COLOR_RGB2BGR)

    # Resample stitched Web Mercator tiles onto exact 1200x1200 EPSG:32644 metric grid
    gx = (np.arange(config.SCENE_W_PX) + 0.5) * config.M_PER_PX
    gy = config.SCENE_H_M - (np.arange(config.SCENE_H_PX) + 0.5) * config.M_PER_PX
    mx, my = np.meshgrid(gx, gy)
    glat, glon = config.local_m_to_latlon(mx, my)
    n_z = 2**zoom
    map_x = ((glon + 180.0) / 360.0 * n_z - tx_min) * 256.0
    lat_rad = np.radians(glat)
    map_y = ((1.0 - np.arcsinh(np.tan(lat_rad)) / math.pi) / 2.0 * n_z - ty_min) * 256.0

    basemap = cv2.remap(stitched, map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_LINEAR)
    cv2.imwrite(str(config.BASEMAP_PATH), basemap)
    meta = {
        "lat_min": lat_s, "lon_min": lon_w, "lat_max": lat_n, "lon_max": lon_e,
        "zoom": zoom, "tiles": nx * ny, "source": "Esri World Imagery",
    }
    config.BASEMAP_META_PATH.write_text(json.dumps(meta, indent=2))
    print(f"Saved {config.BASEMAP_PATH} from {nx * ny} Esri z{zoom} tiles")
    return True


def fetch_osm_buildings() -> bool:
    """Fetch OSM building footprints via Overpass API and save data/buildings.geojson."""
    if config.BUILDINGS_GEOJSON_PATH.exists():
        print(f"Using cached {config.BUILDINGS_GEOJSON_PATH}")
        return True

    lat_s, lon_w, lat_n, lon_e = _scene_geo_bounds()
    query = (
        f"[out:json][timeout:25];"
        f"(way[\"building\"]({lat_s},{lon_w},{lat_n},{lon_e}););"
        f"out body;>;out skel qt;"
    )
    data = None
    for url in OVERPASS_URLS:
        try:
            resp = requests.post(url, data={"data": query}, headers=HEADERS, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            break
        except Exception as exc:
            print(f"[WARN] Overpass {url} failed: {exc}")
    if data is None:
        print("[WARN] Overpass offline; skipping OSM building fetch.")
        return False

    nodes = {el["id"]: (el["lon"], el["lat"]) for el in data.get("elements", []) if el["type"] == "node"}
    features = []
    for el in data.get("elements", []):
        if el["type"] != "way" or "nodes" not in el:
            continue
        coords = [nodes[nid] for nid in el["nodes"] if nid in nodes]
        if len(coords) < 4:
            continue
        poly = Polygon(coords)
        if not poly.is_valid or poly.area <= 0:
            continue
        features.append({
            "type": "Feature",
            "geometry": mapping(poly),
            "properties": {"osm_id": el["id"], "building": el.get("tags", {}).get("building", "yes")},
        })

    fc = {"type": "FeatureCollection", "features": features}
    config.BUILDINGS_GEOJSON_PATH.write_text(json.dumps(fc, indent=2))
    print(f"Saved {len(features)} OSM buildings -> {config.BUILDINGS_GEOJSON_PATH}")
    return True


def main() -> None:
    fetch_esri_basemap()
    fetch_osm_buildings()


if __name__ == "__main__":
    main()
