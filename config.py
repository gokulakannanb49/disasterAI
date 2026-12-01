"""Central configuration and coordinate utilities for AEGIS."""

from pathlib import Path
from pyproj import Transformer

SEED = 42

# Geographic origin (Chennai) and CRS
ORIGIN_LAT = 13.0827
ORIGIN_LON = 80.2707
CRS_WGS84 = "EPSG:4326"
CRS_UTM = "EPSG:32644"

# Scene geometry: 1200x1200 px at 0.5 m/px = 600 m x 600 m
SCENE_W_PX = 1200
SCENE_H_PX = 1200
M_PER_PX = 0.5
SCENE_W_M = SCENE_W_PX * M_PER_PX
SCENE_H_M = SCENE_H_PX * M_PER_PX
BASEMAP_ZOOM = 19

# Scene object counts (planted people/vehicles; buildings from OSM or fallback)
NUM_BUILDINGS = 40
NUM_PEOPLE = 10
NUM_VEHICLES = 6

# UAV camera and flight parameters
FRAME_W = 640
FRAME_H = 480
FOV_DEG = 70.0
ALT_AGL_M = 100.0
FPS = 10
FLIGHT_DURATION_S = 40.0
NUM_FRAMES = int(FPS * FLIGHT_DURATION_S)

# Simulated sensor noise sigmas
GNSS_SIGMA_M = 2.0
ALT_SIGMA_M = 2.0
ATTITUDE_SIGMA_DEG = 0.5

# Workspace paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TILES_DIR = DATA_DIR / "tiles"
BASEMAP_PATH = DATA_DIR / "basemap.png"
BASEMAP_META_PATH = DATA_DIR / "basemap_meta.json"
BUILDINGS_GEOJSON_PATH = DATA_DIR / "buildings.geojson"
REAL_CLIPS_DIR = DATA_DIR / "real_clips"
REAL_FLIGHT_CONFIG_PATH = BASE_DIR / "config" / "real_flight.json"

OUTPUT_DIR = BASE_DIR / "outputs"
DEBUG_DIR = OUTPUT_DIR / "debug"
REAL_OUTPUT_DIR = OUTPUT_DIR / "real"
SCENE_PATH = OUTPUT_DIR / "scene.png"
SCENE_OBJECTS_META_PATH = OUTPUT_DIR / "scene_objects.json"
GROUND_TRUTH_PATH = OUTPUT_DIR / "ground_truth.csv"
VIDEO_PATH = OUTPUT_DIR / "sim_video.mp4"
TELEMETRY_TRUE_PATH = OUTPUT_DIR / "telemetry_true.csv"
TELEMETRY_NOISY_PATH = OUTPUT_DIR / "telemetry_noisy.csv"
GT_BOXES_PATH = OUTPUT_DIR / "gt_boxes.csv"
DETECTIONS_PIXEL_PATH = OUTPUT_DIR / "detections_pixel.csv"
ANNOTATED_VIDEO_PATH = OUTPUT_DIR / "annotated_video.mp4"
DETECTIONS_GEOREF_CSV = OUTPUT_DIR / "detections_georef.csv"
DETECTIONS_GEOREF_GEOJSON = OUTPUT_DIR / "detections_georef.geojson"
METRICS_PATH = OUTPUT_DIR / "metrics.json"
DIAG_PLOT_PATH = DEBUG_DIR / "error_vectors.png"

_TO_UTM = Transformer.from_crs(CRS_WGS84, CRS_UTM, always_xy=True)
_TO_WGS = Transformer.from_crs(CRS_UTM, CRS_WGS84, always_xy=True)
ORIGIN_E, ORIGIN_N = _TO_UTM.transform(ORIGIN_LON, ORIGIN_LAT)


def local_m_to_latlon(x_m, y_m):
    """Convert local East/North meters (relative to origin) to (lat, lon)."""
    lon, lat = _TO_WGS.transform(ORIGIN_E + x_m, ORIGIN_N + y_m)
    return lat, lon


def latlon_to_local_m(lat, lon):
    """Convert (lat, lon) to local East/North meters relative to origin."""
    easting, northing = _TO_UTM.transform(lon, lat)
    return easting - ORIGIN_E, northing - ORIGIN_N


def local_m_to_px(x_m: float, y_m: float) -> tuple[float, float]:
    """Convert local metric coordinates (East, North) to image (px, py)."""
    return x_m / M_PER_PX, SCENE_H_PX - (y_m / M_PER_PX)


def latlon_to_utm(lat, lon):
    """Convert (lat, lon) to UTM (Easting, Northing) in meters (EPSG:32644)."""
    return _TO_UTM.transform(lon, lat)


def utm_to_latlon(easting, northing):
    """Convert UTM (Easting, Northing) in meters to (lat, lon)."""
    lon, lat = _TO_WGS.transform(easting, northing)
    return lat, lon
