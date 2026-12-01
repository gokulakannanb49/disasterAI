# AEGIS — Disaster Assessment & Response

Lightweight prototype combining real Esri World Imagery + OpenStreetMap building footprints with a simulated flood scenario, simulated UAV flight, simulated oracle detection + real Ultralytics YOLO11n inference, ray-casting georeferencing, and a Streamlit command center.

> **Honesty & Validation Note:** All simulated-mode UAV telemetry (`telemetry_true.csv`, `telemetry_noisy.csv`), flood overlay, planted people/vehicles, and oracle detections (`perception/detect.py`) are **SIMULATED**. Georeferencing accuracy metrics are **validated in simulation only**. Real-clip detections use Ultralytics `yolo11n.pt` + ByteTrack (`perception/detect_real.py`) and georeference using `config/real_flight.json` or DJI `.SRT` marked **`ASSUMED TELEMETRY, not validated`**.

## How to Run

```bash
./run.sh                 # Runs fetch_basemap -> make_scene -> make_flight -> detect -> georef -> evaluate -> real mode -> dashboard (:8501)
.venv/bin/pytest -v      # Runs simulation, georeferencing, and real-mode unit tests
```

## Project Structure

- `config.py` & `config/real_flight.json` — Origin (`13.0827, 80.2707`), scene/camera parameters, noise sigmas, paths, `pyproj` (`EPSG:32644`) transforms, and default real-clip flight config.
- `sim/fetch_basemap.py` — Downloads/caches z19 Esri World Imagery tiles (`data/tiles/`, `data/basemap.png`) and OSM buildings (`data/buildings.geojson`) with offline fallback.
- `sim/make_scene.py` — Overlays soft-edged simulated flood water on the satellite basemap, retains OSM building footprints, and plants 10 people and 6 vehicles with drop shadows.
- `sim/make_flight.py` — Simulates a 40 s lawnmower flight at 100 m AGL (`640x480`, 10 fps, 70 deg FOV) with subtle camera shake/blur, H.264 `outputs/sim_video.mp4`, telemetry CSVs, and `outputs/gt_boxes.csv`.
- `perception/detect.py` — Simulated oracle detector + IoU tracker (`outputs/detections_pixel.csv`, `outputs/annotated_video.mp4`).
- `perception/detect_real.py` — Real-clip detector (`yolo11n.pt`, ByteTrack, 2x2 sliced inference for large frames, MPS/CPU) writing to `outputs/real/`.
- `georef/project.py` & `georef/project_real.py` — Ray-casting ENU ground-plane projection for simulated and real clips.
- `georef/evaluate.py` & `georef/diagnose.py` — Accuracy metrics (`outputs/metrics.json`) and error-vector diagnostics.
- `dashboard/` (`app.py`, `ui.py`, `components.py`, `charts.py`) — 5-tab dark glassmorphism AEGIS command center.

## Real Drone Flood Footage (Free / Royalty-Free Sources)

To test `perception/detect_real.py` and `georef/project_real.py` with real aerial footage:
1. Download royalty-free flood or aerial street drone clips from:
   - **Pexels** (`pexels.com/search/videos/flood%20drone/`) — Pexels License (free for personal/commercial use; verify individual clip terms).
   - **Pixabay** (`pixabay.com/videos/search/flood%20aerial/`) — Pixabay Content License (check attribution/restriction notes).
   - **YouTube Creative Commons** (filter search by *Creative Commons* — CC BY 3.0/4.0; credit the creator as required).
2. Check each clip's license and cite its source before redistribution.
3. Drop the video file (`.mp4`, `.mov`, `.avi`, `.mkv`, plus optional matching `.SRT` telemetry file) into `data/real_clips/` and run `./run.sh` (or `python -m perception.detect_real && python -m georef.project_real`).
4. Update `config/real_flight.json` (`lat`, `lon`, `altitude_agl`, `heading_deg`, `gimbal_pitch_deg`, `hfov_deg`, `speed_mps`) if no `.SRT` file is present.

## Attribution

- **Satellite Imagery:** Esri, Maxar, Earthstar Geographics.
- **Building Footprints:** OpenStreetMap contributors (via Overpass API).
