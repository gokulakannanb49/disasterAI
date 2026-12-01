"""AEGIS | Disaster Assessment & Response Streamlit command center."""

import json
import os
import subprocess
import sys
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from dashboard.charts import CLASS_COLORS, render_detections, render_georeferencing
from dashboard.components import render_mission_control
from dashboard.ui import detect_device, inject_theme, kpi_card, render_header


def render_real_footage() -> None:
    st.warning("ASSUMED TELEMETRY, accuracy not validated — real clip georeferencing uses assumed flight config or DJI SRT without ground truth.")
    if not config.REAL_OUTPUT_DIR.exists():
        st.info("No real clips processed yet. Drop clips into `data/real_clips/` and run `python -m perception.detect_real` and `python -m georef.project_real`.")
        return
    clips = sorted(p.stem.replace("_annotated", "") for p in config.REAL_OUTPUT_DIR.glob("*_annotated.mp4"))
    if not clips:
        st.info("No real clips processed yet. Drop royalty-free flood drone clips into `data/real_clips/` and re-run the pipeline.")
        return

    stem = st.selectbox("Select clip", clips)
    ann_mp4 = config.REAL_OUTPUT_DIR / f"{stem}_annotated.mp4"
    det_csv = config.REAL_OUTPUT_DIR / f"{stem}_detections.csv"
    perf_json = config.REAL_OUTPUT_DIR / f"{stem}_perf.json"
    geo_json = config.REAL_OUTPUT_DIR / f"{stem}_georef.geojson"

    c1, c2 = st.columns([3, 2])
    with c1:
        if ann_mp4.exists():
            st.video(str(ann_mp4))
    with c2:
        if perf_json.exists():
            perf = json.loads(perf_json.read_text())
            k1, k2 = st.columns(2)
            kpi_card(k1, "YOLO Throughput", f"{perf.get('fps', 0):.1f} FPS", "#22d3ee")
            kpi_card(k2, "Mean Latency", f"{perf.get('mean_latency_ms', 0):.1f} ms", "#f59e0b")
        if det_csv.exists():
            df = pd.read_csv(det_csv)
            st.subheader("Per-Class Detections")
            st.dataframe(df["class"].value_counts().rename_axis("class").reset_index(name="detections"), width="stretch", hide_index=True)

    if geo_json.exists():
        fc = json.loads(geo_json.read_text())
        feats = fc.get("features", [])
        if feats:
            lat0, lon0 = feats[0]["geometry"]["coordinates"][1], feats[0]["geometry"]["coordinates"][0]
            rmap = folium.Map(location=[lat0, lon0], zoom_start=17, tiles="Esri.WorldImagery")
            folium.TileLayer("OpenStreetMap").add_to(rmap)
            folium.LayerControl().add_to(rmap)
            for ft in feats:
                lon, lat = ft["geometry"]["coordinates"]
                pr = ft["properties"]
                folium.CircleMarker(
                    [lat, lon], radius=6, color=CLASS_COLORS.get(pr["class"], "#22d3ee"),
                    fill=True, fill_opacity=0.85, popup=f"Track #{pr['track_id']} | {pr['class']} ({pr['telemetry_source']})",
                ).add_to(rmap)
            st_folium(rmap, height=420, width=None, returned_objects=[])


def render_system() -> None:
    st.subheader("AEGIS Pipeline Architecture")
    st.code(
        "sim/fetch_basemap.py (Esri z19 + OSM Overpass)\n"
        "  -> sim/make_scene.py (basemap + SIMULATED flood + planted people/vehicles)\n"
        "  -> sim/make_flight.py (40s lawnmower flight + shake/blur + true/noisy telemetry)\n"
        "  -> perception/detect.py (SIMULATED oracle + IoU tracker)\n"
        "  -> georef/project.py -> georef/evaluate.py -> dashboard/app.py\n\n"
        "data/real_clips/* -> perception/detect_real.py (YOLO11n + ByteTrack) -> georef/project_real.py",
        language="text",
    )

    st.subheader("Honesty & Validation Notes")
    st.markdown(
        "- **Simulated Telemetry:** GNSS (2 m), altitude (2 m), and attitude (0.5 deg) noise are synthetically generated.\n"
        "- **Simulated Hazard & Targets:** Flood water polygon, people, and vehicles are synthetically overlaid onto real Esri imagery and OSM building footprints.\n"
        "- **Dual Detectors:** Simulation uses a seeded oracle detector (`perception/detect.py`); real footage uses Ultralytics `yolo11n.pt` + ByteTrack (`perception/detect_real.py`).\n"
        "- **Validation Scope:** Georeferencing accuracy metrics are **validated in simulation only**; real clips report `ASSUMED TELEMETRY, not validated`."
    )

    st.subheader("Workspace Output Files")
    files = sorted([p for p in config.OUTPUT_DIR.rglob("*") if p.is_file()])
    rows = [{"file": str(p.relative_to(config.BASE_DIR)), "size_kb": round(p.stat().st_size / 1024.0, 1)} for p in files]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(page_title="AEGIS | Disaster Assessment & Response", page_icon="🛰️", layout="wide")
    inject_theme()
    render_header(detect_device())

    with st.sidebar:
        st.markdown("### Command Center Controls")
        if st.button("Re-run pipeline", use_container_width=True):
            with st.spinner("Running full AEGIS pipeline..."):
                env = {**os.environ, "AEGIS_PIPELINE_ONLY": "1"}
                res = subprocess.run(["bash", str(config.BASE_DIR / "run.sh")], env=env, capture_output=True, text=True)
                if res.returncode == 0:
                    st.success("Pipeline completed.")
                    st.rerun()
                else:
                    st.error(res.stderr[-800:] if res.stderr else "Pipeline failed.")

    t1, t2, t3, t4, t5 = st.tabs(["Mission Control", "Detections", "Georeferencing", "Real Footage", "System"])
    with t1:
        render_mission_control()
    with t2:
        render_detections()
    with t3:
        render_georeferencing()
    with t4:
        render_real_footage()
    with t5:
        render_system()


if __name__ == "__main__":
    main()
