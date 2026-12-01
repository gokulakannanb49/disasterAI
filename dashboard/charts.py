"""Plotly charts and Folium georeferencing map for Detections and Georeferencing tabs."""

import json

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

import config
from dashboard.ui import kpi_card, missing_card

CLASS_COLORS = {"building": "#22d3ee", "person": "#f59e0b", "vehicle": "#ef4444"}


def _dark_fig(fig: go.Figure, height: int = 310) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(15,23,42,0.55)", plot_bgcolor="rgba(15,23,42,0.35)",
        margin=dict(l=28, r=16, t=38, b=28), height=height, font=dict(family="Inter, sans-serif", color="#e2e8f0"),
    )
    return fig


def render_detections() -> None:
    if missing_card(config.DETECTIONS_PIXEL_PATH, "python -m perception.detect"):
        return
    det = pd.read_csv(config.DETECTIONS_PIXEL_PATH)
    tracks = det.groupby("track_id", as_index=False).agg(class_name=("class", "first"))
    counts = tracks["class_name"].value_counts().to_dict()

    c1, c2, c3, c4 = st.columns(4)
    kpi_card(c1, "People Tracks", str(counts.get("person", 0)), "#f59e0b")
    kpi_card(c2, "Vehicle Tracks", str(counts.get("vehicle", 0)), "#ef4444")
    kpi_card(c3, "Building Tracks", str(counts.get("building", 0)), "#22d3ee")
    kpi_card(c4, "Total Tracks", str(len(tracks)), "#22c55e")

    ch1, ch2 = st.columns(2)
    with ch1:
        df_c = tracks["class_name"].value_counts().reset_index()
        df_c.columns = ["class", "tracks"]
        fig = px.pie(df_c, names="class", values="tracks", hole=0.55, title="Tracks by Class", color="class", color_discrete_map=CLASS_COLORS)
        st.plotly_chart(_dark_fig(fig), width="stretch")
    with ch2:
        det["sec"] = np.floor(det["timestamp"]).astype(int)
        tl = det.groupby(["sec", "class"], as_index=False).size()
        fig2 = px.area(tl, x="sec", y="size", color="class", title="Detections per Second", color_discrete_map=CLASS_COLORS)
        st.plotly_chart(_dark_fig(fig2), width="stretch")

    f1, f2 = st.columns([2, 1])
    cls_sel = f1.multiselect("Filter classes", sorted(det["class"].unique()), default=sorted(det["class"].unique()))
    min_conf = f2.slider("Min confidence", 0.5, 1.0, 0.75, 0.05)
    filt = det[det["class"].isin(cls_sel) & (det["conf"] >= min_conf)]
    st.dataframe(filt, width="stretch", hide_index=True, height=280)


def _track_diagnostics(geo: pd.DataFrame, gt: pd.DataFrame, det: pd.DataFrame) -> pd.DataFrame:
    gt_e, gt_n = config.latlon_to_utm(gt["lat"].to_numpy(), gt["lon"].to_numpy())
    gt_xy, gt_cls, gt_ids = np.column_stack([gt_e, gt_n]), gt["class"].to_numpy(), gt["id"].to_numpy()
    gt_lat, gt_lon = gt["lat"].to_numpy(), gt["lon"].to_numpy()

    det = det.copy()
    det["r_center"] = np.hypot(0.5 * (det["x1"] + det["x2"]) - config.FRAME_W / 2.0, 0.5 * (det["y1"] + det["y2"]) - config.FRAME_H / 2.0)
    r_map = det.groupby("track_id")["r_center"].mean().to_dict()

    tr_e, tr_n = config.latlon_to_utm(geo["lat"].to_numpy(), geo["lon"].to_numpy())
    rows = []
    for i, row in enumerate(geo.to_dict("records")):
        mask = gt_cls == row["class"]
        if not np.any(mask):
            continue
        dx = tr_e[i] - gt_xy[mask, 0]
        dy = tr_n[i] - gt_xy[mask, 1]
        dists = np.hypot(dx, dy)
        j = int(np.argmin(dists))
        rows.append({
            "track_id": int(row["track_id"]), "class": row["class"], "gt_id": str(gt_ids[mask][j]),
            "lat": row["lat"], "lon": row["lon"], "gt_lat": float(gt_lat[mask][j]), "gt_lon": float(gt_lon[mask][j]),
            "dx_east": float(dx[j]), "dy_north": float(dy[j]), "error_m": float(dists[j]),
            "r_center_px": float(r_map.get(int(row["track_id"]), 0.0)),
        })
    return pd.DataFrame(rows)


def render_georeferencing() -> None:
    if missing_card(config.METRICS_PATH, "python -m georef.evaluate") or missing_card(config.DETECTIONS_GEOREF_CSV, "python -m georef.project"):
        return
    m = json.loads(config.METRICS_PATH.read_text())
    noisy, true = m["noisy_telemetry"], m["true_telemetry"]
    geo, gt, det = pd.read_csv(config.DETECTIONS_GEOREF_CSV), pd.read_csv(config.GROUND_TRUTH_PATH), pd.read_csv(config.DETECTIONS_PIXEL_PATH)
    df = _track_diagnostics(geo, gt, det)

    cols = st.columns(6)
    kpi_card(cols[0], "Mean Error", f"{noisy['mean_m']:.2f} m", "#22d3ee")
    kpi_card(cols[1], "Median Error", f"{noisy['median_m']:.2f} m", "#22d3ee")
    kpi_card(cols[2], "P90 Error", f"{noisy['p90_m']:.2f} m", "#f59e0b")
    kpi_card(cols[3], "Max Error", f"{noisy['max_m']:.2f} m", "#ef4444")
    kpi_card(cols[4], "Within 10 m", f"{noisy['pct_within_10m']:.1f}%", "#22c55e")
    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=noisy["mean_m"], title={"text": "Target <= 10 m", "font": {"size": 12}},
        gauge={"axis": {"range": [0, 15]}, "bar": {"color": "#22c55e" if noisy["mean_m"] <= 10 else "#ef4444"}, "threshold": {"line": {"color": "#f59e0b", "width": 3}, "value": 10}},
    ))
    cols[5].plotly_chart(_dark_fig(gauge, height=130), width="stretch")

    fmap = folium.Map(location=[config.ORIGIN_LAT + 0.0027, config.ORIGIN_LON + 0.0027], zoom_start=17, tiles="Esri.WorldImagery")
    folium.TileLayer("OpenStreetMap").add_to(fmap)
    folium.LayerControl().add_to(fmap)
    for r in gt.to_dict("records"):
        folium.CircleMarker([r["lat"], r["lon"]], radius=6, color=CLASS_COLORS.get(r["class"], "#fff"), weight=2, fill=False, popup=f"GT {r['id']}").add_to(fmap)
    for r in df.to_dict("records"):
        ecol = "#22c55e" if r["error_m"] < 2.0 else ("#f59e0b" if r["error_m"] <= 5.0 else "#ef4444")
        folium.PolyLine([[r["lat"], r["lon"]], [r["gt_lat"], r["gt_lon"]]], color=ecol, weight=2, opacity=0.85, tooltip=f"{r['error_m']:.2f} m").add_to(fmap)
        folium.CircleMarker([r["lat"], r["lon"]], radius=4.5, color=CLASS_COLORS.get(r["class"], "#fff"), fill=True, fill_opacity=0.9, popup=f"Track #{r['track_id']} ({r['class']}) | err {r['error_m']:.2f}m").add_to(fmap)
    st_folium(fmap, height=650, width=None, returned_objects=[])

    r1c1, r1c2 = st.columns(2)
    r1c1.plotly_chart(_dark_fig(px.histogram(df, x="error_m", nbins=20, color="class", title="Error Histogram (m)", color_discrete_map=CLASS_COLORS)), width="stretch")
    r1c2.plotly_chart(_dark_fig(px.scatter(df, x="r_center_px", y="error_m", color="class", title="Error vs. Distance from Image Center (px)", color_discrete_map=CLASS_COLORS)), width="stretch")

    r2c1, r2c2 = st.columns(2)
    comp_df = pd.DataFrame([
        {"metric": k, "Noisy": noisy[k], "True": true[k]} for k in ("mean_m", "median_m", "p90_m", "max_m")
    ]).melt("metric", var_name="Telemetry", value_name="Meters")
    r2c1.plotly_chart(_dark_fig(px.bar(comp_df, x="metric", y="Meters", color="Telemetry", barmode="group", title="Noisy vs. True Telemetry (m)")), width="stretch")
    r2c2.plotly_chart(_dark_fig(px.scatter(df, x="dx_east", y="dy_north", color="class", title="Error Vector Scatter (dx_east vs dy_north)", color_discrete_map=CLASS_COLORS)), width="stretch")
