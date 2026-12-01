"""Mission Control HTML component: synchronized video + Leaflet/Canvas map."""

import base64
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import config
from dashboard.ui import missing_card
from georef.project import project_pixel_to_latlon


def _build_mission_payload() -> dict:
    tel = pd.read_csv(config.TELEMETRY_NOISY_PATH).sort_values("frame_idx")
    det = pd.read_csv(config.DETECTIONS_PIXEL_PATH)
    corners = [(0.0, 0.0), (float(config.FRAME_W), 0.0), (float(config.FRAME_W), float(config.FRAME_H)), (0.0, float(config.FRAME_H))]

    frames, footprints = [], []
    tel_map = {}
    for row in tel.to_dict("records"):
        fidx = int(row["frame_idx"])
        tel_map[fidx] = row
        frames.append([float(row["lat"]), float(row["lon"]), float(row["alt_agl"]), float(row["yaw"]), float(row["timestamp"])])
        fp = []
        for u, v in corners:
            glat, glon = project_pixel_to_latlon(u, v, row["lat"], row["lon"], row["alt_agl"], row["yaw"], row["pitch"], row["roll"])
            fp.append([round(glat, 6), round(glon, 6)])
        footprints.append(fp)

    dets_by_frame: dict[str, list] = {}
    for d in det.to_dict("records"):
        fidx = int(d["frame_idx"])
        row = tel_map.get(fidx)
        if row is None:
            continue
        glat, glon = project_pixel_to_latlon(
            0.5 * (d["x1"] + d["x2"]), 0.5 * (d["y1"] + d["y2"]),
            row["lat"], row["lon"], row["alt_agl"], row["yaw"], row["pitch"], row["roll"],
        )
        dets_by_frame.setdefault(str(fidx), []).append([round(glat, 6), round(glon, 6), int(d["track_id"]), d["class"]])

    return {"fps": config.FPS, "frames": frames, "footprints": footprints, "dets": dets_by_frame}


def render_mission_control() -> None:
    if missing_card(config.ANNOTATED_VIDEO_PATH, "python -m perception.detect") or missing_card(config.TELEMETRY_NOISY_PATH, "python -m sim.make_flight"):
        return

    b64 = base64.b64encode(config.ANNOTATED_VIDEO_PATH.read_bytes()).decode("ascii")
    payload = json.dumps(_build_mission_payload())
    html = f"""
    <!doctype html><html><head>
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    <style>
      body {{ margin:0; font-family:Inter,system-ui,sans-serif; color:#e2e8f0; background:transparent; }}
      .mc-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; height:520px; }}
      .pane {{ position:relative; background:rgba(15,23,42,0.75); border:1px solid rgba(148,163,184,0.22); border-radius:14px; overflow:hidden; }}
      video {{ width:100%; height:100%; object-fit:contain; background:#020617; }}
      #map, #fallback {{ width:100%; height:100%; }}
      #fallback {{ display:none; background:#070d1d; }}
      .hud {{
        position:absolute; left:10px; right:10px; bottom:10px; z-index:999;
        display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px;
        padding:8px 12px; border-radius:10px; font-size:12px;
        background:rgba(6,11,25,0.82); backdrop-filter:blur(8px); border:1px solid rgba(34,211,238,0.35);
      }}
      .hud b {{ color:#22d3ee; }}
    </style></head><body>
    <div class="mc-grid">
      <div class="pane"><video id="vid" controls muted playsinline src="data:video/mp4;base64,{b64}"></video></div>
      <div class="pane">
        <div id="map"></div><canvas id="fallback"></canvas>
        <div class="hud" id="hud">Time: <b>0.0s</b> | Lat: <b>--</b> | Lon: <b>--</b> | Alt: <b>--</b> | Objects: <b>0</b></div>
      </div>
    </div>
    <script>
      const D = {payload};
      const clsCol = {{ building:'#22d3ee', person:'#f59e0b', vehicle:'#ef4444' }};
      let useCanvas = (typeof L === 'undefined');
      let map, trail, fpPoly, uavM, detLayer;
      const vid = document.getElementById('vid'), hud = document.getElementById('hud');
      const mapEl = document.getElementById('map'), fbEl = document.getElementById('fallback');

      function switchToCanvas() {{
        useCanvas = true; mapEl.style.display = 'none'; fbEl.style.display = 'block'; drawCanvas(curIdx());
      }}
      if (!useCanvas) {{
        try {{
          map = L.map('map').setView([D.frames[0][0], D.frames[0][1]], 17);
          const esri = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}', {{ attribution:'Esri' }}).addTo(map);
          const osm = L.tileLayer('https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{ attribution:'OSM' }});
          L.control.layers({{ 'Esri Satellite': esri, 'OpenStreetMap': osm }}).addTo(map);
          esri.on('tileerror', switchToCanvas);
          trail = L.polyline([], {{ color:'#22d3ee', weight:2.5, opacity:0.85 }}).addTo(map);
          fpPoly = L.polygon([], {{ color:'#f59e0b', weight:1.5, fillColor:'#f59e0b', fillOpacity:0.15 }}).addTo(map);
          detLayer = L.layerGroup().addTo(map);
          uavM = L.marker([D.frames[0][0], D.frames[0][1]]).addTo(map);
        }} catch(e) {{ switchToCanvas(); }}
      }} else {{ switchToCanvas(); }}

      function curIdx() {{ return Math.max(0, Math.min(D.frames.length - 1, Math.floor((vid.currentTime || 0) * D.fps))); }}
      function drawCanvas(idx) {{
        const c = fbEl; c.width = c.clientWidth || 520; c.height = c.clientHeight || 520;
        const ctx = c.getContext('2d'); ctx.fillStyle = '#070d1d'; ctx.fillRect(0, 0, c.width, c.height);
        const lats = D.frames.map(f => f[0]), lons = D.frames.map(f => f[1]);
        const minLa = Math.min(...lats) - 0.0008, maxLa = Math.max(...lats) + 0.0008;
        const minLo = Math.min(...lons) - 0.0008, maxLo = Math.max(...lons) + 0.0008;
        const toXY = (la, lo) => [((lo - minLo) / (maxLo - minLo)) * c.width, (1 - (la - minLa) / (maxLa - minLa)) * c.height];
        ctx.strokeStyle = 'rgba(148,163,184,0.12)'; ctx.lineWidth = 1;
        for (let g = 1; g < 8; g++) {{ ctx.beginPath(); ctx.moveTo(g*c.width/8, 0); ctx.lineTo(g*c.width/8, c.height); ctx.stroke(); ctx.beginPath(); ctx.moveTo(0, g*c.height/8); ctx.lineTo(c.width, g*c.height/8); ctx.stroke(); }}
        ctx.strokeStyle = '#22d3ee'; ctx.lineWidth = 2; ctx.beginPath();
        for (let i = 0; i <= idx; i++) {{ const [x, y] = toXY(D.frames[i][0], D.frames[i][1]); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }}
        ctx.stroke();
        ctx.strokeStyle = '#f59e0b'; ctx.fillStyle = 'rgba(245,158,11,0.16)'; ctx.beginPath();
        D.footprints[idx].forEach((p, k) => {{ const [x, y] = toXY(p[0], p[1]); k ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }});
        ctx.closePath(); ctx.fill(); ctx.stroke();
        (D.dets[String(idx)] || []).forEach(d => {{ const [x, y] = toXY(d[0], d[1]); ctx.fillStyle = clsCol[d[3]] || '#fff'; ctx.beginPath(); ctx.arc(x, y, 4.5, 0, 6.28); ctx.fill(); }});
        const [ux, uy] = toXY(D.frames[idx][0], D.frames[idx][1]);
        ctx.save(); ctx.translate(ux, uy); ctx.rotate(D.frames[idx][3] * Math.PI / 180);
        ctx.fillStyle = '#22c55e'; ctx.beginPath(); ctx.moveTo(0, -10); ctx.lineTo(7, 8); ctx.lineTo(0, 4); ctx.lineTo(-7, 8); ctx.closePath(); ctx.fill(); ctx.restore();
      }}

      function update() {{
        const idx = curIdx(), f = D.frames[idx], dets = D.dets[String(idx)] || [];
        hud.innerHTML = `Time: <b>${{f[4].toFixed(1)}}s</b> | Lat: <b>${{f[0].toFixed(5)}}</b> | Lon: <b>${{f[1].toFixed(5)}}</b> | Alt: <b>${{f[2].toFixed(1)}}m</b> | Objects: <b>${{dets.length}}</b>`;
        if (useCanvas) {{ drawCanvas(idx); return; }}
        const icon = L.divIcon({{ className:'', iconSize:[24,24], iconAnchor:[12,12], html:`<svg width="24" height="24" style="transform:rotate(${{f[3]}}deg)"><polygon points="12,2 20,20 12,15 4,20" fill="#22c55e" stroke="#060b19" stroke-width="1.5"/></svg>` }});
        uavM.setLatLng([f[0], f[1]]).setIcon(icon);
        trail.setLatLngs(D.frames.slice(0, idx + 1).map(p => [p[0], p[1]]));
        fpPoly.setLatLngs(D.footprints[idx]);
        detLayer.clearLayers();
        dets.forEach(d => L.circleMarker([d[0], d[1]], {{ radius:5, color:clsCol[d[3]]||'#fff', fillOpacity:0.9 }}).bindTooltip(`${{d[3]}} #${{d[2]}}`).addTo(detLayer));
      }}
      vid.addEventListener('timeupdate', update);
      vid.addEventListener('seeked', update);
      vid.addEventListener('loadeddata', update);
      update();
    </script></body></html>
    """
    components.html(html, height=540)
