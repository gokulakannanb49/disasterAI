"""AEGIS styling, header, status chips, and friendly missing-file cards."""

from pathlib import Path
import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; color: #e2e8f0; }
.stApp { background: linear-gradient(135deg, #060b19 0%, #0d172c 55%, #111e38 100%); }
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; }
.aegis-card {
  background: rgba(15, 23, 42, 0.68);
  backdrop-filter: blur(12px);
  border: 1px solid rgba(148, 163, 184, 0.18);
  border-radius: 14px;
  padding: 16px 20px;
  transition: transform 0.2s ease, border-color 0.2s ease;
}
.aegis-card:hover { transform: translateY(-2px); border-color: rgba(34, 211, 238, 0.5); }
.aegis-kpi-val { font-size: 1.75rem; font-weight: 700; color: #f8fafc; margin-top: 4px; }
.aegis-kpi-lbl { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em; color: #94a3b8; }
.aegis-header {
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
  gap: 12px; padding: 14px 20px; margin-bottom: 14px;
  background: rgba(15, 23, 42, 0.75); backdrop-filter: blur(14px);
  border: 1px solid rgba(34, 211, 238, 0.25); border-radius: 16px;
}
.aegis-title { font-size: 1.55rem; font-weight: 700; color: #22d3ee; letter-spacing: 0.06em; }
.aegis-tag { font-size: 0.88rem; color: #cbd5e1; margin-top: 2px; }
.aegis-chips { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.chip {
  padding: 5px 11px; border-radius: 999px; font-size: 0.76rem; font-weight: 600;
  border: 1px solid rgba(148, 163, 184, 0.25); background: rgba(30, 41, 59, 0.85); color: #e2e8f0;
}
.chip-sim { border-color: rgba(245, 158, 11, 0.55); color: #fbbf24; display: inline-flex; align-items: center; gap: 7px; }
.pulse-dot {
  width: 8px; height: 8px; border-radius: 50%; background: #f59e0b;
  box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.7); animation: pulse 1.6s infinite;
}
@keyframes pulse {
  0% { box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.7); }
  70% { box-shadow: 0 0 0 8px rgba(245, 158, 11, 0); }
  100% { box-shadow: 0 0 0 0 rgba(245, 158, 11, 0); }
}
.aegis-attr { font-size: 0.74rem; color: #94a3b8; margin: -6px 0 12px 4px; }
</style>
"""


def inject_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def detect_device() -> str:
    try:
        import torch
        return "MPS" if torch.backends.mps.is_available() else "CPU"
    except Exception:
        return "CPU"


def render_header(device: str) -> None:
    st.markdown(
        f"""
        <div class="aegis-header">
          <div>
            <div class="aegis-title">AEGIS</div>
            <div class="aegis-tag">Agentic AI-powered disaster assessment and response</div>
          </div>
          <div class="aegis-chips">
            <span class="chip chip-sim"><span class="pulse-dot"></span>SIMULATED TELEMETRY</span>
            <span class="chip">Mode: Simulated</span>
            <span class="chip">Detector: Oracle / YOLO11n</span>
            <span class="chip" style="border-color: rgba(34,211,238,0.45); color:#22d3ee;">Device: {device}</span>
          </div>
        </div>
        <div class="aegis-attr">Imagery: Esri, Maxar, Earthstar Geographics. Buildings: OpenStreetMap contributors.</div>
        """,
        unsafe_allow_html=True,
    )


def kpi_card(col, label: str, value: str, accent: str = "#22d3ee") -> None:
    col.markdown(
        f'<div class="aegis-card"><div class="aegis-kpi-lbl">{label}</div>'
        f'<div class="aegis-kpi-val" style="color:{accent};">{value}</div></div>',
        unsafe_allow_html=True,
    )


def missing_card(path: Path, script_cmd: str) -> bool:
    if path.exists():
        return False
    st.markdown(
        f'<div class="aegis-card" style="border-color:rgba(245,158,11,0.5);">'
        f'<strong>Missing artifact:</strong> <code>{path.name}</code><br>'
        f'Run <code>{script_cmd}</code> (or click <em>Re-run pipeline</em> in the sidebar).'
        f"</div>",
        unsafe_allow_html=True,
    )
    return True
