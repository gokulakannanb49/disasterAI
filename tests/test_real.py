"""Unit tests for real drone footage mode (SRT parsing and empty-folder skips)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from georef.project_real import parse_dji_srt
from perception.detect_real import main as detect_real_main


def test_parse_dji_srt(tmp_path):
    srt = tmp_path / "sample.SRT"
    srt.write_text(
        "1\n00:00:00,000 --> 00:00:00,100\n"
        "[latitude: 13.0840] [longitude: 80.2720] [rel_alt: 75.5 abs_alt: 85.0]\n\n"
        "2\n00:00:00,100 --> 00:00:00,200\n"
        "[latitude: 13.0841] [longitude: 80.2721] [rel_alt: 76.0 abs_alt: 85.5]\n"
    )
    parsed = parse_dji_srt(srt)
    assert len(parsed) == 2
    assert parsed[0] == (13.084, 80.272, 75.5)
    assert parsed[1] == (13.0841, 80.2721, 76.0)


def test_detect_real_skips_when_empty(monkeypatch, tmp_path):
    import config

    monkeypatch.setattr(config, "REAL_CLIPS_DIR", tmp_path)
    detect_real_main()
