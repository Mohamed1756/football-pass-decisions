"""Unit tests for broadcast frame decoding (hand-built probe tables)."""

import shutil

import pytest

from src.io.broadcast_frames import needs_deinterlace, parse_pts_table

NEEDS_FFMPEG = shutil.which("ffmpeg") is None


def _frames(*times):
    return [{"pts_time": str(t)} for t in times]


def test_parse_vfr_passthrough():
    assert parse_pts_table(_frames(0.0, 0.033, 0.083, 0.1)) == [0.0, 0.033, 0.083, 0.1]


def test_parse_missing_time_raises():
    with pytest.raises(ValueError):
        parse_pts_table([{"pict_type": "I"}, {"pts_time": "0.04"}])


def test_parse_duplicates_kept_not_filled():
    assert parse_pts_table(_frames(0.0, 0.0, 0.04)) == [0.0, 0.0, 0.04]


def test_needs_deinterlace_flags_fields():
    assert needs_deinterlace("progressive") is False
    assert needs_deinterlace("unknown") is False
    for order in ("tt", "bb", "tb", "bt"):
        assert needs_deinterlace(order) is True


@pytest.mark.skipif(NEEDS_FFMPEG, reason="ffmpeg binary required")
def test_decode_roundtrip_on_generated_clip(tmp_path):
    import subprocess

    from src.io.broadcast_frames import decode_frames

    clip = str(tmp_path / "t.mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1:size=64x64:rate=10",
            "-pix_fmt",
            "yuv420p",
            clip,
        ],
        check=True,
    )
    got = list(decode_frames(clip))
    assert len(got) == 10
    assert [round(t, 3) for _, t, _ in got] == [round(k / 10, 3) for k in range(10)]
    assert all(len(b) == 64 * 64 * 3 for _, _, b in got)


def test_video_filter_policy():
    from src.io.broadcast_frames import video_filter

    assert video_filter("progressive", False) == []
    assert video_filter("unknown", True) == []
    assert video_filter("tt", True) == ["yadif"]
    with pytest.raises(ValueError):
        video_filter("tt", False)
