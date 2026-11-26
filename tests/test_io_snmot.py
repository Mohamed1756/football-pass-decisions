"""Unit tests for the SNMOT tracking loader (hand-built MOT rows)."""

from src.io.snmot import histories, read_detections, read_ground_truth, read_seqinfo


def test_seqinfo_parses_rate_and_size(tmp_path):
    p = tmp_path / "seqinfo.ini"
    p.write_text(
        "[Sequence]\nname=SNMOT-116\nimDir=img1\nframeRate=25\nseqLength=750\n"
        "imWidth=1920\nimHeight=1080\nimExt=.jpg\n"
    )
    s = read_seqinfo(str(p))
    assert (s.frame_rate_hz, s.width_px, s.height_px, s.seq_length) == (
        25.0,
        1920,
        1080,
        750,
    )


def test_ground_truth_keeps_ids_and_centers(tmp_path):
    p = tmp_path / "gt.txt"
    p.write_text("1,1,136,520,51,135,1,-1,-1,-1\n2,1,138,521,50,134,1,-1,-1,-1\n")
    rows = read_ground_truth(str(p))
    assert [(r.frame, r.track_id, r.cx_px, r.cy_px) for r in rows] == [
        (1, 1, 161.5, 587.5),
        (2, 1, 163.0, 588.0),
    ]


def test_detections_drop_ids_but_keep_boxes(tmp_path):
    p = tmp_path / "det.txt"
    p.write_text("1,-1,478,565,51,140,1,-1,-1,-1\n")
    (r,) = read_detections(str(p))
    assert r.track_id is None
    assert (r.cx_px, r.cy_px) == (503.5, 635.0)


def test_histories_orders_centers_by_time():
    from src.io.snmot import SNMOTBox

    rows = [
        SNMOTBox(2, 1, 163.0, 588.0, 1.0),
        SNMOTBox(1, 1, 161.5, 587.5, 1.0),
        SNMOTBox(1, None, 0.0, 0.0, 0.5),
    ]
    h = histories(rows, 25.0)
    assert list(h) == [1]
    assert h[1] == [(0.0, 161.5, 587.5), (0.04, 163.0, 588.0)]


def test_malformed_rows_raise():
    import pytest

    with pytest.raises(ValueError):
        histories([], 0.0)
