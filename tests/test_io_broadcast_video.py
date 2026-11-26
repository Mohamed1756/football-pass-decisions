"""Unit tests for broadcast freeze selection and actor mapping."""

import pytest

from src.io.broadcast_video import actors_at_freeze, select_freeze, split_sides
from src.video.tracklets import TrackPoint


def _pt(t, x=0.0, y=0.0, err=0.5, suspect=False, interp=False):
    return TrackPoint(t, x, y, err, suspect, interp)


def test_exact_hit_returns_point():
    tracks = {"p1": [[_pt(0.0), _pt(0.1, 1.0), _pt(0.2, 2.0)]]}
    out = select_freeze(tracks, 0.1)
    assert out["p1"].point.x_m == pytest.approx(1.0)
    assert out["p1"].index == 1


def test_freeze_between_grids_picks_nearest():
    tracks = {"p1": [[_pt(0.0), _pt(0.1, 1.0), _pt(0.2, 2.0)]]}
    out = select_freeze(tracks, 0.14)
    assert out["p1"].point.t_s == pytest.approx(0.1)


def test_gap_over_freeze_omits_actor():
    tracks = {"p1": [[_pt(0.0)], [_pt(2.5, 5.0)]]}
    assert select_freeze(tracks, 1.0) == {}


def test_skew_beyond_tolerance_omits_actor():
    tracks = {"p1": [[_pt(0.0), _pt(0.1, 1.0)]]}
    assert select_freeze(tracks, 0.17) == {}


def test_span_edge_within_tolerance_kept():
    tracks = {"p1": [[_pt(0.0), _pt(0.1, 1.0)]]}
    out = select_freeze(tracks, 0.14)
    assert out["p1"].point.t_s == pytest.approx(0.1)


def test_empty_and_missing_ids():
    assert select_freeze({}, 1.0) == {}
    tracks = {"p1": [[_pt(0.0)]]}
    assert select_freeze(tracks, 5.0) == {}


def test_actors_carry_velocity_and_teams():
    tracks = {
        "p1": [[_pt(0.0), _pt(0.1, 1.0), _pt(0.2, 2.0)]],
        "p2": [[_pt(0.0, 10.0), _pt(0.1, 11.0), _pt(0.2, 12.0)]],
    }
    actors, omitted = actors_at_freeze(tracks, {"p1": "H", "p2": "A"}, 0.1)
    assert omitted == []
    by_id = {a.provider_id: a for a in actors}
    assert by_id["p1"].vel_ms == (10.0, 0.0)
    assert by_id["p1"].team_id == "H"
    assert by_id["p1"].pitch_valid is True
    assert by_id["p1"].speed_capped is False


def test_suspect_caps_and_error_invalidates():
    tracks = {
        "ok": [[_pt(0.0), _pt(0.1, 1.0), _pt(0.2, 2.0)]],
        "shady": [[_pt(0.0, 5.0), _pt(0.1, 6.0, suspect=True), _pt(0.2, 7.0)]],
        "noisy": [[_pt(0.0, 9.0), _pt(0.1, 9.5, err=1.5), _pt(0.2, 10.0)]],
    }
    actors, _ = actors_at_freeze(tracks, {}, 0.1)
    by_id = {a.provider_id: a for a in actors}
    assert by_id["shady"].speed_capped is True
    assert by_id["shady"].pitch_valid is True
    assert by_id["noisy"].pitch_valid is False
    assert by_id["ok"].team_id == "unknown"


def test_off_pitch_and_nan_invalid():
    tracks = {
        "wide": [[_pt(0.1, 200.0, 34.0)]],
        "nan": [[_pt(0.1, float("nan"), 34.0)]],
    }
    actors, _ = actors_at_freeze(tracks, {}, 0.1)
    assert all(a.pitch_valid is False for a in actors)


def test_omitted_ids_reported():
    tracks = {"here": [[_pt(0.1)]], "gone": [[_pt(5.0)]]}
    _, omitted = actors_at_freeze(tracks, {}, 0.1)
    assert omitted == ["gone"]


def test_split_sides_and_unusable_raise():
    tracks = {
        "h": [[_pt(0.1, 50.0, 34.0)]],
        "a": [[_pt(0.1, 55.0, 34.0)]],
    }
    actors, _ = actors_at_freeze(tracks, {"h": "H", "a": "A"}, 0.1)
    mates, opps = split_sides(actors, "H")
    assert [a.provider_id for a in mates] == ["h"]
    assert [a.provider_id for a in opps] == ["a"]
    with pytest.raises(ValueError):
        split_sides(actors, "X")


def _ball(xs):
    return [[TrackPoint(0.1 * i, x, 34.0, 0.5, False, i > 0) for i, x in enumerate(xs)]]


def test_measured_reception_earliest_meeting():
    from src.core.geometry import PitchPoint
    from src.io.broadcast_video import measured_reception

    ball = _ball([50.0, 52.0, 54.0, 56.0])
    pt, dt = measured_reception(ball, PitchPoint(54.5, 34.0), 0.0)
    assert (pt.x, pt.y) == pytest.approx((54.0, 34.0))
    assert dt == pytest.approx(0.2)


def test_measured_reception_window_and_gap():
    from src.core.geometry import PitchPoint
    from src.io.broadcast_video import measured_reception

    assert measured_reception(_ball([80.0]), PitchPoint(54.5, 34.0), 0.0) is None
    late = [[TrackPoint(1.5, 54.5, 34.0, 0.5, False, False)]]
    assert measured_reception(late, PitchPoint(54.5, 34.0), 0.0) is None


def test_load_freeze_measured_vs_frozen():
    from src.io.broadcast_video import load_freeze

    tracks = {
        "recv": [[_pt(0.0, 60.0, 34.0), _pt(0.1, 61.0, 34.0), _pt(0.2, 62.0, 34.0)]],
        "opp": [[_pt(0.0, 65.0, 34.0), _pt(0.1, 64.0, 34.0), _pt(0.2, 63.0, 34.0)]],
    }
    teams = {"recv": "H", "opp": "A"}
    got = load_freeze(tracks, teams, _ball([55.0, 58.0, 61.0]), "recv", 0.1)
    assert got.time_source == "measured"
    assert got.measured[1] == pytest.approx(0.1)
    assert [a.provider_id for a in got.actors] == ["opp", "recv"]
    noball = load_freeze(tracks, teams, [], "recv", 0.1)
    assert noball.time_source == "frozen" and noball.measured is None
    notarget = load_freeze(tracks, teams, _ball([61.0]), "ghost", 0.1)
    assert notarget.time_source == "frozen" and notarget.measured is None
