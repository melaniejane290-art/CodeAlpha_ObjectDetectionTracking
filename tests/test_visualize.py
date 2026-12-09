import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from visualize import TrailDrawer, color_for, draw_status, draw_tracks, label_text

NAMES = {0: "person", 2: "car"}
TRACK = np.array([[40, 60, 140, 200, 7, 0.88, 0]], dtype=float)


def blank():
    return np.zeros((300, 400, 3), dtype=np.uint8)


def test_label_shows_name_id_and_confidence():
    assert label_text(NAMES, 0, 7, 0.88) == "person #7  88%"


def test_unknown_class_is_called_object():
    assert label_text(NAMES, 99, 1, 0.5).startswith("object #1")


def test_same_id_always_gets_the_same_color():
    assert color_for(3) == color_for(3)
    assert color_for(3) != color_for(4)


def test_drawing_a_track_changes_the_frame():
    frame = draw_tracks(blank(), TRACK, NAMES)
    assert frame.any()


def test_drawing_no_tracks_leaves_the_frame_untouched():
    frame = draw_tracks(blank(), np.zeros((0, 7)), NAMES)
    assert not frame.any()


def test_status_bar_is_drawn():
    assert draw_status(blank(), 12.5, 3).any()


def test_trail_is_limited_and_forgets_old_ids():
    trails = TrailDrawer(max_len=5, forget_after=3)
    for _ in range(10):
        trails.update(TRACK)
    assert len(trails.points[7]) == 5
    for _ in range(5):
        trails.update(np.zeros((0, 7)))
    assert 7 not in trails.points


def test_trail_draws_without_errors():
    trails = TrailDrawer()
    moving = TRACK.copy()
    for step in range(5):
        moving[0, 0] += 5
        moving[0, 2] += 5
        trails.update(moving)
    assert trails.draw(blank()).any()
