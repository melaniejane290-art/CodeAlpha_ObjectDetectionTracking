import numpy as np

from tracker import Sort, bbox_to_z, iou_matrix, z_to_bbox


def box(cx, cy, w=50, h=100, score=0.9, cls=0):
    """A detection row: x1, y1, x2, y2, score, class."""
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, score, cls]


def ids(tracks):
    return {int(t[4]) for t in tracks}


# --- geometry --------------------------------------------------------------
def test_iou_identical_boxes_is_one():
    assert abs(iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10]])[0, 0] - 1.0) < 1e-9


def test_iou_disjoint_boxes_is_zero():
    assert iou_matrix([[0, 0, 10, 10]], [[20, 20, 30, 30]])[0, 0] == 0


def test_iou_half_overlap():
    # two 10x10 boxes overlapping by 5x10: intersection 50, union 150
    assert abs(iou_matrix([[0, 0, 10, 10]], [[5, 0, 15, 10]])[0, 0] - 50 / 150) < 1e-9


def test_iou_with_nothing_has_the_right_shape():
    assert iou_matrix(np.zeros((0, 4)), [[0, 0, 1, 1]]).shape == (0, 1)
    assert iou_matrix([[0, 0, 1, 1]], np.zeros((0, 4))).shape == (1, 0)


def test_bbox_state_round_trip():
    original = np.array([10.0, 20.0, 70.0, 140.0])
    assert np.allclose(z_to_bbox(bbox_to_z(original)), original)


def test_invalid_state_gives_nan_box():
    assert np.isnan(z_to_bbox(np.array([0.0, 0.0, -5.0, 1.0]))).all()


# --- tracking over time ----------------------------------------------------
def test_one_moving_object_keeps_one_id():
    tracker = Sort()
    seen = []
    for t in range(30):
        seen.append(tracker.update([box(100 + 5 * t, 200)]))
    assert ids(np.vstack(seen)) == {1}
    assert all(len(frame) == 1 for frame in seen)


def test_two_separate_objects_get_two_ids_that_never_swap():
    tracker = Sort()
    for t in range(40):
        out = tracker.update([box(100 + 4 * t, 100), box(600 - 4 * t, 400)])
        for row in out:
            expected_id = 1 if row[1] < 250 else 2   # top object is #1, bottom object is #2
            assert int(row[4]) == expected_id
    assert ids(out) == {1, 2}


def test_object_survives_a_short_gap():
    tracker = Sort(max_age=10)
    for t in range(12):
        tracker.update([box(100 + 5 * t, 200)])
    for t in range(12, 17):  # five frames with no detection
        assert len(tracker.update([])) == 0
    out = tracker.update([box(100 + 5 * 17, 200)])
    assert ids(out) == {1}


def test_fast_object_is_re_found_after_missing_frames():
    tracker = Sort(max_age=10)
    for t in range(15):
        tracker.update([box(100 + 20 * t, 200)])
    for _ in range(3):
        tracker.update([])
    out = tracker.update([box(100 + 20 * 18, 200)])
    assert ids(out) == {1}


def test_object_gone_too_long_gets_a_new_id():
    tracker = Sort(max_age=5)
    for t in range(10):
        tracker.update([box(100, 200)])
    for _ in range(10):
        tracker.update([])
    for _ in range(3):  # a brand-new track needs min_hits detections before it is shown
        out = tracker.update([box(100, 200)])
    assert ids(out) == {2}


def test_new_object_gets_next_id_after_it_is_confirmed():
    tracker = Sort(min_hits=3)
    for t in range(10):
        tracker.update([box(100, 100)])
    first = tracker.update([box(100, 100), box(500, 400)])
    assert ids(first) == {1}                       # the newcomer is not shown yet
    tracker.update([box(100, 100), box(500, 400)])
    third = tracker.update([box(100, 100), box(500, 400)])
    assert ids(third) == {1, 2}


def test_jittery_detections_keep_one_id():
    rng = np.random.default_rng(0)
    tracker = Sort()
    seen = []
    for t in range(40):
        jitter = rng.uniform(-3, 3, size=2)
        seen.append(tracker.update([box(200 + 3 * t + jitter[0], 200 + jitter[1])]))
    assert ids(np.vstack(seen)) == {1}


# --- classes and output ----------------------------------------------------
def test_class_and_score_are_kept():
    out = Sort().update([box(100, 100, score=0.77, cls=2)])
    assert out.shape == (1, 7)
    assert int(out[0, 6]) == 2 and abs(out[0, 5] - 0.77) < 1e-9


def test_different_class_in_same_place_is_a_new_object():
    tracker = Sort(class_aware=True)
    tracker.update([box(100, 100, cls=0)])
    out = tracker.update([box(100, 100, cls=1)])
    assert ids(out) == {2}


def test_class_unaware_mode_matches_across_classes():
    tracker = Sort(class_aware=False)
    tracker.update([box(100, 100, cls=0)])
    out = tracker.update([box(100, 100, cls=1)])
    assert ids(out) == {1}


def test_boxes_without_score_or_class_are_accepted():
    out = Sort().update([[10, 10, 60, 110]])
    assert out.shape == (1, 7)


def test_empty_inputs_never_crash():
    tracker = Sort()
    for empty in (None, [], np.zeros((0, 6))):
        out = tracker.update(empty)
        assert out.shape == (0, 7)


def test_each_sort_object_counts_ids_separately():
    a, b = Sort(), Sort()
    assert ids(a.update([box(100, 100)])) == {1}
    assert ids(b.update([box(100, 100)])) == {1}
