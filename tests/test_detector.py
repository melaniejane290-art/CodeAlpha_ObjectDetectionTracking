import numpy as np
import pytest

from detector import class_ids_from_names, detections_from_result


class FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = np.array(xyxy), np.array(conf), np.array(cls)
        self.count = len(xyxy)

    def __len__(self):
        return self.count


class FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


class FakeTensor:
    """Behaves like a torch tensor: has .cpu() and .numpy()."""
    def __init__(self, data):
        self.data = np.array(data)

    def cpu(self):
        return self

    def numpy(self):
        return self.data


RESULT = FakeResult(FakeBoxes([[0, 0, 10, 10], [5, 5, 20, 20]], [0.9, 0.5], [0, 2]))


def test_result_becomes_rows_of_six_numbers():
    dets = detections_from_result(RESULT)
    assert dets.shape == (2, 6)
    assert list(dets[0]) == [0, 0, 10, 10, 0.9, 0]


def test_no_boxes_gives_an_empty_array():
    assert detections_from_result(FakeResult(None)).shape == (0, 6)
    assert detections_from_result(FakeResult(FakeBoxes(np.zeros((0, 4)), [], []))).shape == (0, 6)


def test_class_filter_keeps_only_wanted_classes():
    dets = detections_from_result(RESULT, allowed_classes={2})
    assert dets.shape == (1, 6) and dets[0, 5] == 2


def test_torch_like_tensors_are_supported():
    boxes = FakeBoxes([[1, 2, 3, 4]], [0.8], [1])
    boxes.xyxy, boxes.conf, boxes.cls = (FakeTensor(boxes.xyxy), FakeTensor(boxes.conf),
                                         FakeTensor(boxes.cls))
    dets = detections_from_result(FakeResult(boxes))
    assert dets.shape == (1, 6)


def test_class_names_to_ids():
    names = {0: "person", 1: "bicycle", 2: "car"}
    assert class_ids_from_names(names, ["Person", "car"]) == {0, 2}


def test_unknown_class_name_is_rejected():
    with pytest.raises(ValueError):
        class_ids_from_names({0: "person"}, ["dragon"])
