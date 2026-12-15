"""Tests for the YOLO oriented-box detector logic that need no model weights.

They pin the guarantees the AnyBug detector relies on: weights are checked
before they are unpickled, each image gets the same detections whatever its
batch, boxes are clamped to the image, and boxes with no area are dropped. The
model itself runs in trapdata/api/tests/test_anybug_mixed_v2_pipeline.py.
"""

from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from trapdata.ml.models.localization import (
    AnyBugObjectDetector_YOLO26s_Mixed_v2,
    YoloOBBObjectDetector,
    _corners_to_yolo_detection,
    _load_ultralytics_yolo,
    _tensor_to_bgr_numpy,
)


def _detector_without_weights() -> AnyBugObjectDetector_YOLO26s_Mixed_v2:
    return AnyBugObjectDetector_YOLO26s_Mixed_v2.__new__(
        AnyBugObjectDetector_YOLO26s_Mixed_v2
    )


def _ultralytics_result(corners: list[np.ndarray], scores: list[float], shape):
    result = MagicMock()
    result.obb.xyxyxyxy.cpu().numpy.return_value = np.stack(corners)
    result.obb.conf.cpu().numpy.return_value = np.array(scores)
    result.orig_shape = shape  # (height, width), as Ultralytics reports it
    return result


def test_rotated_box_becomes_its_axis_aligned_envelope():
    # A 10 x 4 rectangle centred at (50, 50), rotated 45 degrees. Its corners
    # reach (5 + 2) / sqrt(2) = 4.9497 px from the centre along x and along y.
    local = np.array([[-5, -2], [5, -2], [5, 2], [-5, 2]], dtype=np.float32)
    cos_a = sin_a = np.sqrt(0.5)
    rotate = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
    corners = local @ rotate.T + 50

    det = _corners_to_yolo_detection(corners, score=0.77)

    assert (det.x1, det.y1, det.x2, det.y2) == pytest.approx(
        (45.0503, 45.0503, 54.9497, 54.9497), abs=1e-4
    )
    assert det.score == pytest.approx(0.77)


def test_boxes_past_the_image_edge_are_clamped_to_the_image():
    """A negative coordinate used as a tensor index counts from the end and
    gives an empty crop, so every edge is clamped to the image."""
    corners = np.array(
        [[-50, -274], [3500, -274], [3500, 2600], [-50, 2600]], dtype=np.float32
    )
    det = _corners_to_yolo_detection(corners, score=0.9, image_shape=(2464, 3280))
    assert (det.x1, det.y1, det.x2, det.y2) == (0.0, 0.0, 3280.0, 2464.0)


def test_post_process_clamps_to_the_image_size_ultralytics_reports():
    corners = np.array(
        [[1566, -274], [2793, -274], [2793, 936], [1566, 936]], dtype=np.float32
    )
    result = _ultralytics_result([corners], [0.9], shape=(2464, 3280))

    (det,) = _detector_without_weights().post_process_single(result)

    assert det.y1 == 0.0
    assert (det.x1, det.x2, det.y2) == (1566.0, 2793.0, 936.0)


def test_post_process_drops_boxes_with_no_area():
    """A crop with a zero side would fail the classifier's resize."""
    valid = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float32)
    flat = np.array([[0, 50], [1045, 50], [1045, 50], [0, 50]], dtype=np.float32)
    result = _ultralytics_result([valid, flat], [0.9, 0.85], shape=(100, 1100))

    dets = _detector_without_weights().post_process_single(result)

    assert [(d.x1, d.y1, d.x2, d.y2) for d in dets] == [(0.0, 0.0, 10.0, 10.0)]


def test_post_process_refuses_a_model_without_oriented_boxes():
    """Reading an axis-aligned model's result as OBB would find nothing, so the
    detector raises instead of returning no detections."""
    result = MagicMock()
    result.obb = None
    with pytest.raises(TypeError, match="OBB"):
        _detector_without_weights().post_process_single(result)


def test_tensors_are_given_to_ultralytics_in_bgr_order():
    """Ultralytics does not reorder numpy input and expects BGR."""
    rgb = torch.zeros((3, 4, 5))
    rgb[0] = 1.0  # red

    bgr = _tensor_to_bgr_numpy(rgb)

    assert bgr.shape == (4, 5, 3) and bgr.dtype == np.uint8
    assert bgr[0, 0].tolist() == [0, 0, 255]


def test_predict_batch_gives_each_image_the_same_letterbox_as_alone():
    """An image's detections must not depend on the other images in its batch.

    Ultralytics pads a batch of same-sized images to the smallest rectangle but
    pads a batch of mixed sizes to a full square, which finds fewer objects. So
    each image size goes in its own call, and results keep the input order.
    """
    detector = _detector_without_weights()
    detector.device = "cpu"
    calls = []

    def fake_predict(imgs, **kwargs):
        calls.append([img.shape for img in imgs])
        # Identify each image by its pixel value, so swapped results are caught.
        return [int(img[0, 0, 0]) for img in imgs]

    detector.model = MagicMock()
    detector.model.predict.side_effect = fake_predict

    first_wide = torch.full((3, 216, 409), 10 / 255)
    small = torch.full((3, 68, 102), 20 / 255)
    second_wide = torch.full((3, 216, 409), 30 / 255)
    results = detector.predict_batch([first_wide, small, second_wide])

    assert all(len(set(shapes)) == 1 for shapes in calls)
    assert sorted(len(shapes) for shapes in calls) == [1, 2]
    assert results == [10, 20, 30]


def test_yolo_loader_refuses_a_checkpoint_with_the_wrong_checksum(tmp_path):
    """Ultralytics unpickles checkpoints, which can run code, so a weights file
    must match its pinned SHA-256 before it is loaded."""
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"not the published weights")

    with pytest.raises(ValueError, match="SHA-256"):
        _load_ultralytics_yolo(checkpoint, expected_sha256="0" * 64)


def test_every_yolo_detector_pins_a_checksum_for_its_weights():
    detectors = YoloOBBObjectDetector.__subclasses__()
    assert AnyBugObjectDetector_YOLO26s_Mixed_v2 in detectors
    for detector in detectors:
        assert len(detector.weights_sha256) == 64, detector


def test_desktop_app_offers_only_its_fasterrcnn_detectors(monkeypatch):
    """The desktop app reads images through a database queue that collates
    tensors, which the YOLO detectors do not accept, so they are API-only.

    The choices include every descendant of ObjectDetector, so the AnyBug
    detector, two levels down, would be offered if it were not marked api_only.
    """
    from trapdata.ml.models import (
        ObjectDetectorChoice,
        desktop_object_detectors,
        object_detectors,
    )
    from trapdata.ml.models.localization import (
        MothObjectDetector_FasterRCNN_2021,
        MothObjectDetector_FasterRCNN_2023,
        MothObjectDetector_FasterRCNN_MobileNet_2023,
    )

    fasterrcnn = [
        MothObjectDetector_FasterRCNN_2021,
        MothObjectDetector_FasterRCNN_2023,
        MothObjectDetector_FasterRCNN_MobileNet_2023,
    ]
    assert desktop_object_detectors() == fasterrcnn
    assert list(object_detectors.values()) == fasterrcnn
    assert [choice.name for choice in ObjectDetectorChoice] == [
        model.get_key() for model in fasterrcnn
    ]

    monkeypatch.setattr(AnyBugObjectDetector_YOLO26s_Mixed_v2, "api_only", False)
    assert AnyBugObjectDetector_YOLO26s_Mixed_v2 in desktop_object_detectors()
