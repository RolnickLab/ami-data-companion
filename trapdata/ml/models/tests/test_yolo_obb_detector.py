"""Tests for the YOLO oriented-box detector logic that need no model weights.

They pin the guarantees the AnyBug detector relies on: weights are checked
before they are unpickled, each image gets the same detections whatever its
batch, boxes are clamped to the image, and boxes with no area are dropped. The
model itself runs in trapdata/api/tests/test_anybug_mixed_v2_pipeline.py.
"""

import io
import json
import os
import subprocess
import sys
from unittest.mock import MagicMock

import numpy as np
import PIL.Image
import pytest
import torch

from trapdata.ml.models.localization import (
    AnyBugObjectDetector_YOLO26s_Mixed_v2,
    load_ultralytics_yolo,
    obb_corners_to_xyxy,
    rgb_tensor_to_bgr_array,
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
    # reach (5 + 2) / sqrt(2) = 4.9497 px from the centre along x and along y,
    # and the envelope is rounded to whole pixels.
    local = np.array([[-5, -2], [5, -2], [5, 2], [-5, 2]], dtype=np.float32)
    cos_a = sin_a = np.sqrt(0.5)
    rotate = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
    corners = local @ rotate.T + 50

    box = obb_corners_to_xyxy(corners)

    assert box == (45, 45, 55, 55)
    assert all(type(v) is int for v in box)


def test_the_same_box_is_reported_identically_on_a_re_run():
    """Antenna reuses a stored detection only when its box is exactly equal, and
    GPU output for the same box differs in the last decimals between runs."""
    corners = np.array(
        [[100.3, 200.7], [300.2, 200.7], [300.2, 400.6], [100.3, 400.6]],
        dtype=np.float32,
    )
    first = _ultralytics_result([corners], [0.9], shape=(2464, 3280))
    second = _ultralytics_result([corners + 1e-3], [0.9], shape=(2464, 3280))

    detector = _detector_without_weights()

    assert detector.post_process_single(first) == detector.post_process_single(second)


@pytest.mark.parametrize(
    "corners, expected",
    [
        pytest.param(
            [[-50, -274], [3500, -274], [3500, 2600], [-50, 2600]],
            [(0, 0, 3280, 2464)],
            id="box past every edge is clamped to the image",
        ),
        pytest.param(
            [[1566, -274], [2793, -274], [2793, 936], [1566, 936]],
            [(1566, 0, 2793, 936)],
            id="box past the top edge keeps its other sides",
        ),
        pytest.param(
            [[0, 50], [1045, 50], [1045, 50], [0, 50]],
            [],
            id="box with no height is dropped",
        ),
        pytest.param(
            [[100.2, 50], [100.4, 50], [100.4, 80], [100.2, 80]],
            [],
            id="box that rounds to no width is dropped",
        ),
    ],
)
def test_post_process_clamps_boxes_to_the_image_and_drops_empty_ones(corners, expected):
    """Boxes are clamped to the image size Ultralytics reports, because a
    negative coordinate used as a tensor index counts from the end and gives
    an empty crop. A box with no area is dropped, because a crop with a zero
    side would fail the classifier's resize."""
    corners = np.array(corners, dtype=np.float32)
    result = _ultralytics_result([corners], [0.9], shape=(2464, 3280))

    dets = _detector_without_weights().post_process_single(result)

    assert [(d.x1, d.y1, d.x2, d.y2) for d in dets] == expected


def test_an_image_that_reaches_the_detection_limit_is_logged(monkeypatch):
    """A crowded image can hold more animals than the limit on detections per
    image. Ultralytics drops the rest without a count, so the detector warns
    when an image reaches the limit, and stays silent below it."""
    from trapdata.ml.models import localization

    fake_logger = MagicMock()
    monkeypatch.setattr(localization, "logger", fake_logger)
    detector = _detector_without_weights()
    monkeypatch.setattr(detector, "box_detections_per_img", 3, raising=False)
    box = np.array([[10, 10], [20, 10], [20, 20], [10, 20]], dtype=np.float32)

    below_limit = _ultralytics_result([box] * 2, [0.9] * 2, (100, 100))
    assert len(detector.post_process_single(below_limit)) == 2
    fake_logger.warning.assert_not_called()

    at_limit = _ultralytics_result([box] * 3, [0.9] * 3, (100, 100))
    assert len(detector.post_process_single(at_limit)) == 3
    fake_logger.warning.assert_called_once()
    assert "limit of 3" in fake_logger.warning.call_args.args[0]


def test_tensors_are_given_to_ultralytics_in_bgr_order():
    """Ultralytics does not reorder numpy input and expects BGR."""
    rgb = torch.zeros((3, 4, 5))
    rgb[0] = 1.0  # red

    bgr = rgb_tensor_to_bgr_array(rgb)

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


def test_pil_images_reach_ultralytics_as_stored_pixels():
    """Ultralytics rotates a PIL image by its EXIF orientation tag, and the
    classifiers crop the stored pixels. The detector converts PIL images to
    arrays itself, so its boxes are in the same pixels as the crops."""
    detector = _detector_without_weights()
    detector.device = "cpu"
    detector.model = MagicMock()
    detector.model.predict.side_effect = lambda imgs, **kwargs: imgs

    image = PIL.Image.new("RGB", (40, 20), color=(255, 0, 0))  # width 40, height 20
    exif = PIL.Image.Exif()
    exif[0x0112] = 6  # Orientation: rotate 90 degrees to display
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    rotated_on_display = PIL.Image.open(buffer)

    (given,) = detector.predict_batch([rotated_on_display])

    assert isinstance(given, np.ndarray)
    assert given.shape == (20, 40, 3)
    assert given[0, 0].argmax() == 2  # red is last, so the array is BGR


def test_yolo_loader_refuses_a_checkpoint_with_the_wrong_checksum(tmp_path):
    """Ultralytics unpickles checkpoints, which can run code, so a weights file
    must match its pinned SHA-256 before it is loaded."""
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"not the published weights")

    with pytest.raises(ValueError, match="SHA-256"):
        load_ultralytics_yolo(checkpoint, expected_sha256="0" * 64)


def test_desktop_app_does_not_offer_api_only_detectors(monkeypatch):
    """The desktop app reads images through a database queue that collates
    tensors, which the YOLO detectors do not accept, so they are API-only.

    The choices include every descendant of ObjectDetector, so the AnyBug
    detector, two levels down, would be offered if it were not marked api_only.
    """
    from trapdata.ml.models import desktop_object_detectors, object_detectors

    assert AnyBugObjectDetector_YOLO26s_Mixed_v2 not in desktop_object_detectors()
    assert not any(model.api_only for model in object_detectors.values())

    monkeypatch.setattr(AnyBugObjectDetector_YOLO26s_Mixed_v2, "api_only", False)
    assert AnyBugObjectDetector_YOLO26s_Mixed_v2 in desktop_object_detectors()


# Runs in a fresh interpreter. It replaces the network entry points with
# recorders before anything imports Ultralytics, then loads the AnyBug detector
# and runs it on a test image. A DNS lookup "succeeds", so Ultralytics believes
# the host is online; every other call fails. Only calls made from Ultralytics
# code are recorded, so downloading our own weights does not count.
_NETWORK_PROBE = """
import json, pathlib, socket, traceback, urllib.request
import requests
import torch

from trapdata.ml.models.localization import AnyBugObjectDetector_YOLO26s_Mixed_v2
from trapdata.ml.utils import get_or_download_file, resolve_model_url

# Our own weights are downloaded first, so the test also runs with an empty
# model cache. This does not import Ultralytics.
get_or_download_file(
    resolve_model_url(AnyBugObjectDetector_YOLO26s_Mixed_v2.weights_path),
    torch.hub.get_dir(),
    prefix="models",
)

calls = []

def record(name, result=None):
    def fake(*args, **kwargs):
        if any("/ultralytics/" in frame.filename for frame in traceback.extract_stack()):
            calls.append(f"{name}({str(args[0])[:60] if args else ''})")
        if result is None:
            raise OSError("network blocked by test")
        return result
    return fake

socket.getaddrinfo = record(
    "socket.getaddrinfo", [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.1", 0))]
)
socket.create_connection = record("socket.create_connection")
urllib.request.urlopen = record("urllib.request.urlopen")
requests.get = record("requests.get")
requests.post = record("requests.post")
requests.Session.request = record("requests.Session.request")

from PIL import Image
from trapdata.api.models.localization import APIAnyBugDetector_YOLO26s_Mixed_v2
from trapdata.tests import TEST_IMAGES_BASE_PATH

detector = APIAnyBugDetector_YOLO26s_Mixed_v2(source_images=[], single=True)
image = sorted(pathlib.Path(TEST_IMAGES_BASE_PATH, "vermont").glob("*.jpg"))[0]
detector.predict_batch([Image.open(image).convert("RGB")])
print(json.dumps(calls))
"""


def test_yolo_detector_makes_no_network_calls(tmp_path):
    """The service processes partner data and must not contact third parties.
    Ultralytics checks whether the host is online when it is imported and
    sends usage events on predict, unless it is configured not to.

    The probe runs outside pytest, because Ultralytics does not send events
    while it detects a test run, and with an empty Ultralytics settings
    directory, so its default settings apply. The environment asks for the
    online features, which the loader must overrule.
    """
    env = {
        key: value for key, value in os.environ.items() if key != "PYTEST_CURRENT_TEST"
    }
    env["YOLO_OFFLINE"] = "false"
    env["YOLO_AUTOINSTALL"] = "true"
    env["YOLO_CONFIG_DIR"] = str(tmp_path)
    result = subprocess.run(
        [sys.executable, "-c", _NETWORK_PROBE],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )

    assert result.returncode == 0, result.stderr[-2000:]
    assert json.loads(result.stdout.strip().splitlines()[-1]) == []
