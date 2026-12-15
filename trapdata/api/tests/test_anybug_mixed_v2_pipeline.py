"""End-to-end test for the ``anybug_mixed_v2_insect_orders_2025`` pipeline.

The AnyBug Mixed v2 oriented-box detector feeds the insect order classifier.
One test image goes through the API's /process endpoint, which reads it as a
PIL image, and through the Antenna worker, which reads it as a tensor, against
a local fake of the Antenna API. Both paths must find exactly the same
whole-pixel boxes and give them the same orders. The first run downloads the detector weights (about
22 MB) and the order classifier weights, then caches them.
"""

import pathlib
from unittest import TestCase
from unittest.mock import MagicMock

import pytest
import torch
from fastapi.testclient import TestClient

from trapdata.antenna.schemas import AntennaPipelineProcessingTask
from trapdata.antenna.tests import antenna_api_server
from trapdata.antenna.tests.antenna_api_server import app as antenna_app
from trapdata.antenna.worker import _process_job
from trapdata.api.api import PipelineChoice, PipelineRequest, PipelineResponse, app
from trapdata.api.models.classification import InsectOrderClassifier
from trapdata.api.schemas import DetectionResponse
from trapdata.api.tests.image_server import StaticFileTestServer
from trapdata.api.tests.utils import get_test_images, patch_antenna_api_requests
from trapdata.ml.models.localization import (
    ANYBUG_EXTRA_INSTALL_HINT,
    ultralytics_installed,
)
from trapdata.tests import TEST_IMAGES_BASE_PATH

# The pipeline is registered only where Ultralytics is installed.
pytestmark = pytest.mark.skipif(
    not ultralytics_installed(),
    reason=f"Ultralytics is not installed; install it with {ANYBUG_EXTRA_INSTALL_HINT}",
)

SLUG = "anybug_mixed_v2_insect_orders_2025"


def _boxes_and_orders(
    detections: list[DetectionResponse],
) -> list[tuple[tuple[float, ...], str]]:
    """Return each detection's box and terminal order label, sorted by box."""
    rows = []
    for detection in detections:
        assert detection.algorithm.key == "anybug_mixed_v2_detector"
        (terminal,) = [c for c in detection.classifications if c.terminal]
        assert terminal.algorithm.key == InsectOrderClassifier.get_key()
        b = detection.bbox
        rows.append(((b.x1, b.y1, b.x2, b.y2), terminal.classification))
    return sorted(rows)


class TestAnyBugMixedV2Pipeline(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_images_dir = pathlib.Path(TEST_IMAGES_BASE_PATH)
        cls.file_server = StaticFileTestServer(cls.test_images_dir)

    @classmethod
    def tearDownClass(cls):
        cls.file_server.stop()

    def setUp(self):
        antenna_api_server.reset()

    def test_process_endpoint_and_worker_find_the_same_insects(self):
        (image,) = get_test_images(
            self.file_server, self.test_images_dir, subdir="vermont", num=1
        )
        request = PipelineRequest(pipeline=PipelineChoice[SLUG], source_images=[image])
        task = AntennaPipelineProcessingTask(
            id="task_0", image_id=image.id, image_url=image.url, reply_subject="r"
        )
        antenna_api_server.setup_job(job_id=300, tasks=[task])
        settings = MagicMock()
        settings.antenna_api_base_url = "http://testserver/api/v2"
        settings.antenna_api_auth_token = "test-token"
        settings.antenna_api_batch_size = 1
        settings.num_workers = 0
        settings.localization_batch_size = 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        antenna_client = TestClient(antenna_app, follow_redirects=False)

        with self.file_server:
            response = TestClient(app).post("/process", json=request.model_dump())
            with patch_antenna_api_requests(antenna_client):
                self.assertTrue(_process_job(SLUG, 300, settings, device=device))
        self.assertEqual(response.status_code, 200, response.text[:500])

        from_process = _boxes_and_orders(PipelineResponse(**response.json()).detections)
        (posted,) = antenna_api_server.get_posted_results(300)
        from_worker = _boxes_and_orders(posted.result.detections)

        self.assertTrue(from_process, "the test image should hold insects")
        # Antenna matches detections by exact box, so the two paths must agree
        # exactly.
        self.assertEqual(from_worker, from_process)
