"""End-to-end tests for the ``anybug_mixed_v2_insect_orders_2025`` pipeline.

The AnyBug Mixed v2 oriented-box detector feeds the insect order classifier.
One test image goes through the API's /process endpoint, and two go through
the Antenna worker against a local fake of the Antenna API. The first run
downloads the detector weights (about 22 MB) and the order classifier weights,
then caches them. Accuracy is out of scope here; the tests check that every
detection is inside its image, carries the detector's rotation, and has a
terminal order classification.
"""

import pathlib
from unittest import TestCase
from unittest.mock import MagicMock

import torch
from fastapi.testclient import TestClient

from trapdata.antenna.schemas import AntennaPipelineProcessingTask
from trapdata.antenna.tests import antenna_api_server
from trapdata.antenna.tests.antenna_api_server import app as antenna_app
from trapdata.antenna.worker import _process_job
from trapdata.api.api import PipelineChoice, PipelineRequest, PipelineResponse, app
from trapdata.api.models.classification import InsectOrderClassifier
from trapdata.api.models.localization import APIAnyBugDetector_YOLO26s_Mixed_v2
from trapdata.api.schemas import DetectionResponse
from trapdata.api.tests.image_server import StaticFileTestServer
from trapdata.api.tests.utils import (
    get_test_image_urls,
    get_test_images,
    patch_antenna_api_requests,
)
from trapdata.tests import TEST_IMAGES_BASE_PATH

SLUG = "anybug_mixed_v2_insect_orders_2025"


def assert_detections_are_classified_orders(
    test: TestCase, detections: list[DetectionResponse]
) -> None:
    test.assertTrue(detections, "pipeline returned no detections")
    detector_key = APIAnyBugDetector_YOLO26s_Mixed_v2.get_key()
    for detection in detections:
        test.assertEqual(detection.algorithm.key, detector_key)
        test.assertIsNotNone(detection.rotation)
        bbox = detection.bbox
        test.assertTrue(0 <= bbox.x1 < bbox.x2 and 0 <= bbox.y1 < bbox.y2, bbox)
        terminal = [c for c in detection.classifications if c.terminal]
        test.assertEqual(
            [c.algorithm.key for c in terminal], [InsectOrderClassifier.get_key()]
        )


class TestAnyBugMixedV2Pipeline(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_images_dir = pathlib.Path(TEST_IMAGES_BASE_PATH)
        cls.file_server = StaticFileTestServer(cls.test_images_dir)
        cls.client = TestClient(app)
        cls.antenna_client = TestClient(antenna_app, follow_redirects=False)

    @classmethod
    def tearDownClass(cls):
        cls.file_server.stop()

    def setUp(self):
        antenna_api_server.reset()

    def test_process_endpoint_runs_the_pipeline_end_to_end(self):
        test_images = get_test_images(
            self.file_server, self.test_images_dir, subdir="vermont", num=1
        )
        request = PipelineRequest(
            pipeline=PipelineChoice[SLUG], source_images=test_images
        )
        with self.file_server:
            response = self.client.post("/process", json=request.model_dump())
        self.assertEqual(response.status_code, 200, response.text[:500])

        result = PipelineResponse(**response.json())
        assert_detections_are_classified_orders(self, result.detections)

    def test_worker_runs_the_pipeline_end_to_end(self):
        image_urls = get_test_image_urls(
            self.file_server, self.test_images_dir, subdir="vermont", num=2
        )
        tasks = [
            AntennaPipelineProcessingTask(
                id=f"task_{i}",
                image_id=f"img_{i}",
                image_url=url,
                reply_subject=f"reply_{i}",
            )
            for i, url in enumerate(image_urls)
        ]
        antenna_api_server.setup_job(job_id=300, tasks=tasks)
        settings = MagicMock()
        settings.antenna_api_base_url = "http://testserver/api/v2"
        settings.antenna_api_auth_token = "test-token"
        settings.antenna_api_batch_size = 2
        settings.num_workers = 0
        settings.localization_batch_size = 2

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with self.file_server, patch_antenna_api_requests(self.antenna_client):
            self.assertTrue(_process_job(SLUG, 300, settings, device=device))

        posted = antenna_api_server.get_posted_results(300)
        self.assertEqual(len(posted), 2)
        self.assertTrue(all(r.result.pipeline == SLUG for r in posted))
        # One of the two test images holds no insects, so check them together.
        detections = [d for r in posted for d in r.result.detections]
        assert_detections_are_classified_orders(self, detections)
