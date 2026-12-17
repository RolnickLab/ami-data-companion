"""End-to-end tests for pipelines that use the AnyBug Mixed v2 detector.

For ``anybug_mixed_v2_insect_orders_2025``, one test image goes through the
API's /process endpoint, which reads it as a PIL image, and through the Antenna
worker, which reads it as a tensor, against a local fake of the Antenna API.
Both paths must find exactly the same whole-pixel boxes and give them the same
orders. For ``anybug_mixed_v2_global_moths_2024``, the same image goes through
the worker, and only detections whose top order is Lepidoptera may get a
species label. The first run downloads the model weights, then caches them.
"""

import pathlib
from unittest import TestCase
from unittest.mock import MagicMock, patch

import torch
from fastapi.testclient import TestClient

from trapdata.antenna.schemas import AntennaPipelineProcessingTask
from trapdata.antenna.tests import antenna_api_server
from trapdata.antenna.tests.antenna_api_server import app as antenna_app
from trapdata.antenna.worker import _process_job
from trapdata.api import settings as api_settings
from trapdata.api.api import PipelineChoice, PipelineRequest, PipelineResponse, app
from trapdata.api.models.classification import (
    InsectOrderClassifier,
    MothClassifierGlobal,
)
from trapdata.api.schemas import DetectionResponse
from trapdata.api.tests.image_server import StaticFileTestServer
from trapdata.api.tests.utils import get_test_images, patch_antenna_api_requests
from trapdata.tests import TEST_IMAGES_BASE_PATH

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

    def _run_worker_job(
        self, pipeline_slug: str, job_id: int, include_features: bool = False
    ) -> None:
        """Run the worker on a job queued in the fake Antenna API, on the GPU
        when there is one."""
        settings = MagicMock()
        settings.antenna_api_base_url = "http://testserver/api/v2"
        settings.antenna_api_auth_token = "test-token"
        settings.antenna_api_batch_size = 1
        settings.num_workers = 0
        settings.localization_batch_size = 1
        # A bare MagicMock attribute is truthy, which would switch vectors on.
        settings.include_features = include_features
        settings.embedding_extractor = "none"
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        antenna_client = TestClient(antenna_app, follow_redirects=False)
        with patch_antenna_api_requests(antenna_client):
            self.assertTrue(
                _process_job(pipeline_slug, job_id, settings, device=device)
            )

    def test_process_endpoint_and_worker_find_the_same_insects(self):
        (image,) = get_test_images(
            self.file_server, self.test_images_dir, subdir="vermont", num=1
        )
        request = PipelineRequest(pipeline=PipelineChoice[SLUG], source_images=[image])
        task = AntennaPipelineProcessingTask(
            id="task_0", image_id=image.id, image_url=image.url, reply_subject="r"
        )
        antenna_api_server.setup_job(job_id=300, tasks=[task])

        with self.file_server:
            response = TestClient(app).post("/process", json=request.model_dump())
            self._run_worker_job(SLUG, 300)
        self.assertEqual(response.status_code, 200, response.text[:500])

        from_process = _boxes_and_orders(PipelineResponse(**response.json()).detections)
        (posted,) = antenna_api_server.get_posted_results(300)
        from_worker = _boxes_and_orders(posted.result.detections)

        self.assertTrue(from_process, "the test image should hold insects")
        # Antenna matches detections by exact box, so the two paths must agree
        # exactly.
        self.assertEqual(from_worker, from_process)

    def test_global_species_pipeline_identifies_only_lepidoptera(self):
        """Detections whose top order is Lepidoptera get a terminal species
        label; every other detection keeps only its non-terminal order label."""
        pipeline_slug = "anybug_mixed_v2_global_moths_2024"
        (image,) = get_test_images(
            self.file_server, self.test_images_dir, subdir="vermont", num=1
        )
        task = AntennaPipelineProcessingTask(
            id="task_0", image_id=image.id, image_url=image.url, reply_subject="r"
        )
        antenna_api_server.setup_job(job_id=301, tasks=[task])

        with self.file_server:
            self._run_worker_job(pipeline_slug, 301)

        (posted,) = antenna_api_server.get_posted_results(301)
        order_is_lepidoptera_seen = set()
        for detection in posted.result.detections:
            (order,) = [
                classification
                for classification in detection.classifications
                if classification.algorithm.key == InsectOrderClassifier.get_key()
            ]
            self.assertFalse(order.terminal)
            terminal_classifications = [
                classification
                for classification in detection.classifications
                if classification.terminal
            ]
            is_lepidoptera = order.classification == "Lepidoptera"
            if is_lepidoptera:
                self.assertEqual(
                    [c.algorithm.key for c in terminal_classifications],
                    [MothClassifierGlobal.get_key()],
                )
            else:
                self.assertEqual(terminal_classifications, [])
            order_is_lepidoptera_seen.add(is_lepidoptera)
        # The test image holds both moths and other insects.
        self.assertEqual(order_is_lepidoptera_seen, {True, False})

    def test_every_detection_gets_a_species_classifier_vector_on_both_paths(self):
        """With AMI_INCLUDE_FEATURES on, every detection carries one vector from
        the species classifier, including those the order filter rejected, on the
        /process path and on the worker. Tracking compares vectors from one model,
        so a detection without one, or with one from the filter, breaks it."""
        pipeline_slug = "anybug_mixed_v2_global_moths_2024"
        (image,) = get_test_images(
            self.file_server, self.test_images_dir, subdir="vermont", num=1
        )
        request = PipelineRequest(
            pipeline=PipelineChoice[pipeline_slug], source_images=[image]
        )
        task = AntennaPipelineProcessingTask(
            id="task_0", image_id=image.id, image_url=image.url, reply_subject="r"
        )
        antenna_api_server.setup_job(job_id=302, tasks=[task])

        with self.file_server, patch.object(api_settings, "include_features", True):
            response = TestClient(app).post("/process", json=request.model_dump())
            self._run_worker_job(pipeline_slug, 302, include_features=True)
        self.assertEqual(response.status_code, 200, response.text[:500])
        (posted,) = antenna_api_server.get_posted_results(302)

        for path, detections in (
            ("/process", PipelineResponse(**response.json()).detections),
            ("worker", posted.result.detections),
        ):
            rejected = [
                d for d in detections if not any(c.terminal for c in d.classifications)
            ]
            self.assertTrue(rejected, f"{path}: the image should hold non-moths")
            for detection in detections:
                self.assertEqual(
                    [
                        (e.algorithm.key, len(e.features))
                        for e in detection.embeddings or []
                    ],
                    [(MothClassifierGlobal.get_key(), 2048)],
                    path,
                )
