"""Integration tests for the REST worker and related utilities.

These tests validate the Antenna API contract and run real ML inference through
the worker's unique code path (RESTDataset → rest_collate_fn → batch processing).
Only external service dependencies are mocked - ML models and image loading are real.
"""

import pathlib
from unittest import TestCase
from unittest.mock import MagicMock, patch

import torch
from fastapi.testclient import TestClient

from trapdata.antenna import registration
from trapdata.antenna.client import get_jobs
from trapdata.antenna.datasets import RESTDataset, rest_collate_fn
from trapdata.antenna.registration import register_pipelines_for_project
from trapdata.antenna.schemas import (
    AntennaPipelineProcessingTask,
    AntennaTaskResult,
    AntennaTaskResultError,
    PipelineConfigResponse,
)
from trapdata.antenna.tests import antenna_api_server
from trapdata.antenna.tests.antenna_api_server import app as antenna_app
from trapdata.antenna.worker import _process_job
from trapdata.api.models.classification import MothClassifierBinary
from trapdata.api.pipelines import PIPELINE_CHOICES
from trapdata.api.schemas import PipelineResultsResponse
from trapdata.api.tests.image_server import StaticFileTestServer
from trapdata.api.tests.test_embedding_extractor import EXTRACTOR_KEY, fake_backbone
from trapdata.api.tests.utils import get_test_image_urls, patch_antenna_api_requests
from trapdata.ml.models.bioclip import BioCLIPFeatureExtractor
from trapdata.tests import TEST_IMAGES_BASE_PATH

# ---------------------------------------------------------------------------
# TestRestCollateFn - Unit tests for collation logic
# ---------------------------------------------------------------------------


class TestDataLoaderMultiWorker(TestCase):
    """DataLoader with num_workers > 0 must be able to start workers."""

    def test_dataloader_starts_with_num_workers(self):
        """Creating an iterator pickles the dataset to send to worker subprocesses."""
        dataset = RESTDataset(
            base_url="http://localhost:1/api/v2",
            auth_token="test-token",
            job_id=1,
            batch_size=4,
        )
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=2,
            num_workers=2,
            collate_fn=rest_collate_fn,
        )
        # iter() pickles the dataset and spawns workers.
        # If the dataset has unpicklable attributes this raises TypeError.
        it = iter(loader)
        del it


class TestRestCollateFn(TestCase):
    """Tests for rest_collate_fn which separates successful/failed items."""

    def test_all_successful(self):
        batch = [
            {
                "image": torch.rand(3, 64, 64),
                "reply_subject": "subj1",
                "image_id": "img1",
                "image_url": "http://example.com/1.jpg",
            },
            {
                "image": torch.rand(3, 64, 64),
                "reply_subject": "subj2",
                "image_id": "img2",
                "image_url": "http://example.com/2.jpg",
            },
        ]
        result = rest_collate_fn(batch)

        assert "images" in result
        assert len(result["images"]) == 2
        assert result["images"][0].shape == (3, 64, 64)
        assert result["image_ids"] == ["img1", "img2"]
        assert result["reply_subjects"] == ["subj1", "subj2"]
        assert result["failed_items"] == []

    def test_all_failed(self):
        batch = [
            {
                "image": None,
                "reply_subject": "subj1",
                "image_id": "img1",
                "image_url": "http://example.com/1.jpg",
                "error": "download failed",
            },
            {
                "image": None,
                "reply_subject": "subj2",
                "image_id": "img2",
                "image_url": "http://example.com/2.jpg",
                "error": "timeout",
            },
        ]
        result = rest_collate_fn(batch)

        assert "images" not in result
        assert result["image_ids"] == []
        assert result["reply_subjects"] == []
        assert len(result["failed_items"]) == 2
        assert result["failed_items"][0]["image_id"] == "img1"
        assert result["failed_items"][1]["error"] == "timeout"

    def test_mixed(self):
        batch = [
            {
                "image": torch.rand(3, 64, 64),
                "reply_subject": "subj1",
                "image_id": "img1",
                "image_url": "http://example.com/1.jpg",
            },
            {
                "image": None,
                "reply_subject": "subj2",
                "image_id": "img2",
                "image_url": "http://example.com/2.jpg",
                "error": "404",
            },
        ]
        result = rest_collate_fn(batch)

        assert len(result["images"]) == 1
        assert result["images"][0].shape == (3, 64, 64)
        assert result["image_ids"] == ["img1"]
        assert len(result["failed_items"]) == 1
        assert result["failed_items"][0]["image_id"] == "img2"


# ---------------------------------------------------------------------------
# TestRESTDatasetIntegration - Integration tests with real image loading
# ---------------------------------------------------------------------------


class TestRESTDatasetIntegration(TestCase):
    """Integration tests for RESTDataset that fetch tasks and load real images."""

    @classmethod
    def setUpClass(cls):
        # Setup file server for test images
        cls.test_images_dir = pathlib.Path(TEST_IMAGES_BASE_PATH)
        cls.file_server = StaticFileTestServer(cls.test_images_dir)
        cls.file_server.start()  # Start server and keep it running for all tests

        # Setup mock Antenna API
        cls.antenna_client = TestClient(antenna_app, follow_redirects=False)

    @classmethod
    def tearDownClass(cls):
        cls.file_server.stop()

    def setUp(self):
        # Reset state between tests
        antenna_api_server.reset()

    def _make_dataset(self, job_id: int = 42, batch_size: int = 2) -> RESTDataset:
        """Create a RESTDataset pointing to the mock API."""
        return RESTDataset(
            base_url="http://testserver/api/v2",
            job_id=job_id,
            batch_size=batch_size,
            auth_token="test-token",
        )

    def test_multiple_batches(self):
        """Dataset fetches multiple batches until queue is empty."""
        # Setup job with 3 images (all available in vermont dir), batch size 2
        image_urls = get_test_image_urls(
            self.file_server, self.test_images_dir, subdir="vermont", num=3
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
        antenna_api_server.setup_job(job_id=4, tasks=tasks)

        with patch_antenna_api_requests(self.antenna_client):
            dataset = self._make_dataset(job_id=4, batch_size=2)
            rows = list(dataset)

        # Dataset now yields pre-collated batches: batch1 (2 images), batch2 (1 image)
        assert len(rows) == 2
        total_images = sum(len(r["image_ids"]) for r in rows)
        assert total_images == 3
        assert all(r["images"] is not None for r in rows)


# ---------------------------------------------------------------------------
# TestGetJobsIntegration - Integration tests for job fetching
# ---------------------------------------------------------------------------


class TestGetJobsIntegration(TestCase):
    """Integration tests for get_jobs() with mock Antenna API."""

    @classmethod
    def setUpClass(cls):
        cls.antenna_client = TestClient(antenna_app, follow_redirects=False)

    def setUp(self):
        antenna_api_server.reset()

    def test_returns_job_ids(self):
        """Successfully fetches list of job IDs."""
        # Setup jobs in queue
        antenna_api_server.setup_job(10, [])
        antenna_api_server.setup_job(20, [])
        antenna_api_server.setup_job(30, [])

        with patch_antenna_api_requests(self.antenna_client):
            result = get_jobs(
                "http://testserver/api/v2",
                "test-token",
                ["moths_2024"],
            )

        assert [job_id for job_id, _ in result] == [10, 20, 30]


# ---------------------------------------------------------------------------
# TestProcessJobIntegration - Integration tests with real ML inference
# ---------------------------------------------------------------------------


class TestProcessJobIntegration(TestCase):
    """Integration tests for _process_job() with real detector and classifier."""

    @classmethod
    def setUpClass(cls):
        cls.test_images_dir = pathlib.Path(TEST_IMAGES_BASE_PATH)
        cls.file_server = StaticFileTestServer(cls.test_images_dir)
        cls.file_server.start()  # Start server and keep it running for all tests
        cls.antenna_client = TestClient(antenna_app, follow_redirects=False)

    @classmethod
    def tearDownClass(cls):
        cls.file_server.stop()

    def setUp(self):
        antenna_api_server.reset()

    def _make_settings(
        self, include_features: bool = False, embedding_extractor: str = "none"
    ):
        """Create mock settings for worker."""
        settings = MagicMock()
        settings.antenna_api_base_url = "http://testserver/api/v2"
        settings.antenna_api_auth_token = "test-token"
        settings.antenna_api_batch_size = 2
        settings.num_workers = 0  # Disable multiprocessing for tests
        settings.localization_batch_size = 2  # Real integer for batch processing
        settings.classification_batch_size = 4
        # A bare MagicMock attribute is truthy, which would switch these on.
        settings.include_features = include_features
        settings.embedding_extractor = embedding_extractor
        return settings

    def _process_frame_with_rejected_crops(self, job_id: int, settings):
        """Run the worker on one frame in which the binary filter rejects some crops."""
        url = self.file_server.get_url("panama/01-20231110214539-snapshot.jpg")
        task = AntennaPipelineProcessingTask(
            id="task_0", image_id="img_0", image_url=url, reply_subject="reply_0"
        )
        antenna_api_server.setup_job(job_id=job_id, tasks=[task])
        with patch_antenna_api_requests(self.antenna_client):
            _process_job(
                "quebec_vermont_moths_2023",
                job_id,
                settings,
                device=torch.device("cpu"),
            )
        (task_result,) = antenna_api_server.get_posted_results(job_id)
        return task_result.result.detections

    def test_vectors_match_what_the_worker_registers(self):
        """With both vector settings on, every crop, rejected ones included, gets one
        vector from each algorithm that the worker's registration declares, of the
        declared length, and no other vector."""
        settings = self._make_settings(
            include_features=True, embedding_extractor=EXTRACTOR_KEY
        )
        settings.pipelines = "quebec_vermont_moths_2023"
        registered = []
        with (
            patch.object(BioCLIPFeatureExtractor, "load_backbone", fake_backbone),
            patch.object(BioCLIPFeatureExtractor, "_loaded", {}),
            patch.object(
                registration,
                "register_pipelines_for_project",
                lambda **kw: registered.extend(kw["pipeline_configs"]) or (True, ""),
            ),
        ):
            registration.register_pipelines(
                project_ids=[1], service_name="test service", settings=settings
            )
            detections = self._process_frame_with_rejected_crops(112, settings)

        (pipeline,) = registered
        declared = {
            a.key: a.embedding_dimensions
            for a in pipeline.algorithms
            if a.embedding_dimensions is not None
        }
        species_key = PIPELINE_CHOICES[
            "quebec_vermont_moths_2023"
        ].terminal_algorithm.get_key()
        self.assertEqual(set(declared), {species_key, EXTRACTOR_KEY})
        self.assertTrue(
            any(not any(c.terminal for c in d.classifications) for d in detections),
            "The fixture frame should contain crops the filter rejects",
        )
        for detection in detections:
            sent = {e.algorithm.key: len(e.features) for e in detection.embeddings}
            self.assertEqual(sent, declared)

    def test_include_features_reaches_rejected_crops(self):
        """Every crop gets one species-classifier vector; rejected crops keep only
        the filter's non-terminal label."""
        species_key = PIPELINE_CHOICES[
            "quebec_vermont_moths_2023"
        ].terminal_algorithm.get_key()
        detections = self._process_frame_with_rejected_crops(
            110, self._make_settings(include_features=True)
        )
        rejected = [
            d for d in detections if not any(c.terminal for c in d.classifications)
        ]
        assert rejected, "The fixture frame should contain crops the filter rejects"
        for detection in detections:
            assert detection.embeddings is not None
            assert len(detection.embeddings) == 1
            assert detection.embeddings[0].algorithm.key == species_key
            assert len(detection.embeddings[0].features) == 2048
        for detection in rejected:
            keys = [c.algorithm.key for c in detection.classifications]
            assert keys == [MothClassifierBinary.get_key()]
            assert detection.classifications[0].terminal is False

    def test_no_embeddings_when_include_features_is_off(self):
        detections = self._process_frame_with_rejected_crops(111, self._make_settings())
        assert detections
        assert all(d.embeddings is None for d in detections)

    def test_empty_queue(self):
        """No tasks in queue → returns False."""
        antenna_api_server.setup_job(job_id=100, tasks=[])

        with patch_antenna_api_requests(self.antenna_client):
            result = _process_job(
                "quebec_vermont_moths_2023",
                100,
                self._make_settings(),
                device=torch.device("cpu"),
            )

        assert result is False

    def test_processes_batch_with_real_inference(self):
        """Worker fetches tasks, loads images, runs ML, posts results."""
        # Setup job with 2 test images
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
        antenna_api_server.setup_job(job_id=101, tasks=tasks)

        # Run worker
        with patch_antenna_api_requests(self.antenna_client):
            result = _process_job(
                "quebec_vermont_moths_2023",
                101,
                self._make_settings(),
                device=torch.device("cpu"),
            )

        # Validate processing succeeded
        assert result is True

        # Validate results were posted
        posted_results = antenna_api_server.get_posted_results(101)
        assert len(posted_results) == 2

        # Validate schema compliance
        for task_result in posted_results:
            assert isinstance(task_result, AntennaTaskResult)
            assert isinstance(task_result.result, PipelineResultsResponse)

            # Validate structure
            response = task_result.result
            assert response.pipeline == "quebec_vermont_moths_2023"
            assert response.total_time > 0
            assert len(response.source_images) == 1
            assert len(response.detections) >= 0  # May be 0 if no moths

    def test_handles_failed_items(self):
        """Failed image downloads produce AntennaTaskResultError."""
        tasks = [
            AntennaPipelineProcessingTask(
                id="task_fail",
                image_id="img_fail",
                image_url="http://invalid-url.test/image.jpg",
                reply_subject="reply_fail",
            )
        ]
        antenna_api_server.setup_job(job_id=102, tasks=tasks)

        with patch_antenna_api_requests(self.antenna_client):
            _process_job(
                "quebec_vermont_moths_2023",
                102,
                self._make_settings(),
                device=torch.device("cpu"),
            )

        posted_results = antenna_api_server.get_posted_results(102)
        assert len(posted_results) == 1
        assert isinstance(posted_results[0].result, AntennaTaskResultError)
        assert posted_results[0].result.error  # Error message should not be empty

    def test_mixed_batch_success_and_failures(self):
        """Batch with some successful and some failed images."""
        # One valid image, one invalid
        valid_url = get_test_image_urls(
            self.file_server, self.test_images_dir, subdir="vermont", num=1
        )[0]

        tasks = [
            AntennaPipelineProcessingTask(
                id="task_good",
                image_id="img_good",
                image_url=valid_url,
                reply_subject="reply_good",
            ),
            AntennaPipelineProcessingTask(
                id="task_bad",
                image_id="img_bad",
                image_url="http://invalid-url.test/bad.jpg",
                reply_subject="reply_bad",
            ),
        ]
        antenna_api_server.setup_job(job_id=103, tasks=tasks)

        with patch_antenna_api_requests(self.antenna_client):
            result = _process_job(
                "quebec_vermont_moths_2023",
                103,
                self._make_settings(),
                device=torch.device("cpu"),
            )

        assert result is True
        posted_results = antenna_api_server.get_posted_results(103)
        assert len(posted_results) == 2

        # One success, one error
        success_results = [
            r for r in posted_results if isinstance(r.result, PipelineResultsResponse)
        ]
        error_results = [
            r for r in posted_results if isinstance(r.result, AntennaTaskResultError)
        ]
        assert len(success_results) == 1
        assert len(error_results) == 1


# ---------------------------------------------------------------------------
# TestWorkerEndToEnd - Full workflow integration tests
# ---------------------------------------------------------------------------


class TestWorkerEndToEnd(TestCase):
    """End-to-end integration tests for complete worker workflow."""

    @classmethod
    def setUpClass(cls):
        cls.test_images_dir = pathlib.Path(TEST_IMAGES_BASE_PATH)
        cls.file_server = StaticFileTestServer(cls.test_images_dir)
        cls.file_server.start()  # Start server and keep it running for all tests
        cls.antenna_client = TestClient(antenna_app, follow_redirects=False)

    @classmethod
    def tearDownClass(cls):
        cls.file_server.stop()

    def setUp(self):
        antenna_api_server.reset()

    def _make_settings(self):
        settings = MagicMock()
        settings.antenna_api_base_url = "http://testserver/api/v2"
        settings.antenna_api_auth_token = "test-token"
        settings.antenna_api_batch_size = 2
        settings.num_workers = 0
        settings.localization_batch_size = 2  # Real integer for batch processing
        settings.include_features = False
        settings.embedding_extractor = "none"
        return settings

    def test_full_workflow_with_real_inference(self):
        """
        Complete workflow: register → fetch jobs → fetch tasks → load images →
        run detection → run classification → post results.
        """
        pipeline_slug = "quebec_vermont_moths_2023"

        # Setup project and job with 2 test images
        antenna_api_server.setup_projects([{"id": 1, "name": "Test Project"}])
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
        antenna_api_server.setup_job(job_id=200, tasks=tasks)

        with patch_antenna_api_requests(self.antenna_client):
            # Step 1: Register pipeline
            pipeline_configs = [
                PipelineConfigResponse(
                    name="Vermont Moths", slug=pipeline_slug, version=1
                )
            ]
            success, _ = register_pipelines_for_project(
                base_url="http://testserver/api/v2",
                auth_token="test-token",
                project_id=1,
                service_name="Test Worker",
                pipeline_configs=pipeline_configs,
            )
            assert success is True

            # Step 2: Get jobs
            jobs = get_jobs(
                "http://testserver/api/v2",
                "test-token",
                [pipeline_slug],
            )
            job_ids = [job_id for job_id, _ in jobs]
            assert 200 in job_ids

            # Step 3: Process job
            result = _process_job(
                pipeline_slug,
                200,
                self._make_settings(),
                device=torch.device("cpu"),
            )
            assert result is True

        # Step 4: Validate results posted
        posted_results = antenna_api_server.get_posted_results(200)
        assert len(posted_results) == 2

        # Validate all results are valid
        for task_result in posted_results:
            assert isinstance(task_result, AntennaTaskResult)
            assert task_result.reply_subject is not None

            # Should be success results
            assert isinstance(task_result.result, PipelineResultsResponse)
            response = task_result.result

            # Validate pipeline response structure
            assert response.pipeline == "quebec_vermont_moths_2023"
            assert response.total_time > 0
            assert len(response.source_images) == 1

            # Validate detections structure (may be empty if no moths)
            assert isinstance(response.detections, list)
            if response.detections:
                detection = response.detections[0]
                assert detection.bbox is not None
                assert detection.source_image_id is not None

    def test_multiple_batches_processed(self):
        """Job with more tasks than batch size processes in multiple batches."""
        # Setup job with 3 images (all available in vermont dir), batch size 2
        image_urls = get_test_image_urls(
            self.file_server, self.test_images_dir, subdir="vermont", num=3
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
        antenna_api_server.setup_job(job_id=201, tasks=tasks)

        with patch_antenna_api_requests(self.antenna_client):
            result = _process_job(
                "quebec_vermont_moths_2023",
                201,
                self._make_settings(),
                device=torch.device("cpu"),
            )

        assert result is True

        # All 3 results should be posted (batch1: 2, batch2: 1)
        posted_results = antenna_api_server.get_posted_results(201)
        assert len(posted_results) == 3

        # All should be successful
        assert all(
            isinstance(r.result, PipelineResultsResponse) for r in posted_results
        )
