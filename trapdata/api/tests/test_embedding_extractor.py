"""BioCLIP embeddings for every detection.

Tracking compares vectors from one feature extractor across captures, so every
detection needs one, whatever the moth/non-moth filter made of it, and none may gain a
classification from it.

The BioCLIP backbone is replaced by a small deterministic encoder, so these tests never
download it. The detector and classifiers are real, as in the other API tests.
"""

import pathlib
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import pytest
import torch
import torchvision
from fastapi.testclient import TestClient

from trapdata.api import api
from trapdata.api.api import (
    PipelineChoice,
    PipelineRequest,
    PipelineResponse,
    app,
    make_pipeline_config_response,
)
from trapdata.api.models.feature_extraction import APIBioCLIP25FeatureExtractor
from trapdata.api.schemas import PipelineConfigRequest, SourceImageRequest
from trapdata.api.tests.image_server import StaticFileTestServer
from trapdata.ml.models.bioclip import BioCLIPFeatureExtractor
from trapdata.tests import TEST_IMAGES_BASE_PATH

EXTRACTOR_KEY = "bioclip_2_5_embeddings"
DIM = APIBioCLIP25FeatureExtractor.embedding_dim
# The binary filter rejects some of the detections in this frame.
IMAGE = "panama/01-20231110214539-snapshot.jpg"
CLASSIFIER_PIPELINE = "quebec_vermont_moths_2023"
REAL_LOAD_BACKBONE = BioCLIPFeatureExtractor.load_backbone


class FakeEncoder(torch.nn.Module):
    """Map a crop to a unit vector that depends on its pixels, like the real encoder."""

    def __init__(self):
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.projection = torch.randn(3 * 8 * 8, DIM, generator=generator)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        pooled = torch.nn.functional.adaptive_avg_pool2d(images, 8).flatten(1)
        features = pooled @ self.projection.to(images.device)
        return features / features.norm(dim=-1, keepdim=True)


def fake_backbone(self):
    transform = torchvision.transforms.Compose(
        [torchvision.transforms.Resize((32, 32)), torchvision.transforms.ToTensor()]
    )
    return FakeEncoder().to(self.device), transform


@pytest.fixture(autouse=True)
def no_backbone_download(monkeypatch):
    monkeypatch.setattr(BioCLIPFeatureExtractor, "load_backbone", fake_backbone)
    monkeypatch.setattr(BioCLIPFeatureExtractor, "_loaded", {})


class _APITestCase(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.file_server = StaticFileTestServer(pathlib.Path(TEST_IMAGES_BASE_PATH))
        cls.client = TestClient(app)
        cls.patches = [
            patch.object(BioCLIPFeatureExtractor, "load_backbone", fake_backbone),
            patch.object(BioCLIPFeatureExtractor, "_loaded", {}),
        ]
        for p in cls.patches:
            p.start()

    @classmethod
    def tearDownClass(cls):
        for p in cls.patches:
            p.stop()
        cls.file_server.stop()

    @classmethod
    def post(cls, request: PipelineRequest):
        with cls.file_server:
            return cls.client.post("/process", json=request.model_dump(mode="json"))

    @classmethod
    def image(cls, image_id: str = "0") -> SourceImageRequest:
        return SourceImageRequest(id=image_id, url=cls.file_server.get_url(IMAGE))


class TestEmbeddingExtractorInAClassifierPipeline(_APITestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # The service advertises the extractor, so a request may turn it on or off.
        cls.setting = patch.object(api.settings, "embedding_extractor", EXTRACTOR_KEY)
        cls.setting.start()
        cls.off = cls._run(PipelineConfigRequest(embedding_extractor=""))
        cls.on = cls._run(PipelineConfigRequest(embedding_extractor=EXTRACTOR_KEY))

    @classmethod
    def tearDownClass(cls):
        cls.setting.stop()
        super().tearDownClass()

    @classmethod
    def _run(cls, config: PipelineConfigRequest) -> PipelineResponse:
        request = PipelineRequest(
            pipeline=PipelineChoice[CLASSIFIER_PIPELINE],
            source_images=[cls.image()],
            config=config,
        )
        response = cls.post(request)
        assert response.status_code == 200, response.text
        return PipelineResponse(**response.json())

    def test_every_detection_including_rejected_ones_has_one_unit_vector(self):
        rejected = [
            d
            for d in self.on.detections
            if not any(c.terminal for c in d.classifications)
        ]
        self.assertGreater(len(rejected), 0, "fixture must include rejected crops")
        for detection in self.on.detections:
            vectors = [
                e
                for e in detection.embeddings or []
                if e.algorithm.key == EXTRACTOR_KEY
            ]
            self.assertEqual(len(vectors), 1)
            self.assertEqual(len(vectors[0].features), DIM)
            norm = torch.tensor(vectors[0].features).norm().item()
            self.assertAlmostEqual(norm, 1.0, places=4)

    def test_classifications_are_unchanged(self):
        def classifications(response):
            return {
                d.bbox.model_dump_json(): [
                    (c.algorithm.key, c.classification, c.terminal)
                    for c in d.classifications
                ]
                for d in response.detections
            }

        self.assertEqual(classifications(self.on), classifications(self.off))
        self.assertTrue(all(d.embeddings is None for d in self.off.detections))

    def test_unknown_extractor_is_rejected(self):
        request = PipelineRequest(
            pipeline=PipelineChoice[CLASSIFIER_PIPELINE],
            source_images=[self.image()],
            config=PipelineConfigRequest(embedding_extractor="not_an_extractor"),
        )
        response = self.post(request)
        self.assertEqual(response.status_code, 422)
        self.assertIn(EXTRACTOR_KEY, response.text)

    def test_an_extractor_the_pipeline_does_not_advertise_is_rejected(self):
        request = PipelineRequest(
            pipeline=PipelineChoice[CLASSIFIER_PIPELINE],
            source_images=[self.image()],
            config=PipelineConfigRequest(embedding_extractor=EXTRACTOR_KEY),
        )
        with patch.object(api.settings, "embedding_extractor", ""):
            response = self.post(request)
        self.assertEqual(response.status_code, 422)
        self.assertIn("not offered", response.text)


def test_setting_advertises_the_extractor_in_classifier_pipelines(monkeypatch):
    Classifier = api.select_pipelines(["moth_binary"])["moth_binary"]

    monkeypatch.setattr(api.settings, "embedding_extractor", "")
    keys = [a.key for a in make_pipeline_config_response(Classifier, "x").algorithms]
    assert EXTRACTOR_KEY not in keys

    monkeypatch.setattr(api.settings, "embedding_extractor", EXTRACTOR_KEY)
    algorithms = make_pipeline_config_response(Classifier, "x").algorithms
    extractor = [a for a in algorithms if a.key == EXTRACTOR_KEY]
    assert len(extractor) == 1
    assert extractor[0].task_type == "embedding"
    assert extractor[0].category_map is None
    assert extractor[0].embedding_dimensions == DIM


def test_invalid_setting_is_rejected(monkeypatch):
    monkeypatch.setattr(api.settings, "embedding_extractor", "not_an_extractor")
    with pytest.raises(ValueError, match=EXTRACTOR_KEY):
        api.resolve_embedding_extractor()


def test_backbone_is_loaded_once_per_device(monkeypatch):
    calls = []

    def counting_backbone(self):
        calls.append(self.device)
        return fake_backbone(self)

    monkeypatch.setattr(BioCLIPFeatureExtractor, "load_backbone", counting_backbone)
    first = APIBioCLIP25FeatureExtractor(source_images=[], device="cpu")
    second = APIBioCLIP25FeatureExtractor(source_images=[], device="cpu")
    assert len(calls) == 1
    assert first.model is second.model


def test_backbone_with_the_wrong_dimension_is_rejected(monkeypatch):
    class Visual:
        output_dim = DIM + 1

    class Model(torch.nn.Module):
        visual = Visual()

    monkeypatch.setattr(BioCLIPFeatureExtractor, "load_backbone", REAL_LOAD_BACKBONE)
    with patch(
        "open_clip.create_model_and_transforms", return_value=(Model(), None, None)
    ):
        with pytest.raises(ValueError, match=str(DIM)):
            APIBioCLIP25FeatureExtractor(source_images=[], device="cpu")


def test_worker_registration_never_advertises_the_extractor(monkeypatch):
    # The async worker does not run the extractor, so registering it would make
    # Antenna wait for output that never arrives.
    from trapdata.antenna import registration

    monkeypatch.setattr(api.settings, "embedding_extractor", EXTRACTOR_KEY)
    registered = []
    monkeypatch.setattr(
        registration,
        "register_pipelines_for_project",
        lambda **kwargs: registered.extend(kwargs["pipeline_configs"]) or (True, ""),
    )
    worker_settings = SimpleNamespace(
        antenna_api_base_url="http://antenna.test/api/v2",
        antenna_api_auth_token="token",
        pipelines="moth_binary",
    )
    registration.register_pipelines([1], "test service", worker_settings)

    assert [p.slug for p in registered] == ["moth_binary"]
    task_types = [a.task_type for p in registered for a in p.algorithms]
    assert "embedding" not in task_types


def test_a_classifier_with_a_backbone_declares_its_vector_length():
    """Antenna stores a model's vectors only when /info declares their length."""
    Classifier = api.select_pipelines(["global_moths_2024"])["global_moths_2024"]
    algorithms = make_pipeline_config_response(Classifier, "x").algorithms
    declared = {a.name: a.embedding_dimensions for a in algorithms}
    assert declared[Classifier.name] == 2048
    localizers = [a for a in algorithms if a.task_type == "localization"]
    assert [a.embedding_dimensions for a in localizers] == [None]
