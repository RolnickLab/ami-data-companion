"""Unit tests for the pipeline registry and the engine that runs pipeline stages.

The algorithms are stubbed, so no test loads detector or classifier weights.
The tests pin these rules:

* each pipeline is advertised under a name an operator can tell apart from the
  others, taken from the pipeline or its terminal algorithm;
* the registry check rejects a pipeline stage that is not an API wrapper class;
* each algorithm annotates the detections it is handed, and the engine routes
  each detection by its own label;
* a filter returns the detections it rejects with its own label marked
  non-terminal, and leaves out the detections it did not classify;
* on the /process path, the request's options reach the terminal algorithm only;
* the /process path and the worker run pipeline stages with the same result.
"""

import datetime
import gc
import weakref

import pytest
import torch

from trapdata.antenna import worker
from trapdata.api import pipelines
from trapdata.api.models.classification import APIMothClassifier, MothClassifierGlobal
from trapdata.api.models.localization import APIMothDetector, APIObjectDetector
from trapdata.api.pipelines import PIPELINE_CHOICES, ProcessEndpointPipelineStageRunner
from trapdata.api.schemas import (
    AlgorithmReference,
    BoundingBox,
    ClassificationResponse,
    DetectionResponse,
    PipelineConfigRequest,
    SourceImage,
)
from trapdata.ml.models.classification import GlobalMothSpeciesClassifier
from trapdata.ml.models.localization import (
    MothObjectDetector_FasterRCNN_2023,
    ObjectDetector,
)
from trapdata.ml.pipeline_definition import PipelineDefinition, PipelineStage

# ---------------------------------------------------------------------------
# Stub algorithms
# ---------------------------------------------------------------------------


class _StubClassifier(APIMothClassifier):
    """A classifier that loads no weights.

    It works on both paths. The /process path constructs it and
    calls ``run``; the worker path calls ``reset``, ``predict_batch``,
    ``post_process_batch`` and ``update_detection_classification``. Either way,
    each detection gets the label that ``labels`` holds for its
    ``source_image_id``. ``run`` leaves the detections in ``unread_ids``
    unlabelled but still in ``results``, as the real classifier does when a
    crop's image cannot be opened.
    """

    name = "Stub classifier"
    description = "stub classifier"
    weights_path = "https://example.invalid/classifier.pt"
    labels_path = None
    category_map: dict = {}

    key = "stub_classifier"
    labels: dict[str, str] = {}
    unread_ids: frozenset[str] = frozenset()

    def __init__(self, source_images=(), detections=(), terminal=True, **kwargs):
        self.detections = list(detections)
        self.terminal = terminal
        self.results: list[DetectionResponse] = []
        for key, value in kwargs.items():
            setattr(self, key, value)
        # Recorded on the class, because the /process path builds and drops the
        # instance inside the runner.
        type(self).received_init_kwargs = {"terminal": terminal, **kwargs}

    def _label(self, detection: DetectionResponse) -> None:
        # The real update_classification attaches the label. Every stub shares
        # one display name, so a pipeline of stubs also checks that a label
        # replaces only the earlier label with its own algorithm key.
        self.update_classification(
            detection,
            ClassificationResponse(
                classification=self.labels[detection.source_image_id],
                scores=[1.0],
                logits=[0.0],
                algorithm=AlgorithmReference(name=self.name, key=self.get_key()),
                terminal=self.terminal,
                timestamp=datetime.datetime.now(),
            ),
        )

    def run(self) -> list[DetectionResponse]:
        for detection in self.detections:
            if detection.source_image_id not in self.unread_ids:
                self._label(detection)
        self.results = self.detections
        return self.results

    def get_transforms(self):
        return lambda crop: torch.zeros(3, 4, 4)

    def predict_batch(self, batch):
        return batch

    def post_process_batch(self, batch_output):
        return [None for _ in batch_output]

    def update_detection_classification(
        self, seconds_per_item, image_id, detection_idx, predictions
    ):
        detection = self.detections[detection_idx]
        self._label(detection)
        return detection


class _StubDetector(APIObjectDetector, ObjectDetector):
    """A detector that loads no weights and finds one 16x16 box per image, on
    both paths: ``run`` for the source images it was built with, ``detect`` for
    a batch of 16x16 image tensors."""

    name = "Stub detector"
    description = "stub detector"
    weights_path = "https://example.invalid/detector.pt"
    labels_path = None
    category_map = {0: "object"}

    def __init__(self, source_images=(), **kwargs):
        self.source_images = list(source_images)
        self.results: list[DetectionResponse] = []

    key = "stub-detector"

    def run(self) -> list[DetectionResponse]:
        self.results = [
            self.make_detection(
                source_image.id, BoundingBox(x1=0, y1=0, x2=16, y2=16), 0
            )
            for source_image in self.source_images
        ]
        return self.results

    def predict_batch(self, images):
        return list(images)

    def post_process_batch(self, batch_output):
        return [[[0, 0, 16, 16]] for _ in batch_output]

    def save_results(self, item_ids, batch_output, seconds_per_item, *args, **kwargs):
        for image_id, image_output in zip(item_ids, batch_output):
            for x1, y1, x2, y2 in image_output:
                bbox = BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
                self.results.append(
                    self.make_detection(image_id, bbox, seconds_per_item)
                )


def _stub_filter(key: str, labels: dict[str, str], **attrs) -> type[_StubClassifier]:
    return type(
        f"Filter_{key}", (_StubClassifier,), {"key": key, "labels": labels, **attrs}
    )


def _stub_terminal(labels: dict[str, str], **attrs) -> type[_StubClassifier]:
    return type(
        "Terminal", (_StubClassifier,), {"key": "species", "labels": labels, **attrs}
    )


def _stub_pipeline_definition(
    filter_algorithm: type[_StubClassifier],
    terminal_algorithm: type[_StubClassifier],
    pass_labels=("pass",),
    **kwargs,
) -> PipelineDefinition:
    return PipelineDefinition(
        (
            PipelineStage(_StubDetector),
            PipelineStage(filter_algorithm, pass_labels=pass_labels),
            PipelineStage(terminal_algorithm, terminal=True),
        ),
        **kwargs,
    )


def _source_images(image_ids: list[str]) -> list[SourceImage]:
    return [
        SourceImage(id=image_id, url=f"https://example.invalid/{image_id}.jpg")
        for image_id in image_ids
    ]


def _run_like_process(pipeline_definition, image_ids, config=None):
    """Run every pipeline stage as the /process path does. The stub detector
    finds one detection per image, named by the image id."""
    pipeline_stage_runner = ProcessEndpointPipelineStageRunner(
        pipeline_definition=pipeline_definition,
        pipeline_slug="stub",
        config=config,
        source_images=_source_images(image_ids),
    )
    return pipeline_stage_runner.run_pipeline_stages()


def _run_like_worker(pipeline_definition, image_ids):
    """Run every pipeline stage as the worker does, on 16x16 image tensors."""
    pipeline_stage_runner = worker.AntennaWorkerPipelineStageRunner(
        pipeline_definition=pipeline_definition, pipeline_slug="stub"
    )
    return pipeline_stage_runner.run_batch(
        images=[torch.zeros(3, 16, 16) for _ in image_ids], image_ids=list(image_ids)
    )


def _labels(detection: DetectionResponse) -> dict[str, tuple[str, bool]]:
    return {
        c.algorithm.key: (c.classification, c.terminal)
        for c in detection.classifications
    }


# ---------------------------------------------------------------------------
# Advertised configuration
# ---------------------------------------------------------------------------


def test_config_response_name_comes_from_the_pipeline_or_its_terminal():
    """A pipeline's own name and description are advertised when set; otherwise
    the terminal algorithm's are. The builder lists one algorithm per pipeline
    stage."""
    filter_algorithm, terminal_algorithm = _stub_filter("filter", {}), _stub_terminal(
        {}
    )

    named = pipelines.make_pipeline_config_response(
        _stub_pipeline_definition(
            filter_algorithm,
            terminal_algorithm,
            name="Custom name",
            description="Custom text",
        ),
        slug="stub",
    )
    unnamed = pipelines.make_pipeline_config_response(
        _stub_pipeline_definition(filter_algorithm, terminal_algorithm), slug="stub"
    )

    assert (named.name, named.description) == ("Custom name", "Custom text")
    assert (unnamed.name, unnamed.description) == (
        terminal_algorithm.name,
        terminal_algorithm.description,
    )
    assert [a.key for a in unnamed.algorithms] == ["stub-detector", "filter", "species"]


def test_every_pipeline_advertises_a_distinct_name():
    """Two pipelines with the same advertised name look identical in the
    platform's picker. Reads class attributes only, so no weights load."""
    slug_by_name: dict[str, str] = {}
    for slug, pipeline_definition in PIPELINE_CHOICES.items():
        advertised = (
            pipeline_definition.name or pipeline_definition.terminal_algorithm.name
        )
        assert advertised not in slug_by_name, (
            f"{slug!r} and {slug_by_name[advertised]!r} both advertise the name "
            f"{advertised!r}; set PipelineDefinition.name on one of them"
        )
        slug_by_name[advertised] = slug


def test_every_registry_entry_is_detector_optional_moth_filter_terminal():
    """Each pipeline on offer runs the moth detector, then the binary moth filter
    or nothing, then one terminal classifier. Reads the registry only, so no
    weights load."""
    for slug, pipeline_definition in PIPELINE_CHOICES.items():
        detector_stage, *middle_stages, terminal_stage = pipeline_definition.stages
        assert detector_stage == pipelines.MOTH_DETECTOR, slug
        assert middle_stages in ([], [pipelines.MOTH_FILTER]), slug
        assert terminal_stage.terminal, slug


# ---------------------------------------------------------------------------
# Registry check
# ---------------------------------------------------------------------------


def test_registry_check_requires_api_wrapper_classes():
    """A registry entry built from ML-layer classes alone is rejected with a
    message that names the API class to subclass."""
    ml_detector = PipelineDefinition(
        (
            PipelineStage(MothObjectDetector_FasterRCNN_2023),
            PipelineStage(MothClassifierGlobal, terminal=True),
        )
    )
    with pytest.raises(TypeError, match="APIObjectDetector"):
        pipelines._require_api_pipeline_stage_classes(
            pipeline_slug="ml_detector", pipeline_definition=ml_detector
        )

    ml_classifier = PipelineDefinition(
        (
            PipelineStage(APIMothDetector),
            PipelineStage(GlobalMothSpeciesClassifier, terminal=True),
        )
    )
    with pytest.raises(TypeError, match="APIMothClassifier"):
        pipelines._require_api_pipeline_stage_classes(
            pipeline_slug="ml_classifier", pipeline_definition=ml_classifier
        )


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


def test_each_detection_keeps_its_own_labels():
    """Rejected detections in the middle of the batch do not move labels onto
    their neighbours. A rejected detection comes back with the filter's label
    only, marked non-terminal, with the filter's scores as it returned them. A
    passed detection the terminal algorithm could not read is returned with its
    filter label only."""
    filter_algorithm = _stub_filter(
        "filter",
        {"d0": "pass", "d1": "reject-1", "d2": "pass", "d3": "reject-3", "d4": "pass"},
    )
    terminal_algorithm = _stub_terminal(
        {"d0": "Species A", "d2": "Species C", "d4": "Species E"},
        unread_ids=frozenset({"d2"}),
    )

    returned = _run_like_process(
        _stub_pipeline_definition(filter_algorithm, terminal_algorithm),
        [f"d{i}" for i in range(5)],
    )
    by_id = {d.source_image_id: _labels(d) for d in returned}

    assert sorted(by_id) == ["d0", "d1", "d2", "d3", "d4"]
    assert len(returned) == 5
    assert by_id["d0"] == {"filter": ("pass", False), "species": ("Species A", True)}
    assert by_id["d1"] == {"filter": ("reject-1", False)}
    assert by_id["d2"] == {"filter": ("pass", False)}
    assert by_id["d3"] == {"filter": ("reject-3", False)}
    assert by_id["d4"] == {"filter": ("pass", False), "species": ("Species E", True)}
    [rejected] = next(d for d in returned if d.source_image_id == "d1").classifications
    assert rejected.scores == [1.0]


def test_filter_leaves_out_detections_it_did_not_classify():
    """A detection the filter did not label (its crop's image could not be
    opened) is neither passed on nor returned, as for the binary moth filter."""
    filter_algorithm = _stub_filter(
        "filter", {"d0": "pass", "d1": "pass"}, unread_ids=frozenset({"d1"})
    )
    terminal_algorithm = _stub_terminal({"d0": "Species A", "d1": "Species B"})

    returned = _run_like_process(
        _stub_pipeline_definition(filter_algorithm, terminal_algorithm),
        ["d0", "d1"],
    )

    assert [d.source_image_id for d in returned] == ["d0"]


def test_request_config_reaches_only_the_terminal_algorithm():
    """On the /process path, each algorithm learns ``terminal`` from its
    pipeline stage, and only the terminal algorithm receives the request's
    ``example_config_param``."""
    filter_algorithm = _stub_filter("filter", {"d0": "pass"})
    terminal_algorithm = _stub_terminal({"d0": "x"})

    _run_like_process(
        _stub_pipeline_definition(filter_algorithm, terminal_algorithm),
        ["d0"],
        config=PipelineConfigRequest(example_config_param=3),
    )

    assert filter_algorithm.received_init_kwargs["terminal"] is False
    assert "example_config_param" not in filter_algorithm.received_init_kwargs
    assert terminal_algorithm.received_init_kwargs["terminal"] is True
    assert terminal_algorithm.received_init_kwargs["example_config_param"] == 3


def test_process_and_worker_runners_give_the_same_result():
    """The /process runner (builds each algorithm, then ``run``) and the worker
    runner (preloaded algorithms, ``detect`` and ``classify`` over tensors) run
    every pipeline stage, detector included, to the same detections with the
    same labels and terminal flags."""
    labels = {"d0": "pass", "d1": "reject", "d2": "pass"}
    pipeline_definition = _stub_pipeline_definition(
        _stub_filter("filter", labels),
        _stub_terminal({"d0": "Species A", "d2": "Species C"}),
    )
    ids = list(labels)

    from_process = _run_like_process(pipeline_definition, ids)
    from_worker = _run_like_worker(pipeline_definition, ids)

    def summary(detections):
        return [(d.source_image_id, d.bbox, _labels(d)) for d in detections]

    assert summary(from_process) == summary(from_worker)
    assert len(from_process) == 3


# ---------------------------------------------------------------------------
# Worker batch path
# ---------------------------------------------------------------------------


def test_detect_returns_only_this_call_and_keeps_nothing():
    """A detector loaded once for a job is called for every batch, so each call
    returns only that batch's detections and keeps none of them."""
    detector = _StubDetector()
    detector.detect(images=[torch.zeros(3, 16, 16)], image_ids=["first"])

    detections = detector.detect(images=[torch.zeros(3, 16, 16)], image_ids=["second"])

    assert [d.source_image_id for d in detections] == ["second"]
    assert detector.results == []


def test_algorithms_clear_their_batch_when_a_call_raises():
    """A detector or classifier loaded for a whole job keeps none of a batch
    whose ``detect`` or ``classify`` call raised partway."""

    class FailingDetector(_StubDetector):
        def save_results(self, *args, **kwargs):
            super().save_results(*args, **kwargs)
            raise RuntimeError("detector failed")

    class FailingClassifier(_stub_terminal({"img0": "Species A"})):
        def post_process_batch(self, batch_output):
            raise RuntimeError("classifier failed")

    detector = FailingDetector()
    with pytest.raises(RuntimeError, match="detector failed"):
        detector.detect(images=[torch.zeros(3, 16, 16)], image_ids=["img0"])
    assert detector.results == []

    classifier = FailingClassifier()
    detections = _StubDetector().detect(
        images=[torch.zeros(3, 16, 16)], image_ids=["img0"]
    )
    with pytest.raises(RuntimeError, match="classifier failed"):
        classifier.classify(
            detections=detections, image_tensors={"img0": torch.zeros(3, 16, 16)}
        )
    assert classifier.detections == []
    assert classifier.results == []


def test_worker_runner_keeps_no_batch_alive():
    """The worker's runner lives for a whole job. After a batch call returns and
    the caller drops its references, the batch's image tensor and detections are
    collected while the runner and its algorithms stay alive, and the runner
    cannot store batch data on itself."""
    pipeline_stage_runner = worker.AntennaWorkerPipelineStageRunner(
        pipeline_definition=_stub_pipeline_definition(
            _stub_filter("filter", {"img0": "pass"}),
            _stub_terminal({"img0": "Species A"}),
        ),
        pipeline_slug="stub",
    )
    image = torch.zeros(3, 16, 16)
    detections = pipeline_stage_runner.run_batch(images=[image], image_ids=["img0"])
    image_ref, detection_ref = weakref.ref(image), weakref.ref(detections[0])

    del image, detections
    gc.collect()

    assert image_ref() is None
    assert detection_ref() is None
    assert len(pipeline_stage_runner.pipeline_algorithms) == 3
    with pytest.raises(AttributeError):
        pipeline_stage_runner.last_images = []


def test_worker_runner_rejects_repeated_image_ids():
    """A batch whose image ids repeat is rejected, naming the id, instead of
    silently processing only one of the images that share it."""
    pipeline_stage_runner = worker.AntennaWorkerPipelineStageRunner(
        pipeline_definition=_stub_pipeline_definition(
            _stub_filter("filter", {"img0": "pass"}),
            _stub_terminal({"img0": "Species A"}),
        ),
        pipeline_slug="stub",
    )
    with pytest.raises(ValueError, match=r"repeated ids: \['img0'\]"):
        pipeline_stage_runner.run_batch(
            images=[torch.zeros(3, 16, 16) for _ in range(3)],
            image_ids=["img0", "img1", "img0"],
        )


def test_worker_runner_usage_example():
    """The usage example in the worker runner's docstring runs as written, with
    a stub pipeline in place of a registry entry."""
    images, ids = [torch.zeros(3, 16, 16)], ["img0"]
    pipeline_stage_runner = worker.AntennaWorkerPipelineStageRunner(
        pipeline_definition=_stub_pipeline_definition(
            _stub_filter("filter", {"img0": "pass"}),
            _stub_terminal({"img0": "Species A"}),
        ),
        pipeline_slug="stub",
    )
    detections = pipeline_stage_runner.run_batch(images=images, image_ids=ids)
    seconds = pipeline_stage_runner.detect_seconds

    assert [d.source_image_id for d in detections] == ["img0"]
    assert seconds >= 0 and pipeline_stage_runner.n_items == 1


def test_worker_batch_splits_binary_labels_with_stub_models():
    """With stub models, ``_process_batch`` posts a non-moth detection with only
    its non-terminal binary label, and a moth detection with the non-terminal
    binary label plus the terminal species label."""
    pipeline_definition = _stub_pipeline_definition(
        _stub_filter("binary", {"img0": "moth", "img1": "nonmoth", "img2": "moth"}),
        _stub_terminal({"img0": "Species A", "img2": "Species B"}),
        pass_labels=("moth",),
    )
    image_ids = ["img0", "img1", "img2"]
    batch = {
        "images": [torch.zeros(3, 16, 16) for _ in image_ids],
        "image_ids": image_ids,
        "reply_subjects": [f"reply_{i}" for i in image_ids],
        "image_urls": [f"http://example.com/{i}.jpg" for i in image_ids],
        "failed_items": [],
    }

    n_items, n_detections, batch_results, _, _ = worker._process_batch(
        batch=batch,
        batch_num=0,
        pipeline_stage_runner=worker.AntennaWorkerPipelineStageRunner(
            pipeline_definition=pipeline_definition,
            pipeline_slug="quebec_vermont_moths_2023",
        ),
    )

    assert (n_items, n_detections) == (3, 3)
    by_subject = {r.reply_subject: r.result for r in batch_results}
    [d1] = by_subject["reply_img1"].detections
    assert _labels(d1) == {"binary": ("nonmoth", False)}
    [d0] = by_subject["reply_img0"].detections
    assert _labels(d0) == {
        "binary": ("moth", False),
        "species": ("Species A", True),
    }
