"""Unit tests for pipeline definitions and the classification stage engine.

The model stages are stubbed, so no test loads detector or classifier weights.
The tests pin these rules:

* the /info builder emits one algorithm per stage, and each pipeline is
  advertised under a name an operator can tell apart from the others;
* a pipeline definition rejects stages of the wrong type and a classifier used
  twice;
* each stage annotates the detections it is handed, and the engine routes each
  detection by its own label;
* a gate returns the detections it rejects with its own label marked
  non-terminal, and leaves out the detections it did not classify;
* per-request options reach the stages through ``stage_options``;
* the /process stage runner and the worker stage runner give the same result.
"""

import datetime

import pytest
import torch

from trapdata.antenna import worker
from trapdata.api import api
from trapdata.api.api import (
    PIPELINE_CHOICES,
    IntermediateStage,
    PipelineDefinition,
    run_classification_stages,
)
from trapdata.api.models.base import APIInferenceBaseClass
from trapdata.api.models.classification import APIMothClassifier, MothClassifierGlobal
from trapdata.api.models.localization import APIMothDetector
from trapdata.api.schemas import (
    AlgorithmReference,
    BoundingBox,
    ClassificationResponse,
    DetectionResponse,
    PipelineConfigRequest,
)
from trapdata.ml.models.localization import ObjectDetector

# ---------------------------------------------------------------------------
# Stub stages
# ---------------------------------------------------------------------------


def _make_detection(detection_id: str) -> DetectionResponse:
    """A detection whose ``source_image_id`` doubles as its name in the tests."""
    return DetectionResponse(
        source_image_id=detection_id,
        bbox=BoundingBox(x1=0, y1=0, x2=1, y2=1),
        algorithm=AlgorithmReference(name="stub-detector", key="stub_detector"),
        timestamp=datetime.datetime.now(),
    )


class _StubStage(APIMothClassifier):
    """A classifier stage that loads no weights.

    It works with both stage runners. The /process runner constructs it and
    calls ``run``; the worker runner calls ``reset``, ``predict_batch``,
    ``post_process_batch`` and ``update_detection_classification``. Either way,
    each detection gets the label that ``labels`` holds for its
    ``source_image_id``. ``run`` leaves the detections in ``unread_ids``
    unlabelled but still in ``results``, as the real classifier does when a
    crop's image cannot be opened.
    """

    name = "Stub stage"
    description = "stub stage"
    weights_path = "https://example.invalid/stage.pt"
    labels_path = None
    category_map: dict = {}

    algorithm_key = "stub_stage"
    labels: dict[str, str] = {}
    unread_ids: frozenset[str] = frozenset()

    def __init__(self, source_images=(), detections=(), terminal=True, **kwargs):
        self.detections = list(detections)
        self.terminal = terminal
        self.results: list[DetectionResponse] = []
        for key, value in kwargs.items():
            setattr(self, key, value)

    def get_key(self) -> str:
        return self.algorithm_key

    def _label(self, detection: DetectionResponse) -> None:
        detection.classifications = [
            c for c in detection.classifications if c.algorithm.key != self.get_key()
        ]
        detection.classifications.append(
            ClassificationResponse(
                classification=self.labels[detection.source_image_id],
                scores=[1.0],
                logits=[0.0],
                algorithm=AlgorithmReference(name=self.name, key=self.get_key()),
                terminal=self.terminal,
                timestamp=datetime.datetime.now(),
            )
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


class _StubDetector(APIInferenceBaseClass, ObjectDetector):
    """A detector that loads no weights and finds one full-frame box per image
    in a batch of 16x16 image tensors."""

    task_type = "localization"
    name = "Stub detector"
    description = "stub detector"
    weights_path = "https://example.invalid/detector.pt"
    labels_path = None
    category_map = {0: "object"}

    def __init__(self, source_images=(), **kwargs):
        self.results: list[DetectionResponse] = []

    def get_key(self) -> str:
        return "stub-detector"

    def reset(self, source_images):
        self.results = []

    def predict_batch(self, images):
        return list(images)

    def post_process_batch(self, batch_output):
        return [[[0, 0, 16, 16]] for _ in batch_output]

    def save_results(self, item_ids, batch_output, seconds_per_item, *args, **kwargs):
        for image_id, image_output in zip(item_ids, batch_output):
            for x1, y1, x2, y2 in image_output:
                self.results.append(
                    DetectionResponse(
                        source_image_id=image_id,
                        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                        algorithm=AlgorithmReference(
                            name=self.name, key=self.get_key()
                        ),
                        timestamp=datetime.datetime.now(),
                    )
                )


def _gate(key: str, labels: dict[str, str], **attrs) -> type[_StubStage]:
    return type(
        f"Gate_{key}", (_StubStage,), {"algorithm_key": key, "labels": labels, **attrs}
    )


def _terminal(labels: dict[str, str], **attrs) -> type[_StubStage]:
    return type(
        "Terminal",
        (_StubStage,),
        {"algorithm_key": "species", "labels": labels, **attrs},
    )


def _pipeline(
    gate: type[_StubStage], terminal: type[_StubStage], pass_labels=("pass",), **kwargs
) -> PipelineDefinition:
    return PipelineDefinition(
        detector=_StubDetector,
        terminal=terminal,
        intermediates=(IntermediateStage(classifier=gate, pass_labels=pass_labels),),
        **kwargs,
    )


def _run_process_engine(pipeline, detections, config=None):
    """Run the engine with the /process stage runner."""
    return run_classification_stages(
        pipeline=pipeline,
        detector_results=detections,
        config=config or PipelineConfigRequest(),
        run_stage=api._make_default_stage_runner(source_images=[]),
    )


def _labels(detection: DetectionResponse) -> dict[str, tuple[str, bool]]:
    return {
        c.algorithm.key: (c.classification, c.terminal)
        for c in detection.classifications
    }


# ---------------------------------------------------------------------------
# Advertised configuration
# ---------------------------------------------------------------------------


def test_config_response_lists_one_algorithm_per_stage():
    """The /info builder emits one algorithm per stage, in stage order. Antenna
    rejects a pipeline that advertises more than one localization algorithm.
    """
    pipeline = _pipeline(_gate("gate", {}), _terminal({}))

    config = api.make_pipeline_config_response(pipeline, slug="stub")

    assert [(a.task_type, a.key) for a in config.algorithms] == [
        ("localization", "stub-detector"),
        ("classification", "gate"),
        ("classification", "species"),
    ]


def test_config_response_name_comes_from_the_pipeline_or_its_terminal():
    """A pipeline's own name and description are advertised when set; otherwise
    the terminal classifier's are."""
    gate, terminal = _gate("gate", {}), _terminal({})

    named = api.make_pipeline_config_response(
        _pipeline(gate, terminal, name="Custom name", description="Custom text"),
        slug="stub",
    )
    unnamed = api.make_pipeline_config_response(_pipeline(gate, terminal), slug="stub")

    assert (named.name, named.description) == ("Custom name", "Custom text")
    assert (unnamed.name, unnamed.description) == (terminal.name, terminal.description)


def test_every_pipeline_advertises_a_distinct_name():
    """Two pipelines with the same advertised name look identical in the
    platform's picker. Reads class attributes only, so no weights load."""
    slug_by_name: dict[str, str] = {}
    for slug, pipeline in PIPELINE_CHOICES.items():
        advertised = pipeline.name or pipeline.terminal.name
        assert advertised not in slug_by_name, (
            f"{slug!r} and {slug_by_name[advertised]!r} both advertise the name "
            f"{advertised!r}; set PipelineDefinition.name on one of them"
        )
        slug_by_name[advertised] = slug


# ---------------------------------------------------------------------------
# Definition validation
# ---------------------------------------------------------------------------


def test_definition_rejects_stages_of_the_wrong_type():
    with pytest.raises(TypeError, match="APIInferenceBaseClass and ObjectDetector"):
        PipelineDefinition(detector=MothClassifierGlobal, terminal=MothClassifierGlobal)
    with pytest.raises(TypeError, match="APIMothClassifier"):
        PipelineDefinition(detector=APIMothDetector, terminal=APIMothDetector)
    with pytest.raises(TypeError):
        PipelineDefinition(
            detector=APIMothDetector,
            terminal=MothClassifierGlobal,
            intermediates=(APIMothDetector,),
        )
    with pytest.raises(TypeError):
        IntermediateStage(classifier=APIMothDetector, pass_labels=("moth",))
    for pass_labels in (["moth"], (), None):
        with pytest.raises(TypeError):
            IntermediateStage(classifier=MothClassifierGlobal, pass_labels=pass_labels)


def test_definition_rejects_a_classifier_used_twice():
    """The worker keeps one loaded model per classifier class, so a class may
    appear only once in a pipeline."""
    terminal = _terminal({})
    with pytest.raises(ValueError, match="only once"):
        _pipeline(terminal, terminal)
    gate = _gate("gate", {})
    with pytest.raises(ValueError, match="only once"):
        PipelineDefinition(
            detector=_StubDetector,
            terminal=terminal,
            intermediates=(
                IntermediateStage(classifier=gate, pass_labels=("pass",)),
                IntermediateStage(classifier=gate, pass_labels=("pass",)),
            ),
        )


# ---------------------------------------------------------------------------
# Stage engine
# ---------------------------------------------------------------------------


def test_each_detection_keeps_its_own_labels():
    """Rejected detections in the middle of the batch do not move labels onto
    their neighbours. A passed detection the terminal classifier could not read
    is returned with its gate label only."""
    gate = _gate(
        "gate",
        {"d0": "pass", "d1": "reject-1", "d2": "pass", "d3": "reject-3", "d4": "pass"},
    )
    terminal = _terminal(
        {"d0": "Species A", "d2": "Species C", "d4": "Species E"},
        unread_ids=frozenset({"d2"}),
    )

    returned = _run_process_engine(
        _pipeline(gate, terminal), [_make_detection(f"d{i}") for i in range(5)]
    )
    by_id = {d.source_image_id: _labels(d) for d in returned}

    assert sorted(by_id) == ["d0", "d1", "d2", "d3", "d4"]
    assert len(returned) == 5
    assert by_id["d0"] == {"gate": ("pass", False), "species": ("Species A", True)}
    assert by_id["d1"] == {"gate": ("reject-1", False)}
    assert by_id["d2"] == {"gate": ("pass", False)}
    assert by_id["d3"] == {"gate": ("reject-3", False)}
    assert by_id["d4"] == {"gate": ("pass", False), "species": ("Species E", True)}


def test_gate_leaves_out_detections_it_did_not_classify():
    """A detection the gate did not label (its crop's image could not be opened)
    is neither passed on nor returned, as for the binary moth filter."""
    gate = _gate("gate", {"d0": "pass", "d1": "pass"}, unread_ids=frozenset({"d1"}))
    terminal = _terminal({"d0": "Species A", "d1": "Species B"})

    returned = _run_process_engine(
        _pipeline(gate, terminal), [_make_detection("d0"), _make_detection("d1")]
    )

    assert [d.source_image_id for d in returned] == ["d0"]


def test_non_binary_gate_returns_rejected_detections_non_terminal():
    """Every gate follows one rule. A passed detection reaches the terminal
    classifier. A rejected detection comes back with exactly one classification,
    the gate's, marked non-terminal, with the gate's scores unchanged."""
    gate = _gate("order_gate", {"moth": "Lepidoptera", "beetle": "Coleoptera"})
    terminal = _terminal({"moth": "Some species"})

    returned = _run_process_engine(
        _pipeline(gate, terminal, pass_labels=("Lepidoptera",)),
        [_make_detection("moth"), _make_detection("beetle")],
    )
    by_id = {d.source_image_id: d for d in returned}

    [rejected] = by_id["beetle"].classifications
    assert (rejected.classification, rejected.terminal) == ("Coleoptera", False)
    assert rejected.scores == [1.0]
    assert _labels(by_id["moth"]) == {
        "order_gate": ("Lepidoptera", False),
        "species": ("Some species", True),
    }


def test_request_options_reach_every_stage_through_stage_options():
    """The terminal classifier receives ``example_config_param``; a gate
    receives no options."""
    received: dict[str, dict] = {}
    default_runner = api._make_default_stage_runner(source_images=[])

    def recording_runner(classifier_class, detections, terminal, options):
        received[classifier_class.algorithm_key] = options
        return default_runner(classifier_class, detections, terminal, options)

    run_classification_stages(
        pipeline=_pipeline(_gate("gate", {"d0": "pass"}), _terminal({"d0": "x"})),
        detector_results=[_make_detection("d0")],
        config=PipelineConfigRequest(example_config_param=3),
        run_stage=recording_runner,
    )

    assert received == {"gate": {}, "species": {"example_config_param": 3}}


def test_process_and_worker_stage_runners_give_the_same_result():
    """The /process runner (construct each stage, then ``run``) and the worker
    runner (preloaded models over image tensors) return the same detections
    with the same labels and terminal flags."""
    labels = {"d0": "pass", "d1": "reject", "d2": "pass"}
    pipeline = _pipeline(
        _gate("gate", labels), _terminal({"d0": "Species A", "d2": "Species C"})
    )
    ids = list(labels)

    from_process = _run_process_engine(pipeline, [_make_detection(i) for i in ids])
    from_worker = run_classification_stages(
        pipeline=pipeline,
        detector_results=[_make_detection(i) for i in ids],
        config=PipelineConfigRequest(),
        run_stage=worker._make_tensor_stage_runner(
            worker._build_stage_models(pipeline),
            {i: torch.zeros(3, 16, 16) for i in ids},
        ),
    )

    def summary(detections):
        return [(d.source_image_id, _labels(d)) for d in detections]

    assert summary(from_process) == summary(from_worker)
    assert len(from_process) == 3


# ---------------------------------------------------------------------------
# Worker batch path
# ---------------------------------------------------------------------------


def test_worker_batch_splits_binary_labels_with_stub_models():
    """With stub models, ``_process_batch`` posts a non-moth detection with only
    its non-terminal binary label, and a moth detection with the non-terminal
    binary label plus the terminal species label."""
    binary = _gate("binary", {"img0": "moth", "img1": "nonmoth", "img2": "moth"})
    species = _terminal({"img0": "Species A", "img2": "Species B"})
    pipeline_def = _pipeline(binary, species, pass_labels=("moth",))
    image_ids = ["img0", "img1", "img2"]
    batch = {
        "images": [torch.zeros(3, 16, 16) for _ in image_ids],
        "image_ids": image_ids,
        "reply_subjects": [f"reply_{i}" for i in image_ids],
        "image_urls": [f"http://example.com/{i}.jpg" for i in image_ids],
        "failed_items": [],
    }

    n_items, n_detections, batch_results, _, _ = worker._process_batch(
        batch,
        0,
        _StubDetector(),
        worker._build_stage_models(pipeline_def),
        pipeline_def,
        "quebec_vermont_moths_2023",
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
