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
* a pipeline stage without pass labels passes every detection on, and a
  pipeline without a terminal stage returns each detection once;
* every registered filter passes only labels its algorithm can predict;
* on the /process path, the request's options reach the terminal algorithm only;
* the /process path and the worker run pipeline stages with the same result.
"""

import pytest
import torch

from trapdata.antenna import worker
from trapdata.api import pipelines
from trapdata.api.models.classification import MothClassifierGlobal
from trapdata.api.models.localization import APIMothDetector
from trapdata.api.pipelines import PIPELINE_CHOICES, ProcessEndpointPipelineStageRunner
from trapdata.api.schemas import PipelineConfigRequest, SourceImage
from trapdata.api.tests.stub_algorithms import (
    StubDetector,
    labels_by_algorithm_key,
    stub_filter,
    stub_pipeline_definition,
    stub_terminal,
)
from trapdata.ml.models.classification import GlobalMothSpeciesClassifier
from trapdata.ml.models.localization import MothObjectDetector_FasterRCNN_2023
from trapdata.ml.pipeline_definition import PipelineDefinition, PipelineStage

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Advertised configuration
# ---------------------------------------------------------------------------


def test_config_response_name_comes_from_the_pipeline_or_its_terminal():
    """A pipeline's own name and description are advertised when set; otherwise
    the terminal algorithm's are. The builder lists one algorithm per pipeline
    stage."""
    filter_algorithm, terminal_algorithm = stub_filter("filter", {}), stub_terminal({})

    named = pipelines.make_pipeline_config_response(
        stub_pipeline_definition(
            filter_algorithm,
            terminal_algorithm,
            name="Custom name",
            description="Custom text",
        ),
        slug="stub",
    )
    unnamed = pipelines.make_pipeline_config_response(
        stub_pipeline_definition(filter_algorithm, terminal_algorithm), slug="stub"
    )

    assert (named.name, named.description) == ("Custom name", "Custom text")
    assert (unnamed.name, unnamed.description) == (
        terminal_algorithm.name,
        terminal_algorithm.description,
    )
    assert [a.key for a in unnamed.algorithms] == ["stub-detector", "filter", "species"]


def test_algorithm_link_is_the_model_card_when_one_is_published():
    """An algorithm with a published model card links to it; the others link to
    their weights file."""
    with_card = stub_terminal({}, model_card_url="https://doi.org/10.0000/example")
    without_card = stub_terminal({})

    assert (
        pipelines.make_algorithm_config_response(with_card()).uri
        == "https://doi.org/10.0000/example"
    )
    assert (
        pipelines.make_algorithm_config_response(without_card()).uri
        == without_card.weights_path
    )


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
    filter_algorithm = stub_filter(
        "filter",
        {"d0": "pass", "d1": "reject-1", "d2": "pass", "d3": "reject-3", "d4": "pass"},
    )
    terminal_algorithm = stub_terminal(
        {"d0": "Species A", "d2": "Species C", "d4": "Species E"},
        unread_ids=frozenset({"d2"}),
    )

    returned = _run_like_process(
        stub_pipeline_definition(filter_algorithm, terminal_algorithm),
        [f"d{i}" for i in range(5)],
    )
    by_id = {d.source_image_id: labels_by_algorithm_key(d) for d in returned}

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
    filter_algorithm = stub_filter(
        "filter", {"d0": "pass", "d1": "pass"}, unread_ids=frozenset({"d1"})
    )
    terminal_algorithm = stub_terminal({"d0": "Species A", "d1": "Species B"})

    returned = _run_like_process(
        stub_pipeline_definition(filter_algorithm, terminal_algorithm),
        ["d0", "d1"],
    )

    assert [d.source_image_id for d in returned] == ["d0"]


def test_registered_filters_pass_only_labels_their_algorithm_can_predict():
    """A pass label that matches none of the model's labels would turn every
    detection away without an error. Reads each filter algorithm's label file,
    not its weights."""
    filter_stages = [
        (pipeline_slug, pipeline_stage)
        for pipeline_slug, pipeline_definition in PIPELINE_CHOICES.items()
        for pipeline_stage in pipeline_definition.stages
        if pipeline_stage.pass_labels is not None
    ]
    assert filter_stages
    for pipeline_slug, pipeline_stage in filter_stages:
        algorithm_class = pipeline_stage.algorithm
        # get_labels reads only class attributes, so no weights are loaded.
        labels = algorithm_class.__new__(algorithm_class).get_labels(
            algorithm_class.labels_path
        )
        # Each pass label must match exactly one of the model's labels, by
        # the filter's own letter-case rule.
        matched_labels = [
            label
            for label in labels.values()
            if pipeline_stage.passes_label(label=label)
        ]
        assert len(matched_labels) == len(pipeline_stage.pass_labels), (
            f"{pipeline_slug}: pass labels {pipeline_stage.pass_labels} match "
            f"the model labels {matched_labels}"
        )


def test_request_config_reaches_only_the_terminal_algorithm():
    """On the /process path, each algorithm learns ``terminal`` from its
    pipeline stage, and only the terminal algorithm receives the request's
    ``example_config_param``."""
    filter_algorithm = stub_filter("filter", {"d0": "pass"})
    terminal_algorithm = stub_terminal({"d0": "x"})

    _run_like_process(
        stub_pipeline_definition(filter_algorithm, terminal_algorithm),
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
    pipeline_definition = stub_pipeline_definition(
        stub_filter("filter", labels),
        stub_terminal({"d0": "Species A", "d2": "Species C"}),
    )
    ids = list(labels)

    from_process = _run_like_process(pipeline_definition, ids)
    from_worker = _run_like_worker(pipeline_definition, ids)

    def summary(detections):
        return [
            (d.source_image_id, d.bbox, labels_by_algorithm_key(d)) for d in detections
        ]

    assert summary(from_process) == summary(from_worker)
    assert len(from_process) == 3


# ---------------------------------------------------------------------------
# Pipeline stages without pass labels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("run", [_run_like_process, _run_like_worker])
def test_stage_without_pass_labels_passes_every_detection_on(run):
    """A classifier without pass labels that is not terminal labels every
    detection, marked non-terminal, and hands all of them to the terminal
    stage. Each detection is returned once, on both runner paths."""
    pipeline_definition = PipelineDefinition(
        stages=(
            PipelineStage(algorithm=StubDetector),
            PipelineStage(algorithm=stub_filter("extra", {"d0": "a", "d1": "b"})),
            PipelineStage(
                algorithm=stub_terminal({"d0": "Species A", "d1": "Species B"}),
                terminal=True,
            ),
        )
    )

    returned = run(pipeline_definition, ["d0", "d1"])

    assert [labels_by_algorithm_key(d) for d in returned] == [
        {"extra": ("a", False), "species": ("Species A", True)},
        {"extra": ("b", False), "species": ("Species B", True)},
    ]


def test_pipeline_without_terminal_stage_returns_each_detection_once():
    """A pipeline whose last stage is neither a filter nor terminal is valid,
    and returns every detection once with that stage's non-terminal label."""
    pipeline_definition = PipelineDefinition(
        stages=(
            PipelineStage(algorithm=StubDetector),
            PipelineStage(algorithm=stub_filter("extra", {"d0": "a", "d1": "b"})),
        ),
        name="Stub pipeline without a terminal stage",
        description="Labels every detection and marks no label terminal.",
    )

    returned = _run_like_process(pipeline_definition, ["d0", "d1"])

    assert [(d.source_image_id, labels_by_algorithm_key(d)) for d in returned] == [
        ("d0", {"extra": ("a", False)}),
        ("d1", {"extra": ("b", False)}),
    ]


def test_filter_then_stage_without_pass_labels_and_no_terminal_stage():
    """A detection the filter turns away is returned once with only the
    filter's label; a passed detection is returned once after the last stage,
    with both labels."""
    pipeline_definition = PipelineDefinition(
        stages=(
            PipelineStage(algorithm=StubDetector),
            PipelineStage(
                algorithm=stub_filter("filter", {"d0": "pass", "d1": "reject"}),
                pass_labels=("pass",),
            ),
            PipelineStage(algorithm=stub_filter("extra", {"d0": "a", "d1": "b"})),
        ),
        name="Stub pipeline without a terminal stage",
        description="Labels every detection and marks no label terminal.",
    )

    returned = _run_like_process(pipeline_definition, ["d0", "d1"])

    assert sorted(
        (d.source_image_id, labels_by_algorithm_key(d)) for d in returned
    ) == [
        ("d0", {"filter": ("pass", False), "extra": ("a", False)}),
        ("d1", {"filter": ("reject", False)}),
    ]
