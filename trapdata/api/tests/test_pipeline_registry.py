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
* a filter's pass labels are checked against its algorithm's labels before
  any algorithm loads, on both runners and when /info describes the pipeline;
* on the /process path, the request's options reach the terminal algorithm only;
* the /process path and the worker run pipeline stages with the same result.
"""

import pytest
import torch

from trapdata.antenna import worker
from trapdata.api import pipelines
from trapdata.api.models.classification import (
    InsectOrderClassifier,
    MothClassifierBinary,
    MothClassifierGlobal,
    MothClassifierQuebecVermont,
    MothClassifierUKDenmark,
)
from trapdata.api.models.localization import (
    APIAnyBugDetector_YOLO26s_Mixed_v2,
    APIMothDetector,
)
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


@pytest.mark.parametrize(
    "pipeline_slug, species_classifier",
    [
        ("anybug_mixed_v2_global_moths_2024", MothClassifierGlobal),
        ("anybug_mixed_v2_quebec_vermont_moths_2023", MothClassifierQuebecVermont),
        ("anybug_mixed_v2_uk_denmark_moths_2023", MothClassifierUKDenmark),
    ],
)
def test_anybug_species_pipelines_filter_on_the_lepidoptera_order(
    pipeline_slug, species_classifier
):
    """The AnyBug species pipelines send only detections whose top insect order
    is Lepidoptera to the species classifier. Reads class attributes only."""
    pipeline_definition = pipelines.PIPELINE_CHOICES[pipeline_slug]
    assert pipeline_definition.stages == (
        PipelineStage(algorithm=APIAnyBugDetector_YOLO26s_Mixed_v2),
        PipelineStage(algorithm=InsectOrderClassifier, pass_labels=("Lepidoptera",)),
        PipelineStage(algorithm=species_classifier, terminal=True),
    )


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


class _DetectorThatMustNotLoad(StubDetector):
    def __init__(self, *args, **kwargs):
        pytest.fail("the detector was loaded before the pass labels were checked")


@pytest.mark.parametrize(
    "load_pipeline",
    [
        lambda pipeline_definition: ProcessEndpointPipelineStageRunner(
            pipeline_definition=pipeline_definition,
            pipeline_slug="stub",
            source_images=_source_images(["d0"]),
        ),
        lambda pipeline_definition: worker.AntennaWorkerPipelineStageRunner(
            pipeline_definition=pipeline_definition, pipeline_slug="stub"
        ),
        lambda pipeline_definition: pipelines.make_pipeline_config_response(
            pipeline_definition=pipeline_definition, slug="stub"
        ),
    ],
    ids=["process_runner", "worker_runner", "info"],
)
def test_misspelled_pass_label_fails_before_any_algorithm_loads(load_pipeline):
    """A misspelled pass label would otherwise turn every detection away
    quietly. Building either runner, or describing the pipeline for /info and
    registration, raises before the detector is even constructed."""
    pipeline_definition = PipelineDefinition(
        stages=(
            PipelineStage(algorithm=_DetectorThatMustNotLoad),
            PipelineStage(
                algorithm=stub_filter("filter", {"d0": "Lepidoptera"}),
                pass_labels=("Lepidopetra",),
            ),
            PipelineStage(algorithm=stub_terminal({"d0": "Species A"}), terminal=True),
        )
    )

    with pytest.raises(
        ValueError,
        match="Pipeline stub: the filter filter.*'Lepidopetra'.*'Lepidoptera'",
    ):
        load_pipeline(pipeline_definition)


def test_registry_filters_pass_labels_their_algorithms_can_predict():
    """Reads each filter algorithm's label file, without loading its weights.
    Covers every registered pipeline, including the AnyBug pipelines that are
    offered only where Ultralytics is installed."""
    registered_pipelines = pipelines.build_pipeline_choices(
        include_anybug_pipelines=True
    )
    filter_algorithms = {
        pipeline_stage.algorithm
        for pipeline_definition in registered_pipelines.values()
        for pipeline_stage in pipeline_definition.stages
        if pipeline_stage.pass_labels is not None
    }
    assert filter_algorithms == {MothClassifierBinary, InsectOrderClassifier}
    for pipeline_slug, pipeline_definition in registered_pipelines.items():
        pipelines.require_filter_pass_labels(
            pipeline_definition=pipeline_definition, pipeline_slug=pipeline_slug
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
