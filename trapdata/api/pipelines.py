"""
Which pipelines this service offers and how one runs. The API server and the Antenna
worker both run pipelines through the functions here.
"""

import typing

from ..common.logs import logger
from ..ml.models.base import InferenceBaseClass
from ..ml.models.localization import ObjectDetector
from ..ml.pipeline_definition import IntermediateStage, PipelineDefinition
from ..ml.utils import resolve_model_url
from . import settings
from .models.classification import (
    APIMothClassifier,
    InsectOrderClassifier,
    MothClassifierBinary,
    MothClassifierGlobal,
    MothClassifierPanama,
    MothClassifierPanama2024,
    MothClassifierQuebecVermont,
    MothClassifierTuringAnguilla,
    MothClassifierTuringCostaRica,
    MothClassifierTuringKenyaUganda,
    MothClassifierUKDenmark,
)
from .models.localization import APIMothDetector, APIObjectDetector
from .schemas import (
    AlgorithmCategoryMapResponse,
    AlgorithmConfigResponse,
    DetectionResponse,
    PipelineConfigRequest,
    PipelineConfigResponse,
    SourceImage,
)

# The binary moth/non-moth filter used by every species pipeline: only "moth"
# detections proceed; everything else is returned tagged non-moth.
BINARY_MOTH_FILTER = IntermediateStage(
    classifier=MothClassifierBinary,
    pass_labels=(MothClassifierBinary.positive_binary_label,),
)

PIPELINE_CHOICES: dict[str, PipelineDefinition] = {
    "panama_moths_2023": PipelineDefinition(
        APIMothDetector, MothClassifierPanama, (BINARY_MOTH_FILTER,)
    ),
    "panama_moths_2024": PipelineDefinition(
        APIMothDetector, MothClassifierPanama2024, (BINARY_MOTH_FILTER,)
    ),
    "quebec_vermont_moths_2023": PipelineDefinition(
        APIMothDetector, MothClassifierQuebecVermont, (BINARY_MOTH_FILTER,)
    ),
    "uk_denmark_moths_2023": PipelineDefinition(
        APIMothDetector, MothClassifierUKDenmark, (BINARY_MOTH_FILTER,)
    ),
    "costa_rica_moths_turing_2024": PipelineDefinition(
        APIMothDetector, MothClassifierTuringCostaRica, (BINARY_MOTH_FILTER,)
    ),
    "anguilla_moths_turing_2024": PipelineDefinition(
        APIMothDetector, MothClassifierTuringAnguilla, (BINARY_MOTH_FILTER,)
    ),
    "kenya-uganda_moths_turing_2024": PipelineDefinition(
        APIMothDetector, MothClassifierTuringKenyaUganda, (BINARY_MOTH_FILTER,)
    ),
    "global_moths_2024": PipelineDefinition(
        APIMothDetector, MothClassifierGlobal, (BINARY_MOTH_FILTER,)
    ),
    # The binary and order classifiers are themselves terminal, with no upstream
    # gate: the stage list is the single source of truth for whether a binary
    # filter runs.
    "moth_binary": PipelineDefinition(APIMothDetector, MothClassifierBinary),
    "insect_orders_2025": PipelineDefinition(APIMothDetector, InsectOrderClassifier),
}


def _require_api_stage_classes(slug: str, pipeline: PipelineDefinition) -> None:
    """Raise TypeError unless every stage of a registry entry is an API wrapper
    class, because the stage engine and the /info builders use their API members.
    """
    detector = pipeline.detector
    if not (
        issubclass(detector, APIObjectDetector) and issubclass(detector, ObjectDetector)
    ):
        raise TypeError(
            f"Pipeline {slug!r}: the detector must subclass APIObjectDetector and an "
            f"ObjectDetector, like APIMothDetector; got {detector!r}"
        )
    classifiers = [stage.classifier for stage in pipeline.intermediates]
    for classifier in [*classifiers, pipeline.terminal]:
        if not issubclass(classifier, APIMothClassifier):
            raise TypeError(
                f"Pipeline {slug!r}: every classifier must subclass "
                f"APIMothClassifier; got {classifier!r}"
            )


for _slug, _pipeline in PIPELINE_CHOICES.items():
    _require_api_stage_classes(_slug, _pipeline)


def parse_pipeline_setting(value: str) -> list[str]:
    """Split the AMI_PIPELINES setting, a comma-separated list of slugs, into slugs."""
    return [slug.strip() for slug in value.split(",") if slug.strip()]


def select_pipelines(
    slugs: list[str] | None = None,
) -> dict[str, PipelineDefinition]:
    """
    Return the pipelines this service offers, keyed by slug.

    Offering a pipeline means downloading and loading its models to describe it, which
    takes time, so a deployment can offer a subset. The slugs come from the argument when one is given,
    such as the worker's --pipeline option, and otherwise from the AMI_PIPELINES
    setting, a comma-separated list. When neither names a pipeline, every pipeline in
    PIPELINE_CHOICES is offered. An unknown slug raises ValueError, so a typo stops
    the service at startup instead of quietly leaving a pipeline out.
    """
    from_setting = slugs is None
    if slugs is None:
        slugs = parse_pipeline_setting(settings.pipelines)
    if not slugs:
        return dict(PIPELINE_CHOICES)
    unknown = [slug for slug in slugs if slug not in PIPELINE_CHOICES]
    if unknown:
        where = " in the AMI_PIPELINES setting" if from_setting else ""
        raise ValueError(
            f"Unknown pipeline(s){where}: {', '.join(unknown)}. "
            f"Must be one of: {', '.join(PIPELINE_CHOICES)}"
        )
    return {slug: PIPELINE_CHOICES[slug] for slug in slugs}


def top_label_for_algorithm(
    detection: DetectionResponse, algorithm_key: str
) -> str | None:
    """Return the top predicted label assigned to ``detection`` by the algorithm
    with ``algorithm_key``, or ``None`` if that algorithm did not classify it.
    Used by the intermediate gates to decide which detections proceed.
    """
    for classification in detection.classifications:
        if classification.algorithm.key == algorithm_key:
            return classification.classification
    return None


def make_category_map_response(
    model: APIMothDetector | APIMothClassifier,
) -> AlgorithmCategoryMapResponse:
    categories_sorted_by_index = sorted(model.category_map.items(), key=lambda x: x[0])
    # as list of dicts:
    categories_sorted_by_index = [
        {
            "index": index,
            "label": label,
            "taxon_rank": model.default_taxon_rank,
        }
        for index, label in categories_sorted_by_index
    ]
    label_strings_sorted_by_index = [cat["label"] for cat in categories_sorted_by_index]
    return AlgorithmCategoryMapResponse(
        data=categories_sorted_by_index,
        labels=label_strings_sorted_by_index,
        uri=resolve_model_url(model.labels_path),
    )


def make_algorithm_response(
    model: APIMothDetector | APIMothClassifier,
) -> AlgorithmConfigResponse:
    category_map = make_category_map_response(model) if model.category_map else None
    return AlgorithmConfigResponse(
        name=model.name,
        key=model.get_key(),
        task_type=model.task_type,
        description=model.description,
        category_map=category_map,
        uri=resolve_model_url(model.weights_path),
    )


def make_algorithm_config_response(
    model: APIMothDetector | APIMothClassifier,
) -> AlgorithmConfigResponse:
    category_map = make_category_map_response(model)
    return AlgorithmConfigResponse(
        name=model.name,
        key=model.get_key(),
        task_type=model.task_type,
        description=model.description,
        category_map=category_map,
        uri=resolve_model_url(model.weights_path),
    )


def make_pipeline_config_response(
    pipeline: PipelineDefinition,
    slug: str,
) -> PipelineConfigResponse:
    """
    Create a configuration for an entire pipeline by iterating its configured
    stages: detector, any intermediate gate classifiers, then the terminal
    classifier.

    The advertised name and description come from the pipeline when it sets them
    and from the terminal classifier otherwise.
    """
    algorithms = []

    detector: APIObjectDetector = pipeline.detector(source_images=[])
    algorithms.append(make_algorithm_config_response(detector))

    for stage in pipeline.intermediates:
        gate: APIMothClassifier = stage.classifier(
            source_images=[], detections=[], terminal=False
        )
        algorithms.append(make_algorithm_config_response(gate))

    classifier: APIMothClassifier = pipeline.terminal(
        source_images=[],
        detections=[],
        batch_size=settings.classification_batch_size,
        num_workers=settings.num_workers,
        terminal=True,
    )
    algorithms.append(make_algorithm_config_response(classifier))

    return PipelineConfigResponse(
        name=pipeline.name or classifier.name,
        slug=slug,
        description=pipeline.description or classifier.description,
        version=1,
        algorithms=algorithms,
    )


class RunClassifier(typing.Protocol):
    """A function that runs one classifier on the given detections.

    It attaches the classifier's label to each detection in place and returns
    the classifier instance with ``results`` set to the detections it
    classified. ``terminal`` says whether the classifier is the pipeline's last
    one, and ``options`` holds the per-request options from stage_options.
    """

    def __call__(
        self,
        *,
        classifier_class: type[InferenceBaseClass],
        detections: list[DetectionResponse],
        terminal: bool,
        options: dict[str, typing.Any],
    ) -> APIMothClassifier:
        ...


def stage_options(
    config: PipelineConfigRequest, terminal: bool
) -> dict[str, typing.Any]:
    """Return the per-request options for one classifier stage.

    This is the only place that maps a request's config onto the classifiers, so
    the /process path and the worker give a classifier the same options. ``example_config_param`` goes
    to the terminal classifier only.
    """
    if terminal:
        return {"example_config_param": config.example_config_param}
    return {}


def make_run_classifier_from_urls(source_images: list[SourceImage]) -> RunClassifier:
    """Return the function that runs one classifier on the /process path. It
    constructs the classifier with its options as keyword arguments and reads
    each crop's image from its URL.
    """

    def run_classifier(
        *,
        classifier_class: type[InferenceBaseClass],
        detections: list[DetectionResponse],
        terminal: bool,
        options: dict[str, typing.Any],
    ) -> APIMothClassifier:
        kwargs: dict = {
            "source_images": source_images,
            "detections": detections,
            "batch_size": settings.classification_batch_size,
            "num_workers": settings.num_workers,
            # "single": True if len(detections) == 1 else False,
            # @TODO solve issues with reading images in multiprocessing
            "single": True,
            "terminal": terminal,
            **options,
        }
        classifier: APIMothClassifier = classifier_class(**kwargs)
        classifier.run()
        return classifier

    return run_classifier


def run_classification_stages(
    pipeline: PipelineDefinition,
    detector_results: list[DetectionResponse],
    config: PipelineConfigRequest,
    run_classifier: RunClassifier,
    algorithms_used: dict[str, AlgorithmConfigResponse] | None = None,
) -> list[DetectionResponse]:
    """Run each intermediate gate, then the terminal classifier, and return the
    detections to report.

    This is the classification engine for both the /process path and the
    worker, so the two paths cannot drift. Only how one classifier runs differs
    between them, and ``run_classifier`` supplies that. Each classifier receives
    its per-request options from ``stage_options``.

    Stages annotate the detections they are handed in place, and the gate split
    routes each detection by its own top label from that gate:

    * a detection in the gate's ``pass_labels`` goes on to the next stage;
    * any other labelled detection is returned with the gate's label, marked
      non-terminal;
    * a detection the gate did not label (its crop could not be read) is left
      out, with a warning.

    The terminal stage's ``results`` are returned as they are. When
    ``algorithms_used`` is given, it is filled in place with each stage's
    algorithm description.
    """
    num_pre_filter = len(detector_results)
    detections_to_return: list[DetectionResponse] = []
    # Detections that survive every gate so far and continue to the next stage.
    detections_for_next_stage: list[DetectionResponse] = detector_results

    for stage in pipeline.intermediates:
        gate = run_classifier(
            classifier_class=stage.classifier,
            detections=detections_for_next_stage,
            terminal=False,
            options=stage_options(config, terminal=False),
        )
        if algorithms_used is not None:
            algorithms_used[gate.get_key()] = make_algorithm_response(gate)

        passing: list[DetectionResponse] = []
        non_passing: list[DetectionResponse] = []
        num_unlabelled = 0
        for detection in gate.results:
            top_label = top_label_for_algorithm(detection, gate.get_key())
            if top_label is None:
                num_unlabelled += 1
            elif top_label in stage.pass_labels:
                passing.append(detection)
            else:
                non_passing.append(detection)
        if num_unlabelled:
            logger.warning(
                f"{gate.name}: left out {num_unlabelled} detections that it did "
                "not classify"
            )
        logger.info(
            f"{gate.name}: {len(passing)} of {len(gate.results)} detections "
            f"passed the {stage.pass_labels} gate"
        )
        detections_to_return += non_passing
        detections_for_next_stage = passing

    logger.info(
        f"Sending {len(detections_for_next_stage)} of {num_pre_filter} "
        "detections to the terminal classifier"
    )

    classifier = run_classifier(
        classifier_class=pipeline.terminal,
        detections=detections_for_next_stage,
        terminal=True,
        options=stage_options(config, terminal=True),
    )
    if algorithms_used is not None:
        algorithms_used[classifier.get_key()] = make_algorithm_response(classifier)

    detections_to_return += classifier.results
    return detections_to_return


def detect_from_urls(
    pipeline: PipelineDefinition,
    source_images: list[SourceImage],
    algorithms_used: dict[str, AlgorithmConfigResponse],
) -> list[DetectionResponse]:
    """Run the pipeline's detector on the /process path, reading each source
    image from its URL, and return its detections. ``algorithms_used`` is filled
    in place.
    """
    detector: APIObjectDetector = pipeline.detector(
        source_images=source_images,
        batch_size=settings.localization_batch_size,
        num_workers=settings.num_workers,
        # single=True if len(source_images) == 1 else False,
        single=True,  # @TODO solve issues with reading images in multiprocessing
    )
    detector_results = detector.run()
    algorithms_used[detector.get_key()] = make_algorithm_response(detector)
    return detector_results
