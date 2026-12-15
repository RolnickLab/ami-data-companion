"""
Which pipelines this service offers and how one runs. The API server and the Antenna
worker both run pipelines through the functions here.
"""

import typing

from ..common.logs import logger
from ..ml.models.base import InferenceBaseClass
from ..ml.pipeline_definition import PipelineDefinition, PipelineStage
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
    ProcessingServiceInfoResponse,
    SourceImage,
)

# ---------------------------------------------------------------------------
# Registry: the pipelines this service can offer
# ---------------------------------------------------------------------------


MOTH_DETECTOR = PipelineStage(APIMothDetector)

# The binary moth/non-moth filter used by every species pipeline: only "moth"
# detections go on; the rest are returned with the non-moth label.
MOTH_FILTER = PipelineStage(
    MothClassifierBinary,
    pass_labels=(MothClassifierBinary.positive_binary_label,),
)


def _species_pipeline(classifier_class: type[APIMothClassifier]) -> PipelineDefinition:
    """A pipeline that detects, keeps the moths, then classifies them."""
    return PipelineDefinition(
        (MOTH_DETECTOR, MOTH_FILTER, PipelineStage(classifier_class, terminal=True))
    )


PIPELINE_CHOICES: dict[str, PipelineDefinition] = {
    "panama_moths_2023": _species_pipeline(MothClassifierPanama),
    "panama_moths_2024": _species_pipeline(MothClassifierPanama2024),
    "quebec_vermont_moths_2023": _species_pipeline(MothClassifierQuebecVermont),
    "uk_denmark_moths_2023": _species_pipeline(MothClassifierUKDenmark),
    "costa_rica_moths_turing_2024": _species_pipeline(MothClassifierTuringCostaRica),
    "anguilla_moths_turing_2024": _species_pipeline(MothClassifierTuringAnguilla),
    "kenya-uganda_moths_turing_2024": _species_pipeline(
        MothClassifierTuringKenyaUganda
    ),
    "global_moths_2024": _species_pipeline(MothClassifierGlobal),
    "moth_binary": PipelineDefinition(
        (MOTH_DETECTOR, PipelineStage(MothClassifierBinary, terminal=True))
    ),
    "insect_orders_2025": PipelineDefinition(
        (MOTH_DETECTOR, PipelineStage(InsectOrderClassifier, terminal=True))
    ),
}


def _require_api_pipeline_stage_classes(
    pipeline_slug: str, pipeline_definition: PipelineDefinition
) -> None:
    """Raise TypeError unless every pipeline stage of a registry entry uses an API
    wrapper class, because the code here calls their API members."""
    for pipeline_stage in pipeline_definition.stages:
        algorithm_class = pipeline_stage.algorithm
        if pipeline_stage.is_detector:
            if not issubclass(algorithm_class, APIObjectDetector):
                raise TypeError(
                    f"Pipeline {pipeline_slug!r}: the detector must subclass "
                    "APIObjectDetector and an ObjectDetector, like APIMothDetector; "
                    f"got {algorithm_class!r}"
                )
        elif not issubclass(algorithm_class, APIMothClassifier):
            raise TypeError(
                f"Pipeline {pipeline_slug!r}: every classifier must subclass "
                f"APIMothClassifier; got {algorithm_class!r}"
            )


for _pipeline_slug, _pipeline_definition in PIPELINE_CHOICES.items():
    _require_api_pipeline_stage_classes(
        pipeline_slug=_pipeline_slug, pipeline_definition=_pipeline_definition
    )


# ---------------------------------------------------------------------------
# Selection: the pipelines a deployment offers
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# /info: describing the offered pipelines
# ---------------------------------------------------------------------------


def make_category_map_response(
    algorithm: APIObjectDetector | APIMothClassifier,
) -> AlgorithmCategoryMapResponse:
    categories_sorted_by_index = sorted(
        algorithm.category_map.items(), key=lambda x: x[0]
    )
    # as list of dicts:
    categories_sorted_by_index = [
        {
            "index": index,
            "label": label,
            "taxon_rank": algorithm.default_taxon_rank,
        }
        for index, label in categories_sorted_by_index
    ]
    label_strings_sorted_by_index = [cat["label"] for cat in categories_sorted_by_index]
    return AlgorithmCategoryMapResponse(
        data=categories_sorted_by_index,
        labels=label_strings_sorted_by_index,
        uri=resolve_model_url(algorithm.labels_path),
    )


def make_algorithm_config_response(
    algorithm: APIObjectDetector | APIMothClassifier,
) -> AlgorithmConfigResponse:
    category_map = make_category_map_response(algorithm)
    return AlgorithmConfigResponse(
        name=algorithm.name,
        key=algorithm.get_key(),
        task_type=algorithm.task_type,
        description=algorithm.description,
        category_map=category_map,
        uri=resolve_model_url(algorithm.weights_path),
    )


def make_pipeline_config_response(
    pipeline_definition: PipelineDefinition,
    slug: str,
) -> PipelineConfigResponse:
    """
    Describe a pipeline for /info: one algorithm per pipeline stage, in order.

    The advertised name and description come from the pipeline when it sets them
    and from the terminal algorithm otherwise.
    """
    detector: APIObjectDetector = pipeline_definition.detector(source_images=[])
    algorithm_configs = [make_algorithm_config_response(algorithm=detector)]
    for pipeline_stage in pipeline_definition.stages_after_detector:
        algorithm: APIMothClassifier = pipeline_stage.algorithm(
            source_images=[], detections=[], terminal=pipeline_stage.terminal
        )
        algorithm_configs.append(make_algorithm_config_response(algorithm=algorithm))

    terminal_algorithm = pipeline_definition.terminal_algorithm
    return PipelineConfigResponse(
        name=pipeline_definition.name or terminal_algorithm.name,
        slug=slug,
        description=pipeline_definition.description or terminal_algorithm.description,
        version=1,
        algorithms=algorithm_configs,
    )


def initialize_service_info(
    pipelines: list[str] | None = None,
) -> ProcessingServiceInfoResponse:
    """
    Describe the pipelines this service offers, for the /info endpoint and for
    registering the pipelines with Antenna.

    Describing a pipeline loads its models into memory, so only the pipelines chosen
    by select_pipelines are included.
    """
    pipeline_configs = [
        make_pipeline_config_response(
            pipeline_definition=pipeline_definition, slug=slug
        )
        for slug, pipeline_definition in select_pipelines(pipelines).items()
    ]

    _info = ProcessingServiceInfoResponse(
        name="Antenna Inference API",
        description=(
            "The primary endpoint for processing images for the Antenna platform. "
            "This API provides access to multiple detection and classification "
            "algorithms by multiple labs for processing images of moths."
        ),
        pipelines=pipeline_configs,
        # algorithms=list(algorithm_choices.values()),
    )
    return _info


# ---------------------------------------------------------------------------
# Running the pipeline stages after the detector
# ---------------------------------------------------------------------------


class PipelineStageRunner(typing.Protocol):
    """A function that runs one pipeline stage's algorithm on the given detections.

    It attaches the algorithm's label to each detection in place and returns the
    detections the algorithm processed. ``options`` holds the per-request
    options from pipeline_stage_options, including ``terminal``.
    """

    def __call__(
        self,
        *,
        algorithm_class: type[InferenceBaseClass],
        detections: list[DetectionResponse],
        options: dict[str, typing.Any],
    ) -> list[DetectionResponse]:
        ...


def pipeline_stage_options(
    config: PipelineConfigRequest, pipeline_stage: PipelineStage
) -> dict[str, typing.Any]:
    """Return the per-request options for one pipeline stage's algorithm.

    This is the only place that maps a request's config onto the algorithms, so
    the /process path and the worker give an algorithm the same options.
    ``example_config_param`` goes to the terminal algorithm only.
    """
    options: dict[str, typing.Any] = {"terminal": pipeline_stage.terminal}
    if pipeline_stage.terminal:
        options["example_config_param"] = config.example_config_param
    return options


def top_label_for_algorithm(
    detection: DetectionResponse, algorithm_key: str
) -> str | None:
    """Return the top predicted label assigned to ``detection`` by the algorithm
    with ``algorithm_key``, or ``None`` if that algorithm did not classify it.
    Used by the filters to decide which detections go on.
    """
    for classification in detection.classifications:
        if classification.algorithm.key == algorithm_key:
            return classification.classification
    return None


def run_pipeline_stages(
    pipeline_definition: PipelineDefinition,
    detector_results: list[DetectionResponse],
    config: PipelineConfigRequest,
    run_pipeline_stage: PipelineStageRunner,
) -> list[DetectionResponse]:
    """Run every pipeline stage after the detector, in order, and return the
    detections to report.

    This is the engine for both the /process path and the worker, so the two
    paths cannot drift. Only how one pipeline stage runs differs between them,
    and ``run_pipeline_stage`` supplies that. Each algorithm receives its
    per-request options from ``pipeline_stage_options``.

    Algorithms annotate the detections they are handed in place, and a filter
    routes each detection by its own top label from that filter:

    * a detection in the filter's ``pass_labels`` goes on to the next pipeline
      stage;
    * any other labelled detection is returned with the filter's label, marked
      non-terminal;
    * a detection the filter did not label (its crop could not be read) is left
      out, with a warning.

    The terminal pipeline stage's detections are returned as they are.
    """
    detections_to_return: list[DetectionResponse] = []
    detections_for_next_pipeline_stage = detector_results

    for pipeline_stage in pipeline_definition.stages_after_detector:
        algorithm_key = pipeline_stage.algorithm.get_key()
        processed_detections = run_pipeline_stage(
            algorithm_class=pipeline_stage.algorithm,
            detections=detections_for_next_pipeline_stage,
            options=pipeline_stage_options(
                config=config, pipeline_stage=pipeline_stage
            ),
        )
        if pipeline_stage.terminal:
            logger.info(
                f"{algorithm_key}: classified {len(processed_detections)} of "
                f"{len(detector_results)} detections as the terminal pipeline stage"
            )
            detections_to_return += processed_detections
            continue

        passed_detections: list[DetectionResponse] = []
        rejected_detections: list[DetectionResponse] = []
        num_unlabelled = 0
        for detection in processed_detections:
            top_label = top_label_for_algorithm(
                detection=detection, algorithm_key=algorithm_key
            )
            if top_label is None:
                num_unlabelled += 1
            elif top_label in pipeline_stage.pass_labels:
                passed_detections.append(detection)
            else:
                rejected_detections.append(detection)
        if num_unlabelled:
            logger.warning(
                f"{algorithm_key}: left out {num_unlabelled} detections that it "
                "did not classify"
            )
        logger.info(
            f"{algorithm_key}: {len(passed_detections)} of "
            f"{len(processed_detections)} detections passed the filter "
            f"{pipeline_stage.pass_labels}"
        )
        detections_to_return += rejected_detections
        detections_for_next_pipeline_stage = passed_detections

    return detections_to_return


# ---------------------------------------------------------------------------
# The /process path: images read from URLs
# ---------------------------------------------------------------------------


def make_pipeline_stage_runner_from_urls(
    source_images: list[SourceImage],
) -> PipelineStageRunner:
    """Return the function that runs one pipeline stage on the /process path. It
    constructs the algorithm with its options as keyword arguments and reads each
    crop's image from its URL.
    """

    def run_pipeline_stage(
        *,
        algorithm_class: type[InferenceBaseClass],
        detections: list[DetectionResponse],
        options: dict[str, typing.Any],
    ) -> list[DetectionResponse]:
        algorithm: APIMothClassifier = algorithm_class(
            source_images=source_images,
            detections=detections,
            batch_size=settings.classification_batch_size,
            num_workers=settings.num_workers,
            # single=True if len(detections) == 1 else False,
            # @TODO solve issues with reading images in multiprocessing
            single=True,
            **options,
        )
        return algorithm.run()

    return run_pipeline_stage


def detect_from_urls(
    pipeline_definition: PipelineDefinition,
    source_images: list[SourceImage],
) -> list[DetectionResponse]:
    """Run the pipeline's detector on the /process path, reading each source
    image from its URL, and return its detections.
    """
    detector: APIObjectDetector = pipeline_definition.detector(
        source_images=source_images,
        batch_size=settings.localization_batch_size,
        num_workers=settings.num_workers,
        # single=True if len(source_images) == 1 else False,
        single=True,  # @TODO solve issues with reading images in multiprocessing
    )
    return detector.run()
