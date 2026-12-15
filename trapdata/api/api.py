"""
Fast API interface for processing images through the localization and classification
pipelines.
"""

import dataclasses
import enum
import time
import typing
from collections.abc import Callable
from contextlib import asynccontextmanager

import fastapi
import pydantic
from fastapi.middleware.gzip import GZipMiddleware

from ..common.logs import logger  # noqa: F401
from ..ml.models.localization import ObjectDetector
from ..ml.utils import resolve_model_url
from . import settings
from .models.base import APIInferenceBaseClass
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
from .models.localization import APIMothDetector
from .schemas import (
    AlgorithmCategoryMapResponse,
    AlgorithmConfigResponse,
    DetectionResponse,
    PipelineConfigRequest,
    PipelineConfigResponse,
)
from .schemas import PipelineRequest as PipelineRequest_
from .schemas import PipelineResultsResponse as PipelineResponse_
from .schemas import ProcessingServiceInfoResponse, SourceImage, SourceImageResponse


@asynccontextmanager
async def lifespan(app: fastapi.FastAPI):
    # cache the service info to be built only once at startup
    app.state.service_info = initialize_service_info()
    logger.info("Initialized service info")
    yield
    # Shutdown event: Clean up resources (if necessary)
    logger.info("Shutting down API")


app = fastapi.FastAPI(lifespan=lifespan)
app.add_middleware(GZipMiddleware)


def _require_detector_class(obj: object, where: str) -> None:
    """Raise TypeError unless ``obj`` is an API detector class.

    There is no single base class for API detectors, so a detector must subclass
    both APIInferenceBaseClass (the API request plumbing) and ObjectDetector (the
    batch inference interface), and set ``task_type = "localization"``.
    APIMothDetector is the example to follow.
    """
    if not (
        isinstance(obj, type)
        and issubclass(obj, APIInferenceBaseClass)
        and issubclass(obj, ObjectDetector)
        and getattr(obj, "task_type", None) == "localization"
    ):
        raise TypeError(
            f"{where} must be a detector class that subclasses "
            "APIInferenceBaseClass and ObjectDetector and sets "
            f'task_type = "localization", like APIMothDetector; got {obj!r}'
        )


def _require_classifier_class(obj: object, where: str) -> None:
    """Raise TypeError unless ``obj`` is a subclass of APIMothClassifier, the base
    class of every API classifier."""
    if not (isinstance(obj, type) and issubclass(obj, APIMothClassifier)):
        raise TypeError(
            f"{where} must be a classifier class that subclasses "
            f"APIMothClassifier; got {obj!r}"
        )


@dataclasses.dataclass(frozen=True)
class IntermediateStage:
    """A classifier that gates detections between the detector and the terminal
    classifier.

    Detections whose top label from this classifier is in ``pass_labels`` go on
    to the next stage. The rest are returned with this classifier's label marked
    non-terminal, which is how the binary moth filter reports non-moth
    detections.
    """

    classifier: type[APIMothClassifier]
    pass_labels: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_classifier_class(self.classifier, "IntermediateStage.classifier")
        if (
            not isinstance(self.pass_labels, tuple)
            or not self.pass_labels
            or not all(isinstance(label, str) for label in self.pass_labels)
        ):
            raise TypeError(
                "IntermediateStage.pass_labels must be a non-empty tuple of label "
                f"strings, got {self.pass_labels!r}"
            )


@dataclasses.dataclass(frozen=True)
class PipelineDefinition:
    """The stages of one pipeline: a detector, zero or more intermediate gate
    classifiers, then a terminal classifier. It decides both how a pipeline
    slug is processed and how it is advertised in /info.

    The shape is validated on construction, so a wrong registry entry fails at
    import time rather than on the first request. Each classifier class may
    appear only once in a pipeline, because the worker keeps one loaded model
    per classifier class.

    ``name`` and ``description`` are what the platform shows an operator choosing
    a pipeline. When unset, the terminal classifier's are used, so set them
    whenever two pipelines share a terminal classifier.
    """

    # Typed as the API base class because there is no narrower shared base for
    # API detectors; __post_init__ checks the full requirement.
    detector: type[APIInferenceBaseClass]
    terminal: type[APIMothClassifier]
    intermediates: tuple[IntermediateStage, ...] = ()
    name: str | None = None
    description: str | None = None

    def __post_init__(self) -> None:
        _require_detector_class(self.detector, "PipelineDefinition.detector")
        _require_classifier_class(self.terminal, "PipelineDefinition.terminal")
        if not isinstance(self.intermediates, tuple) or not all(
            isinstance(stage, IntermediateStage) for stage in self.intermediates
        ):
            raise TypeError(
                "PipelineDefinition.intermediates must be a tuple of "
                f"IntermediateStage, got {self.intermediates!r}"
            )
        classifiers = [stage.classifier for stage in self.intermediates]
        classifiers.append(self.terminal)
        if len(set(classifiers)) != len(classifiers):
            raise ValueError(
                "A classifier class may appear only once in a pipeline, got "
                f"{[c.__name__ for c in classifiers]}"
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


def _offered_pipeline_slugs() -> list[str]:
    """
    Name the pipelines for the request and response schema, so that the API docs list
    only the pipelines this server offers.

    The schema is built once, when this module is imported. Every ami command imports
    this module, so an invalid AMI_PIPELINES setting must not break the import: it
    falls back to every pipeline here, and the API server still refuses to start,
    because initialize_service_info calls select_pipelines again at startup.
    """
    try:
        return list(select_pipelines())
    except ValueError:
        return list(PIPELINE_CHOICES)


_offered_pipeline_choices = {slug: slug for slug in _offered_pipeline_slugs()}
PipelineChoice = enum.Enum("PipelineChoice", _offered_pipeline_choices)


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

    detector = pipeline.detector(source_images=[])
    algorithms.append(make_algorithm_config_response(detector))

    for stage in pipeline.intermediates:
        gate = stage.classifier(source_images=[], detections=[], terminal=False)
        algorithms.append(make_algorithm_config_response(gate))

    classifier = pipeline.terminal(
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


# How one classifier stage (an intermediate gate or the terminal classifier) is
# executed on the detections it is handed. Given the stage's class, its
# detections, whether it is the terminal stage, and its per-request options
# (from stage_options), the runner returns the stage instance with its
# predictions attached to those detections and its ``results`` set to the
# detections the engine passes on or returns. /process constructs a fresh model
# and reads crops from image URLs; the worker reuses a preloaded model and
# slices crops from image tensors already in memory.
StageRunner = Callable[
    [type[APIMothClassifier], list[DetectionResponse], bool, dict[str, typing.Any]],
    APIMothClassifier,
]


def stage_options(
    config: PipelineConfigRequest, terminal: bool
) -> dict[str, typing.Any]:
    """Return the per-request options for one classifier stage.

    This is the only place that maps a request's config onto the stages, so both
    stage runners give a stage the same options. ``example_config_param`` goes
    to the terminal classifier only.
    """
    if terminal:
        return {"example_config_param": config.example_config_param}
    return {}


def _make_default_stage_runner(source_images: list[SourceImage]) -> StageRunner:
    """The /process stage runner: construct each stage fresh, with its options as
    keyword arguments, and run it through its own URL-reading dataset.
    """

    def run_stage(
        classifier_class: type[APIMothClassifier],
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
        stage = classifier_class(**kwargs)
        stage.run()
        return stage

    return run_stage


def run_classification_stages(
    pipeline: PipelineDefinition,
    detector_results: list[DetectionResponse],
    config: PipelineConfigRequest,
    run_stage: StageRunner,
    algorithms_used: dict[str, AlgorithmConfigResponse] | None = None,
) -> list[DetectionResponse]:
    """Run each intermediate gate, then the terminal classifier, and return the
    detections to report.

    This is the classification engine for both the /process path and the
    worker, so the two paths cannot drift. Only how one stage runs its inference
    differs between them, and ``run_stage`` supplies that. Each stage receives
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
        gate = run_stage(
            stage.classifier,
            detections_for_next_stage,
            False,
            stage_options(config, terminal=False),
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

    classifier = run_stage(
        pipeline.terminal,
        detections_for_next_stage,
        True,
        stage_options(config, terminal=True),
    )
    if algorithms_used is not None:
        algorithms_used[classifier.get_key()] = make_algorithm_response(classifier)

    detections_to_return += classifier.results
    return detections_to_return


def run_detector(
    pipeline: PipelineDefinition,
    source_images: list[SourceImage],
    algorithms_used: dict[str, AlgorithmConfigResponse],
) -> list[DetectionResponse]:
    """Run the pipeline's detector on the source images and return its detections.

    This is the only detector call on the /process path. ``algorithms_used`` is
    filled in place.
    """
    detector = pipeline.detector(
        source_images=source_images,
        batch_size=settings.localization_batch_size,
        num_workers=settings.num_workers,
        # single=True if len(source_images) == 1 else False,
        single=True,  # @TODO solve issues with reading images in multiprocessing
    )
    detector_results = detector.run()
    algorithms_used[detector.get_key()] = make_algorithm_response(detector)
    return detector_results


class PipelineRequest(PipelineRequest_):
    pipeline: PipelineChoice = pydantic.Field(
        description=PipelineRequest_.model_fields["pipeline"].description,
        examples=list(_offered_pipeline_choices.keys()),
    )


class PipelineResponse(PipelineResponse_):
    pipeline: PipelineChoice = pydantic.Field(
        PipelineChoice,
        description=PipelineResponse_.model_fields["pipeline"].description,
        examples=list(_offered_pipeline_choices.keys()),
    )


@app.get("/")
async def root():
    return fastapi.responses.RedirectResponse("/docs")


@app.post(
    "/pipeline/process/", deprecated=True, tags=["services"]
)  # old endpoint, deprecated, remove after jan 2025
@app.post("/process", tags=["services"])  # new endpoint
@app.post("/process/", tags=["services"])  # new endpoint
async def process(data: PipelineRequest) -> PipelineResponse:
    algorithms_used: dict[str, AlgorithmConfigResponse] = {}

    # Ensure that the source images are unique, filter out duplicates
    source_images_index = {
        source_image.id: source_image for source_image in data.source_images
    }
    incoming_source_images = list(source_images_index.values())
    if len(incoming_source_images) != len(data.source_images):
        logger.warning(
            f"Removed {len(data.source_images) - len(incoming_source_images)} "
            "duplicate source images"
        )

    source_image_results = [
        SourceImageResponse(**image.model_dump()) for image in incoming_source_images
    ]
    source_images = [
        SourceImage(**image.model_dump()) for image in incoming_source_images
    ]

    start_time = time.time()

    pipeline = PIPELINE_CHOICES[str(data.pipeline)]

    detector_results = run_detector(pipeline, source_images, algorithms_used)

    detections_to_return = run_classification_stages(
        pipeline=pipeline,
        detector_results=detector_results,
        config=data.config,
        algorithms_used=algorithms_used,
        run_stage=_make_default_stage_runner(source_images),
    )
    end_time = time.time()
    seconds_elapsed = float(end_time - start_time)

    logger.info(
        f"Processed {len(source_images)} images in {seconds_elapsed:.2f} seconds"
    )
    logger.info(f"Algorithms used: {list(algorithms_used.keys())}")
    logger.info(f"Returning {len(detections_to_return)} detections")
    # print(all_detections)

    # If the number of detections is greater than 200, its suspicious. Log it.
    if len(detections_to_return) > 200:
        logger.warning(
            f"Detected {len(detections_to_return)} detections. "
            "This is suspicious and may contain duplicates."
        )

    response = PipelineResponse(
        pipeline=data.pipeline,
        source_images=source_image_results,
        detections=detections_to_return,
        total_time=seconds_elapsed,
    )
    return response


@app.get("/info", tags=["services"])
async def info() -> ProcessingServiceInfoResponse:
    return app.state.service_info


# Check if the server is online
@app.get("/livez", tags=["health checks"])
async def livez():
    return fastapi.responses.JSONResponse(status_code=200, content={"status": True})


# Check if the pipelines are ready to process data
@app.get("/readyz", tags=["health checks"])
async def readyz():
    """
    Check if the server is ready to process data.

    Returns a list of pipeline slugs that are online and ready to process data.
    @TODO may need to simplify this to just return True/False. Pipeline algorithms will
    likely be loaded into memory on-demand when the pipeline is selected.
    """
    enabled_pipelines = list(select_pipelines())
    if enabled_pipelines:
        return fastapi.responses.JSONResponse(
            status_code=200, content={"status": enabled_pipelines}
        )
    else:
        return fastapi.responses.JSONResponse(status_code=503, content={"status": []})


# Future methods

# batch processing
# async def process_batch(data: PipelineRequest) -> PipelineResponse:
#     pass

# render image crops and bboxes on top of the original image
# async def render(data: PipelineRequest) -> PipelineResponse:
#     pass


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
        make_pipeline_config_response(pipeline, slug=slug)
        for slug, pipeline in select_pipelines(pipelines).items()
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


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=2000)
