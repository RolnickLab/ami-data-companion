"""
Which pipelines this service offers and how one runs. The API server and the Antenna
worker both run pipelines through the code here.
"""


import functools

import torch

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
from .models.localization import (
    APIAnyBugDetector_YOLO26s_Mixed_v2,
    APIMothDetector,
    APIObjectDetector,
)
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


MOTH_DETECTOR = PipelineStage(algorithm=APIMothDetector)
ANYBUG_DETECTOR = PipelineStage(algorithm=APIAnyBugDetector_YOLO26s_Mixed_v2)

# The binary moth/non-moth filter used by every species pipeline: only "moth"
# detections go on; the rest are returned with the non-moth label.
MOTH_FILTER = PipelineStage(
    algorithm=MothClassifierBinary,
    pass_labels=(MothClassifierBinary.positive_binary_label,),
)


# The insect order classifier's label for moths and butterflies, as spelled in
# its category map.
LEPIDOPTERA_ORDER_LABEL = "Lepidoptera"

# The order filter used by the AnyBug species pipelines: only detections whose
# top order is Lepidoptera go on; the rest are returned with their order label.
LEPIDOPTERA_ORDER_FILTER = PipelineStage(
    algorithm=InsectOrderClassifier, pass_labels=(LEPIDOPTERA_ORDER_LABEL,)
)


def _species_pipeline(classifier_class: type[APIMothClassifier]) -> PipelineDefinition:
    """A pipeline that detects, keeps the moths, then classifies them."""
    return PipelineDefinition(
        stages=(
            MOTH_DETECTOR,
            MOTH_FILTER,
            PipelineStage(algorithm=classifier_class, terminal=True),
        )
    )


def _anybug_species_pipeline(
    classifier_class: type[APIMothClassifier], name: str
) -> PipelineDefinition:
    """A pipeline that detects any insect, keeps the moths and butterflies by
    insect order, then classifies them to species."""
    return PipelineDefinition(
        stages=(
            ANYBUG_DETECTOR,
            LEPIDOPTERA_ORDER_FILTER,
            PipelineStage(algorithm=classifier_class, terminal=True),
        ),
        name=name,
        description=(
            "Finds any insect with the AnyBug Mixed v2 detector and keeps moths "
            "and butterflies by insect order. It identifies those to species with "
            f"the {classifier_class.name} and returns other insects labelled by "
            "order."
        ),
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
        stages=(
            MOTH_DETECTOR,
            PipelineStage(algorithm=MothClassifierBinary, terminal=True),
        )
    ),
    "insect_orders_2025": PipelineDefinition(
        stages=(
            MOTH_DETECTOR,
            PipelineStage(algorithm=InsectOrderClassifier, terminal=True),
        )
    ),
    "anybug_mixed_v2_insect_orders_2025": PipelineDefinition(
        stages=(
            ANYBUG_DETECTOR,
            PipelineStage(algorithm=InsectOrderClassifier, terminal=True),
        ),
        name="Insect Order Classifier with AnyBug Mixed v2 Detector",
        description=(
            "Finds any insect with the AnyBug Mixed v2 detector, which is trained "
            "on moth-sheet, sticky-card and natural photos, then classifies each "
            "detection to one of 16 insect orders."
        ),
    ),
    "anybug_mixed_v2_global_moths_2024": _anybug_species_pipeline(
        MothClassifierGlobal,
        name="Global Species Classifier with AnyBug Mixed v2 Detector",
    ),
    "anybug_mixed_v2_quebec_vermont_moths_2023": _anybug_species_pipeline(
        MothClassifierQuebecVermont,
        name="Quebec & Vermont Species Classifier with AnyBug Mixed v2 Detector",
    ),
    "anybug_mixed_v2_uk_denmark_moths_2023": _anybug_species_pipeline(
        MothClassifierUKDenmark,
        name="UK & Denmark Species Classifier with AnyBug Mixed v2 Detector",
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
        # A published model card says more than a link to the weights file.
        uri=algorithm.model_card_url or resolve_model_url(algorithm.weights_path),
    )


def load_pipeline_stage_algorithm(
    pipeline_stage: PipelineStage,
) -> APIObjectDetector | APIMothClassifier:
    """Load a pipeline stage's algorithm with no images, as /info and the worker
    do before any images arrive. Loading reads the algorithm's weights."""
    if pipeline_stage.is_detector:
        return pipeline_stage.algorithm(source_images=[])
    return pipeline_stage.algorithm(
        source_images=[], detections=[], terminal=pipeline_stage.terminal
    )


def make_pipeline_config_response(
    pipeline_definition: PipelineDefinition,
    slug: str,
) -> PipelineConfigResponse:
    """
    Describe a pipeline for /info: one algorithm per pipeline stage, in order.

    The advertised name and description come from the pipeline when it sets them
    and from the terminal algorithm otherwise. The filters' pass labels are
    checked before any weights load, so /info and worker registration refuse a
    pipeline with a misspelled pass label.
    """
    require_filter_pass_labels(
        pipeline_definition=pipeline_definition, pipeline_slug=slug
    )
    algorithm_configs = [
        make_algorithm_config_response(
            algorithm=load_pipeline_stage_algorithm(pipeline_stage=pipeline_stage)
        )
        for pipeline_stage in pipeline_definition.stages
    ]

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
# Running the pipeline stages
# ---------------------------------------------------------------------------


@functools.cache
def algorithm_labels(algorithm_class: type[InferenceBaseClass]) -> frozenset[str]:
    """Return the labels an algorithm can predict, without loading its weights.

    They come from the class's ``category_map`` when it sets one, and otherwise
    from its label file, read the way its constructor reads it. Reading the
    label file downloads it into the model cache if it is not there yet, as the
    constructor would.
    """
    if algorithm_class.category_map:
        return frozenset(algorithm_class.category_map.values())
    algorithm = algorithm_class.__new__(algorithm_class)
    return frozenset(algorithm.get_labels(algorithm_class.labels_path).values())


def require_filter_pass_labels(
    *, pipeline_definition: PipelineDefinition, pipeline_slug: str
) -> None:
    """Raise ValueError unless every pass label of every filter in a pipeline is
    a label that filter's algorithm can predict. A misspelled pass label would
    otherwise turn every detection away without an error.

    It reads label files only, so it runs before any weights load: when a
    pipeline is described for /info or worker registration, and when a runner
    is built for a /process request or a worker job.
    """
    for pipeline_stage in pipeline_definition.stages:
        if not pipeline_stage.pass_labels:
            continue
        labels = algorithm_labels(pipeline_stage.algorithm)
        missing = [label for label in pipeline_stage.pass_labels if label not in labels]
        if missing:
            examples = ", ".join(repr(label) for label in sorted(labels)[:5])
            raise ValueError(
                f"Pipeline {pipeline_slug}: the {pipeline_stage.algorithm.get_key()} "
                f"filter passes {', '.join(map(repr, missing))}, which is not among "
                f"its algorithm's labels (for example: {examples})"
            )


class PipelineStageRunner:
    """Runs the pipeline stages of one pipeline, detector first.

    The /process path and the Antenna worker get their images differently, so
    each has a subclass that implements ``run_pipeline_stage``.

    Detections travel as method arguments and return values. ``image_tensors``
    maps each source image id to its decoded image, for a path that already
    holds the images in memory; a path that reads images by URL leaves it as
    ``None``. The /process runner lives for one request and holds that
    request's source images. The worker's runner lives for a whole job and
    holds no batch data.
    """

    # Subclasses list their own attributes in __slots__ too, so a runner cannot
    # gain an attribute, and with it a reference to batch data, by accident.
    __slots__ = ("pipeline_definition", "pipeline_slug", "config")

    def __init__(
        self,
        *,
        pipeline_definition: PipelineDefinition,
        pipeline_slug: str,
        config: PipelineConfigRequest | None = None,
    ) -> None:
        # Checked here, before a subclass loads any algorithm, so a misspelled
        # pass label stops a /process request or a worker job before any model
        # runs on its images, rather than failing on every batch.
        require_filter_pass_labels(
            pipeline_definition=pipeline_definition, pipeline_slug=pipeline_slug
        )
        self.pipeline_definition = pipeline_definition
        self.pipeline_slug = pipeline_slug
        self.config = config or PipelineConfigRequest()

    def run_pipeline_stage(
        self,
        *,
        pipeline_stage: PipelineStage,
        detections: list[DetectionResponse],
        image_tensors: dict[str, torch.Tensor] | None = None,
    ) -> list[DetectionResponse]:
        """Run the algorithm of one pipeline stage.

        A detector creates detections from the images and ignores
        ``detections``. Any other algorithm attaches its label, in place, to
        each detection it is given and returns the detections. A detection
        whose crop could not be read gets no label: the /process path returns
        it unlabelled, and the worker leaves it out.
        """
        raise NotImplementedError

    def run_pipeline_stages(
        self, *, image_tensors: dict[str, torch.Tensor] | None = None
    ) -> list[DetectionResponse]:
        """Run every pipeline stage in order, detector first, and return the
        detections to report.

        A filter routes each detection by its own top label from that filter:

        * a detection in the filter's ``pass_labels`` goes on to the next
          pipeline stage;
        * any other labelled detection is returned with the filter's label,
          marked non-terminal;
        * a detection the filter did not label (its crop could not be read) is
          left out, with a warning.

        The terminal pipeline stage's detections are returned as they are.
        """
        log_prefix = f"Pipeline {self.pipeline_slug}"
        detections_to_return: list[DetectionResponse] = []
        detector_results: list[DetectionResponse] = []
        detections_for_next_pipeline_stage: list[DetectionResponse] = []

        # This loop is on the base class so the HTTP path and the worker cannot
        # differ in how filters and the terminal stage are applied. A subclass
        # only decides how one algorithm gets its images.
        for pipeline_stage in self.pipeline_definition.stages:
            algorithm_key = pipeline_stage.algorithm.get_key()
            # The detector is the first pipeline stage and creates the detections.
            # A rule that skips it when the request already carries detections
            # belongs here.
            processed_detections = self.run_pipeline_stage(
                pipeline_stage=pipeline_stage,
                detections=detections_for_next_pipeline_stage,
                image_tensors=image_tensors,
            )
            if pipeline_stage.is_detector:
                logger.info(
                    f"{log_prefix}, {algorithm_key}: found "
                    f"{len(processed_detections)} detections"
                )
                detector_results = processed_detections
                detections_for_next_pipeline_stage = processed_detections
                continue
            if pipeline_stage.terminal:
                logger.info(
                    f"{log_prefix}, {algorithm_key}: classified "
                    f"{len(processed_detections)} of {len(detector_results)} "
                    "detections as the terminal pipeline stage"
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
                    f"{log_prefix}, {algorithm_key}: left out {num_unlabelled} "
                    "detections that it did not classify"
                )
            logger.info(
                f"{log_prefix}, {algorithm_key}: {len(passed_detections)} of "
                f"{len(processed_detections)} detections passed the filter "
                f"{pipeline_stage.pass_labels}"
            )
            detections_to_return += rejected_detections
            detections_for_next_pipeline_stage = passed_detections

        return detections_to_return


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


# ---------------------------------------------------------------------------
# The /process path: images read from URLs
# ---------------------------------------------------------------------------


class ProcessEndpointPipelineStageRunner(PipelineStageRunner):
    """Runs a pipeline for one /process request: it builds each algorithm for the
    request and reads the request's source images by URL.

    Usage::

        pipeline_stage_runner = ProcessEndpointPipelineStageRunner(
            pipeline_definition=PIPELINE_CHOICES["moth_binary"],
            pipeline_slug="moth_binary",
            source_images=[SourceImage(id="night1", url="https://example.org/1.jpg")],
        )
        detections = pipeline_stage_runner.run_pipeline_stages()
    """

    __slots__ = ("source_images",)

    def __init__(
        self,
        *,
        pipeline_definition: PipelineDefinition,
        pipeline_slug: str,
        config: PipelineConfigRequest | None = None,
        source_images: list[SourceImage],
    ) -> None:
        super().__init__(
            pipeline_definition=pipeline_definition,
            pipeline_slug=pipeline_slug,
            config=config,
        )
        self.source_images = source_images

    def run_pipeline_stage(
        self,
        *,
        pipeline_stage: PipelineStage,
        detections: list[DetectionResponse],
        image_tensors: dict[str, torch.Tensor] | None = None,
    ) -> list[DetectionResponse]:
        # Each algorithm reads the request's source images by URL through its own
        # dataset, so image_tensors is not used on this path.
        if pipeline_stage.is_detector:
            detector: APIObjectDetector = pipeline_stage.algorithm(
                source_images=self.source_images,
                batch_size=settings.localization_batch_size,
                num_workers=settings.num_workers,
                # single=True if len(source_images) == 1 else False,
                # @TODO solve issues with reading images in multiprocessing
                single=True,
            )
            return detector.run()
        # This is the one place that maps the request's config onto the
        # algorithms: example_config_param goes to the terminal algorithm only.
        request_options = {}
        if pipeline_stage.terminal:
            request_options["example_config_param"] = self.config.example_config_param
        algorithm: APIMothClassifier = pipeline_stage.algorithm(
            source_images=self.source_images,
            detections=detections,
            batch_size=settings.classification_batch_size,
            num_workers=settings.num_workers,
            # single=True if len(detections) == 1 else False,
            # @TODO solve issues with reading images in multiprocessing
            single=True,
            terminal=pipeline_stage.terminal,
            **request_options,
        )
        return algorithm.run()
