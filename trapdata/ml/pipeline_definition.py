"""
The shape of a processing pipeline, named by ML-layer model classes.

- An algorithm is one model. There are four kinds: a detector finds objects in
  an image, a classifier labels a detection, an embedder gives a detection a
  feature vector, and a measurer gives it a measurement such as body size. A
  pipeline accepts detectors and classifiers so far.
- A pipeline stage is an algorithm's place in a pipeline plus what the pipeline
  does with its output. Position in ``stages`` decides which detections a
  pipeline stage sees.
- A pipeline stage with ``pass_labels`` is a filter. Detections whose top label
  from it is one of the pass labels go on to the next pipeline stage. The rest
  are returned with that label, marked non-terminal. The comparison ignores
  letter case unless the pipeline stage sets ``pass_labels_case_sensitive``.
- The terminal pipeline stage comes last, and its label is marked terminal.

A pipeline always declares its detector. Code that runs a pipeline, such as
the API service, decides which model classes it accepts.
"""

import dataclasses

from .models.base import InferenceBaseClass
from .models.localization import ObjectDetector


def is_detector_class(algorithm_class: type) -> bool:
    """True when ``algorithm_class`` is a detector, an ObjectDetector subclass."""
    return issubclass(algorithm_class, ObjectDetector)


@dataclasses.dataclass(frozen=True)
class PipelineStage:
    """One algorithm's place in a pipeline: a detector, a filter (with
    ``pass_labels``) or the terminal classifier (with ``terminal=True``)."""

    algorithm: type[InferenceBaseClass]
    pass_labels: tuple[str, ...] | None = None
    terminal: bool = False
    # Pass labels match a model's labels without regard to letter case, so a
    # label typed as "lepidoptera" still passes "Lepidoptera". Set this for a
    # model whose labels differ only by case.
    pass_labels_case_sensitive: bool = False

    def __post_init__(self) -> None:
        if not (
            isinstance(self.algorithm, type)
            and issubclass(self.algorithm, InferenceBaseClass)
        ):
            raise TypeError(
                "PipelineStage.algorithm must be a model class that subclasses "
                f"InferenceBaseClass; got {self.algorithm!r}"
            )
        if self.pass_labels is None:
            return
        if (
            not isinstance(self.pass_labels, tuple)
            or not self.pass_labels
            or not all(isinstance(label, str) for label in self.pass_labels)
        ):
            raise TypeError(
                "PipelineStage.pass_labels must be None or a non-empty tuple of "
                f"label strings, such as ('moth',); got {self.pass_labels!r}"
            )
        if self.terminal:
            raise ValueError(
                f"Pipeline stage {self.algorithm.__name__} has pass_labels and "
                "terminal=True; a filter passes detections on, so it cannot be "
                "the terminal pipeline stage"
            )

    def passes_label(self, label: str) -> bool:
        """True when a detection with this top label goes on to the next
        pipeline stage. Always False for a pipeline stage that is not a filter."""
        if self.pass_labels is None:
            return False
        if self.pass_labels_case_sensitive:
            return label in self.pass_labels
        return label.casefold() in {
            pass_label.casefold() for pass_label in self.pass_labels
        }

    @property
    def is_detector(self) -> bool:
        """True when this pipeline stage's algorithm is a detector."""
        return is_detector_class(self.algorithm)


@dataclasses.dataclass(frozen=True)
class PipelineDefinition:
    """The pipeline stages of one pipeline, in the order they run.

    ``stages[0]`` is the pipeline's one detector. Every later pipeline stage is a
    filter, except the last, which is the terminal pipeline stage. An algorithm
    key appears only once, because the code that runs a pipeline keeps one label
    per algorithm key on a detection. The rules are checked on construction.

    ``name`` and ``description`` are what a user choosing a pipeline sees. When
    unset, the terminal algorithm's are used, so set them whenever two pipelines
    share a terminal algorithm.

    Example, with API model classes: detect, keep the moths, classify them::

        PipelineDefinition(
            stages=(
                PipelineStage(algorithm=APIMothDetector),
                PipelineStage(algorithm=MothClassifierBinary, pass_labels=("moth",)),
                PipelineStage(algorithm=MothClassifierGlobal, terminal=True),
            ),
            name="Global moths",
        )
    """

    stages: tuple[PipelineStage, ...]
    name: str | None = None
    description: str | None = None

    def __post_init__(self) -> None:
        pipeline_stages = self.stages
        if (
            not isinstance(pipeline_stages, tuple)
            or not pipeline_stages
            or not all(isinstance(s, PipelineStage) for s in pipeline_stages)
        ):
            raise TypeError(
                "PipelineDefinition.stages must be a non-empty tuple of "
                f"PipelineStage; got {pipeline_stages!r}"
            )
        detector_stage, *stages_after_detector = pipeline_stages
        if not detector_stage.is_detector:
            raise TypeError(
                "The first pipeline stage must be the detector, "
                "PipelineStage(algorithm=<an ObjectDetector subclass>); "
                f"got {detector_stage.algorithm!r}"
            )
        if detector_stage.pass_labels is not None or detector_stage.terminal:
            raise ValueError(
                "The detector pipeline stage takes no pass_labels and is not "
                "terminal; write PipelineStage(algorithm=<detector class>)"
            )
        if not stages_after_detector or not stages_after_detector[-1].terminal:
            raise ValueError(
                "The last pipeline stage must be a classifier with terminal=True, "
                "such as PipelineStage(algorithm=<classifier class>, terminal=True)"
            )
        # Positions count the detector as pipeline stage 1, as a reader of the
        # stages tuple counts them.
        for position, pipeline_stage in enumerate(stages_after_detector, start=2):
            algorithm_name = pipeline_stage.algorithm.__name__
            if pipeline_stage.is_detector:
                raise TypeError(
                    f"Pipeline stage {position} ({algorithm_name}) is a detector; "
                    "only the first pipeline stage may be a detector"
                )
            is_last = position == len(pipeline_stages)
            if not is_last and pipeline_stage.terminal:
                raise ValueError(
                    f"Pipeline stage {position} ({algorithm_name}) is terminal but "
                    "not last; only the last pipeline stage may set terminal=True"
                )
            if not is_last and pipeline_stage.pass_labels is None:
                raise ValueError(
                    f"Pipeline stage {position} ({algorithm_name}) is neither a "
                    "filter nor the last pipeline stage; give it pass_labels"
                )
        classes_by_algorithm_key: dict[str, list[str]] = {}
        for pipeline_stage in pipeline_stages:
            classes_by_algorithm_key.setdefault(
                pipeline_stage.algorithm.get_key(), []
            ).append(pipeline_stage.algorithm.__name__)
        for algorithm_key, class_names in classes_by_algorithm_key.items():
            if len(class_names) > 1:
                raise ValueError(
                    f"An algorithm key may appear only once in a pipeline; "
                    f"{class_names} share the key {algorithm_key!r}"
                )

    @property
    def terminal_algorithm(self) -> type[InferenceBaseClass]:
        """The algorithm class of the terminal pipeline stage, which is last."""
        return self.stages[-1].algorithm
