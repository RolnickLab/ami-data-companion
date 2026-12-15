"""
The shape of a processing pipeline, named by ML-layer model classes.

- An algorithm is one model: a detector or a classifier.
- A pipeline stage is an algorithm's place in a pipeline plus what the pipeline
  does with its output. Position in ``stages`` decides which detections a
  pipeline stage sees.
- A pipeline stage with ``pass_labels`` is a filter. Detections whose top label
  from it is one of the pass labels go on to the next pipeline stage. The rest
  are returned with that label, marked non-terminal.
- The terminal pipeline stage comes last, and its label is marked terminal.

A pipeline always declares its detector, even though a run may not need to
execute it. Code that runs a pipeline, such as the API service, decides which
model classes it accepts.
"""

import dataclasses
import typing

from .models.base import InferenceBaseClass
from .models.localization import ObjectDetector


def _is_detector(algorithm: type) -> bool:
    return issubclass(algorithm, ObjectDetector)


@dataclasses.dataclass(frozen=True)
class PipelineStage:
    """One algorithm's place in a pipeline: a detector, a filter (with
    ``pass_labels``) or the terminal classifier (with ``terminal=True``)."""

    algorithm: type[InferenceBaseClass]
    pass_labels: tuple[str, ...] | None = None
    terminal: bool = False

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


@dataclasses.dataclass(frozen=True)
class PipelineDefinition:
    """The pipeline stages of one pipeline, in the order they run.

    ``stages[0]`` is the pipeline's one detector. Every later pipeline stage is a
    filter, except the last, which is the terminal pipeline stage. An algorithm
    class appears only once, because the code that runs a pipeline keeps one
    label per algorithm on a detection. The rules are checked on construction.

    ``name`` and ``description`` are what a user choosing a pipeline sees. When
    unset, the terminal algorithm's are used, so set them whenever two pipelines
    share a terminal algorithm.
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
        detector_stage, *classifier_stages = pipeline_stages
        if not _is_detector(detector_stage.algorithm):
            raise TypeError(
                "The first pipeline stage must be the detector, "
                "PipelineStage(<an ObjectDetector subclass>); "
                f"got {detector_stage.algorithm!r}"
            )
        if detector_stage.pass_labels is not None or detector_stage.terminal:
            raise ValueError(
                "The detector pipeline stage takes no pass_labels and is not "
                "terminal; write PipelineStage(<detector class>)"
            )
        if not classifier_stages or not classifier_stages[-1].terminal:
            raise ValueError(
                "The last pipeline stage must be a classifier with terminal=True, "
                "such as PipelineStage(<classifier class>, terminal=True)"
            )
        for position, pipeline_stage in enumerate(classifier_stages, start=1):
            algorithm_name = pipeline_stage.algorithm.__name__
            if _is_detector(pipeline_stage.algorithm):
                raise TypeError(
                    f"Pipeline stage {position} ({algorithm_name}) is a detector; "
                    "only the first pipeline stage may be a detector"
                )
            is_last = position == len(classifier_stages)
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
        algorithm_classes = [s.algorithm for s in pipeline_stages]
        if len(set(algorithm_classes)) != len(algorithm_classes):
            raise ValueError(
                "An algorithm class may appear only once in a pipeline; got "
                f"{[a.__name__ for a in algorithm_classes]}"
            )

    @property
    def detector(self) -> type[ObjectDetector]:
        """The detector's class, from the first pipeline stage."""
        # __post_init__ checks that the first pipeline stage is an ObjectDetector.
        return typing.cast(type[ObjectDetector], self.stages[0].algorithm)

    @property
    def classifier_stages(self) -> tuple[PipelineStage, ...]:
        """The pipeline stages after the detector, in the order they run."""
        return self.stages[1:]
