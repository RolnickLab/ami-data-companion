"""
The shape of a processing pipeline: a detector, optional gate classifiers and a
terminal classifier, named by their ML-layer model classes. Code that runs a
pipeline, such as the API service, decides which model classes it accepts.
"""

import dataclasses

from .models.base import InferenceBaseClass
from .models.localization import ObjectDetector


def _require_detector_class(obj: object, where: str) -> None:
    if not (isinstance(obj, type) and issubclass(obj, ObjectDetector)):
        raise TypeError(
            f"{where} must be a detector class that subclasses ObjectDetector; "
            f"got {obj!r}"
        )


def _require_classifier_class(obj: object, where: str) -> None:
    if not (
        isinstance(obj, type)
        and issubclass(obj, InferenceBaseClass)
        and not issubclass(obj, ObjectDetector)
    ):
        raise TypeError(
            f"{where} must be a classifier class: a subclass of InferenceBaseClass "
            f"that is not an ObjectDetector; got {obj!r}"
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

    classifier: type[InferenceBaseClass]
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
    classifiers, then a terminal classifier.

    The shape is validated on construction, so a wrong definition fails when it
    is created rather than on the first run. Each classifier class may appear
    only once in a pipeline, because the stage engine keeps one label per
    classifier on a detection, so a second run would replace the first label.

    ``name`` and ``description`` are what a user choosing a pipeline sees. When
    unset, the terminal classifier's are used, so set them whenever two
    pipelines share a terminal classifier.
    """

    detector: type[ObjectDetector]
    terminal: type[InferenceBaseClass]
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
