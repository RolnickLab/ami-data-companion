"""Tests for the pipeline definition rules in trapdata.ml.pipeline_definition.

They use ML-layer model classes as stand-ins and never instantiate them, so no
weights load.
"""

import pytest

from trapdata.ml.models.classification import (
    GlobalMothSpeciesClassifier,
    MothNonMothClassifier,
)
from trapdata.ml.models.localization import MothObjectDetector_FasterRCNN_2023
from trapdata.ml.pipeline_definition import IntermediateStage, PipelineDefinition

DETECTOR = MothObjectDetector_FasterRCNN_2023


def test_definition_rejects_stages_of_the_wrong_type():
    with pytest.raises(TypeError, match="ObjectDetector"):
        PipelineDefinition(
            detector=GlobalMothSpeciesClassifier, terminal=GlobalMothSpeciesClassifier
        )
    with pytest.raises(TypeError, match="classifier"):
        PipelineDefinition(detector=DETECTOR, terminal=DETECTOR)
    with pytest.raises(TypeError):
        PipelineDefinition(
            detector=DETECTOR,
            terminal=GlobalMothSpeciesClassifier,
            intermediates=(MothNonMothClassifier,),
        )
    with pytest.raises(TypeError):
        IntermediateStage(classifier=DETECTOR, pass_labels=("moth",))
    for pass_labels in (["moth"], (), ("moth", 1), None):
        with pytest.raises(TypeError):
            IntermediateStage(classifier=MothNonMothClassifier, pass_labels=pass_labels)


def test_definition_rejects_a_classifier_used_twice():
    """The stage engine keeps one label per classifier on a detection, so a
    class may appear only once in a pipeline."""
    gate = IntermediateStage(classifier=MothNonMothClassifier, pass_labels=("moth",))
    with pytest.raises(ValueError, match="only once"):
        PipelineDefinition(
            detector=DETECTOR,
            terminal=MothNonMothClassifier,
            intermediates=(gate,),
        )
    with pytest.raises(ValueError, match="only once"):
        PipelineDefinition(
            detector=DETECTOR,
            terminal=GlobalMothSpeciesClassifier,
            intermediates=(gate, gate),
        )
