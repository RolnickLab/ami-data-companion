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
from trapdata.ml.pipeline_definition import PipelineDefinition, PipelineStage

DETECTOR = PipelineStage(MothObjectDetector_FasterRCNN_2023)
MOTH_FILTER = PipelineStage(MothNonMothClassifier, pass_labels=("moth",))
SPECIES = PipelineStage(GlobalMothSpeciesClassifier, terminal=True)


def test_a_detector_filter_terminal_pipeline_is_valid():
    pipeline_definition = PipelineDefinition((DETECTOR, MOTH_FILTER, SPECIES))

    assert pipeline_definition.detector is MothObjectDetector_FasterRCNN_2023
    assert pipeline_definition.classifier_stages == (MOTH_FILTER, SPECIES)


@pytest.mark.parametrize(
    "make_definition, error",
    [
        (lambda: PipelineDefinition(()), TypeError),
        (lambda: PipelineDefinition([DETECTOR, SPECIES]), TypeError),
        (lambda: PipelineDefinition((SPECIES,)), TypeError),
        (lambda: PipelineDefinition((MOTH_FILTER, DETECTOR, SPECIES)), TypeError),
        (lambda: PipelineDefinition((DETECTOR, DETECTOR, SPECIES)), TypeError),
        (lambda: PipelineDefinition((DETECTOR,)), ValueError),
        (lambda: PipelineDefinition((DETECTOR, MOTH_FILTER)), ValueError),
        (
            lambda: PipelineDefinition(
                (DETECTOR, PipelineStage(MothNonMothClassifier), SPECIES)
            ),
            ValueError,
        ),
        (
            lambda: PipelineDefinition(
                (
                    DETECTOR,
                    PipelineStage(MothNonMothClassifier, terminal=True),
                    SPECIES,
                )
            ),
            ValueError,
        ),
        (
            lambda: PipelineDefinition(
                (
                    PipelineStage(
                        MothObjectDetector_FasterRCNN_2023, pass_labels=("x",)
                    ),
                    SPECIES,
                )
            ),
            ValueError,
        ),
        (
            lambda: PipelineDefinition(
                (
                    DETECTOR,
                    MOTH_FILTER,
                    PipelineStage(MothNonMothClassifier, terminal=True),
                )
            ),
            ValueError,
        ),
        (lambda: PipelineStage(int), TypeError),
        (lambda: PipelineStage(MothNonMothClassifier, pass_labels=["moth"]), TypeError),
        (lambda: PipelineStage(MothNonMothClassifier, pass_labels=()), TypeError),
        (
            lambda: PipelineStage(MothNonMothClassifier, pass_labels=("moth", 1)),
            TypeError,
        ),
        (
            lambda: PipelineStage(
                MothNonMothClassifier, pass_labels=("moth",), terminal=True
            ),
            ValueError,
        ),
    ],
    ids=[
        "empty stages",
        "stages not a tuple",
        "no detector",
        "detector not first",
        "two detectors",
        "no terminal stage",
        "last stage not terminal",
        "middle stage neither filter nor terminal",
        "terminal stage not last",
        "detector with pass_labels",
        "algorithm used twice",
        "algorithm not a model class",
        "pass_labels not a tuple",
        "pass_labels empty",
        "pass_labels not strings",
        "filter marked terminal",
    ],
)
def test_definition_rejects_each_rule_violation(make_definition, error):
    with pytest.raises(error):
        make_definition()
