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

# A subclass that inherits its parent's algorithm key.
SameKeyClassifier = type("SameKeyClassifier", (MothNonMothClassifier,), {})


RULE_VIOLATIONS = {
    "empty stages": (lambda: PipelineDefinition(()), TypeError, "non-empty tuple"),
    "stages not a tuple": (
        lambda: PipelineDefinition([DETECTOR, SPECIES]),
        TypeError,
        "non-empty tuple",
    ),
    "no detector": (
        lambda: PipelineDefinition((SPECIES,)),
        TypeError,
        "first pipeline stage must be the detector",
    ),
    "detector not first": (
        lambda: PipelineDefinition((MOTH_FILTER, DETECTOR, SPECIES)),
        TypeError,
        "first pipeline stage must be the detector",
    ),
    "two detectors": (
        lambda: PipelineDefinition((DETECTOR, DETECTOR, SPECIES)),
        TypeError,
        r"Pipeline stage 2 \(MothObjectDetector_FasterRCNN_2023\) is a detector",
    ),
    "detector with pass_labels": (
        lambda: PipelineDefinition(
            (
                PipelineStage(MothObjectDetector_FasterRCNN_2023, pass_labels=("x",)),
                SPECIES,
            )
        ),
        ValueError,
        "detector pipeline stage takes no pass_labels",
    ),
    "detector with terminal=True": (
        lambda: PipelineDefinition(
            (PipelineStage(MothObjectDetector_FasterRCNN_2023, terminal=True), SPECIES)
        ),
        ValueError,
        "detector pipeline stage takes no pass_labels and is not terminal",
    ),
    "detector only": (
        lambda: PipelineDefinition((DETECTOR,)),
        ValueError,
        "needs at least one pipeline stage after the detector",
    ),
    "two terminal stages": (
        lambda: PipelineDefinition(
            (DETECTOR, PipelineStage(MothNonMothClassifier, terminal=True), SPECIES)
        ),
        ValueError,
        r"Pipeline stage 2 \(MothNonMothClassifier\) is terminal but not last",
    ),
    "terminal stage not last": (
        lambda: PipelineDefinition(
            (
                DETECTOR,
                PipelineStage(MothNonMothClassifier, terminal=True),
                PipelineStage(GlobalMothSpeciesClassifier),
            )
        ),
        ValueError,
        r"Pipeline stage 2 \(MothNonMothClassifier\) is terminal but not last",
    ),
    "no terminal stage and no name": (
        lambda: PipelineDefinition((DETECTOR, PipelineStage(MothNonMothClassifier))),
        ValueError,
        "must set name and description",
    ),
    "algorithm used twice": (
        lambda: PipelineDefinition(
            (
                DETECTOR,
                MOTH_FILTER,
                PipelineStage(MothNonMothClassifier, terminal=True),
            )
        ),
        ValueError,
        "share the key",
    ),
    "two classes with one algorithm key": (
        lambda: PipelineDefinition(
            (DETECTOR, MOTH_FILTER, PipelineStage(SameKeyClassifier, terminal=True))
        ),
        ValueError,
        r"\['MothNonMothClassifier', 'SameKeyClassifier'\] share the key",
    ),
    "algorithm not a model class": (
        lambda: PipelineStage(int),
        TypeError,
        "subclasses InferenceBaseClass",
    ),
    "pass_labels not a tuple": (
        lambda: PipelineStage(MothNonMothClassifier, pass_labels=["moth"]),
        TypeError,
        "non-empty tuple of label strings",
    ),
    "pass_labels empty": (
        lambda: PipelineStage(MothNonMothClassifier, pass_labels=()),
        TypeError,
        "non-empty tuple of label strings",
    ),
    "pass_labels not strings": (
        lambda: PipelineStage(MothNonMothClassifier, pass_labels=("moth", 1)),
        TypeError,
        "non-empty tuple of label strings",
    ),
    "filter marked terminal": (
        lambda: PipelineStage(
            MothNonMothClassifier, pass_labels=("moth",), terminal=True
        ),
        ValueError,
        "cannot be the terminal pipeline stage",
    ),
}


@pytest.mark.parametrize(
    "make_definition, error, message",
    RULE_VIOLATIONS.values(),
    ids=RULE_VIOLATIONS.keys(),
)
def test_definition_rejects_each_rule_violation(make_definition, error, message):
    with pytest.raises(error, match=message):
        make_definition()


def test_filter_matches_pass_labels_without_regard_to_letter_case():
    """A pass label typed in another letter case than the model's label still
    passes the detection. With a case-sensitive match it would pass nothing,
    and every detection would stop at the filter without an error."""
    pipeline_stage = PipelineStage(
        algorithm=MothNonMothClassifier, pass_labels=("MOTH",)
    )
    assert pipeline_stage.passes_label(label="moth")
    assert not pipeline_stage.passes_label(label="nonmoth")


def test_filter_can_require_the_exact_letter_case():
    """A model whose labels differ only by letter case needs an exact match,
    which ``pass_labels_case_sensitive`` turns on."""
    pipeline_stage = PipelineStage(
        algorithm=MothNonMothClassifier,
        pass_labels=("moth",),
        pass_labels_case_sensitive=True,
    )
    assert pipeline_stage.passes_label(label="moth")
    assert not pipeline_stage.passes_label(label="Moth")
