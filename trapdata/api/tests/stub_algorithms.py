"""Stub detector and classifiers for pipeline tests, so that no test loads
model weights. The registry tests and the worker tests share them."""

import datetime

import torch

from trapdata.api.models.classification import APIMothClassifier
from trapdata.api.models.localization import APIObjectDetector
from trapdata.api.schemas import (
    AlgorithmReference,
    BoundingBox,
    ClassificationResponse,
    DetectionResponse,
)
from trapdata.ml.models.localization import ObjectDetector
from trapdata.ml.pipeline_definition import PipelineDefinition, PipelineStage


class StubClassifier(APIMothClassifier):
    """A classifier that loads no weights.

    It works on both paths. The /process path constructs it and
    calls ``run``; the worker path calls ``reset``, ``predict_batch``,
    ``post_process_batch`` and ``update_detection_classification``. Either way,
    each detection gets the label that ``labels`` holds for its
    ``source_image_id``. ``run`` leaves the detections in ``unread_ids``
    unlabelled but still in ``results``, as the real classifier does when a
    crop's image cannot be opened.
    """

    name = "Stub classifier"
    description = "stub classifier"
    weights_path = "https://example.invalid/classifier.pt"
    labels_path = None
    category_map: dict = {}

    key = "stub_classifier"
    labels: dict[str, str] = {}
    unread_ids: frozenset[str] = frozenset()

    def __init__(self, source_images=(), detections=(), terminal=True, **kwargs):
        self.detections = list(detections)
        self.terminal = terminal
        self.results: list[DetectionResponse] = []
        for key, value in kwargs.items():
            setattr(self, key, value)
        # Recorded on the class, because the /process path builds and drops the
        # instance inside the runner.
        type(self).received_init_kwargs = {"terminal": terminal, **kwargs}

    def _label(self, detection: DetectionResponse) -> None:
        # The real update_classification attaches the label. Every stub shares
        # one display name, so a pipeline of stubs also checks that a label
        # replaces only the earlier label with its own algorithm key.
        self.update_classification(
            detection,
            ClassificationResponse(
                classification=self.labels[detection.source_image_id],
                scores=[1.0],
                logits=[0.0],
                algorithm=AlgorithmReference(name=self.name, key=self.get_key()),
                terminal=self.terminal,
                timestamp=datetime.datetime.now(),
            ),
        )

    def run(self) -> list[DetectionResponse]:
        for detection in self.detections:
            if detection.source_image_id not in self.unread_ids:
                self._label(detection)
        self.results = self.detections
        return self.results

    def get_transforms(self):
        return lambda crop: torch.zeros(3, 4, 4)

    def predict_batch(self, batch):
        return batch

    def post_process_batch(self, batch_output):
        return [None for _ in batch_output]

    def update_detection_classification(
        self, seconds_per_item, image_id, detection_idx, predictions
    ):
        detection = self.detections[detection_idx]
        self._label(detection)
        return detection


class StubDetector(APIObjectDetector, ObjectDetector):
    """A detector that loads no weights and finds one 16x16 box per image, on
    both paths: ``run`` for the source images it was built with, ``detect`` for
    a batch of 16x16 image tensors."""

    name = "Stub detector"
    description = "stub detector"
    weights_path = "https://example.invalid/detector.pt"
    labels_path = None
    category_map = {0: "object"}

    def __init__(self, source_images=(), **kwargs):
        self.source_images = list(source_images)
        self.results: list[DetectionResponse] = []

    key = "stub-detector"

    def run(self) -> list[DetectionResponse]:
        self.results = [
            self.make_detection(
                source_image.id, BoundingBox(x1=0, y1=0, x2=16, y2=16), 0
            )
            for source_image in self.source_images
        ]
        return self.results

    def predict_batch(self, images):
        return list(images)

    def post_process_batch(self, batch_output):
        return [[[0, 0, 16, 16]] for _ in batch_output]

    def save_results(self, item_ids, batch_output, seconds_per_item, *args, **kwargs):
        for image_id, image_output in zip(item_ids, batch_output):
            for x1, y1, x2, y2 in image_output:
                bbox = BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
                self.results.append(
                    self.make_detection(image_id, bbox, seconds_per_item)
                )


def stub_filter(key: str, labels: dict[str, str], **attrs) -> type[StubClassifier]:
    # The runner requires a filter's pass labels to be among its algorithm's
    # labels, so the category map holds every label the stub gives plus "pass".
    category_map = dict(enumerate(sorted({"pass", *labels.values()})))
    return type(
        f"Filter_{key}",
        (StubClassifier,),
        {"key": key, "labels": labels, "category_map": category_map, **attrs},
    )


def stub_terminal(labels: dict[str, str], **attrs) -> type[StubClassifier]:
    return type(
        "Terminal", (StubClassifier,), {"key": "species", "labels": labels, **attrs}
    )


def stub_pipeline_definition(
    filter_algorithm: type[StubClassifier],
    terminal_algorithm: type[StubClassifier],
    pass_labels=("pass",),
    **kwargs,
) -> PipelineDefinition:
    """A pipeline of the stub detector, one filter and a terminal classifier."""
    return PipelineDefinition(
        stages=(
            PipelineStage(algorithm=StubDetector),
            PipelineStage(algorithm=filter_algorithm, pass_labels=pass_labels),
            PipelineStage(algorithm=terminal_algorithm, terminal=True),
        ),
        **kwargs,
    )


def labels_by_algorithm_key(
    detection: DetectionResponse,
) -> dict[str, tuple[str, bool]]:
    """Map each algorithm key on ``detection`` to its label and terminal flag."""
    return {
        c.algorithm.key: (c.classification, c.terminal)
        for c in detection.classifications
    }
