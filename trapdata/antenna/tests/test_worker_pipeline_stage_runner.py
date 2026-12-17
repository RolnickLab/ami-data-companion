"""Unit tests for the worker's pipeline stage runner and the in-memory
``detect`` and ``classify`` calls it makes.

The algorithms are stubs, so no test loads model weights. The tests pin these
rules: the runner and its algorithms live for a whole job but keep no batch
data, a batch with repeated image ids is rejected, and ``_process_batch``
returns each detection with the labels its pipeline stages gave it.
"""

import gc
import weakref

import pytest
import torch

from trapdata.antenna import worker
from trapdata.api.tests.stub_algorithms import (
    StubDetector,
    labels_by_algorithm_key,
    stub_filter,
    stub_pipeline_definition,
    stub_terminal,
)


def _stub_runner(
    filter_labels: dict[str, str], terminal_labels: dict[str, str]
) -> worker.AntennaWorkerPipelineStageRunner:
    return worker.AntennaWorkerPipelineStageRunner(
        pipeline_definition=stub_pipeline_definition(
            stub_filter("filter", filter_labels), stub_terminal(terminal_labels)
        ),
        pipeline_slug="stub",
    )


def test_worker_runner_keeps_no_batch_alive():
    """The worker's runner and its algorithms live for a whole job. Each batch
    call returns only that batch's detections. After the caller drops its
    references, the batch's image tensor and detections are collected, the
    loaded detector holds no results, and the runner cannot store batch data on
    itself."""
    pipeline_stage_runner = _stub_runner(
        filter_labels={"img0": "pass", "img1": "pass"},
        terminal_labels={"img0": "Species A", "img1": "Species B"},
    )
    image = torch.zeros(3, 16, 16)
    detections = pipeline_stage_runner.run_batch(images=[image], image_ids=["img0"])
    image_ref, detection_ref = weakref.ref(image), weakref.ref(detections[0])

    second_batch_detections = pipeline_stage_runner.run_batch(
        images=[torch.zeros(3, 16, 16)], image_ids=["img1"]
    )
    del image, detections
    gc.collect()

    assert [d.source_image_id for d in second_batch_detections] == ["img1"]
    assert image_ref() is None
    assert detection_ref() is None
    assert len(pipeline_stage_runner.pipeline_algorithms) == 3
    for algorithm in pipeline_stage_runner.pipeline_algorithms.values():
        assert algorithm.results == []
    with pytest.raises(AttributeError):
        pipeline_stage_runner.last_images = []


def test_algorithms_clear_their_batch_when_a_call_raises():
    """A detector or classifier loaded for a whole job keeps none of a batch
    whose ``detect`` or ``classify`` call raised partway."""

    class FailingDetector(StubDetector):
        def save_results(self, *args, **kwargs):
            super().save_results(*args, **kwargs)
            raise RuntimeError("detector failed")

    class FailingClassifier(stub_terminal({"img0": "Species A"})):
        def post_process_batch(self, batch_output):
            raise RuntimeError("classifier failed")

    detector = FailingDetector()
    with pytest.raises(RuntimeError, match="detector failed"):
        detector.detect(images=[torch.zeros(3, 16, 16)], image_ids=["img0"])
    assert detector.results == []

    classifier = FailingClassifier()
    detections = StubDetector().detect(
        images=[torch.zeros(3, 16, 16)], image_ids=["img0"]
    )
    with pytest.raises(RuntimeError, match="classifier failed"):
        classifier.classify(
            detections=detections, image_tensors={"img0": torch.zeros(3, 16, 16)}
        )
    assert classifier.detections == []
    assert classifier.results == []


def test_worker_runner_rejects_repeated_image_ids():
    """A batch whose image ids repeat is rejected, naming the id, instead of
    silently processing only one of the images that share it."""
    pipeline_stage_runner = _stub_runner(
        filter_labels={"img0": "pass"}, terminal_labels={"img0": "Species A"}
    )
    with pytest.raises(ValueError, match=r"repeated ids: \['img0'\]"):
        pipeline_stage_runner.run_batch(
            images=[torch.zeros(3, 16, 16) for _ in range(3)],
            image_ids=["img0", "img1", "img0"],
        )


def test_worker_batch_splits_binary_labels_with_stub_models():
    """With stub models, ``_process_batch`` returns a non-moth detection with only
    its non-terminal binary label, and a moth detection with the non-terminal
    binary label plus the terminal species label."""
    pipeline_definition = stub_pipeline_definition(
        stub_filter("binary", {"img0": "moth", "img1": "nonmoth", "img2": "moth"}),
        stub_terminal({"img0": "Species A", "img2": "Species B"}),
        pass_labels=("moth",),
    )
    image_ids = ["img0", "img1", "img2"]
    batch = {
        "images": [torch.zeros(3, 16, 16) for _ in image_ids],
        "image_ids": image_ids,
        "reply_subjects": [f"reply_{i}" for i in image_ids],
        "image_urls": [f"http://example.com/{i}.jpg" for i in image_ids],
        "failed_items": [],
    }

    n_items, n_detections, batch_results, _, _ = worker._process_batch(
        batch=batch,
        batch_num=0,
        pipeline_stage_runner=worker.AntennaWorkerPipelineStageRunner(
            pipeline_definition=pipeline_definition,
            pipeline_slug="quebec_vermont_moths_2023",
        ),
    )

    assert (n_items, n_detections) == (3, 3)
    by_subject = {r.reply_subject: r.result for r in batch_results}
    [d1] = by_subject["reply_img1"].detections
    assert labels_by_algorithm_key(d1) == {"binary": ("nonmoth", False)}
    [d0] = by_subject["reply_img0"].detections
    assert labels_by_algorithm_key(d0) == {
        "binary": ("moth", False),
        "species": ("Species A", True),
    }
