import collections
import datetime
import logging
import pathlib
import tempfile
import typing
import unittest
from unittest import TestCase

import PIL.Image
import pytest
import torch

from trapdata.api.models.classification import (
    APIMothClassifier,
    MothClassifierBinary,
    MothClassifierQuebecVermont,
)
from trapdata.api.models.localization import APIMothDetector
from trapdata.api.schemas import (
    AlgorithmReference,
    BoundingBox,
    DetectionResponse,
    SourceImage,
)
from trapdata.api.tests.image_server import StaticFileTestServer
from trapdata.common.filemanagement import find_images
from trapdata.tests import TEST_IMAGES_BASE_PATH

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


TEST_IMAGE_SIZE = (100, 100)
TEST_BASE64_IMAGES = {
    # 10x10 pixel images
    "RED": "iVBORw0KGgoAAAANSUhEUgAAAAoAAAAKCAYAAACNMs+9AAAAFUlEQVR42mP8z8BQz0AEYBxVSF+FABJADveWkH6oAAAAAElFTkSuQmCC",  # noqa: E501
    "GREEN": "iVBORw0KGgoAAAANSUhEUgAAAAoAAAAKCAYAAACNMs+9AAAAFUlEQVR42mNk+M9Qz0AEYBxVSF+FAAhKDveksOjmAAAAAElFTkSuQmCC",  # noqa: E501
    "BLUE": "iVBORw0KGgoAAAANSUhEUgAAAAoAAAAKCAYAAACNMs+9AAAAFUlEQVR42mNkYPhfz0AEYBxVSF+FAP5FDvcfRYWgAAAAAElFTkSuQmCC",  # noqa: E501
    "BROWSER_STRING": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAoAAAAKCAYAAACNMs+9AAAAFUlEQVR42mNkYPhfz0AEYBxVSF+FAP5FDvcfRYWgAAAAAElFTkSuQmCC=",  # noqa: E501
}


def get_empty_test_images(read: bool = False):
    assert len(TEST_BASE64_IMAGES) > 0, "No empty test images found"
    images = [SourceImage(id=name, b64=b64) for name, b64 in TEST_BASE64_IMAGES.items()]
    if read:
        for image in images:
            image.open(raise_exception=True)
    return list(images)


def get_empty_detections():
    # Return one large detection for each image
    # @TODO Also test zero sized box = [0, 0, 0, 0]
    return [
        DetectionResponse(
            source_image_id=img.id,
            bbox=BoundingBox.from_coords([0, 0, img.width, img.height]),  # type: ignore
            algorithm=AlgorithmReference(
                name="Full width and height",
                key="full_width_height",
            ),
            timestamp=datetime.datetime.now(),
        )
        for img in get_empty_test_images(read=True)
    ]


def make_image():
    # Create a fake test image and save to temporary filepath

    img = PIL.Image.new("RGB", TEST_IMAGE_SIZE, color="red")  # type: ignore
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        img.save(f.name)
        return f.name


def get_test_images(
    subdirs: typing.Iterable[str] = ("vermont", "panama"),
    limit: int = 6,
    with_urls: bool = False,
) -> list[SourceImage]:
    return [
        SourceImage(
            id=str(img["path"].name),
            filepath=img["path"],
            url=img["url"] if with_urls else None,
        )
        for subdir in subdirs
        for img in find_images(pathlib.Path(TEST_IMAGES_BASE_PATH) / subdir)
    ][:limit]


def check_for_duplicate_classifications(results: list[DetectionResponse]):
    """
    Ensure that there is only one classification per classifier, per bounding box
    """
    result_counts = collections.defaultdict(int)
    for result in results:
        for classification in result.classifications:
            bbox = result.bbox.to_tuple()
            unique_result = tuple(list(bbox) + [classification.algorithm.key])
            result_counts[unique_result] += 1

    duplicates = {k: v for k, v in result_counts.items() if v > 1}
    msg = f"Duplicate detections found: {duplicates}"
    assert not duplicates, msg


class TestLocalization(TestCase):
    def test_localization_zero(self):
        detector = APIMothDetector(source_images=get_empty_test_images())
        detector.run()
        results = detector.results
        self.assertEqual(len(results), 0)

    def test_localization(self):
        test_images = get_test_images()
        detector = APIMothDetector(
            source_images=test_images,
        )
        detector.run()
        results = detector.results

        # Results are not grouped by image, all detections are in one list
        results_image_ids = {det.source_image_id for det in results}
        all_test_image_ids = {img.id for img in test_images}

        # If an image has no detections, it is not included in the results
        # Check that results_image_ids is a subset of all_test_image_ids
        assert set(results_image_ids).issubset(all_test_image_ids)

        # @TODO ensure bounding boxes are correct

        for detection in detector.results:
            msg = "Detection result is not a Detection object"
            assert isinstance(detection, DetectionResponse), msg
            self.assertIn(detection.source_image_id, all_test_image_ids)


class TestClassification(TestCase):
    def get_detections(self, test_images: list[SourceImage]) -> list[DetectionResponse]:
        # @TODO Reuse the results from the localization test. Or provide serialized
        # results.
        detector = APIMothDetector(
            source_images=test_images,
        )
        detector.run()
        return detector.results

    def filter_detections(
        self,
        test_images: list[SourceImage],
        detections: list[DetectionResponse],
    ) -> list[DetectionResponse]:
        # Filter detections based on results of the binary classifier
        classifier = MothClassifierBinary(
            source_images=test_images,
            detections=detections,
            filter_results=True,
        )
        classifier.run()
        filtered_detections = classifier.results
        self.assertLessEqual(len(filtered_detections), len(detections))
        return filtered_detections

    def test_classification_zero(self):
        classifier = MothClassifierQuebecVermont(
            source_images=get_empty_test_images(),
            detections=get_empty_detections(),
        )
        classifier.run()
        results = classifier.results
        print(results)
        self.assertGreater(len(results), 0)
        # Assert that all results have very low scores
        for result in results:
            for classification in result.classifications:
                self.assertLessEqual(classification.scores[0], 0.4)

    @pytest.mark.skip(reason="Binary classifier is classifying empty images as moths")
    def test_binary_classification_zero(self):
        # @TODO
        # This is classifying empty images as moths!

        classifier = MothClassifierBinary(
            source_images=get_empty_test_images(),
            detections=get_empty_detections(),
        )
        classifier.run()
        results = classifier.results
        self.assertGreater(len(results), 0)
        # Assert that all results are predicted negative and have high scores
        for result in results:
            for classification in result.classifications:
                self.assertEqual(
                    classification.classification,
                    MothClassifierBinary.negative_binary_label,
                )
                self.assertLessEqual(classification.scores[0], 0.9)

    def test_binary_classification(self):
        test_images = get_test_images()
        detections = self.get_detections(test_images)
        classifier = MothClassifierBinary(
            source_images=test_images,
            detections=detections,
        )
        classifier.run()
        results = classifier.results

        check_for_duplicate_classifications(results)

        self.assertEqual(len(results), len(detections))
        for result in results:
            for classification in result.classifications:
                self.assertIn(
                    classification.classification,
                    (
                        MothClassifierBinary.positive_binary_label,
                        MothClassifierBinary.negative_binary_label,
                    ),
                )
        # @TODO ensure classification results are correct

    def test_classification(self):
        test_images = get_test_images()
        detections = self.get_detections(test_images)
        detections = self.filter_detections(test_images, detections)
        classifier = MothClassifierQuebecVermont(
            source_images=test_images,
            detections=detections,
        )
        classifier.run()
        results = classifier.results
        # image_lookup = {img.id: img for img in test_images}
        self.assertEqual(len(results), len(detections))

        check_for_duplicate_classifications(results)

        # Assert that each result has at least one classification
        for result in results:
            msg = f"{result} has no classifications"
            self.assertGreater(len(result.classifications), 0, msg)

        # @TODO ensure classification results are correct


class TestSourceImageSchema(TestCase):
    def setUp(self) -> None:
        super().setUp()
        self.test_image = make_image()

    def test_filepath(self):
        filepath = self.test_image
        source_image = SourceImage(id="1", filepath=filepath)
        self.assertEqual(source_image.filepath, filepath)
        img = source_image.open()
        self.assertIsNotNone(img)
        assert img is not None  # For type hinting
        self.assertEqual(img.size, TEST_IMAGE_SIZE)
        img.close()

    def test_url(self):
        """
        A source image created from a URL downloads the image and reads its size.

        The image is served by a local HTTP server rather than fetched from the
        public internet, so the test does not break when a third-party host
        becomes unreachable or changes which image sizes it will serve. The
        dimensions are deliberately unequal so the assertion would catch a
        mixed-up or placeholder image rather than only a failed download.
        """
        image_size = (103, 94)
        with tempfile.TemporaryDirectory() as served_dir:
            filename = "source-image.png"
            PIL.Image.new("RGB", image_size, color="blue").save(  # type: ignore
                pathlib.Path(served_dir) / filename
            )
            with StaticFileTestServer(served_dir) as file_server:
                url = file_server.get_url(filename)
                source_image = SourceImage(id="1", url=url)
                self.assertEqual(source_image.url, url)
                img = source_image.open()
                self.assertIsNotNone(img)
                assert img is not None
                self.assertEqual(img.size, image_size)
                img.close()

    def test_bad_base64(self):
        base64_string = "happy birthday"
        source_image = SourceImage(id="1", b64=base64_string)
        from binascii import Error

        with self.assertRaises(Error):
            source_image.open(raise_exception=True)

    def _test_base64(self, base64_string):
        source_image = SourceImage(id="1", b64=base64_string)
        img = source_image.open(raise_exception=True)
        self.assertIsNotNone(img)
        assert img is not None
        self.assertEqual(img.size, (10, 10))
        img.close()

    def test_base64_images(self):
        for image in TEST_BASE64_IMAGES.values():
            self._test_base64(image)


if __name__ == "__main__":
    unittest.main()


class _ChunkRecordingClassifier(APIMothClassifier):
    """A classifier that loads no weights. Each crop is one pixel whose value
    names its column, and that value is the crop's label."""

    name = "Chunk recording classifier"

    def __init__(self, batch_size: int = 4, out_of_memory_above: int | None = None):
        self.batch_size = batch_size
        # Chunks larger than this raise a CUDA out-of-memory error.
        self.out_of_memory_above = out_of_memory_above
        self.batch_sizes: list[int] = []
        self.labels_by_detection_idx: dict[int, int] = {}

    def get_key(self) -> str:
        return "chunk_recording_classifier"

    def reset(self, detections):
        self.detections = list(detections)

    def get_transforms(self):
        return lambda crop: crop.reshape(-1)[:1]

    def predict_batch(self, batch):
        self.batch_sizes.append(len(batch))
        if (
            self.out_of_memory_above is not None
            and len(batch) > self.out_of_memory_above
        ):
            raise torch.OutOfMemoryError(
                "CUDA out of memory. Tried to allocate 426 MiB"
            )
        return batch[:, 0]

    def post_process_batch(self, output):
        return [int(value) for value in output]

    def update_detection_classification(
        self, seconds_per_item, image_id, detection_idx, predictions
    ):
        self.labels_by_detection_idx[detection_idx] = predictions


def test_classifiers_give_the_same_labels_when_crops_are_chunked():
    """A detector can return thousands of boxes per image, so classify() works
    in chunks of crops. The model must never see more than one chunk, and every
    detection must get the label it gets when all crops go at once, including
    when a box that cannot be cropped sits between the others."""
    n_boxes = 11
    image = torch.arange(n_boxes, dtype=torch.float32).repeat(3, 1, 1)  # (3, 1, 11)
    detections = [
        DetectionResponse(
            source_image_id="img",
            # Box 5 has no width, so it cannot be cropped.
            bbox=BoundingBox(x1=x, y1=0, x2=x if x == 5 else x + 1, y2=1),
            algorithm=AlgorithmReference(name="detector", key="detector"),
            timestamp=datetime.datetime.now(),
        )
        for x in range(n_boxes)
    ]

    def classify_with_chunk_size(chunk_size: int) -> _ChunkRecordingClassifier:
        classifier = _ChunkRecordingClassifier(batch_size=chunk_size)
        classifier.classify(detections=detections, image_tensors={"img": image})
        return classifier

    whole = classify_with_chunk_size(chunk_size=1000)
    chunked = classify_with_chunk_size(chunk_size=4)

    assert whole.batch_sizes == [n_boxes - 1]
    assert max(chunked.batch_sizes) <= 4
    assert sum(chunked.batch_sizes) == n_boxes - 1
    assert chunked.labels_by_detection_idx == whole.labels_by_detection_idx
    assert list(chunked.labels_by_detection_idx.items()) == [
        (x, x) for x in range(n_boxes) if x != 5
    ]


def _one_pixel_detections(n_boxes: int) -> tuple[torch.Tensor, list[DetectionResponse]]:
    image = torch.arange(n_boxes, dtype=torch.float32).repeat(3, 1, 1)
    detections = [
        DetectionResponse(
            source_image_id="img",
            bbox=BoundingBox(x1=x, y1=0, x2=x + 1, y2=1),
            algorithm=AlgorithmReference(name="detector", key="detector"),
            timestamp=datetime.datetime.now(),
        )
        for x in range(n_boxes)
    ]
    return image, detections


def test_classifier_halves_its_chunks_when_gpu_memory_runs_out():
    """A chunk that fails to allocate GPU memory is retried at half the size, and
    every detection still gets its own label, in order."""
    image, detections = _one_pixel_detections(10)
    classifier = _ChunkRecordingClassifier(batch_size=8, out_of_memory_above=2)

    classifier.classify(detections=detections, image_tensors={"img": image})

    # 8 fails, 4 fails, then 2 at a time for the rest of the call.
    assert classifier.batch_sizes == [8, 4, 2, 2, 2, 2, 2]
    assert classifier.labels_by_detection_idx == {x: x for x in range(10)}


def test_classifier_raises_when_one_crop_does_not_fit():
    image, detections = _one_pixel_detections(3)
    classifier = _ChunkRecordingClassifier(batch_size=2, out_of_memory_above=0)

    with pytest.raises(torch.OutOfMemoryError):
        classifier.classify(detections=detections, image_tensors={"img": image})
    assert classifier.batch_sizes == [2, 1]


def test_classifier_does_not_retry_other_errors():
    image, detections = _one_pixel_detections(3)
    classifier = _ChunkRecordingClassifier(batch_size=2)
    classifier.predict_batch = lambda batch: (_ for _ in ()).throw(
        RuntimeError("shape mismatch")
    )

    with pytest.raises(RuntimeError, match="shape mismatch"):
        classifier.classify(detections=detections, image_tensors={"img": image})


def test_detector_runs_batch_size_images_per_forward_pass():
    """The worker hands the detector a whole fetch batch; it runs
    localization_batch_size images at a time."""
    detector = APIMothDetector.__new__(APIMothDetector)
    detector.batch_size = 2
    detector.name = "Stub detector"
    forward_pass_sizes = []

    def predict_batch(images):
        forward_pass_sizes.append(len(images))
        return [[] for _ in images]

    detector.predict_batch = predict_batch
    detector.post_process_batch = lambda output: output
    detector.save_results = lambda item_ids, batch_output, seconds_per_item: None
    detector.detect(images=[torch.zeros(3, 4, 4)] * 5, image_ids=list("abcde"))

    assert forward_pass_sizes == [2, 2, 1]
