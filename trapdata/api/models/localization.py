import datetime
import typing

import torch

from trapdata.ml.models.localization import (
    AnyBugObjectDetector_YOLO26s_Mixed_v2,
    MothObjectDetector_FasterRCNN_2023,
    YoloDetection,
)

from ..datasets import LocalizationImageDataset
from ..schemas import AlgorithmReference, BoundingBox, DetectionResponse, SourceImage
from .base import APIInferenceBaseClass


class APIObjectDetector(APIInferenceBaseClass):
    """API behaviour shared by every detector: read source images by URL and
    collect the detections as ``DetectionResponse`` objects in ``results``.

    A subclass lists this class first and an ML-layer detector second, and
    implements ``save_results`` for that detector's output format. This class
    does not subclass ObjectDetector itself, because the desktop app offers every
    direct subclass of ObjectDetector as a detector choice.
    """

    task_type = "localization"

    def __init__(self, source_images: typing.Iterable[SourceImage], *args, **kwargs):
        self.source_images = source_images
        self.results: list[DetectionResponse] = []
        super().__init__(*args, **kwargs)

    def reset(self, source_images: typing.Iterable[SourceImage]):
        self.source_images = source_images
        self.results = []

    def get_dataset(self):
        return LocalizationImageDataset(
            self.source_images, self.get_transforms(), batch_size=self.batch_size
        )

    def get_source_image(self, source_image_id: int) -> SourceImage:
        for source_image in self.source_images:
            if source_image.id == source_image_id:
                return source_image
        raise ValueError(f"Source image with id {source_image_id} not found")

    def make_detection(
        self, image_id, bbox: BoundingBox, seconds_per_item
    ) -> DetectionResponse:
        return DetectionResponse(
            source_image_id=image_id,
            bbox=bbox,
            inference_time=seconds_per_item,
            algorithm=AlgorithmReference(name=self.name, key=self.get_key()),
            timestamp=datetime.datetime.now(),
            crop_image_url=None,
        )

    def run(self) -> list[DetectionResponse]:
        """Detect in the source images, read by URL through this detector's own
        dataset. The /process path uses this mode."""
        super().run()
        return self.results

    # These classes are combined with the ML-layer classes by multiple
    # inheritance, so a method name here must not be one the ML-layer classes
    # define (run, reset, predict_batch, save_results) unless it is meant to
    # replace that behaviour, as run() does. run() reads images through the
    # algorithm's own dataset; detect() takes images already in memory.
    @torch.no_grad()
    def detect(
        self, images: list[torch.Tensor], image_ids: list[str]
    ) -> list[DetectionResponse]:
        """Detect in images already decoded in memory. The Antenna worker uses
        this mode.

        Each image is a CHW float tensor with values from 0 to 1, as
        ``torchvision.transforms.ToTensor`` produces, and ``image_ids[i]`` names
        ``images[i]``. The per-call state on the detector is cleared when the
        call ends, also when it raises, so a detector loaded for a whole job does
        not keep a batch alive. Callers use the return value and do not read
        ``results`` afterwards.

        Example::

            image = torchvision.transforms.functional.to_tensor(pil_image)
            detector = APIMothDetector(source_images=[])
            detections = detector.detect(images=[image], image_ids=["night1"])
        """
        self.results = []
        try:
            batch_output = []
            if len(images) > 0:
                batch_output = self.predict_batch(images)
            batch_output = list(self.post_process_batch(batch_output))
            # TODO CGJS: Add seconds per item calculation for both detector and classifier
            self.save_results(
                item_ids=image_ids, batch_output=batch_output, seconds_per_item=0
            )
            return self.results
        finally:
            self.results = []


class APIMothDetector(APIObjectDetector, MothObjectDetector_FasterRCNN_2023):
    def save_results(self, item_ids, batch_output, seconds_per_item, *args, **kwargs):
        for image_id, image_output in zip(item_ids, batch_output):
            for coords in image_output:
                bbox = BoundingBox(
                    x1=coords[0], y1=coords[1], x2=coords[2], y2=coords[3]
                )
                self.results.append(
                    self.make_detection(image_id, bbox, seconds_per_item)
                )


class APIAnyBugDetector_YOLO26s_Mixed_v2(
    APIObjectDetector, AnyBugObjectDetector_YOLO26s_Mixed_v2
):
    def save_results(self, item_ids, batch_output, seconds_per_item, *args, **kwargs):
        detections: list[YoloDetection]
        for image_id, detections in zip(item_ids, batch_output):
            for d in detections:
                bbox = BoundingBox(x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2)
                detection = self.make_detection(image_id, bbox, seconds_per_item)
                detection.rotation = d.rotation
                self.results.append(detection)
