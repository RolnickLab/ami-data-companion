import datetime
import typing

from trapdata.ml.models.localization import MothObjectDetector_FasterRCNN_2023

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
        super().run()
        return self.results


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
