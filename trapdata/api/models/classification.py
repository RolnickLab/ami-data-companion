import datetime
import typing

import numpy as np
import torch

from trapdata.common.logs import logger
from trapdata.ml import trained_heads
from trapdata.ml.models.base import ClassifierResult
from trapdata.ml.models.bioclip import (
    BioCLIP25NewfoundlandClassifier,
    BioCLIP25PanamaClassifier,
)
from trapdata.ml.models.classification import (
    GlobalMothSpeciesClassifier,
    InferenceBaseClass,
    InsectOrderClassifier2025,
    MothNonMothClassifier,
    PanamaMothSpeciesClassifier2024,
    PanamaMothSpeciesClassifierMixedResolution2023,
    QuebecVermontMothSpeciesClassifier2024,
    TuringAnguillaSpeciesClassifier,
    TuringCostaRicaSpeciesClassifier,
    TuringKenyaUgandaSpeciesClassifier,
    UKDenmarkMothSpeciesClassifier2024,
)

from ..datasets import ClassificationImageDataset
from ..schemas import (
    AlgorithmReference,
    ClassificationResponse,
    DetectionResponse,
    EmbeddingResponse,
    SourceImage,
)
from .base import APIInferenceBaseClass

# Most crops a classifier transforms, stacks and classifies at once in
# classify(). A detector can return hundreds of boxes per image, and stacking
# every crop of a batch of images into one tensor can exhaust memory.
CROP_CHUNK_SIZE = 256


class APIMothClassifier(
    APIInferenceBaseClass,
    InferenceBaseClass,
):
    task_type = "classification"

    def __init__(
        self,
        source_images: typing.Iterable[SourceImage],
        detections: typing.Iterable[DetectionResponse],
        terminal: bool = True,
        *args,
        **kwargs,
    ):
        self.source_images = source_images
        self.detections = list(detections)
        self.terminal = terminal
        self.results: list[DetectionResponse] = []
        super().__init__(*args, **kwargs)
        logger.info(
            f"Initialized {self.__class__.__name__} with {len(self.detections)} "
            "detections"
        )

    def reset(self, detections: typing.Iterable[DetectionResponse]):
        self.detections = list(detections)
        self.results = []

    def get_dataset(self):
        return ClassificationImageDataset(
            source_images=self.source_images,
            detections=self.detections,
            image_transforms=self.get_transforms(),
            batch_size=self.batch_size,
        )

    def post_process_batch(self, batch_output: torch.Tensor | tuple):
        """
        Return the labels, softmax/calibrated scores, and the original logits for
        each image in the batch.

        Almost like the base class method, but we need to return the logits as well.

        A model whose head can be retrained returns ``(logits, features)`` so the
        embedding travels with the classification it produced; anything else returns
        logits alone.
        """
        if isinstance(batch_output, tuple):
            logits, features = batch_output
            features = features.cpu()
        else:
            logits, features = batch_output, None

        predictions = torch.nn.functional.softmax(logits, dim=1)
        predictions = predictions.cpu().numpy()
        logits = logits.cpu()

        batch_results = []

        for i, pred in enumerate(predictions):
            class_indices = np.arange(len(pred))
            labels = [self.category_map[i] for i in class_indices]
            logit = logits[i].tolist()

            result = ClassifierResult(
                labels=labels,
                logit=logit,
                scores=pred.tolist(),
                features=features[i].tolist() if features is not None else None,
            )

            batch_results.append(result)

        logger.debug(f"Post-processing result batch: {batch_results}")

        return batch_results

    def get_best_label(self, predictions):
        """
        Convenience method to get the best label from the predictions, which are a list of tuples
        in the order of the model's class index, NOT the values.

        This must not modify the predictions list!

        predictions look like:
        [
            ('label1', score1, logit1),
            ('label2', score2, logit2),
            ...
        ]
        """
        best_label = predictions.labels[np.argmax(predictions.scores)]
        return best_label

    def save_results(
        self, metadata, batch_output, seconds_per_item, *args, **kwargs
    ) -> list[DetectionResponse]:
        image_ids = metadata[0]
        detection_idxes = metadata[1]
        for image_id, detection_idx, predictions in zip(
            image_ids, detection_idxes, batch_output
        ):
            self.update_detection_classification(
                seconds_per_item,
                image_id,
                detection_idx,
                predictions,
            )

        self.results = self.detections
        logger.info(f"Saving {len(self.results)} detections with classifications")
        return self.results

    def update_classification(
        self, detection: DetectionResponse, new_classification: ClassificationResponse
    ) -> None:
        # Replace an earlier label from this algorithm, matched by key rather than
        # by display name, because a pipeline keeps algorithm keys unique but not
        # names. Labels from the other pipeline stages stay on the detection.
        new_algorithm_key = new_classification.algorithm.key
        detection.classifications = [
            c for c in detection.classifications if c.algorithm.key != new_algorithm_key
        ]
        # Add the new classification for this algorithm
        detection.classifications.append(new_classification)
        logger.debug(
            f"Updated classification for detection {detection.bbox}. "
            f"Total classifications: {len(detection.classifications)}"
        )

    def update_detection_classification(
        self,
        seconds_per_item: float,
        image_id: str,
        detection_idx: int,
        predictions: ClassifierResult,
    ) -> DetectionResponse:
        detection = self.detections[detection_idx]
        if detection.source_image_id != image_id:
            raise ValueError(
                f"Detection index {detection_idx} has mismatched image_id: "
                f"expected '{image_id}', got '{detection.source_image_id}'"
            )

        classification = ClassificationResponse(
            classification=self.get_best_label(predictions),
            scores=predictions.scores,
            logits=predictions.logit,
            features=predictions.features,
            inference_time=seconds_per_item,
            algorithm=AlgorithmReference(name=self.name, key=self.get_key()),
            timestamp=datetime.datetime.now(),
            terminal=self.terminal,
        )
        self.update_classification(detection, classification)
        if predictions.features is not None:
            # Also on the detection, where Antenna stores vectors (antenna#1462).
            embedding = EmbeddingResponse(
                features=predictions.features, algorithm=classification.algorithm
            )
            detection.embeddings = [
                e
                for e in (detection.embeddings or [])
                if e.algorithm.key != embedding.algorithm.key
            ] + [embedding]
        return detection

    # These classes are combined with the ML-layer classes by multiple
    # inheritance, so a method name here must not be one the ML-layer classes
    # define (run, reset, predict_batch, save_results) unless it is meant to
    # replace that behaviour, as run() does. run() reads images through the
    # algorithm's own dataset; classify() takes images already in memory.
    @torch.no_grad()
    def classify(
        self,
        detections: list[DetectionResponse],
        image_tensors: dict[str, torch.Tensor],
    ) -> list[DetectionResponse]:
        """Classify detections by cropping images already decoded in memory. The
        Antenna worker uses this mode.

        ``image_tensors`` maps each source image id to a CHW float tensor with
        values from 0 to 1. Each label is attached to its detection in place. A
        detection whose box has zero width or height in pixels cannot be cropped;
        it is logged and left out of the returned list, so it is not returned as a
        bare box. Crops are transformed and classified ``CROP_CHUNK_SIZE`` at a
        time, so the memory for transformed crops does not grow with the number of
        detections.
        Returns the detections it classified. The per-call state on the
        classifier is cleared when the call ends, also when it raises, so a
        classifier loaded for a whole job does not keep a batch alive. Callers
        use the return value and do not read ``results`` afterwards.

        Example, with ``detections`` from a detector's ``detect`` call::

            classifier = MothClassifierBinary(source_images=[], detections=[])
            detections = classifier.classify(
                detections=detections, image_tensors={"night1": image}
            )
            detections[0].classifications[-1].classification  # "moth"
        """
        self.reset(detections)
        try:
            transforms = self.get_transforms()

            crops = []
            valid_indices = []
            for idx, detection in enumerate(self.detections):
                image_tensor = image_tensors[detection.source_image_id]
                bbox = detection.bbox
                y1, y2 = int(bbox.y1), int(bbox.y2)
                x1, x2 = int(bbox.x1), int(bbox.x2)
                if y1 >= y2 or x1 >= x2:
                    logger.warning(
                        f"Skipping {self.get_key()} detection {idx} with invalid bbox: "
                        f"({x1},{y1})->({x2},{y2})"
                    )
                    continue
                # A slice is a view of the image tensor, so collecting them is cheap.
                crops.append(image_tensor[:, y1:y2, x1:x2])
                valid_indices.append(idx)

            for start in range(0, len(crops), CROP_CHUNK_SIZE):
                chunk = torch.stack(
                    [
                        transforms(crop)
                        for crop in crops[start : start + CROP_CHUNK_SIZE]
                    ]
                )
                predictions_batch = self.post_process_batch(self.predict_batch(chunk))
                for idx, predictions in zip(
                    valid_indices[start : start + CROP_CHUNK_SIZE], predictions_batch
                ):
                    self.update_detection_classification(
                        seconds_per_item=0,
                        image_id=self.detections[idx].source_image_id,
                        detection_idx=idx,
                        predictions=predictions,
                    )

            return [self.detections[idx] for idx in valid_indices]
        finally:
            self.reset([])

    def run(self) -> list[DetectionResponse]:
        """Classify the detections, reading each crop's image by URL through this
        classifier's own dataset. The /process path uses this mode."""
        logger.info(
            f"Starting {self.__class__.__name__} run with {len(self.results)} "
            "detections"
        )
        super().run()
        logger.info(
            f"Finished {self.__class__.__name__} run. "
            f"Processed {len(self.results)} detections"
        )
        return self.results


class MothClassifierBinary(APIMothClassifier, MothNonMothClassifier):
    pass


class MothClassifierBioCLIP25Newfoundland(
    APIMothClassifier, BioCLIP25NewfoundlandClassifier
):
    pass


class MothClassifierBioCLIP25Panama(APIMothClassifier, BioCLIP25PanamaClassifier):
    pass


class MothClassifierPanama(
    APIMothClassifier, PanamaMothSpeciesClassifierMixedResolution2023
):
    pass


class MothClassifierPanama2024(APIMothClassifier, PanamaMothSpeciesClassifier2024):
    pass


class MothClassifierUKDenmark(APIMothClassifier, UKDenmarkMothSpeciesClassifier2024):
    pass


class MothClassifierQuebecVermont(
    APIMothClassifier, QuebecVermontMothSpeciesClassifier2024
):
    pass


class MothClassifierTuringCostaRica(
    APIMothClassifier, TuringCostaRicaSpeciesClassifier
):
    pass


class MothClassifierTuringAnguilla(APIMothClassifier, TuringAnguillaSpeciesClassifier):
    pass


class MothClassifierTuringKenyaUganda(
    APIMothClassifier, TuringKenyaUgandaSpeciesClassifier
):
    pass


class MothClassifierGlobal(APIMothClassifier, GlobalMothSpeciesClassifier):
    pass


class InsectOrderClassifier(APIMothClassifier, InsectOrderClassifier2025):
    pass


def _make_retrained_classifier(
    head: "trained_heads.TrainedHead", classifier_choices: dict
) -> type:
    """
    Build the classifier class that serves one retrained head.

    A retrained head is stored in the label-map convention save_head writes, so it is served
    through the Newfoundland-style base. Only the backbone it was fit on varies by source, so
    carry that across from the source algorithm; fall back to the default if it is unknown.
    """
    source_key = head.metadata.get("algorithm_key")
    source = classifier_choices.get(source_key) if source_key else None
    if source_key and source is None:
        logger.warn(
            f"Retrained head '{head.name}' names an unknown source algorithm '{source_key}'; serving on the default backbone"
        )

    attrs = {
        "name": f"BioCLIP 2.5 + LogReg head (retrained {head.name})",
        "description": (
            "A classifier head retrained from verified identifications. "
            f"Trained on {sum(head.metadata.get('counts', {}).values()) or 'an unrecorded number of'} crops."
        ),
        "key": head.pipeline_slug,
        "head_local_dir": str(head.directory),
        "head_filename": f"{head.name}{trained_heads.HEAD_SUFFIX}",
        "categories_filename": f"{head.name}{trained_heads.LABELS_SUFFIX}",
    }
    for attr in ("backbone_name", "embedding_dimensions"):
        value = getattr(source, attr, None)
        if value is not None:
            attrs[attr] = value

    return type(
        f"MothClassifierRetrained_{head.name.replace('-', '_')}",
        (MothClassifierBioCLIP25Newfoundland,),
        attrs,
    )


def register_retrained_heads(
    classifier_choices: dict, directory: str | None = None
) -> list[str]:
    """
    Add every retrained head on disk to the pipeline choices, and say which were added.

    Called at startup and again after a training run, so a head becomes selectable without
    restarting the service.
    """
    added = []
    for head in trained_heads.discover(directory):
        if head.pipeline_slug in classifier_choices:
            continue
        classifier_choices[head.pipeline_slug] = _make_retrained_classifier(
            head, classifier_choices
        )
        added.append(head.pipeline_slug)

    if added:
        logger.info(f"Registered {len(added)} retrained head(s): {added}")
    return added
