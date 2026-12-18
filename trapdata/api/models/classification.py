import contextlib
import datetime
import typing

import numpy as np
import torch

from trapdata.common.logs import logger
from trapdata.ml.models.base import ClassifierResult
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
    SourceImage,
)
from .base import APIInferenceBaseClass, crop_detections
from .feature_extraction import attach_embedding

# Most crops a classifier transforms, stacks and classifies at once in
# classify(). A detector can return hundreds of boxes per image, and stacking
# every crop of a batch of images into one tensor can exhaust memory.
CROP_CHUNK_SIZE = 256


class APIMothClassifier(
    APIInferenceBaseClass,
    InferenceBaseClass,
):
    task_type = "classification"
    # Defaults for the per-instance state that __init__ sets, so that a subclass
    # that does not call it still classifies without embeddings.
    include_embeddings: bool = False
    _embedding_only: bool = False
    _last_features: torch.Tensor | None = None

    def __init__(
        self,
        source_images: typing.Iterable[SourceImage],
        detections: typing.Iterable[DetectionResponse],
        terminal: bool = True,
        *args,
        include_embeddings: bool = False,
        **kwargs,
    ):
        self.source_images = source_images
        self.detections = list(detections)
        self.terminal = terminal
        self.include_embeddings = include_embeddings
        self._embedding_only = False
        self._last_features: torch.Tensor | None = None
        self.results: list[DetectionResponse] = []
        super().__init__(*args, **kwargs)
        if include_embeddings and not self.supports_features():
            logger.warning(
                f"{self.__class__.__name__} has no feature extractor, so "
                "detections will be returned without embeddings. "
                "Only classifiers built on Resnet50TimmClassifier support them."
            )
        if not self.produces_embeddings:
            # Declared means always sent: Antenna re-sends every capture whose
            # detections lack a vector from an algorithm that declares a length.
            self.embedding_dimensions = None
        logger.info(
            f"Initialized {self.__class__.__name__} with {len(self.detections)} "
            "detections"
        )

    @classmethod
    def supports_features(cls) -> bool:
        """Whether this classifier can return backbone features at all.

        Lets callers tell "embeddings were switched off" apart from "this model
        cannot produce them", which otherwise both look like no vector.
        """
        return cls.forward_with_features is not InferenceBaseClass.forward_with_features

    @property
    def produces_embeddings(self) -> bool:
        """Whether this instance attaches an embedding to each detection it sees."""
        return bool(self.include_embeddings) and self.supports_features()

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

    @torch.no_grad()
    def predict_batch(self, batch: torch.Tensor) -> torch.Tensor:
        """Return the batch logits, stashing features for ``post_process_batch``.

        The base class ``run()`` and ``classify()`` call these two in sequence on
        one batch, which is what lets the features be handed over on the
        instance. ``no_grad`` is declared here rather than left to the caller.
        """
        batch_input = batch.to(self.device, non_blocking=True)
        if self.produces_embeddings:
            logits, self._last_features = self.forward_with_features(batch_input)
        else:
            logits, self._last_features = self.model(batch_input), None
        return logits

    def post_process_batch(self, batch_output: torch.Tensor) -> list[ClassifierResult]:
        """
        Return the labels, softmax/calibrated scores, the original logits and, when
        embeddings are on, the backbone feature vector for each image in the batch.
        """
        logits = batch_output
        features = self._last_features
        self._last_features = None  # Release GPU tensor reference
        if self._embedding_only:
            # Only the vectors are used. Converting every class score to a list
            # costs far more than the backbone pass on large-vocabulary models.
            if features is None:
                raise ValueError(f"{self.name} returned no features to embed")
            return [
                ClassifierResult(labels=None, logit=None, scores=[], features=vec)
                for vec in features.cpu().tolist()
            ]
        predictions = torch.nn.functional.softmax(logits, dim=1)
        predictions = predictions.cpu().numpy()
        logits = logits.cpu()
        if features is not None:
            features = features.cpu()

        batch_results = []

        for i, pred in enumerate(predictions):
            class_indices = np.arange(len(pred))
            labels = [self.category_map[idx] for idx in class_indices]
            logit = logits[i].tolist()
            feature_vec = features[i].tolist() if features is not None else None

            result = ClassifierResult(
                labels=labels,
                logit=logit,
                scores=pred.tolist(),
                features=feature_vec,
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
            if self._embedding_only:
                self.update_detection_embedding(image_id, detection_idx, predictions)
            else:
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
        detection = self._get_detection(image_id, detection_idx)

        classification = ClassificationResponse(
            classification=self.get_best_label(predictions),
            scores=predictions.scores,
            logits=predictions.logit,
            inference_time=seconds_per_item,
            algorithm=AlgorithmReference(name=self.name, key=self.get_key()),
            timestamp=datetime.datetime.now(),
            terminal=self.terminal,
        )
        self.update_classification(detection, classification)
        if self.produces_embeddings:
            self._attach_embedding(detection, detection_idx, predictions)
        return detection

    def update_detection_embedding(
        self,
        image_id: str,
        detection_idx: int,
        predictions: ClassifierResult,
    ) -> DetectionResponse:
        """Attach this model's embedding to a detection without classifying it.

        For detections the moth/non-moth filter rejected: tracking needs their
        vector, but a species label would compete with the filter's label for the
        determination downstream.
        """
        detection = self._get_detection(image_id, detection_idx)
        self._attach_embedding(detection, detection_idx, predictions)
        return detection

    def _get_detection(self, image_id: str, detection_idx: int) -> DetectionResponse:
        detection = self.detections[detection_idx]
        if detection.source_image_id != image_id:
            raise ValueError(
                f"Detection index {detection_idx} has mismatched image_id: "
                f"expected '{image_id}', got '{detection.source_image_id}'"
            )
        return detection

    def _attach_embedding(
        self,
        detection: DetectionResponse,
        detection_idx: int,
        predictions: ClassifierResult,
    ) -> None:
        if not self.produces_embeddings or predictions.features is None:
            raise ValueError(
                f"{self.name} returned no features for detection {detection_idx}; "
                "embeddings need a classifier with a backbone hook and "
                "include_embeddings=True."
            )
        attach_embedding(
            detection,
            predictions.features,
            AlgorithmReference(name=self.name, key=self.get_key()),
            self.embedding_dimensions,
        )

    def embed(
        self,
        detections: typing.Iterable[DetectionResponse],
        image_tensors: dict[str, torch.Tensor] | None = None,
    ) -> list[DetectionResponse]:
        """Attach an embedding, and no classification, to each of these detections.

        It is for detections that an earlier filter rejected, which keep that
        filter's label and gain a vector from the same model as the detections
        this classifier labelled. With ``image_tensors``, as on the Antenna worker,
        the crops are cut from images already in memory, as ``classify()`` does,
        and a detection whose box has no area gets no vector. Without them, as on
        the /process path, the crops are read by URL, as ``run()`` does. Like
        ``reset()``, the URL mode replaces ``detections`` and ``results``, so read
        the results of an earlier ``run()`` before calling it.
        """
        if not self.produces_embeddings:
            raise ValueError(
                f"{self.__class__.__name__} was not asked for embeddings or cannot "
                "produce them; check produces_embeddings before calling embed()."
            )
        if image_tensors is not None:
            with self.embedding_only():
                return self.classify(
                    detections=list(detections), image_tensors=image_tensors
                )
        self.reset(detections)
        self.dataset = self.get_dataset()
        self.dataloader = self.get_dataloader()
        with self.embedding_only():
            self.run()
        return self.detections

    @contextlib.contextmanager
    def embedding_only(self):
        """Within this block, batches yield embeddings and no classifications.

        ``post_process_batch`` then skips the class scores and ``save_results``
        and ``classify()`` attach embeddings only.
        """
        self._embedding_only = True
        try:
            yield self
        finally:
            self._embedding_only = False

    # These classes are combined with the ML-layer classes by multiple
    # inheritance, so a method name here must not be one the ML-layer classes
    # define (run, reset, predict_batch, save_results) unless it is meant to
    # replace that behaviour, as run() and predict_batch() do. run() reads images through the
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

            crops, valid_indices = crop_detections(
                detections=self.detections,
                image_tensors=image_tensors,
                algorithm_key=self.get_key(),
            )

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
                    image_id = self.detections[idx].source_image_id
                    if self._embedding_only:
                        self.update_detection_embedding(
                            image_id=image_id,
                            detection_idx=idx,
                            predictions=predictions,
                        )
                    else:
                        self.update_detection_classification(
                            seconds_per_item=0,
                            image_id=image_id,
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
