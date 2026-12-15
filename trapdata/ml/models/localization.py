import dataclasses
import hashlib
import importlib.util
import os
import pathlib

import numpy as np
import torch
import torchvision
import torchvision.models.detection.anchor_utils
import torchvision.models.detection.backbone_utils
import torchvision.models.detection.faster_rcnn
import torchvision.models.mobilenetv3

from trapdata import TrapImage, db, logger
from trapdata.db.models.detections import save_detected_objects
from trapdata.db.models.queue import ImageQueue
from trapdata.ml.models.base import InferenceBaseClass
from trapdata.ml.utils import load_model_checkpoint, open_image

# The most boxes any detector returns for one image. Each detection carries the
# scores and logits of every class of the species classifier (about 29,000 for
# the global one), so one limit for all detectors keeps memory, response size
# and classifier load predictable. It is above Ultralytics' default of 300,
# because dense moth sheets can hold more boxes than that.
MAX_DETECTIONS_PER_IMAGE = 500


class LocalizationIterableDatabaseDataset(torch.utils.data.IterableDataset):
    def __init__(self, queue, image_transforms, batch_size=1):
        super().__init__()
        self.queue = queue
        self.image_transforms = image_transforms
        self.batch_size = batch_size

    def __len__(self):
        return self.queue.queue_count()

    def __iter__(self):
        while len(self):
            worker_info = torch.utils.data.get_worker_info()
            logger.info(f"Using worker: {worker_info}")

            records = self.queue.pull_n_from_queue(self.batch_size)
            if records:
                # Filter out None transforms
                valid_records = []
                valid_transforms = []

                for record in records:
                    transformed = self.transform(record.absolute_path)
                    if transformed is not None:
                        valid_records.append(record)
                        valid_transforms.append(transformed)

                # Only yield if we have valid images
                if valid_transforms:
                    item_ids = torch.utils.data.default_collate(
                        [record.id for record in valid_records]
                    )

                    # Try batch collation first, fall back to list if sizes differ
                    try:
                        batch_data = torch.utils.data.default_collate(valid_transforms)
                    except RuntimeError as e:
                        if "stack expects each tensor to be equal size" in str(e):
                            # Fallback: return as list for variable sizes
                            logger.info(
                                "Image sizes differ, returning as list for individual processing"
                            )
                            batch_data = valid_transforms
                        else:
                            # Re-raise if it's a different RuntimeError
                            raise

                    yield (item_ids, batch_data)

    def transform(self, img_path):
        img = open_image(img_path, raise_exception=False)
        if img is None:
            return None
        return self.image_transforms(img)


class LocalizationDatabaseDataset(torch.utils.data.Dataset):
    def __init__(self, db_path, image_transforms):
        super().__init__()

        self.db_path = db_path
        self.transform = image_transforms
        self.query_args = {"in_queue": True}

    def __len__(self):
        with db.get_session(self.db_path) as sesh:
            count = sesh.query(TrapImage).filter_by(**self.query_args).count()
            logger.info(f"Images found in queue: {count}")
            return int(count)

    def __getitem__(self, idx):
        # @TODO this exits with an exception if there are no
        # images in the queue.
        # @TODO use a custom sampler instead to query all images in the batch
        # from the DB at one, rather than one by one.

        # What properties do we need while session is open?
        item_id, img_path = None, None

        with db.get_session(self.db_path) as sesh:
            next_image = sesh.query(TrapImage).filter_by(**self.query_args).first()

            if not next_image:
                return

            img_path = next_image.absolute_path
            item_id = next_image.id
            next_image.in_queue = False
            sesh.add(next_image)
            sesh.commit()

        img_path = img_path
        pil_image = open_image(img_path, raise_exception=False)
        if pil_image is None:
            logger.warning(f"Failed to open image: {img_path}")
            return None

        item = (item_id, self.transform(pil_image))
        return item


class LocalizationFilesystemDataset(torch.utils.data.Dataset):
    def __init__(self, directory, image_names):
        super().__init__()

        self.directory = pathlib.Path(directory)
        self.image_names = image_names
        self.transform = self.get_transforms()

    def __len__(self):
        return len(self.image_names)

    def get_transforms(self):
        transform_list = [torchvision.transforms.ToTensor()]
        return torchvision.transforms.Compose(transform_list)

    def __getitem__(self, idx):
        img_name = self.image_names[idx]
        img_path = self.directory / img_name
        pil_image = open_image(img_path, raise_exception=False)
        return str(img_path), self.transform(pil_image)


class ObjectDetector(InferenceBaseClass):
    # True for detectors that run only behind the API and the Antenna worker, so
    # the desktop app does not offer them (see trapdata.ml.models.object_detectors).
    api_only = False

    title = "Unknown Object Detector"
    type = "object_detection"
    stage = 1

    def get_transforms(self):
        return torchvision.transforms.Compose(
            [
                torchvision.transforms.ToTensor(),
            ]
        )

    def get_queue(self) -> ImageQueue:
        return ImageQueue(self.db_path, self.image_base_path)

    def get_dataset(self):
        dataset = LocalizationIterableDatabaseDataset(
            queue=self.queue,
            image_transforms=self.get_transforms(),
            batch_size=self.batch_size,
        )
        return dataset

    def predict_batch(self, batch):
        """
        Override base class method to handle both batched tensors and lists of tensors.
        The dataset now handles size mismatches and provides the appropriate format.
        """
        if isinstance(batch, torch.Tensor):
            # Same-size images: use efficient batch transfer
            batch_input = batch.to(self.device, non_blocking=True)
            batch_output = self.model(batch_input)
            return batch_output
        elif isinstance(batch, list):
            # Different-size images: transfer individually
            batch_input = [img.to(self.device, non_blocking=True) for img in batch]
            batch_output = self.model(batch_input)
            return batch_output
        else:
            raise TypeError(f"Expected tensor or list of tensors, got {type(batch)}")

    def save_results(self, item_ids, batch_output, *args, **kwargs):
        # Format data to be saved in DB
        # Here we are just saving the bboxes of detected objects
        detected_objects_data = []
        for image_output in batch_output:
            detected_objects = [
                {
                    "bbox": bbox,
                    "model_name": self.name,
                }
                for bbox in image_output
            ]
            detected_objects_data.append(detected_objects)

        save_detected_objects(
            self.db_path, item_ids, detected_objects_data, self.user_data_path
        )


class MothObjectDetector_FasterRCNN_2021(ObjectDetector):
    name = "FasterRCNN for AMI Moth Traps 2021"
    weights_path = "moths/localization/v1_localizmodel_2021-08-17-12-06.pt"
    description = (
        "Model trained on moth trap data in 2021. "
        "Accurate but can be slow on a machine without GPU."
    )
    bbox_score_threshold = 0.99
    box_detections_per_img = MAX_DETECTIONS_PER_IMAGE

    def get_model(self):
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
            weights=None,
            box_detections_per_img=self.box_detections_per_img,
        )
        num_classes = 2  # 1 class (object) + background
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = (
            torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
                in_features, num_classes
            )
        )
        logger.debug(f"Loading weights: {self.weights}")
        checkpoint = load_model_checkpoint(self.weights, self.device)
        state_dict = checkpoint.get("model_state_dict") or checkpoint
        model.load_state_dict(state_dict)
        model = model.to(self.device)
        model.eval()
        self.model = model
        return self.model

    def post_process_single(self, output):
        # This model does not use the labels from the object detection model
        _ = output["labels"]
        assert all(label == 1 for label in output["labels"])

        # Filter out objects if their score is under score threshold
        bboxes = output["boxes"][output["scores"] > self.bbox_score_threshold]

        logger.debug(
            f"Keeping {len(bboxes)} out of {len(output['boxes'])} objects found (threshold: {self.bbox_score_threshold})"
        )

        bboxes = bboxes.cpu().numpy().astype(int).tolist()
        return bboxes


class MothObjectDetector_FasterRCNN_2023(ObjectDetector):
    name = "FasterRCNN for AMI Moth Traps 2023"
    weights_path = "moths/localization/fasterrcnn_resnet50_fpn_tz53qv9v.pt"
    description = (
        "Model trained on GBIF images and synthetic data in 2023. "
        "Accurate but can be slow on a machine without GPU."
    )
    bbox_score_threshold = 0.80
    box_detections_per_img = MAX_DETECTIONS_PER_IMAGE

    def get_model(self):
        num_classes = 2  # 1 class (object) + background
        logger.debug(f"Loading weights: {self.weights}")
        model = torchvision.models.get_model(
            name="fasterrcnn_resnet50_fpn",
            num_classes=num_classes,
            weights=None,
            box_detections_per_img=self.box_detections_per_img,
        )
        checkpoint = load_model_checkpoint(self.weights, self.device)
        state_dict = checkpoint.get("model_state_dict") or checkpoint
        model.load_state_dict(state_dict)
        model = model.to(self.device)
        model.eval()
        self.model = model
        return self.model

    def post_process_single(self, output):
        # This model does not use the labels from the object detection model
        _ = output["labels"]
        assert all(label == 1 for label in output["labels"])

        # Filter out objects if their score is under score threshold
        bboxes = output["boxes"][output["scores"] > self.bbox_score_threshold]

        logger.debug(
            f"Keeping {len(bboxes)} out of {len(output['boxes'])} objects found (threshold: {self.bbox_score_threshold})"
        )

        bboxes = bboxes.cpu().numpy().astype(int).tolist()
        return bboxes


class MothObjectDetector_FasterRCNN_MobileNet_2023(ObjectDetector):
    name = "FasterRCNN - MobileNet for AMI Moth Traps 2023"
    weights_path = "moths/localization/fasterrcnn_mobilenet_v3_large_fpn_uqfh7u9w.pt"
    description = (
        "Model trained on GBIF images and synthetic data in 2023. "
        "Slightly less accurate but much faster than other models."
    )
    bbox_score_threshold = 0.50
    trainable_backbone_layers = 6  # all layers are trained
    anchor_sizes = (64, 128, 256, 512)
    num_classes = 2
    box_detections_per_img = MAX_DETECTIONS_PER_IMAGE

    def get_model(self):
        norm_layer = torch.nn.BatchNorm2d
        backbone = torchvision.models.mobilenetv3.mobilenet_v3_large(
            weights=None, norm_layer=norm_layer
        )
        backbone = torchvision.models.detection.backbone_utils._mobilenet_extractor(
            backbone, True, self.trainable_backbone_layers
        )
        anchor_sizes = (self.anchor_sizes,) * 3
        aspect_ratios = ((0.5, 1.0, 2.0),) * len(anchor_sizes)
        model = torchvision.models.detection.faster_rcnn.FasterRCNN(
            backbone,
            self.num_classes,
            rpn_anchor_generator=torchvision.models.detection.anchor_utils.AnchorGenerator(
                anchor_sizes, aspect_ratios
            ),
            rpn_score_thresh=0.05,
            box_detections_per_img=self.box_detections_per_img,
        )
        checkpoint = load_model_checkpoint(self.weights, self.device)
        state_dict = checkpoint.get("model_state_dict") or checkpoint
        model.load_state_dict(state_dict)
        model = model.to(self.device)
        model.eval()
        self.model = model
        return self.model

    def post_process_single(self, output):
        # This model does not use the labels from the object detection model
        _ = output["labels"]
        assert all(label == 1 for label in output["labels"])

        # Filter out objects if their score is under score threshold
        bboxes = output["boxes"][output["scores"] > self.bbox_score_threshold]

        logger.debug(
            f"Keeping {len(bboxes)} out of {len(output['boxes'])} objects found (threshold: {self.bbox_score_threshold})"
        )

        bboxes = bboxes.cpu().numpy().astype(int).tolist()
        return bboxes


@dataclasses.dataclass(frozen=True)
class YoloDetection:
    """One detection from an oriented-box (OBB) YOLO model.

    ``x1, y1, x2, y2`` is the axis-aligned envelope of the rotated box in whole
    pixels, which is what the classifiers crop. ``score`` is the confidence, in
    [0, 1].
    """

    x1: int
    y1: int
    x2: int
    y2: int
    score: float


def _corners_to_yolo_detection(
    corners: np.ndarray,
    score: float,
    image_shape: tuple[int, int] | None = None,
) -> YoloDetection:
    """Convert the 4 corner points of a rotated box and its score to a detection.

    The envelope is rounded to the nearest whole pixel, like the boxes of every
    other detector. When ``image_shape`` (height, width) is given, it is then
    clamped to the image. An OBB model can place corners outside the image for
    an object at the edge, and a negative coordinate used as a tensor index
    counts from the end, which gives an empty crop.
    """
    pts = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    # Antenna reuses a stored detection only when the box is exactly equal, so
    # boxes are whole pixels and the same on every run. Matching by overlap in
    # Antenna would remove this dependency. See RolnickLab/antenna#1614.
    x1, y1 = round(float(pts[:, 0].min())), round(float(pts[:, 1].min()))
    x2, y2 = round(float(pts[:, 0].max())), round(float(pts[:, 1].max()))
    if image_shape is not None:
        h, w = image_shape
        x1 = max(0, min(x1, int(w)))
        x2 = max(0, min(x2, int(w)))
        y1 = max(0, min(y1, int(h)))
        y2 = max(0, min(y2, int(h)))
    return YoloDetection(x1=x1, y1=y1, x2=x2, y2=y2, score=float(score))


def _tensor_to_bgr_numpy(t: torch.Tensor) -> np.ndarray:
    """Convert a (C, H, W) RGB float tensor in [0, 1] to an (H, W, C) BGR uint8
    array. Ultralytics takes numpy input as BGR (the cv2.imread order its models
    are trained on) and does not reorder it, so RGB input would shift the colours.
    """
    return (t.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)[..., ::-1]


# The command that installs the optional dependencies of the YOLO detectors.
ANYBUG_EXTRA_INSTALL_HINT = 'pip install "trapdata[anybug]"'


def ultralytics_installed() -> bool:
    """Return whether Ultralytics, an optional dependency, can be imported.

    Ultralytics is installed with the ``anybug`` extra. The check looks the
    package up without importing it, because importing it starts its online
    checks before _import_ultralytics_offline can turn them off.
    """
    return importlib.util.find_spec("ultralytics") is not None


def _import_ultralytics_offline():
    """Import Ultralytics with its online features turned off and return YOLO.

    On import Ultralytics checks whether the host is online with a DNS lookup,
    and on predict it sends usage events when its ``sync`` setting is on. It can
    also install missing packages on its own. ``YOLO_OFFLINE`` skips the online
    check, which also disables events and downloads, and ``YOLO_AUTOINSTALL``
    stops package installs. Both are read once, on the first import, so they
    are set before it; an operator can still override them in the environment.
    ``sync`` is turned off as well, in case Ultralytics was imported earlier.
    """
    # The service processes partner data and must not contact third parties.
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    # Imported here, not at the top of the module, so the services start
    # without Ultralytics when they offer no YOLO pipeline.
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise ImportError(
            "The YOLO detectors need Ultralytics, which is not installed. "
            f"Install it with: {ANYBUG_EXTRA_INSTALL_HINT}"
        ) from error
    from ultralytics.utils import SETTINGS

    if SETTINGS.get("sync"):
        SETTINGS.update({"sync": False})
    return YOLO


def _load_ultralytics_yolo(weights_path, expected_sha256: str):
    """Load an ultralytics YOLO checkpoint after checking its SHA-256.

    Ultralytics unpickles checkpoints, and unpickling can run code, so only a
    file that matches the published weights is loaded.
    """
    YOLO = _import_ultralytics_offline()

    digest = hashlib.sha256(pathlib.Path(weights_path).read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError(
            f"SHA-256 of {weights_path} is {digest}, expected {expected_sha256}. "
            "Delete the file so it is downloaded again."
        )
    return YOLO(str(weights_path))


class YoloOBBObjectDetector(ObjectDetector):
    """Shared logic for Ultralytics YOLO models that predict oriented boxes (OBB).

    A subclass sets the model settings: ``name``, ``weights_path``,
    ``weights_sha256``, ``category_map``, ``imgsz`` and the thresholds.

    These detectors are API-only. The desktop app reads images through a
    database queue that collates tensors, and this class takes PIL images or
    tensors and does not write detections to the desktop database.
    """

    api_only = True
    weights_sha256: str = ""
    category_map: dict[int, str] = {}
    imgsz = 1600
    bbox_score_threshold = 0.25
    # IoU above which Ultralytics' NMS drops the lower-scoring of two boxes.
    nms_iou_threshold = 0.7
    box_detections_per_img = MAX_DETECTIONS_PER_IMAGE

    def get_labels(self, labels_path) -> dict[int, str]:
        # The base __init__ assigns the return value to self.category_map, so
        # return the class-level map when no label file is configured.
        if labels_path:
            return super().get_labels(labels_path)
        return type(self).category_map

    def get_transforms(self):
        # Ultralytics letterboxes and normalizes the image itself.
        return lambda pil_image: pil_image

    def get_model(self):
        logger.debug(f"Loading YOLO weights: {self.weights}")
        # Ultralytics places the model on a device per call (see predict_batch).
        return _load_ultralytics_yolo(self.weights, self.weights_sha256)

    def get_dataloader(self):
        """Collate batches as lists, because PIL images cannot be stacked."""

        def collate_as_lists(batch):
            return [b[0] for b in batch], [b[1] for b in batch]

        self.dataloader = torch.utils.data.DataLoader(
            self.dataset,
            num_workers=0 if self.single else self.num_workers,
            persistent_workers=not self.single,
            shuffle=False,
            pin_memory=False,
            batch_size=self.batch_size,
            collate_fn=collate_as_lists,
        )
        return self.dataloader

    def predict_batch(self, batch):
        """Run the model on a batch and return one Ultralytics result per image.

        The batch is a list of PIL images (the API dataset), or a (B, C, H, W)
        tensor or list of (C, H, W) tensors in RGB [0, 1] (the Antenna worker's
        dataset). Tensors are converted to BGR uint8 arrays, the input order
        Ultralytics expects for numpy.

        Each image size goes to Ultralytics as a separate call. Ultralytics pads
        a batch of same-sized images to the smallest rectangle, but pads a batch
        of mixed sizes to a full square, which finds fewer objects. One call per
        size gives every image the result it would get on its own.
        """
        if isinstance(batch, torch.Tensor) or (
            isinstance(batch, list) and batch and isinstance(batch[0], torch.Tensor)
        ):
            imgs = [_tensor_to_bgr_numpy(t) for t in batch]
        else:
            imgs = batch

        indices_by_size: dict[tuple[int, ...], list[int]] = {}
        for i, img in enumerate(imgs):
            # numpy arrays have .shape (H, W, C); PIL images have .size (W, H).
            size = img.shape[:2] if hasattr(img, "shape") else img.size
            indices_by_size.setdefault(tuple(size), []).append(i)

        results = [None] * len(imgs)
        for indices in indices_by_size.values():
            outputs = self.model.predict(
                [imgs[i] for i in indices],
                imgsz=self.imgsz,
                conf=self.bbox_score_threshold,
                iou=self.nms_iou_threshold,
                max_det=self.box_detections_per_img,
                device=self.device,
                verbose=False,
            )
            for i, output in zip(indices, outputs):
                results[i] = output
        return results

    def post_process_single(self, result) -> list[YoloDetection]:
        """Turn one Ultralytics result into detections clamped to the image.

        The classifiers read axis-aligned crops, so each rotated box becomes its
        axis-aligned envelope. A box with no area after clamping cannot be
        cropped, so it is dropped and logged. The confidence threshold is
        already applied inside ``predict``.
        """
        if result.obb is None:
            raise TypeError(
                f"{self.name} returned no oriented boxes; "
                "YoloOBBObjectDetector needs an OBB model."
            )
        corners_batch = result.obb.xyxyxyxy.cpu().numpy()  # (N, 4, 2)
        scores = result.obb.conf.cpu().numpy()  # (N,)
        image_shape = result.orig_shape  # (height, width)
        detections = []
        for corners, score in zip(corners_batch, scores):
            det = _corners_to_yolo_detection(
                corners, float(score), image_shape=image_shape
            )
            if det.x2 <= det.x1 or det.y2 <= det.y1:
                logger.warning(
                    f"Skipping {self.name} detection with no area after clamping "
                    f"to image {image_shape}: x1={det.x1:.1f} y1={det.y1:.1f} "
                    f"x2={det.x2:.1f} y2={det.y2:.1f}"
                )
                continue
            detections.append(det)
        return detections

    def save_results(self, item_ids, batch_output, *args, **kwargs):
        # The API wrapper saves the results; this class has no desktop database.
        raise NotImplementedError(
            f"{self.name} is API-only; use its API wrapper to save results."
        )


class AnyBugObjectDetector_YOLO26s_Mixed_v2(YoloOBBObjectDetector):
    """Single-class "creature" detector for any insect, from Digital Naturalism
    Laboratories' Mothbot project (Anybug-Mixed-v2-0).

    A YOLO26s-OBB trained at 1600 px on a mix of moth-sheet, sticky-card and
    natural or DSLR photos, so it is not limited to light-trap captures.

    The weights are a copy of trained_models/Anybug-Mixed-v2-0.pt from
    Digital-Naturalism-Laboratories/Mothbot_Process at commit 889da44
    (same SHA-256 as weights_sha256). They are licensed under AGPL-3.0, as the
    checkpoint's own metadata states.
    """

    name = "AnyBug Mixed v2.0 Detector"
    # Antenna stores the key on every detection, so it is fixed here rather than
    # derived from the name, which would give "anybug_mixed_v20_detector".
    key = "anybug_mixed_v2_detector"
    weights_path = "anybug/detection/Anybug-Mixed-v2-0.pt"
    weights_sha256 = "5e7926f081704dbdf19014bc4240e35e0bea1290c71f595fe4db39d1621db167"
    description = (
        "Single-class 'creature' detector for any insect, from Digital "
        "Naturalism Laboratories' Mothbot project (Anybug-Mixed-v2-0). "
        "YOLO26s-OBB trained at imgsz=1600 on moth-sheet, sticky-card and "
        "natural photos, Oct 2026."
    )
    category_map = {0: "creature"}
    imgsz = 1600
    bbox_score_threshold = 0.25
    # The checkpoint ships without a one-to-one head, so Ultralytics runs NMS.
    # The Mothbot app's config for this model uses a much lower IoU (0.1); the
    # Ultralytics default is kept until the two are compared on Antenna data.
    nms_iou_threshold = 0.7
