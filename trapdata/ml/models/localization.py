import dataclasses
import hashlib
import os
import pathlib

import numpy as np
import PIL.Image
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
                    item_ids = [record.id for record in valid_records]
                    # YOLO does its own resizing and batching on whole images.
                    if isinstance(valid_transforms[0], PIL.Image.Image):
                        yield item_ids, valid_transforms
                        continue

                    item_ids = torch.utils.data.default_collate(item_ids)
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


def obb_corners_to_xyxy(
    corners: np.ndarray,
    image_shape: tuple[int, int] | None = None,
) -> tuple[int, int, int, int]:
    """Convert the 4 corner points of a rotated box to an upright box.

    The result is ``(x1, y1, x2, y2)``, the smallest axis-aligned box that
    holds every corner, in whole pixels. ``corners`` is any array of 4 (x, y)
    points, such as one row of Ultralytics' ``result.obb.xyxyxyxy``.

    The box is rounded to the nearest whole pixel, like the boxes of every
    other detector. When ``image_shape`` (height, width) is given, it is then
    clamped to the image. An OBB model can place corners outside the image for
    an object at the edge, and a negative coordinate used as a tensor index
    counts from the end, which gives an empty crop. A box that lies outside
    the image has no area after clamping (``x2 <= x1`` or ``y2 <= y1``).

    Example::

        corners = np.array([[10.2, 5.1], [20.4, 5.1], [20.4, 9.6], [10.2, 9.6]])
        obb_corners_to_xyxy(corners)  # (10, 5, 20, 10)
        obb_corners_to_xyxy(corners, image_shape=(8, 15))  # (10, 5, 15, 8)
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
    return x1, y1, x2, y2


def rgb_tensor_to_bgr_array(image: torch.Tensor) -> np.ndarray:
    """Convert a (C, H, W) RGB float tensor in [0, 1] to an (H, W, C) BGR uint8
    array.

    Ultralytics and OpenCV take numpy images as BGR (the ``cv2.imread`` order
    their models are trained on) and do not reorder them, so RGB input would
    shift the colours.
    """
    return (image.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)[..., ::-1]


def pil_image_to_bgr_array(image: PIL.Image.Image) -> np.ndarray:
    """Convert a PIL image to an (H, W, C) BGR uint8 array, pixel for pixel.

    The pixels are not rotated by the EXIF orientation tag. Ultralytics rotates
    a PIL image by that tag but not an array, and the classifiers crop the
    stored pixels, so the detector must see the same pixels as they do.
    """
    return np.asarray(image.convert("RGB"))[..., ::-1]


def load_ultralytics_yolo(weights_path: str | pathlib.Path, expected_sha256: str):
    """Load an Ultralytics YOLO checkpoint with its SHA-256 checked and the
    online features of Ultralytics turned off. Return the ``YOLO`` model.

    Ultralytics unpickles checkpoints, and unpickling can run code, so only a
    file that matches ``expected_sha256`` is loaded.

    Ultralytics always runs offline here, because the service processes
    partner data and must not contact third parties. ``YOLO_OFFLINE`` stops its
    online check, usage events and downloads, and ``YOLO_AUTOINSTALL`` stops it
    installing packages. Both are forced, and read on the first import.
    """
    digest = hashlib.sha256(pathlib.Path(weights_path).read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError(
            f"SHA-256 of {weights_path} is {digest}, expected {expected_sha256}. "
            "Delete the file so it is downloaded again."
        )

    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    # Imported here, not at the top of the module, so the switches above are
    # set first and a service that offers no YOLO pipeline skips the import.
    from ultralytics import YOLO

    return YOLO(str(weights_path))


class YoloOBBObjectDetector(ObjectDetector):
    """Shared logic for Ultralytics YOLO models that predict oriented boxes (OBB).

    A subclass sets the model settings: ``name``, ``weights_path``,
    ``weights_sha256``, ``category_map``, ``imgsz`` and the thresholds.

    Keep this base class out of the desktop choices. Concrete detectors
    can opt in by setting api_only = False.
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
        # An empty Compose is an identity transform that workers can pickle.
        return torchvision.transforms.Compose([])

    def get_model(self):
        logger.debug(f"Loading YOLO weights: {self.weights}")
        # Ultralytics places the model on a device per call (see predict_batch).
        return load_ultralytics_yolo(self.weights, self.weights_sha256)

    def get_dataloader(self):
        """The desktop queue already yields batches. Only the API needs collation."""
        if isinstance(self.dataset, LocalizationIterableDatabaseDataset):
            return super().get_dataloader()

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

        The batch is a list of PIL images (API or desktop), or a (B, C, H, W)
        tensor or list of (C, H, W) tensors in RGB [0, 1] (the Antenna worker's
        dataset). Both are converted to BGR uint8 arrays, so Ultralytics gets
        the same pixels on both paths and does not rotate an image by its EXIF
        orientation tag.

        Each image size goes to Ultralytics as a separate call. Ultralytics pads
        a batch of same-sized images to the smallest rectangle, but pads a batch
        of mixed sizes to a full square, which finds fewer objects. One call per
        size gives every image the result it would get on its own.
        """
        imgs = [
            (
                rgb_tensor_to_bgr_array(image)
                if isinstance(image, torch.Tensor)
                else pil_image_to_bgr_array(image)
            )
            for image in batch
        ]

        indices_by_size: dict[tuple[int, int], list[int]] = {}
        for i, img in enumerate(imgs):
            indices_by_size.setdefault(img.shape[:2], []).append(i)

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
        already applied inside ``predict``. An image that reaches the limit on
        detections per image is logged, because boxes may be missing from it.
        """
        if result.obb is None:
            raise TypeError(
                f"{self.name} returned no oriented boxes; "
                "YoloOBBObjectDetector needs an OBB model."
            )
        corners_batch = result.obb.xyxyxyxy.cpu().numpy()  # (N, 4, 2)
        scores = result.obb.conf.cpu().numpy()  # (N,)
        image_shape = result.orig_shape  # (height, width)
        if len(scores) >= self.box_detections_per_img:
            # Ultralytics keeps the highest-scoring boxes and does not report
            # how many it dropped, so the log can only say the limit was reached.
            logger.warning(
                f"{self.name} reached the limit of {self.box_detections_per_img} "
                f"detections on an image of {image_shape}; boxes with lower "
                "scores may have been dropped"
            )
        detections = []
        for corners, score in zip(corners_batch, scores):
            x1, y1, x2, y2 = obb_corners_to_xyxy(corners, image_shape=image_shape)
            if x2 <= x1 or y2 <= y1:
                logger.warning(
                    f"Skipping {self.name} detection with no area after clamping "
                    f"to image {image_shape}: x1={x1} y1={y1} x2={x2} y2={y2}"
                )
                continue
            detections.append(
                YoloDetection(x1=x1, y1=y1, x2=x2, y2=y2, score=float(score))
            )
        return detections

    def save_results(self, item_ids, batch_output, *args, **kwargs):
        boxes = [
            [[d.x1, d.y1, d.x2, d.y2] for d in detections]
            for detections in batch_output
        ]
        super().save_results(item_ids, boxes, *args, **kwargs)


class AnyBugObjectDetector_YOLO26s_Mixed_v2(YoloOBBObjectDetector):
    """Single-class "creature" detector for arthropods, from Digital Naturalism
    Laboratories' Mothbot project (Anybug-Mixed-v2-0).

    The target is arthropods in general: small, numerous animals such as
    insects and spiders, and later others such as lice and some marine
    arthropods. Pipeline names and descriptions say "insect" as the everyday
    word for them.

    A YOLO26s-OBB trained at 1600 px on a mix of moth-sheet, sticky-card and
    natural or DSLR photos, so it is not limited to light-trap captures.

    The model predicts one class, "creature", so a detection says only that
    something is there and where. It does not say what kind of insect it is:
    order and species labels come from the classifiers that follow the
    detector in a pipeline.

    The weights are a copy of trained_models/Anybug-Mixed-v2-0.pt from
    Digital-Naturalism-Laboratories/Mothbot_Process at commit 889da44
    (same SHA-256 as weights_sha256). The authors publish the model under
    CC BY 4.0 in the Zenodo record in model_card_url, which also has the
    training data and test results. The checkpoint's metadata names AGPL-3.0,
    which is the text Ultralytics writes into every checkpoint it saves.
    """

    api_only = False
    name = "AnyBug Mixed v2.0 Detector"
    # Antenna stores the key on every detection, so it is fixed here rather than
    # derived from the name, which would give "anybug_mixed_v20_detector".
    key = "anybug_mixed_v2_detector"
    weights_path = "anybug/detection/Anybug-Mixed-v2-0.pt"
    weights_sha256 = "5e7926f081704dbdf19014bc4240e35e0bea1290c71f595fe4db39d1621db167"
    description = (
        "Finds arthropods in a photo as one class, 'creature'. "
        "Anybug-Mixed-v2-0 is a YOLO26s oriented-box model, trained at 1600 px "
        "on light-trap sheets, sticky cards, trays and close-up nature photos "
        "by Digital Naturalism Laboratories and collaborators."
    )
    model_card_url = "https://doi.org/10.5281/zenodo.23929656"
    category_map = {0: "creature"}
    imgsz = 1600
    bbox_score_threshold = 0.25
    # The checkpoint has its end-to-end head switched off, so Ultralytics runs
    # NMS. 0.7 is the IoU the model was trained and validated with. The Mothbot
    # app's config for this model uses 0.1 for both confidence and IoU; the
    # values here stay until the two are compared on Antenna data.
    nms_iou_threshold = 0.7
