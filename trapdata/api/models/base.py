import torch

from trapdata.common.logs import logger

from ..schemas import DetectionResponse


class APIInferenceBaseClass:
    """
    Override methods and properties in the InferenceBaseClass that
    are needed or not needed for the API version.
    """

    def __init__(self, *args, **kwargs):
        # Don't need to set these for API version
        kwargs["db_path"] = None
        kwargs["image_base_path"] = None
        super().__init__(*args, **kwargs)


def crop_detections(
    detections: list[DetectionResponse],
    image_tensors: dict[str, torch.Tensor],
    algorithm_key: str,
) -> tuple[list[torch.Tensor], list[int]]:
    """Cut each detection's box out of its image, for algorithms that read images
    already decoded in memory, as the Antenna worker holds them.

    ``image_tensors`` maps each source image id to a CHW tensor. Returns the crops
    and, for each crop, the index of its detection in ``detections``. A box with
    zero width or height in pixels cannot be cropped, so it is logged and has no
    crop. Each crop is a view of its image tensor, so collecting them is cheap.
    """
    crops = []
    valid_indices = []
    for idx, detection in enumerate(detections):
        image_tensor = image_tensors[detection.source_image_id]
        bbox = detection.bbox
        y1, y2 = int(bbox.y1), int(bbox.y2)
        x1, x2 = int(bbox.x1), int(bbox.x2)
        if y1 >= y2 or x1 >= x2:
            logger.warning(
                f"Skipping {algorithm_key} detection {idx} with invalid bbox: "
                f"({x1},{y1})->({x2},{y2})"
            )
            continue
        crops.append(image_tensor[:, y1:y2, x1:x2])
        valid_indices.append(idx)
    return crops, valid_indices
