from collections.abc import Callable, Sequence
from typing import Any

import torch

from trapdata.common.logs import logger


def is_cuda_memory_error(error: BaseException) -> bool:
    """Whether an error is a failed GPU memory allocation.

    Covers PyTorch's ``torch.OutOfMemoryError`` and the plain ``RuntimeError``
    that CUDA libraries raise when their own workspace allocation fails, such as
    ``CUBLAS_STATUS_ALLOC_FAILED``.
    """
    if isinstance(error, torch.OutOfMemoryError):
        return True
    message = str(error)
    return "out of memory" in message or "ALLOC_FAILED" in message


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

    def predict_in_chunks(
        self,
        items: Sequence,
        prepare: Callable[[Sequence], Any] = list,
    ) -> list:
        """Run ``predict_batch`` and ``post_process_batch`` over ``items``,
        ``batch_size`` at a time, and return one result per item, in order.

        ``prepare`` turns a chunk of items into the model's input, for example
        stacking transformed crops; it runs per chunk, so only one chunk of
        prepared input is in memory at a time. When a chunk fails to allocate GPU
        memory, as when another process on the same GPU is busy, the chunk size is
        halved and the chunk retried, down to one item. The next call starts again
        at ``batch_size``. See #162.
        """
        chunk_size = max(1, int(self.batch_size))
        results: list = []
        start = 0
        while start < len(items):
            chunk = items[start : start + chunk_size]
            failed = False
            try:
                output = self.predict_batch(prepare(chunk))
            except RuntimeError as error:
                if chunk_size == 1 or not is_cuda_memory_error(error):
                    raise
                failed = True
            if failed:
                # Outside the except block, so the traceback no longer holds the
                # chunk's tensors when the cache is emptied.
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                chunk_size = max(1, chunk_size // 2)
                logger.warning(
                    f"{self.name}: GPU memory ran out on {len(chunk)} items; "
                    f"retrying {chunk_size} at a time"
                )
                continue
            results.extend(self.post_process_batch(output))
            start += len(chunk)
        return results
