"""Worker loop for processing jobs from Antenna API."""

from __future__ import annotations

import datetime
import signal
import time
from collections import Counter
from collections.abc import Callable
from multiprocessing.synchronize import Event as EventType
from types import FrameType

import numpy as np
import torch
import torch.multiprocessing as mp

from trapdata.antenna.client import get_full_service_name, get_jobs
from trapdata.antenna.datasets import CUDAPrefetcher, get_rest_dataloader
from trapdata.antenna.result_posting import ResultPoster
from trapdata.antenna.schemas import AntennaTaskResult, AntennaTaskResultError
from trapdata.api.models.classification import APIMothClassifier
from trapdata.api.models.localization import APIObjectDetector
from trapdata.api.pipelines import (
    PIPELINE_CHOICES,
    PipelineStageRunner,
    load_pipeline_stage_algorithm,
)
from trapdata.api.schemas import (
    DetectionResponse,
    PipelineResultsResponse,
    SourceImageResponse,
)
from trapdata.common.logs import logger
from trapdata.common.utils import log_time
from trapdata.ml.models.base import InferenceBaseClass
from trapdata.ml.pipeline_definition import PipelineDefinition, PipelineStage
from trapdata.settings import Settings, read_settings

MAX_PENDING_POSTS = 5  # Maximum number of concurrent result posts before blocking
SLEEP_TIME_SECONDS = 5

_MIB = 1024 * 1024


class _DrainRequest:
    """A request for the worker process to exit at the next safe point.

    Set by SIGUSR1 (an operator or process supervisor asking for a recycle),
    by the worker itself when a between-jobs recycle cap is hit (see
    ``_after_job_check``), or by the parent of a multi-GPU worker group
    through ``parent_event``. A safe point is a batch boundary: the batch in
    flight finishes and its results are posted before the process exits with
    status 0, so a process manager configured to restart the worker after a
    clean exit starts a fresh one (fresh memory, file descriptors, and
    DataLoader state) without losing in-flight work.
    """

    def __init__(self, parent_event: EventType | None = None) -> None:
        self.reason: str | None = None
        self._parent_event = parent_event

    @property
    def requested(self) -> bool:
        # Reading the parent's event here means every safe point already in
        # the worker — the polling loop and the batch-boundary
        # ``should_stop`` — observes a drain published by the parent without
        # having to check for it separately.
        if self._parent_event is not None and self._parent_event.is_set():
            self.request("parent process requested a drain")
        return self.reason is not None

    def request(self, reason: str) -> None:
        # The first reason wins; later triggers change nothing.
        if self.reason is None:
            self.reason = reason

    def handle_signal(self, signum: int, frame: FrameType | None) -> None:
        logger.info(
            "SIGUSR1 received: will finish the batch in flight, post its "
            "results, and exit cleanly"
        )
        self.request("SIGUSR1")


def _install_drain_handler(drain: _DrainRequest) -> None:
    """Route SIGUSR1 to ``drain`` on platforms that have the signal."""
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, drain.handle_signal)


def _install_parent_drain_handler(drain_event: EventType) -> None:
    """Let the parent of a worker group publish drains without signalling children.

    The parent owns SIGUSR1 on behalf of the whole group, because signalling
    the children directly is unsafe during their startup: they are started
    with the spawn method, so each begins life with SIGUSR1 at its default
    action of terminating the process and only installs its own handler once
    ``_worker_loop`` runs. A signal landing in that window kills the child,
    and torch responds by terminating its siblings — the opposite of a clean
    drain. Publishing the request through an event the children read at their
    own safe points removes that window rather than narrowing it.

    Installing this before any child is spawned also closes the matching
    window in the parent, which is otherwise still at SIGUSR1's default
    action while its children are already running, so a drain arriving then
    would kill the parent and orphan workers holding GPU memory.
    """
    if not hasattr(signal, "SIGUSR1"):
        return

    def _publish_drain(signum: int, frame: FrameType | None) -> None:
        logger.info(
            "SIGUSR1 received: asking every worker instance to finish the "
            "batch in flight, post its results, and exit cleanly"
        )
        drain_event.set()

    signal.signal(signal.SIGUSR1, _publish_drain)


def _current_rss_bytes() -> int | None:
    """Resident set size of this process, or None where /proc is unavailable."""
    try:
        with open("/proc/self/status") as status:
            for line in status:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        return None
    return None


def _after_job_check(
    drain: _DrainRequest, settings: Settings, jobs_processed: int
) -> None:
    """Log per-job memory and request a drain when a recycle cap is hit.

    Runs between jobs, when the working set is at its idle baseline, so the
    logged reading — and the ``worker_max_rss_mb`` comparison — reflects
    memory retained across jobs rather than a job's transient working set.
    The log line lets operators answer "does resident memory keep climbing
    job after job, or plateau after the first model load?" from ordinary
    worker logs, without instrumenting the host.

    Two independent triggers, each disabled at 0 (the default):

    - ``worker_max_jobs``: drain after this many jobs. Deterministic bound
      for retention that scales with jobs processed, useful even before the
      retained memory's size or source is known.
    - ``worker_max_rss_mb``: drain when resident memory reaches this many
      MiB. Catches whatever the job cap does not predict.
    """
    rss_bytes = _current_rss_bytes()
    rss_mb = rss_bytes // _MIB if rss_bytes is not None else None
    if rss_mb is not None:
        logger.info(f"Resident memory after job {jobs_processed}: {rss_mb} MiB")
    if drain.requested:
        return
    max_jobs = settings.worker_max_jobs
    if max_jobs > 0 and jobs_processed >= max_jobs:
        logger.info(
            f"Processed {jobs_processed} jobs, reaching the "
            f"{max_jobs}-job cap (AMI_WORKER_MAX_JOBS); exiting cleanly so "
            "the process supervisor restarts a fresh worker"
        )
        drain.request(f"{jobs_processed} jobs processed, cap {max_jobs}")
        return
    max_rss_mb = settings.worker_max_rss_mb
    if max_rss_mb > 0 and rss_mb is not None and rss_mb >= max_rss_mb:
        logger.warning(
            f"Resident memory {rss_mb} MiB reached the {max_rss_mb} MiB cap "
            "(AMI_WORKER_MAX_RSS_MB); exiting cleanly so the process "
            "supervisor restarts a fresh worker"
        )
        drain.request(f"resident memory {rss_mb} MiB reached the {max_rss_mb} MiB cap")


def run_worker(pipelines: list[str]):
    """Run the worker to process images from the REST API queue.

    Automatically spawns one AMI worker instance process per available GPU.
    On single-GPU or CPU-only machines, runs in-process (no overhead).
    """
    settings = read_settings()

    # Validate auth token
    if not settings.antenna_api_auth_token:
        raise ValueError(
            "AMI_ANTENNA_API_AUTH_TOKEN environment variable must be set. "
            "Get your auth token from your Antenna project settings."
        )

    # Validate service name
    if not settings.antenna_service_name or not settings.antenna_service_name.strip():
        raise ValueError(
            "AMI_ANTENNA_SERVICE_NAME configuration setting must be set. "
            "Configure it via environment variable or .env file."
        )

    gpu_count = torch.cuda.device_count()
    if gpu_count > 1:
        logger.info(f"Found {gpu_count} GPUs, spawning one AMI worker instance per GPU")
        # A process manager delivers signals to this parent process, which
        # relays them to the group through this event. Both the event and its
        # handler are set up before the first child exists, so a drain
        # arriving at any point during startup is recorded rather than lost.
        # The event has to come from the spawn context to be shareable with
        # processes started by mp.spawn.
        drain_event = mp.get_context("spawn").Event()
        _install_parent_drain_handler(drain_event)
        # Don't pass settings through mp.spawn — Settings contains enums that
        # can't be pickled. Each child process calls read_settings() itself.
        context = mp.spawn(
            _worker_loop,
            args=(pipelines, drain_event),
            nprocs=gpu_count,
            join=False,
        )
        assert context is not None
        while not context.join():
            pass
    else:
        if gpu_count == 1:
            logger.info(f"Found 1 GPU: {torch.cuda.get_device_name(0)}")
        else:
            logger.info("No GPUs found, running on CPU")
        _worker_loop(0, pipelines)


def _worker_loop(
    gpu_id: int, pipelines: list[str], drain_event: EventType | None = None
):
    """Main polling loop for a single AMI worker instance, pinned to a specific GPU.

    The loop runs until a drain is requested — by SIGUSR1, by a between-jobs
    recycle cap (see ``_after_job_check``), or by the parent of a multi-GPU
    group — and then returns so the process exits with status 0 for its
    process manager to restart.

    Args:
        gpu_id: GPU index to pin this AMI worker instance to (0 for CPU-only).
        pipelines: List of pipeline slugs to poll for jobs.
        drain_event: Shared event the parent of a multi-GPU worker group sets
            to ask this instance to drain. None when the worker runs
            in-process and owns SIGUSR1 itself.
    """
    # Set up drain handling before any slower startup work, so a drain
    # arriving early is recorded rather than acted on by SIGUSR1's default
    # action of terminating the process.
    drain = _DrainRequest(drain_event)
    _install_drain_handler(drain)
    settings = read_settings()
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        torch.cuda.set_device(gpu_id)
        logger.info(
            f"AMI worker instance {gpu_id} pinned to GPU {gpu_id}: {torch.cuda.get_device_name(gpu_id)}"
        )

    # Build full service name with hostname
    full_service_name = get_full_service_name(settings.antenna_service_name)
    logger.info(f"Running worker as: {full_service_name}")

    jobs_processed = 0
    while not drain.requested:
        # TODO CGJS: Support pulling and prioritizing single image tasks, which are used in interactive testing
        # These should probably come from a dedicated endpoint and should preempt batch jobs under the assumption that they
        # would run on the same GPU.
        any_jobs = False
        logger.info(
            f"[GPU {gpu_id}] Checking for jobs for pipelines: {', '.join(pipelines)}"
        )
        jobs = get_jobs(
            base_url=settings.antenna_api_base_url,
            auth_token=settings.antenna_api_auth_token,
            pipeline_slugs=pipelines,
        )
        for job_id, pipeline in jobs:
            if drain.requested:
                break
            logger.info(
                f"[GPU {gpu_id}] Processing job {job_id} with pipeline {pipeline}"
            )
            # A job that raised mid-processing still counts toward the
            # recycle caps: it may have loaded models and run batches, so
            # it retains memory like a completed job. Claims that yielded
            # no work do not count.
            work_attempted = False
            try:
                any_work_done = _process_job(
                    pipeline=pipeline,
                    job_id=job_id,
                    settings=settings,
                    device=device,
                    should_stop=lambda: drain.requested,
                )
                any_jobs = any_jobs or any_work_done
                work_attempted = any_work_done
            except Exception as e:
                logger.error(
                    f"[GPU {gpu_id}] Failed to process job {job_id} with pipeline {pipeline}: {e}",
                    exc_info=True,
                )
                # Continue to next job rather than crashing the worker
                work_attempted = True
            if work_attempted:
                jobs_processed += 1
                _after_job_check(drain, settings, jobs_processed)

        if not any_jobs and not drain.requested:
            logger.info(
                f"[GPU {gpu_id}] No jobs found, sleeping for {SLEEP_TIME_SECONDS} seconds"
            )
            time.sleep(SLEEP_TIME_SECONDS)

    logger.info(
        f"[GPU {gpu_id}] Drain complete ({drain.reason}); exiting cleanly for "
        "the process supervisor to restart a fresh worker"
    )


class AntennaWorkerPipelineStageRunner(PipelineStageRunner):
    """Runs a pipeline on the Antenna worker, one batch of decoded images at a
    time.

    Each pipeline stage's algorithm is loaded once, in ``__init__``.
    ``n_items``, ``detect_seconds`` and ``classify_seconds`` hold the last
    batch's numbers. A loaded algorithm keeps per-call state while it runs, so
    one instance must not run two calls at once; the worker runs one process per
    GPU and processes batches in sequence.

    Usage::

        pipeline_stage_runner = AntennaWorkerPipelineStageRunner(
            pipeline_definition=PIPELINE_CHOICES["moth_binary"],
            pipeline_slug="moth_binary",
        )
        detections = pipeline_stage_runner.run_batch(images=images, image_ids=ids)
        seconds = pipeline_stage_runner.detect_seconds
    """

    # The runner lives for a whole job, so anything stored on it stays in memory
    # between batches. It holds only what belongs to the job: the loaded
    # algorithms, the pipeline definition, slug and config, and timing numbers. A
    # batch's images and detections are passed as arguments and returned, so they
    # are freed when the batch call returns. Worker memory growth is an open
    # concern; see #144.
    __slots__ = ("pipeline_algorithms", "n_items", "detect_seconds", "classify_seconds")

    def __init__(
        self,
        *,
        pipeline_definition: PipelineDefinition,
        pipeline_slug: str,
    ) -> None:
        super().__init__(
            pipeline_definition=pipeline_definition, pipeline_slug=pipeline_slug
        )
        # Keyed by algorithm class; PipelineDefinition keeps algorithm keys, and
        # so classes, unique within a pipeline.
        self.pipeline_algorithms: dict[
            type[InferenceBaseClass], APIObjectDetector | APIMothClassifier
        ] = {
            pipeline_stage.algorithm: load_pipeline_stage_algorithm(
                pipeline_stage=pipeline_stage
            )
            for pipeline_stage in pipeline_definition.stages
        }
        self.n_items = 0
        self.detect_seconds = 0.0
        self.classify_seconds = 0.0

    def run_batch(
        self, *, images: list[torch.Tensor], image_ids: list[str]
    ) -> list[DetectionResponse]:
        """Run every pipeline stage on one batch of images and return the
        detections to report. Each image is a CHW float tensor with values from 0
        to 1, and ``image_ids[i]`` names ``images[i]``. Image ids must be
        unique, because the images are keyed by id and a repeated id would
        silently drop an image; a repeated id raises ValueError."""
        duplicate_image_ids = [
            image_id for image_id, count in Counter(image_ids).items() if count > 1
        ]
        if duplicate_image_ids:
            raise ValueError(
                f"Each image in a batch needs its own id; repeated ids: "
                f"{duplicate_image_ids}"
            )
        self.n_items = 0
        self.detect_seconds = 0.0
        self.classify_seconds = 0.0
        return self.run_pipeline_stages(
            image_tensors=dict(zip(image_ids, images, strict=True))
        )

    def run_pipeline_stage(
        self,
        *,
        pipeline_stage: PipelineStage,
        detections: list[DetectionResponse],
        image_tensors: dict[str, torch.Tensor] | None = None,
    ) -> list[DetectionResponse]:
        if image_tensors is None:
            raise ValueError(
                "The worker runs pipeline stages on images held in memory; "
                "pass image_tensors, or call run_batch."
            )
        algorithm = self.pipeline_algorithms[pipeline_stage.algorithm]
        started = time.perf_counter()
        if pipeline_stage.is_detector:
            assert isinstance(algorithm, APIObjectDetector)
            processed_detections = algorithm.detect(
                images=list(image_tensors.values()), image_ids=list(image_tensors)
            )
            self.n_items = len(image_tensors)
            self.detect_seconds += time.perf_counter() - started
        else:
            assert isinstance(algorithm, APIMothClassifier)
            processed_detections = algorithm.classify(
                detections=detections, image_tensors=image_tensors
            )
            self.classify_seconds += time.perf_counter() - started
        return processed_detections


def _process_batch(
    batch: dict,
    batch_num: int,
    pipeline_stage_runner: AntennaWorkerPipelineStageRunner,
) -> tuple[int, int, list[AntennaTaskResult], float, float]:
    """Process a single batch of images through the pipeline stages that
    ``pipeline_stage_runner`` runs, the same loop the /process path uses.

    The batch's images and detections are held only in local variables here, in
    the runner's ``run_batch`` and in each algorithm's ``detect`` or
    ``classify`` call, which clears its per-call state when it ends. Nothing
    that lives for the whole job keeps a reference to them after this function
    returns.

    Args:
        batch: Dictionary with images, image_ids, reply_subjects, image_urls, failed_items
        batch_num: 0-based batch index (for logging)
        pipeline_stage_runner: The job's runner, with every algorithm loaded

    Returns:
        (n_items, n_detections, batch_results, detect_time, classify_time)
    """
    images = batch.get("images", [])
    image_ids = batch.get("image_ids", [])
    reply_subjects = batch.get("reply_subjects", [None] * len(images))
    image_urls = batch.get("image_urls", [None] * len(images))

    batch_results: list[AntennaTaskResult] = []

    try:
        # Validate all arrays have same length before zipping
        if len(image_ids) != len(images):
            raise ValueError(
                f"Length mismatch: image_ids ({len(image_ids)}) != images ({len(images)})"
            )
        if len(image_ids) != len(reply_subjects) or len(image_ids) != len(image_urls):
            raise ValueError(
                f"Length mismatch: image_ids ({len(image_ids)}), "
                f"reply_subjects ({len(reply_subjects)}), image_urls ({len(image_urls)})"
            )

        batch_start_time = datetime.datetime.now()

        # Convert image_ids to list if needed
        if isinstance(image_ids, (np.ndarray, torch.Tensor)):
            image_ids = image_ids.tolist()

        detections_to_return = pipeline_stage_runner.run_batch(
            images=images, image_ids=image_ids
        )
        n_items = pipeline_stage_runner.n_items
        detect_time = pipeline_stage_runner.detect_seconds
        classify_time = pipeline_stage_runner.classify_seconds

        # Group the returned detections by image for posting.
        image_detections: dict[str, list[DetectionResponse]] = {
            img_id: [] for img_id in image_ids
        }
        for detection in detections_to_return:
            image_detections[detection.source_image_id].append(detection)
        n_detections = len(detections_to_return)

        # Calculate batch processing time
        batch_end_time = datetime.datetime.now()
        batch_elapsed = (batch_end_time - batch_start_time).total_seconds()

        # Post results back to the API with PipelineResponse for each image
        for reply_subject, image_id, image_url in zip(
            reply_subjects, image_ids, image_urls, strict=True
        ):
            source_image = SourceImageResponse(id=image_id, url=image_url)
            pipeline_response = PipelineResultsResponse(
                pipeline=pipeline_stage_runner.pipeline_slug,
                source_images=[source_image],
                detections=image_detections[image_id],
                total_time=batch_elapsed / len(image_ids),
            )
            batch_results.append(
                AntennaTaskResult(
                    reply_subject=reply_subject,
                    result=pipeline_response,
                )
            )
    except Exception as e:
        logger.error(
            f"Batch {batch_num + 1} failed during processing: {e}", exc_info=True
        )
        # Report errors back to Antenna so tasks aren't stuck in the queue
        batch_results = []
        for reply_subject, image_id in zip(reply_subjects, image_ids, strict=True):
            batch_results.append(
                AntennaTaskResult(
                    reply_subject=reply_subject,
                    result=AntennaTaskResultError(
                        error=f"Batch processing error: {e}",
                        image_id=str(image_id) if image_id is not None else None,
                    ),
                )
            )
        n_items = 0
        n_detections = 0
        detect_time = 0.0
        classify_time = 0.0

    failed_items = batch.get("failed_items")
    if failed_items:
        for failed_item in failed_items:
            batch_results.append(
                AntennaTaskResult(
                    reply_subject=failed_item.get("reply_subject"),
                    result=AntennaTaskResultError(
                        error=failed_item.get("error", "Unknown error"),
                        image_id=failed_item.get("image_id"),
                    ),
                )
            )

    torch.cuda.empty_cache()
    return n_items, n_detections, batch_results, detect_time, classify_time


@torch.no_grad()
def _process_job(
    pipeline: str,
    job_id: int,
    settings: Settings,
    device: torch.device | None = None,
    on_batch_complete: Callable | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> bool:
    """Run the worker to process images from the REST API queue.

    Args:
        pipeline: Pipeline name to use for processing (e.g., moth_binary, panama_moths_2024)
        job_id: Job ID to process
        settings: Settings object with antenna_api_* configuration
        device: The device to use for processing. Auto-detected if None.
        on_batch_complete: Optional callback invoked after each batch, with kwargs
            batch_num (int) and items (int, cumulative items processed so far).
        should_stop: Optional callable checked at every batch boundary. When
            it returns True the job stops before starting another batch:
            results for completed batches are still posted, and the job's
            remaining tasks stay queued for the next worker to claim.
    Returns:
        True if any work was done, False otherwise
    """
    did_work = False
    loader = get_rest_dataloader(
        job_id=job_id,
        settings=settings,
    )
    pipeline_stage_runner: AntennaWorkerPipelineStageRunner | None = None
    pipeline_definition = PIPELINE_CHOICES[pipeline]

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    items = 0

    total_detection_time = 0.0
    total_classification_time = 0.0
    total_dl_time = 0.0
    total_detections = 0
    _, t = log_time()
    result_poster: ResultPoster | None = None
    # Conditionally use CUDA prefetcher; fall back to plain iterator on CPU
    if torch.cuda.is_available():
        batch_source = CUDAPrefetcher(
            loader, device
        )  # __init__ already calls preload()
    else:
        batch_source = iter(loader)

    _, t_total = log_time()
    try:
        for i, batch in enumerate(batch_source):
            if should_stop and should_stop():
                logger.info(
                    f"Stop requested; leaving job {job_id} at a batch "
                    "boundary. Remaining tasks stay queued for the next "
                    "worker to claim."
                )
                break
            cls_time = 0.0
            det_time = 0.0
            load_time, t = t()
            total_dl_time += load_time
            if not batch:
                logger.warning(f"Batch {i + 1} is empty, skipping")
                continue

            # Defer loading the poster and the algorithms until there is data, so
            # an empty job loads no model weights. Each algorithm is loaded once
            # here, then reused across batches.
            if pipeline_stage_runner is None:
                pipeline_stage_runner = AntennaWorkerPipelineStageRunner(
                    pipeline_definition=pipeline_definition, pipeline_slug=pipeline
                )
                result_poster = ResultPoster(max_pending=MAX_PENDING_POSTS)

            assert result_poster is not None, "ResultPoster not initialized"
            did_work = True

            n_items, n_detections, batch_results, det_time, cls_time = _process_batch(
                batch=batch,
                batch_num=i,
                pipeline_stage_runner=pipeline_stage_runner,
            )
            items += n_items
            total_detections += n_detections
            total_detection_time += det_time
            total_classification_time += cls_time

            # Post results asynchronously (non-blocking)
            result_poster.post_async(
                settings.antenna_api_base_url,
                settings.antenna_api_auth_token,
                job_id,
                batch_results,
            )
            batch_total, t_total = t_total()
            logger.info(
                f"Batch {i + 1}: {batch_total / max(n_items, 1):.2f}s/image, "
                f"Classification time: {cls_time:.2f}s, Detection time: {det_time:.2f}s, "
                f"Load time: {load_time:.2f}s"
            )
            (
                _,
                t,
            ) = log_time()  # reset before next() call to measure next batch's load time

            if on_batch_complete:
                on_batch_complete(batch_num=i, items=items)

        if result_poster:
            # Wait for all async posts to complete before finishing the job
            logger.info("Waiting for all pending result posts to complete...")
            result_poster.wait_for_all_posts(min_timeout=60, per_post_timeout=30)

            # Get final metrics
            post_metrics = result_poster.get_metrics()

            logger.info(
                f"Done, detections: {total_detections}. Detecting time: {total_detection_time:.2f}s, "
                f"classification time: {total_classification_time:.2f}s, dl time: {total_dl_time:.2f}s, "
                f"result posts: {post_metrics.total_posts} "
                f"(success: {post_metrics.successful_posts}, failed: {post_metrics.failed_posts}, "
                f"success rate: {post_metrics.success_rate:.1f}%, avg post time: "
                f"{post_metrics.total_post_time / post_metrics.total_posts if post_metrics.total_posts > 0 else 0:.2f}s, "
                f"max queue size: {post_metrics.max_queue_size})"
            )
        return did_work
    finally:
        if result_poster:
            result_poster.shutdown()
