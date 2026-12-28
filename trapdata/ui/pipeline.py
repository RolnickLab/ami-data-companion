import pathlib
from dataclasses import dataclass, field
from threading import Event

from trapdata import logger, ml
from trapdata.common.schemas import FilePath
from trapdata.db.base import get_session_class

# @TODO Replace this pipeline file with the version in ml/pipeline.py after fully
# switching the Kivy settings to Pydantic settings in main.py


@dataclass
class PipelineProgress:
    stage: str = "Starting"
    active_queue: str = ""
    resume: Event = field(default_factory=Event)
    paused: Event = field(default_factory=Event)

    def __post_init__(self):
        self.resume.set()

    def wait_if_paused(self):
        # The loader removes prefetched items from the queue. Keep its iterator
        # alive until we resume so the next batch is not lost.
        if not self.resume.is_set():
            self.paused.set()
            self.resume.wait()
            self.paused.clear()


def start_pipeline(
    db_path: str,
    image_base_path: FilePath,
    config: dict,
    single: bool = False,
    progress: PipelineProgress | None = None,
):
    progress = progress or PipelineProgress()
    user_data_path = pathlib.Path(config.get("paths", "user_data_path"))
    logger.info(f"Local user data path: {user_data_path}")
    num_workers = int(config.get("performance", "num_workers"))

    models = ml.models
    stages = [
        ("localization_model", models.object_detectors, "Detecting insects"),
        ("binary_classification_model", models.binary_classifiers, "Classifying moths"),
        (
            "species_classification_model",
            models.species_classifiers,
            "Identifying species",
        ),
        ("feature_extractor", models.feature_extractors, "Extracting features"),
    ]
    for key, choices, stage in stages:
        progress.wait_if_paused()
        name = config.get("models", key)
        progress.stage = f"Loading {name} (first use may require a download)"
        batch_key = (
            "localization_batch_size"
            if key == "localization_model"
            else "classification_batch_size"
        )
        model = choices[name](
            db_path=db_path,
            image_base_path=image_base_path,
            user_data_path=user_data_path,
            batch_size=int(config.get("performance", batch_key)),
            num_workers=num_workers,
            single=single,
        )
        progress.wait_if_paused()
        if model.queue.queue_count() > 0:
            progress.stage = stage
            progress.active_queue = model.queue.name
            model.run(before_batch=progress.wait_if_paused)
            progress.active_queue = ""
        del model

    progress.wait_if_paused()
    progress.stage = "Tracking insects across images"
    # @TODO this should only generate tracks with cnn_features for all detections
    # in a monitoring session. Consider creating or updating a QueueManager
    # instead of the code below.
    # @TODO standardize and clean up this method for find all tracks
    Session = get_session_class(db_path)
    with Session() as session:
        events = ml.models.tracking.get_events_that_need_tracks(
            base_directory=image_base_path,
            session=session,
        )
        for event in events:
            progress.wait_if_paused()
            ml.models.tracking.find_all_tracks(
                monitoring_session=event, session=session
            )

        # Debug extra unprocessed objects:
        # from trapdata.ml.models.tracking import UntrackedObjectsQueue
        # queue = UntrackedObjectsQueue(db_path=db_path, base_directory=image_base_path)
        # queue.add_unprocessed()
        # for obj, previous_objects in queue.pull_n_from_queue(100):
        #     print(len(previous_objects), obj)
