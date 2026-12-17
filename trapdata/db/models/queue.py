from collections import OrderedDict
from typing import Sequence, Union

import sqlalchemy as sa

from trapdata import constants, logger
from trapdata.common.schemas import FilePath
from trapdata.db import get_session
from trapdata.db.models.detections import DetectedObject
from trapdata.db.models.events import MonitoringSession
from trapdata.db.models.images import TrapImage


class QueueManager:
    name = "Unnamed Queue"
    base_directory: FilePath

    def __init__(self, db_path: str, base_directory: FilePath):
        self.db_path = db_path
        self.base_directory = base_directory

    def ids(self) -> sa.ScalarSelect:
        """
        Return subquery of all IDs managed by the scope of this queue.
        """
        return sa.select().scalar_subquery()

    def queue_count(self) -> int:
        return 0

    def unprocessed_count(self) -> int:
        return 0

    def done_count(self) -> int:
        return 0

    def add_unprocessed(self, *_):
        raise NotImplementedError

    def clear_queue(self, *_):
        raise NotImplementedError

    def status(self):
        return NotImplementedError

    def pull_n_from_queue(self, n: int):
        return NotImplementedError

    def process_queue(self, model):
        logger.info(f"Processing {self.name} queue")
        model.run()
        logger.info(f"Done processing {self.name} queue")


class ImageQueue(QueueManager):
    name = "Source images"
    description = "Raw images from camera needing object detection"

    def ids(self) -> sa.ScalarSelect:
        """
        Return subquery of all IDs managed by the scope of this queue.
        """
        return (
            sa.select(TrapImage.id)
            .where(MonitoringSession.base_directory == str(self.base_directory))
            .join(
                MonitoringSession,
                TrapImage.monitoring_session_id == MonitoringSession.id,
            )
            .scalar_subquery()
        )

    def queue_count(self) -> int:
        logger.debug("Getting length of image queue")
        with get_session(self.db_path) as sesh:
            stmt = sa.select(sa.func.count(TrapImage.id)).where(
                (TrapImage.id.in_(self.ids()) & (TrapImage.in_queue.is_(True)))
            )
            count = sesh.execute(stmt).scalar()
            return count or 0

    def unprocessed_count(self) -> int:
        with get_session(self.db_path) as sesh:
            stmt = sa.select(sa.func.count(TrapImage.id)).where(
                (TrapImage.id.in_(self.ids()) & (TrapImage.last_processed.is_(None)))
            )
            count = sesh.execute(stmt).scalar()
            return count or 0

    def done_count(self) -> int:
        with get_session(self.db_path) as sesh:
            stmt = sa.select(sa.func.count(TrapImage.id)).where(
                (TrapImage.id.in_(self.ids()) & (TrapImage.last_processed.is_not(None)))
            )
            count = sesh.execute(stmt).scalar()
            return count or 0

    def add_unprocessed(self, *_) -> None:
        logger.info("Adding all unprocessed deployment images to queue")
        with get_session(self.db_path) as sesh:
            stmt = (
                sa.update(TrapImage)
                .where(
                    TrapImage.id.in_(self.ids()) & TrapImage.last_processed.is_(None)
                )
                .values({"in_queue": True})
            )
            sesh.execute(stmt)
            sesh.commit()

    def clear_queue(self, *_) -> None:
        logger.info("Clearing all deployment images in queue")
        with get_session(self.db_path) as sesh:
            stmt = (
                sa.update(TrapImage)
                .where(TrapImage.id.in_(self.ids()) & TrapImage.in_queue.is_(True))
                .values({"in_queue": False})
            )
            sesh.execute(stmt)
            sesh.commit()

    def pull_n_from_queue(self, n: int) -> Sequence[TrapImage]:
        logger.debug(f"Attempting to pull {n} images from queue")
        select_stmt = (
            sa.select(TrapImage.id)
            .where(TrapImage.id.in_(self.ids()) & (TrapImage.in_queue.is_(True)))
            .limit(n)
            .with_for_update()
        )
        update_stmt = (
            sa.update(TrapImage)
            .where(TrapImage.id.in_(select_stmt.scalar_subquery()))
            # .where(TrapImage.status == Status.waiting)
            .values({"in_queue": False})
            .returning(TrapImage)
        )
        with get_session(self.db_path) as sesh:
            images = sesh.execute(update_stmt).unique().scalars().all()
            sesh.commit()
            logger.info(f"Pulled {len(images)} images from queue")
            return images


class DetectedObjectQueue(QueueManager):
    name = "Detected objects"
    description = "Objects that were detected in an image but have not been classified"

    def ids(self) -> sa.ScalarSelect:
        """
        Return subquery of all IDs managed by the scope of this queue.
        """
        return (
            sa.select(sa.func.max(DetectedObject.id))
            .where(
                (MonitoringSession.base_directory == str(self.base_directory))
                & DetectedObject.bbox.is_not(None)
            )
            .join(
                MonitoringSession,
                DetectedObject.monitoring_session_id == MonitoringSession.id,
            )
            .group_by(DetectedObject.bbox.cast(sa.String))
            .scalar_subquery()
        )

    def queue_count(self):
        logger.debug("Getting length of detected object queue")
        with get_session(self.db_path) as sesh:
            stmt = sa.select(sa.func.count(DetectedObject.id)).where(
                (
                    (DetectedObject.id.in_(self.ids()))
                    & DetectedObject.in_queue.is_(True)
                    & (DetectedObject.binary_label.is_(None))
                )
            )
            count = sesh.execute(stmt).scalar()
            return count

    def unprocessed_count(self):
        with get_session(self.db_path) as sesh:
            stmt = sa.select(sa.func.count(DetectedObject.id)).where(
                (
                    (DetectedObject.id.in_(self.ids()))
                    & (DetectedObject.binary_label.is_(None))
                )
            )
            count = sesh.execute(stmt).scalar()
            return count

    def done_count(self):
        with get_session(self.db_path) as sesh:
            stmt = sa.select(sa.func.count(DetectedObject.id)).where(
                (
                    (DetectedObject.id.in_(self.ids()))
                    & (DetectedObject.binary_label.is_not(None))
                )
            )
            count = sesh.execute(stmt).scalar()
            return count

    def add_unprocessed(self, *_) -> None:
        logger.info("Adding detected objects in deployment to queue")
        with get_session(self.db_path) as sesh:
            stmt = (
                sa.update(DetectedObject)
                .where(
                    (DetectedObject.id.in_(self.ids()))
                    & (DetectedObject.in_queue.is_(False))
                    & (DetectedObject.binary_label.is_(None))
                )
                .values({"in_queue": True})
            )
            sesh.execute(stmt)
            sesh.commit()

    def clear_queue(self, *_) -> None:
        logger.info("Removing detected objects in deployment from queue")
        with get_session(self.db_path) as sesh:
            stmt = (
                sa.update(DetectedObject)
                .where(
                    (DetectedObject.id.in_(self.ids()))
                    & (DetectedObject.in_queue.is_(True))
                    & (DetectedObject.binary_label.is_(None))
                )
                .values({"in_queue": False})
            )
            sesh.execute(stmt)
            sesh.commit()

    def pull_n_from_queue(self, n: int) -> Sequence[DetectedObject]:
        logger.debug(f"Attempting to pull {n} detected objects from queue")
        select_stmt = (
            sa.select(DetectedObject.id)
            .where(
                (DetectedObject.id.in_(self.ids()))
                & (DetectedObject.in_queue.is_(True))
                & (DetectedObject.binary_label.is_(None))
            )
            .limit(n)
            .with_for_update()
        )
        update_stmt = (
            sa.update(DetectedObject)
            .where(DetectedObject.id.in_(select_stmt.scalar_subquery()))
            .values({"in_queue": False})
            .returning(DetectedObject.id)
        )
        with get_session(self.db_path) as sesh:
            record_ids = sesh.execute(update_stmt).unique().scalars().all()
            sesh.commit()
            objs = (
                sesh.execute(
                    sa.select(DetectedObject).where(DetectedObject.id.in_(record_ids))
                )
                .unique()
                .scalars()
                .all()
            )
            logger.info(f"Pulled {len(objs)} detected objects from queue")
            return objs


class UnclassifiedObjectQueue(QueueManager):
    name = "Unclassified objects"
    description = """
    Objects that have been identified as something of interest (e.g. a moth)
    but have not yet been classified to the species level.
    """

    def ids(self) -> sa.ScalarSelect:
        """
        Return subquery of all IDs managed by the scope of this queue.
        """
        return (
            sa.select(sa.func.max(DetectedObject.id))
            .where(
                (MonitoringSession.base_directory == str(self.base_directory))
                & (DetectedObject.binary_label == constants.POSITIVE_BINARY_LABEL)
            )
            .join(
                MonitoringSession,
                DetectedObject.monitoring_session_id == MonitoringSession.id,
            )
            .group_by(DetectedObject.bbox.cast(sa.String))
            .scalar_subquery()
        )

    def queue_count(self) -> Union[int, None]:
        logger.debug("Getting length of unclassified object queue")
        with get_session(self.db_path) as sesh:
            stmt = sa.select(sa.func.count(DetectedObject.id)).where(
                (
                    (DetectedObject.id.in_(self.ids()))
                    & DetectedObject.in_queue.is_(True)
                    & DetectedObject.specific_label.is_(None)
                )
            )
            count = sesh.execute(stmt).scalar()
            return count

    def unprocessed_count(self) -> Union[int, None]:
        with get_session(self.db_path) as sesh:
            stmt = sa.select(sa.func.count(DetectedObject.id)).where(
                (
                    (DetectedObject.id.in_(self.ids()))
                    & DetectedObject.specific_label.is_(None)
                )
            )
            count = sesh.execute(stmt).scalar()
            return count

    def done_count(self) -> Union[int, None]:
        with get_session(self.db_path) as sesh:
            stmt = sa.select(sa.func.count(DetectedObject.id)).where(
                (
                    (DetectedObject.id.in_(self.ids()))
                    & DetectedObject.specific_label.is_not(None)
                )
            )
            count = sesh.execute(stmt).scalar()
            return count

    def add_unprocessed(self, *_) -> None:
        logger.info("Adding unclassified objects in deployment to queue")
        with get_session(self.db_path) as sesh:
            stmt = (
                sa.update(DetectedObject)
                .where(
                    (DetectedObject.id.in_(self.ids()))
                    & (DetectedObject.in_queue.is_(False))
                    & (DetectedObject.specific_label.is_(None))
                )
                .values({"in_queue": True})
            )
            sesh.execute(stmt)
            sesh.commit()

    def clear_queue(self, *_) -> None:
        logger.info("Removing unclassified objects in deployment from queue")
        with get_session(self.db_path) as sesh:
            stmt = (
                sa.update(DetectedObject)
                .where(
                    (DetectedObject.id.in_(self.ids()))
                    & (DetectedObject.in_queue.is_(True))
                    & (DetectedObject.specific_label.is_(None))
                )
                .values({"in_queue": False})
            )
            sesh.execute(stmt)
            sesh.commit()

    def pull_n_from_queue(self, n: int) -> Sequence[DetectedObject]:
        logger.debug(f"Attempting to pull {n} objects of interest from queue")
        select_stmt = (
            sa.select(DetectedObject.id)
            .where(
                (DetectedObject.id.in_(self.ids()))
                & (DetectedObject.in_queue.is_(True))
                & (DetectedObject.specific_label.is_(None))
                & (DetectedObject.bbox.is_not(None))
            )
            .limit(n)
            .with_for_update()
        )
        update_stmt = (
            sa.update(DetectedObject)
            .where(DetectedObject.id.in_(select_stmt.scalar_subquery()))
            .values({"in_queue": False})
            .returning(DetectedObject.id)
        )
        with get_session(self.db_path) as sesh:
            record_ids = sesh.execute(update_stmt).scalars().all()
            sesh.commit()
            objs = (
                sesh.execute(
                    sa.select(DetectedObject).where(DetectedObject.id.in_(record_ids))
                )
                .unique()
                .scalars()
                .all()
            )
            logger.info(f"Pulled {len(objs)} objects of interest from queue")
            return objs


class ObjectsWithoutFeaturesQueue(QueueManager):
    name = "Detections without features"
    description = """
    Objects that have been identified as something of interest (e.g. a moth)
    and need CNN features stored for using to generate tracks & similarity later.
    """

    def ids(self) -> sa.ScalarSelect:
        """
        Return subquery of all IDs managed by the scope of this queue.
        """
        return (
            sa.select(sa.func.max(DetectedObject.id))
            .where(
                (MonitoringSession.base_directory == str(self.base_directory))
                & (DetectedObject.binary_label == constants.POSITIVE_BINARY_LABEL)
            )
            .join(
                MonitoringSession,
                DetectedObject.monitoring_session_id == MonitoringSession.id,
            )
            .group_by(DetectedObject.bbox.cast(sa.String))
            .scalar_subquery()
        )

    def queue_count(self) -> int:
        logger.debug("Getting length of objects without features queue")
        with get_session(self.db_path) as sesh:
            stmt = sa.select(sa.func.count(DetectedObject.id)).where(
                (
                    (DetectedObject.id.in_(self.ids()))
                    & DetectedObject.in_queue.is_(True)
                    & DetectedObject.cnn_features.is_(None)
                )
            )
            count = sesh.execute(stmt).scalar()
            return count or 0

    def unprocessed_count(self) -> int:
        with get_session(self.db_path) as sesh:
            stmt = sa.select(sa.func.count(DetectedObject.id)).where(
                (
                    (DetectedObject.id.in_(self.ids()))
                    & DetectedObject.cnn_features.is_(None)
                )
            )
            count = sesh.execute(stmt).scalar()
            return count or 0

    def done_count(self) -> int:
        with get_session(self.db_path) as sesh:
            stmt = sa.select(sa.func.count(DetectedObject.id)).where(
                (
                    (DetectedObject.id.in_(self.ids()))
                    & DetectedObject.cnn_features.is_not(None)
                )
            )
            count = sesh.execute(stmt).scalar()
            return count or 0

    def add_unprocessed(self, *_) -> None:
        logger.info("Adding objects without feature in deployment to queue")
        with get_session(self.db_path) as sesh:
            stmt = (
                sa.update(DetectedObject)
                .where(
                    (DetectedObject.id.in_(self.ids()))
                    & (DetectedObject.in_queue.is_(False))
                    & (DetectedObject.cnn_features.is_(None))
                )
                .values({"in_queue": True})
            )
            sesh.execute(stmt)
            sesh.commit()

    def clear_queue(self, *_) -> None:
        logger.info("Removing objects without features in deployment from queue")
        with get_session(self.db_path) as sesh:
            stmt = (
                sa.update(DetectedObject)
                .where(
                    (DetectedObject.id.in_(self.ids()))
                    & (DetectedObject.in_queue.is_(True))
                    & (DetectedObject.cnn_features.is_(None))
                )
                .values({"in_queue": False})
            )
            sesh.execute(stmt)
            sesh.commit()

    def pull_n_from_queue(self, n: int) -> Sequence[DetectedObject]:
        logger.debug(f"Attempting to pull {n} objects without features from queue")
        select_stmt = (
            sa.select(DetectedObject.id)
            .where(
                (DetectedObject.id.in_(self.ids()))
                & (DetectedObject.in_queue.is_(True))
                & (DetectedObject.cnn_features.is_(None))
            )
            .limit(n)
            .with_for_update()
        )
        update_stmt = (
            sa.update(DetectedObject)
            .where(DetectedObject.id.in_(select_stmt.scalar_subquery()))
            .values({"in_queue": False})
            .returning(DetectedObject.id)
        )
        with get_session(self.db_path) as sesh:
            record_ids = sesh.execute(update_stmt).scalars().all()
            sesh.commit()
            objs = (
                sesh.execute(
                    sa.select(DetectedObject).where(DetectedObject.id.in_(record_ids))
                )
                .unique()
                .scalars()
                .all()
            )
            logger.info(f"Pulled {len(objs)} objects without features from queue")
            return objs


class UntrackedObjectsQueue(QueueManager):
    name = "Untracked detections"
    description = """
    Objects that have been identified as something of interest (e.g. a moth)
    but have not yet been "tracked" e.g. grouped into multiple frames of the same organism.
    """

    def ids(self) -> sa.ScalarSelect:
        """
        Return subquery of all IDs managed by the scope of this queue.
        """
        return (
            sa.select(sa.func.max(DetectedObject.id))
            .where(
                (MonitoringSession.base_directory == str(self.base_directory))
                & (DetectedObject.binary_label == constants.POSITIVE_BINARY_LABEL)
                & (DetectedObject.cnn_features.is_not(None))
            )
            .join(
                MonitoringSession,
                DetectedObject.monitoring_session_id == MonitoringSession.id,
            )
            .group_by(DetectedObject.bbox.cast(sa.String))
            .scalar_subquery()
        )

    def queue_count(self) -> int:
        logger.debug("Getting length of untracked objects queue")
        with get_session(self.db_path) as sesh:
            stmt = sa.select(sa.func.count(DetectedObject.id)).where(
                (
                    (DetectedObject.id.in_(self.ids()))
                    & DetectedObject.in_queue.is_(True)
                    & DetectedObject.sequence_id.is_(None)
                )
            )
            count = sesh.execute(stmt).scalar()
            return count or 0

    def unprocessed_count(self) -> int:
        with get_session(self.db_path) as sesh:
            stmt = sa.select(sa.func.count(DetectedObject.id)).where(
                (
                    (DetectedObject.id.in_(self.ids()))
                    & DetectedObject.sequence_id.is_(None)
                )
            )
            count = sesh.execute(stmt).scalar()
            return count or 0

    def done_count(self) -> int:
        with get_session(self.db_path) as sesh:
            stmt = sa.select(sa.func.count(DetectedObject.id)).where(
                (
                    (DetectedObject.id.in_(self.ids()))
                    & DetectedObject.sequence_id.is_not(None)
                )
            )
            count = sesh.execute(stmt).scalar()
            return count or 0

    def add_unprocessed(self, *_) -> None:
        logger.info("Adding objects without tracks in deployment to queue")
        with get_session(self.db_path) as sesh:
            stmt = (
                sa.update(DetectedObject)
                .where(
                    (DetectedObject.id.in_(self.ids()))
                    & (DetectedObject.in_queue.is_(False))
                    & (DetectedObject.sequence_id.is_(None))
                )
                .values({"in_queue": True})
            )
            sesh.execute(stmt)
            sesh.commit()

    def clear_queue(self, *_) -> None:
        logger.info("Removing untracked objects in deployment from queue")
        with get_session(self.db_path) as sesh:
            stmt = (
                sa.update(DetectedObject)
                .where(
                    (DetectedObject.id.in_(self.ids()))
                    & (DetectedObject.in_queue.is_(True))
                    & (DetectedObject.sequence_id.is_(None))
                )
                .values({"in_queue": False})
            )
            sesh.execute(stmt)
            sesh.commit()

    def pull_n_from_queue(
        self, n: int
    ) -> Sequence[tuple[DetectedObject, Sequence[DetectedObject]]]:
        """
        Fetch detected objects that need to be assigned to a sequence / track and
        all of the objects from the previous frame that will be compared.
        This will return more DetectedObjects than specified by `n` because
        it includes all of the related objects.

        This could also happen on a MonitoringSession scope
        """
        logger.debug(f"Attempting to pull {n} objects without tracks from queue")
        select_stmt = (
            sa.select(DetectedObject.id)
            .where(
                (DetectedObject.id.in_(self.ids()))
                & (DetectedObject.in_queue.is_(True))
                & (DetectedObject.sequence_id.is_(None))
            )
            .limit(n)
            .with_for_update()
        )
        update_stmt = (
            sa.update(DetectedObject)
            .where(DetectedObject.id.in_(select_stmt.scalar_subquery()))
            .values({"in_queue": False})
            .returning(DetectedObject.id)
        )
        with get_session(self.db_path) as sesh:
            record_ids = sesh.execute(update_stmt).scalars().all()
            sesh.commit()
            objs = (
                sesh.execute(
                    sa.select(DetectedObject).where(DetectedObject.id.in_(record_ids))
                )
                .unique()
                .scalars()
                .all()
            )
            logger.info(f"Pulled {len(objs)} objects without tracks from queue")
            objs_with_comparisons = [
                (obj, obj.previous_frame_detections(sesh)) for obj in objs
            ]
            return objs_with_comparisons


def all_queues(db_path, base_directory) -> OrderedDict[str, QueueManager]:
    return OrderedDict(
        {
            q.name: q
            for q in [
                ImageQueue(db_path, base_directory),
                DetectedObjectQueue(db_path, base_directory),
                UnclassifiedObjectQueue(db_path, base_directory),
                ObjectsWithoutFeaturesQueue(db_path, base_directory),
                UntrackedObjectsQueue(db_path, base_directory),
            ]
        }
    )


def add_image_to_queue(db_path, image_id):
    with get_session(db_path) as sesh:
        logger.info(f"Adding image id {image_id} to queue")
        stmt = sa.update(TrapImage).filter_by(id=image_id).values({"in_queue": True})
        sesh.execute(stmt)
        sesh.commit()


def add_sample_to_queue(db_path, sample_size=10):
    images = []
    with get_session(db_path) as sesh:
        num_in_queue = sesh.query(TrapImage).filter_by(in_queue=True).count()
        if num_in_queue < sample_size:
            for image in (
                sesh.query(TrapImage)
                .filter_by(
                    in_queue=False,
                )
                .order_by(sa.func.random())
                .limit(sample_size - num_in_queue)
                .all()
            ):
                image.in_queue = True
                images.append(image)
            logger.info(f"Adding {len(images)} images to queue")
            sesh.bulk_save_objects(images)
            sesh.commit()

    return images


def add_monitoring_session_to_queue(db_path, monitoring_session):
    """
    Add images captured during a give Monitoring Session to the
    processing queue.
    @TODO option to add random sample or subset
    """
    ms = monitoring_session

    logger.info(f"Adding all images for Monitoring Session {ms.id} to queue")
    with get_session(db_path) as sesh:
        count = sesh.execute(
            sa.select(sa.func.count()).where(TrapImage.monitoring_session_id == ms.id)
        ).scalar()
        logger.info(f"Adding {count} images to queue")
        stmt = (
            sa.update(TrapImage)
            .where(
                TrapImage.in_queue.is_(False)
                & (TrapImage.monitoring_session_id == ms.id)
            )
            .values({"in_queue": True})
        )
        sesh.execute(stmt)
        sesh.commit()


def images_in_queue(db_path):
    with get_session(db_path) as sesh:
        return sesh.query(TrapImage).filter_by(in_queue=True).count()


def queue_counts(db_path):
    logger.debug("Getting queue counts for database")
    counts = {}
    with get_session(db_path) as sesh:
        counts["images"] = sesh.query(TrapImage).filter_by(in_queue=True).count()
        counts["unclassified_objects"] = (
            sesh.query(DetectedObject)
            .filter_by(in_queue=True, binary_label=None)
            .count()
        )
        counts["unclassified_species"] = (
            sesh.query(DetectedObject)
            .filter_by(
                in_queue=True,
                specific_label=None,
            )
            .filter(
                DetectedObject.binary_label.is_not(None),
            )
            .count()
        )
    return counts


def unprocessed_counts(db_path):
    counts = {}
    with get_session(db_path) as sesh:
        counts["images"] = sesh.query(TrapImage).filter_by(last_processed=None).count()
        counts["unclassified_objects"] = (
            sesh.query(DetectedObject).filter_by(binary_label=None).count()
        )
        counts["unclassified_moths"] = (
            sesh.query(DetectedObject)
            .filter_by(
                specific_label=None,
            )
            .filter(
                DetectedObject.binary_label.is_not(None),
            )
            .count()
        )
    return counts


def queue_detections_for_reprocessing(
    db_path: str,
    base_directory: FilePath,
    sample_size: int | None = None,
) -> None:
    """
    Add all detections (processed and unprocessed) to the queue for reprocessing.
    This clears existing binary and specific labels and adds them back to the queue.
    """
    logger.info(f"Adding {sample_size or 'all'} detections to queue for reprocessing")

    with get_session(db_path) as sesh:
        # Get all detections for this base directory
        detections_query = (
            sa.select(DetectedObject.id)
            .where(MonitoringSession.base_directory == str(base_directory))
            .join(
                MonitoringSession,
                DetectedObject.monitoring_session_id == MonitoringSession.id,
            )
        )
        if sample_size is not None:
            detections_query = detections_query.order_by(sa.func.random()).limit(
                sample_size
            )

        # Clear binary and specific labels, and add to queue
        stmt = (
            sa.update(DetectedObject)
            .where(DetectedObject.id.in_(detections_query.scalar_subquery()))
            .values(
                {
                    "binary_label": None,
                    "binary_label_score": None,
                    "specific_label": None,
                    "specific_label_score": None,
                    "in_queue": True,
                }
            )
        )

        result = sesh.execute(stmt)
        sesh.commit()

        logger.info(f"Added {result.rowcount} detections to queue for reprocessing")


def clear_all_queues(db_path, base_directory):
    logger.info("Clearing all queues")

    for name, queue in all_queues(db_path, base_directory).items():
        logger.info(f"Clearing queue: {name}")
        queue.clear_queue()
