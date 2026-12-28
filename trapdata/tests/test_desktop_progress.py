from concurrent.futures import ThreadPoolExecutor

from trapdata.ml.models.base import InferenceBaseClass
from trapdata.ui.pipeline import PipelineProgress


def test_resume_keeps_the_batch_already_pulled_from_the_image_queue():
    progress = PipelineProgress()
    saved = []

    class Detector(InferenceBaseClass):
        def __init__(self):
            self.name = "Test detector"
            self.batch_size = 1
            self.dataloader = [([i], [i]) for i in range(3)]

        def predict_batch(self, batch):
            return batch

        def post_process_batch(self, batch_output):
            return batch_output

        def save_results(self, item_ids, batch_output, **kwargs):
            saved.extend(item_ids)
            if item_ids == [0]:
                progress.resume.clear()

    with ThreadPoolExecutor(max_workers=1) as worker:
        run = worker.submit(Detector().run, before_batch=progress.wait_if_paused)
        try:
            assert progress.paused.wait(timeout=5)
            assert saved == [0]
        finally:
            progress.resume.set()
        run.result(timeout=5)

    assert saved == [0, 1, 2]
