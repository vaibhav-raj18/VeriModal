"""Background analysis jobs with progress reporting.

Analyses are CPU-heavy, so they run in a single worker thread (extra requests
queue) and the client polls ``/api/analysis/<id>/status``. Finished reports are
saved to disk, so they survive a server restart.
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

from config import MAX_CONCURRENT_JOBS
from services.analysis_pipeline import (
    STAGES,
    AnalysisCancelled,
    load_result,
    run_analysis,
)

_TOTAL_WEIGHT = sum(weight for _, _, weight in STAGES)


class JobManager:
    def __init__(self):
        self._jobs = {}
        self._cancel = set()
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(
            max_workers=MAX_CONCURRENT_JOBS, thread_name_prefix="verimodal-analysis"
        )

    # ------------------------------------------------------------ helpers --
    def _blank_status(self, video_id):
        return {
            "video_id": video_id,
            "state": "queued",
            "stage": None,
            "stage_label": None,
            "message": "Waiting for a free analysis worker.",
            "progress": 0.0,
            "stages": [
                {"id": sid, "label": label, "status": "pending"} for sid, label, _ in STAGES
            ],
            "error": None,
            "queued_at": time.time(),
            "started_at": None,
            "finished_at": None,
        }

    def _update_progress(self, video_id, stage_id, message, fraction):
        if video_id in self._cancel:
            raise AnalysisCancelled()
        with self._lock:
            job = self._jobs.get(video_id)
            if job is None:
                return
            done_weight, current_index = 0, 0
            for index, (sid, _label, weight) in enumerate(STAGES):
                if sid == stage_id:
                    current_index = index
                    break
                done_weight += weight
            weight = STAGES[current_index][2]
            job["progress"] = round(
                100.0 * (done_weight + weight * min(max(fraction, 0.0), 1.0)) / _TOTAL_WEIGHT, 1
            )
            job["stage"], job["stage_label"], job["message"] = (
                stage_id, STAGES[current_index][1], message)
            for index, entry in enumerate(job["stages"]):
                if index < current_index:
                    entry["status"] = "completed"
                elif index == current_index:
                    entry["status"] = "completed" if fraction >= 1.0 else "running"

    # --------------------------------------------------------------- API --
    def submit(self, video_id, original_filename=None):
        """Queue an analysis. Returns the current status (existing if running)."""
        with self._lock:
            existing = self._jobs.get(video_id)
            if existing and existing["state"] in ("queued", "running"):
                return dict(existing)
            self._cancel.discard(video_id)
            self._jobs[video_id] = self._blank_status(video_id)
        self._executor.submit(self._run, video_id, original_filename)
        return self.status(video_id)

    def _run(self, video_id, original_filename):
        with self._lock:
            if video_id in self._cancel:
                self._jobs[video_id].update(state="cancelled", message="Cancelled before start.",
                                            finished_at=time.time())
                return
            self._jobs[video_id].update(state="running", started_at=time.time(),
                                        message="Starting analysis.")
        try:
            run_analysis(
                video_id,
                progress=lambda stage, msg, frac: self._update_progress(video_id, stage, msg, frac),
                original_filename=original_filename,
            )
            with self._lock:
                job = self._jobs[video_id]
                for entry in job["stages"]:
                    entry["status"] = "completed"
                job.update(state="completed", progress=100.0, message="Analysis complete.",
                           finished_at=time.time())
        except AnalysisCancelled:
            with self._lock:
                self._jobs[video_id].update(state="cancelled", message="Analysis cancelled.",
                                            finished_at=time.time())
        except Exception as error:
            message = str(error) or type(error).__name__
            with self._lock:
                job = self._jobs[video_id]
                for entry in job["stages"]:
                    if entry["status"] == "running":
                        entry["status"] = "failed"
                job.update(state="failed", message=message,
                           error={"message": message, "stage": job.get("stage")},
                           finished_at=time.time())
        finally:
            with self._lock:
                self._cancel.discard(video_id)

    def status(self, video_id):
        with self._lock:
            job = self._jobs.get(video_id)
            if job is not None:
                return dict(job)
        # Not in memory (e.g. server restarted): a saved report means it finished.
        if load_result(video_id) is not None:
            status = self._blank_status(video_id)
            for entry in status["stages"]:
                entry["status"] = "completed"
            status.update(state="completed", progress=100.0, message="Analysis complete.")
            return status
        return None

    def cancel(self, video_id):
        with self._lock:
            job = self._jobs.get(video_id)
            if job is None or job["state"] not in ("queued", "running"):
                return False
            self._cancel.add(video_id)
            return True

    def forget(self, video_id):
        with self._lock:
            self._jobs.pop(video_id, None)
            self._cancel.discard(video_id)


job_manager = JobManager()
