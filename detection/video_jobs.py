from concurrent.futures import ThreadPoolExecutor
import logging

from django.conf import settings

from .tasks import process_video_job_task
from .video_pipeline import run_video_processing_job

logger = logging.getLogger(__name__)
_local_executor = None


def _get_local_executor():
    global _local_executor
    if _local_executor is None:
        _local_executor = ThreadPoolExecutor(
            max_workers=settings.VIDEO_PROCESSING_CONCURRENCY,
            thread_name_prefix="smart-vision-video",
        )
    return _local_executor


def dispatch_video_job(job):
    """Dispatch a VideoProcessingJob to Celery or the local background executor."""
    job_id_str = str(job.job_id)
    if settings.VIDEO_TASK_BACKEND == "celery" and settings.CELERY_BROKER_URL:
        async_result = process_video_job_task.delay(job_id_str)
        job.celery_task_id = str(async_result.id or "")
        job.save(update_fields=["celery_task_id"])
        return "celery"

    if getattr(settings, "CELERY_TASK_ALWAYS_EAGER", False):
        run_video_processing_job(job_id_str)
        return "eager"

    _get_local_executor().submit(run_video_processing_job, job_id_str)
    return "local"
