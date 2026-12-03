from celery import shared_task

from .video_pipeline import run_video_processing_job


@shared_task(bind=True, max_retries=2, default_retry_delay=5)
def process_video_job_task(self, job_id):
    """Celery task wrapper for background video face detection."""
    try:
        run_video_processing_job(job_id)
    except Exception as exc:
        raise self.retry(exc=exc)
