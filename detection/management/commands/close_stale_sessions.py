from datetime import timedelta
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone

from detection.models import DetectionSession, VideoProcessingJob


class Command(BaseCommand):
    help = "Mark old active detection sessions and stale video jobs as failed after worker shutdown."

    def add_arguments(self, parser):
        parser.add_argument(
            "--older-than-minutes",
            type=int,
            default=1440,
            help="Only close sessions and jobs older than this many minutes (default: 1440).",
        )

    def handle(self, *args, **options):
        minutes = options["older_than_minutes"]
        if minutes < 1:
            raise CommandError("--older-than-minutes must be at least 1.")

        now = timezone.now()
        cutoff = now - timedelta(minutes=minutes)

        updated_sessions = DetectionSession.objects.filter(
            status=DetectionSession.Status.ACTIVE,
            started_at__lt=cutoff,
        ).update(
            status=DetectionSession.Status.FAILED,
            ended_at=now,
        )

        stale_jobs = VideoProcessingJob.objects.filter(
            status__in=[
                VideoProcessingJob.Status.QUEUED,
                VideoProcessingJob.Status.PROCESSING,
                VideoProcessingJob.Status.PAUSED,
            ],
            created_at__lt=cutoff,
        )
        media_root = Path(settings.MEDIA_ROOT).resolve()
        updated_jobs = 0
        for job in stale_jobs.iterator(chunk_size=100):
            if job.input_path:
                target = (media_root / job.input_path).resolve()
                if media_root in target.parents and target.is_file():
                    target.unlink(missing_ok=True)
            job.status = VideoProcessingJob.Status.FAILED
            job.input_path = ""
            job.error_message = (
                job.error_message
                or "Marked failed by stale session cleanup after worker interruption."
            )
            job.completed_at = now
            job.save(
                update_fields=["status", "input_path", "error_message", "completed_at"]
            )
            updated_jobs += 1

        self.stdout.write(
            self.style.SUCCESS(
                f"Marked {updated_sessions} stale session(s) and {updated_jobs} stale video job(s) as failed."
            )
        )
