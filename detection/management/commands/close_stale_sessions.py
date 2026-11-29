from datetime import timedelta

from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone

from detection.models import DetectionSession


class Command(BaseCommand):
    help = "Mark old active detection sessions as failed after worker shutdown."

    def add_arguments(self, parser):
        parser.add_argument(
            "--older-than-minutes",
            type=int,
            default=1440,
            help="Only close sessions older than this many minutes (default: 1440).",
        )

    def handle(self, *args, **options):
        minutes = options["older_than_minutes"]
        if minutes < 1:
            raise CommandError("--older-than-minutes must be at least 1.")

        now = timezone.now()
        updated = DetectionSession.objects.filter(
            status=DetectionSession.Status.ACTIVE,
            started_at__lt=now - timedelta(minutes=minutes),
        ).update(
            status=DetectionSession.Status.FAILED,
            ended_at=now,
        )
        self.stdout.write(
            self.style.SUCCESS(f"Marked {updated} stale session(s) as failed.")
        )
