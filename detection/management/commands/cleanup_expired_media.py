from datetime import timedelta

from django.core.management.base import BaseCommand, CommandError
from django.db.models import QuerySet
from django.utils import timezone

from accounts.models import UserProfile
from detection.models import DetectionSession, SavedRecording, SavedScreenshot


class Command(BaseCommand):
    help = (
        "Preview or remove expired screenshots and recordings according to "
        "each user's retention preference."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--execute",
            action="store_true",
            help="Delete expired media. Without this flag, only report counts.",
        )
        parser.add_argument(
            "--user-id",
            type=int,
            help="Limit cleanup to a single user's profile.",
        )

    def handle(self, *args, **options):
        profiles = UserProfile.objects.filter(media_retention_days__gt=0)
        if options["user_id"] is not None:
            profiles = profiles.filter(user_id=options["user_id"])
            if not profiles.exists():
                raise CommandError("No user profile has automatic media retention.")

        execute = options["execute"]
        totals = {"screenshots": 0, "recordings": 0}
        for profile in profiles.iterator():
            cutoff = timezone.now() - timedelta(
                days=profile.media_retention_days
            )
            expired = (
                SavedScreenshot.objects.filter(
                    user_id=profile.user_id,
                    created_at__lt=cutoff,
                )
                .exclude(session__status=DetectionSession.Status.ACTIVE)
            )
            expired_recordings = (
                SavedRecording.objects.filter(
                    user_id=profile.user_id,
                    created_at__lt=cutoff,
                )
                .exclude(session__status=DetectionSession.Status.ACTIVE)
            )
            totals["screenshots"] += self._process(expired, execute)
            totals["recordings"] += self._process(expired_recordings, execute)

        action = "Deleted" if execute else "Would delete"
        self.stdout.write(
            self.style.SUCCESS(
                f"{action} {totals['screenshots']} screenshot(s) and "
                f"{totals['recordings']} recording(s)."
            )
        )
        if not execute:
            self.stdout.write("Dry run only. Pass --execute to remove expired media.")

    @staticmethod
    def _process(queryset: QuerySet, execute: bool) -> int:
        count = queryset.count()
        if execute:
            for asset in queryset.iterator(chunk_size=200):
                asset.delete()
        return count
