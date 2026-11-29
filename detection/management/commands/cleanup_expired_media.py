import uuid
from datetime import timedelta

from django.core.management.base import BaseCommand, CommandError
from django.db.models import QuerySet
from django.utils import timezone

from accounts.models import UserProfile
from detection.models import (
    DetectionSession,
    SavedRecording,
    SavedScreenshot,
    VisitorIdentity,
)


class Command(BaseCommand):
    help = (
        "Preview or remove expired screenshots and recordings according to "
        "each visitor's retention preference."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--execute",
            action="store_true",
            help="Delete expired media. Without this flag, only report counts.",
        )
        owner_filter = parser.add_mutually_exclusive_group()
        owner_filter.add_argument(
            "--user-id",
            type=int,
            help="Limit cleanup to a single legacy user profile.",
        )
        owner_filter.add_argument(
            "--visitor-id",
            type=uuid.UUID,
            help="Limit cleanup to a single visitor identity.",
        )

    def handle(self, *args, **options):
        profiles = UserProfile.objects.filter(media_retention_days__gt=0)
        if options["user_id"] is not None:
            profiles = profiles.filter(user_id=options["user_id"])
            if not profiles.exists():
                raise CommandError("No user profile has automatic media retention.")
        elif options["visitor_id"] is not None:
            profiles = profiles.none()

        execute = options["execute"]
        totals = {"screenshots": 0, "recordings": 0}
        for profile in profiles.iterator():
            totals = self._clean_owner_media(
                totals,
                owner_field="user_id",
                owner_id=profile.user_id,
                retention_days=profile.media_retention_days,
                execute=execute,
            )

        visitors = VisitorIdentity.objects.filter(media_retention_days__gt=0)
        if options["visitor_id"] is not None:
            visitors = visitors.filter(visitor_id=options["visitor_id"])
            if not visitors.exists():
                raise CommandError(
                    "No visitor has automatic media retention configured."
                )
        elif options["user_id"] is not None:
            visitors = visitors.none()
        for visitor in visitors.iterator():
            totals = self._clean_owner_media(
                totals,
                owner_field="visitor_id",
                owner_id=visitor.visitor_id,
                retention_days=visitor.media_retention_days,
                execute=execute,
            )

        action = "Deleted" if execute else "Would delete"
        self.stdout.write(
            self.style.SUCCESS(
                f"{action} {totals['screenshots']} screenshot(s) and "
                f"{totals['recordings']} recording(s)."
            )
        )
        if not execute:
            self.stdout.write("Dry run only. Pass --execute to remove expired media.")

    @classmethod
    def _clean_owner_media(
        cls,
        totals,
        owner_field,
        owner_id,
        retention_days,
        execute,
    ):
        cutoff = timezone.now() - timedelta(days=retention_days)
        screenshots = (
            SavedScreenshot.objects.filter(
                **{owner_field: owner_id},
                created_at__lt=cutoff,
            )
            .exclude(session__status=DetectionSession.Status.ACTIVE)
        )
        recordings = (
            SavedRecording.objects.filter(
                **{owner_field: owner_id},
                created_at__lt=cutoff,
            )
            .exclude(session__status=DetectionSession.Status.ACTIVE)
        )
        totals["screenshots"] += cls._process(screenshots, execute)
        totals["recordings"] += cls._process(recordings, execute)
        return totals

    @staticmethod
    def _process(queryset: QuerySet, execute: bool) -> int:
        count = queryset.count()
        if execute:
            for asset in queryset.iterator(chunk_size=200):
                asset.delete()
        return count
