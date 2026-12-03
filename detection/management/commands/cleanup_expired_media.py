from datetime import timedelta
from pathlib import Path
import uuid

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db.models import QuerySet
from django.utils import timezone

from accounts.models import UserProfile
from detection.models import (
    DetectionSession,
    ImageProcessingRecord,
    SavedRecording,
    SavedScreenshot,
    VideoProcessingJob,
    VisitorIdentity,
)


class Command(BaseCommand):
    help = (
        "Preview or remove expired screenshots, recordings, and optional temporary "
        "processing files according to visitor retention and expiry settings."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--execute",
            action="store_true",
            help="Delete expired media. Without this flag, only report counts.",
        )
        parser.add_argument(
            "--include-temp",
            action="store_true",
            help="Also remove expired temporary image/video job files.",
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

        if options["include_temp"]:
            temp_removed = self._clean_temp_files(
                execute=execute,
                visitor_id=options["visitor_id"],
            )
            self.stdout.write(
                f"{action} {temp_removed['images']} temp image(s) and "
                f"{temp_removed['videos']} temp video job file(s)."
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
    def _clean_temp_files(execute: bool, visitor_id=None):
        cutoff = timezone.now() - timedelta(hours=settings.TEMP_JOB_EXPIRY_HOURS)
        media_root = Path(settings.MEDIA_ROOT).resolve()

        images_qs = ImageProcessingRecord.objects.filter(
            created_at__lt=cutoff
        ).exclude(temp_annotated_path="")
        videos_qs = VideoProcessingJob.objects.filter(
            created_at__lt=cutoff,
            status__in=[
                VideoProcessingJob.Status.COMPLETED,
                VideoProcessingJob.Status.CANCELLED,
                VideoProcessingJob.Status.FAILED,
            ],
        ).exclude(output_path="", input_path="")

        if visitor_id is not None:
            images_qs = images_qs.filter(visitor_id=visitor_id)
            videos_qs = videos_qs.filter(visitor_id=visitor_id)

        image_count = images_qs.count()
        video_count = videos_qs.count()
        if execute:
            for rec in images_qs.iterator(chunk_size=100):
                _unlink_safe(media_root, rec.temp_annotated_path)
                rec.temp_annotated_path = ""
                rec.save(update_fields=["temp_annotated_path"])
            for job in videos_qs.iterator(chunk_size=100):
                _unlink_safe(media_root, job.input_path)
                _unlink_safe(media_root, job.output_path)
                job.input_path = ""
                job.output_path = ""
                job.save(update_fields=["input_path", "output_path"])
        return {"images": image_count, "videos": video_count}

    @staticmethod
    def _process(queryset: QuerySet, execute: bool) -> int:
        count = queryset.count()
        if execute:
            for asset in queryset.iterator(chunk_size=200):
                asset.delete()
        return count


def _unlink_safe(media_root: Path, rel_path: str):
    if not rel_path:
        return
    target = (media_root / rel_path).resolve()
    if media_root in target.parents and target.is_file():
        target.unlink(missing_ok=True)
