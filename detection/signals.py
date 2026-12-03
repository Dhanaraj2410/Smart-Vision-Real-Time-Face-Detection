from pathlib import Path

from django.conf import settings
from django.db.models.signals import pre_delete
from django.dispatch import receiver

from .models import (
    ImageProcessingRecord,
    SavedRecording,
    SavedScreenshot,
    VideoProcessingJob,
)


def _remove_relative_media_file(rel_path):
    if not rel_path:
        return
    media_root = Path(settings.MEDIA_ROOT).resolve()
    target = (media_root / rel_path).resolve()
    if media_root in target.parents and target.is_file():
        target.unlink(missing_ok=True)


@receiver(pre_delete, sender=SavedScreenshot)
def remove_screenshot_file(sender, instance, **kwargs):
    if instance.image:
        instance.image.delete(save=False)


@receiver(pre_delete, sender=SavedRecording)
def remove_recording_file(sender, instance, **kwargs):
    if instance.video:
        instance.video.delete(save=False)


@receiver(pre_delete, sender=ImageProcessingRecord)
def remove_temp_image_file(sender, instance, **kwargs):
    _remove_relative_media_file(instance.temp_annotated_path)


@receiver(pre_delete, sender=VideoProcessingJob)
def remove_temp_video_files(sender, instance, **kwargs):
    _remove_relative_media_file(instance.input_path)
    _remove_relative_media_file(instance.output_path)
