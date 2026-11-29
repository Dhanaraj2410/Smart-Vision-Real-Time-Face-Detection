from django.db.models.signals import pre_delete
from django.dispatch import receiver

from .models import SavedRecording, SavedScreenshot


@receiver(pre_delete, sender=SavedScreenshot)
def remove_screenshot_file(sender, instance, **kwargs):
    if instance.image:
        instance.image.delete(save=False)


@receiver(pre_delete, sender=SavedRecording)
def remove_recording_file(sender, instance, **kwargs):
    if instance.video:
        instance.video.delete(save=False)
