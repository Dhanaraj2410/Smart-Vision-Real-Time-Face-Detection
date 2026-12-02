from django.conf import settings
from django.db.models.signals import post_save, pre_delete, pre_save
from django.dispatch import receiver

from .models import UserProfile


@receiver(pre_save, sender=UserProfile)
def remember_replaced_profile_image(sender, instance, update_fields=None, **kwargs):
    if update_fields is not None and "profile_image" not in update_fields:
        return
    if not instance.pk:
        return
    try:
        previous = sender.objects.only("profile_image").get(pk=instance.pk)
    except sender.DoesNotExist:
        return
    if previous.profile_image and (
        previous.profile_image.name != instance.profile_image.name
    ):
        instance._replaced_profile_image = previous.profile_image


@receiver(post_save, sender=UserProfile)
def remove_replaced_profile_image(sender, instance, **kwargs):
    previous = getattr(instance, "_replaced_profile_image", None)
    if previous:
        previous.delete(save=False)
        del instance._replaced_profile_image


@receiver(pre_delete, sender=UserProfile)
def remove_profile_image(sender, instance, **kwargs):
    if instance.profile_image:
        instance.profile_image.delete(save=False)


@receiver(post_save, sender=settings.AUTH_USER_MODEL)
def ensure_user_profile(sender, instance, created, **kwargs):
    if created:
        UserProfile.objects.get_or_create(user=instance)
