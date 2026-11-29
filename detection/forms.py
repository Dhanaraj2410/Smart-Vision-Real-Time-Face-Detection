from django import forms
from django.conf import settings

from .models import DetectionSession
from .validators import validate_recording


class SessionHistoryFilterForm(forms.Form):
    status = forms.ChoiceField(
        required=False,
        choices=[("", "All statuses"), *DetectionSession.Status.choices],
        widget=forms.Select(attrs={"class": "form-select"}),
    )


class ScreenshotUploadForm(forms.Form):
    session_id = forms.UUIDField()
    image = forms.ImageField()

    def clean_image(self):
        image = self.cleaned_data["image"]
        if image.size > min(settings.MAX_UPLOAD_SIZE, 15 * 1024 * 1024):
            raise forms.ValidationError("Screenshots must be no larger than 15 MB.")
        return image


class RecordingUploadForm(forms.Form):
    session_id = forms.UUIDField()
    duration_seconds = forms.IntegerField(min_value=1, max_value=3600)
    video = forms.FileField()

    def clean_video(self):
        video = self.cleaned_data["video"]
        try:
            validate_recording(video)
        except forms.ValidationError as exc:
            raise forms.ValidationError(exc.messages) from exc
        return video
