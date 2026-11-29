from django import forms
from django.conf import settings

from .models import DetectionSession, VisitorIdentity
from .validators import validate_recording


class SessionHistoryFilterForm(forms.Form):
    start_date = forms.DateField(
        required=False,
        widget=forms.DateInput(attrs={"type": "date", "class": "form-control"}),
    )
    end_date = forms.DateField(
        required=False,
        widget=forms.DateInput(attrs={"type": "date", "class": "form-control"}),
    )
    status = forms.ChoiceField(
        required=False,
        choices=[("", "All statuses"), *DetectionSession.Status.choices],
        widget=forms.Select(attrs={"class": "form-select"}),
    )
    order = forms.ChoiceField(
        required=False,
        choices=[
            ("newest", "Newest first"),
            ("oldest", "Oldest first"),
            ("faces", "Most face detections"),
            ("fps", "Highest average FPS"),
        ],
        initial="newest",
        widget=forms.Select(attrs={"class": "form-select"}),
    )

    def clean(self):
        cleaned_data = super().clean()
        start_date = cleaned_data.get("start_date")
        end_date = cleaned_data.get("end_date")
        if start_date and end_date and start_date > end_date:
            self.add_error("end_date", "End date must not be before start date.")
        return cleaned_data


class VisitorRetentionForm(forms.ModelForm):
    class Meta:
        model = VisitorIdentity
        fields = ("media_retention_days",)
        widgets = {
            "media_retention_days": forms.Select(
                attrs={"class": "form-select"}
            )
        }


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
