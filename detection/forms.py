from django import forms
from django.conf import settings

from smart_vision import config as cv_config

from .models import DetectionSession, VisitorIdentity
from .validators import validate_image_upload, validate_recording, validate_video_header


class SessionHistoryFilterForm(forms.Form):
    start_date = forms.DateField(
        required=False,
        widget=forms.DateInput(attrs={"type": "date", "class": "form-control"}),
    )
    end_date = forms.DateField(
        required=False,
        widget=forms.DateInput(attrs={"type": "date", "class": "form-control"}),
    )
    mode = forms.ChoiceField(
        required=False,
        choices=[("", "All modes"), *DetectionSession.Mode.choices],
        widget=forms.Select(attrs={"class": "form-select"}),
    )
    status = forms.ChoiceField(
        required=False,
        choices=[("", "All statuses"), *DetectionSession.Status.choices],
        widget=forms.Select(attrs={"class": "form-select"}),
    )
    q = forms.CharField(
        required=False,
        max_length=80,
        widget=forms.TextInput(
            attrs={"class": "form-control", "placeholder": "Search model or ID"}
        ),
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


class GalleryFilterForm(forms.Form):
    q = forms.CharField(
        required=False,
        max_length=80,
        widget=forms.TextInput(
            attrs={"class": "form-control", "placeholder": "Search title or mode..."}
        ),
    )
    start_date = forms.DateField(
        required=False,
        widget=forms.DateInput(attrs={"type": "date", "class": "form-control"}),
    )
    end_date = forms.DateField(
        required=False,
        widget=forms.DateInput(attrs={"type": "date", "class": "form-control"}),
    )
    source_mode = forms.ChoiceField(
        required=False,
        choices=[
            ("", "All sources"),
            ("live", "Live Camera"),
            ("image", "Image Upload"),
            ("video", "Video Upload"),
        ],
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
    title = forms.CharField(required=False, max_length=160)
    faces_detected = forms.IntegerField(required=False, min_value=0, max_value=500)

    def clean_image(self):
        image = self.cleaned_data["image"]
        if image.size > min(settings.MAX_UPLOAD_SIZE, 15 * 1024 * 1024):
            raise forms.ValidationError("Screenshots must be no larger than 15 MB.")
        return image


class RecordingUploadForm(forms.Form):
    session_id = forms.UUIDField()
    duration_seconds = forms.IntegerField(min_value=1, max_value=3600)
    video = forms.FileField()
    title = forms.CharField(required=False, max_length=160)
    faces_detected = forms.IntegerField(required=False, min_value=0, max_value=500)

    def clean_video(self):
        video = self.cleaned_data["video"]
        try:
            validate_recording(video)
        except forms.ValidationError as exc:
            raise forms.ValidationError(exc.messages) from exc
        return video


class ImageDetectionForm(forms.Form):
    image = forms.FileField()
    model_name = forms.ChoiceField(
        required=False,
        choices=[("yunet", "OpenCV YuNet"), ("haar", "Haar Cascade")],
        initial="yunet",
    )
    confidence_threshold = forms.FloatField(
        required=False,
        min_value=0.1,
        max_value=0.99,
        initial=cv_config.DEFAULT_UPLOAD_CONFIDENCE_THRESHOLD,
    )
    min_face_size = forms.IntegerField(
        required=False, min_value=8, max_value=400,
        initial=cv_config.DEFAULT_UPLOAD_MIN_FACE_SIZE,
    )
    processing_mode = forms.ChoiceField(
        required=False,
        choices=[
            ("high_accuracy", "High accuracy"),
            ("balanced", "Balanced"),
            ("fast", "Fast"),
        ],
        initial="balanced",
    )
    small_face_mode = forms.BooleanField(required=False)
    box_color = forms.CharField(required=False, max_length=24, initial="sky")
    blur_mode = forms.ChoiceField(
        required=False,
        choices=[("pixelate", "Pixelate"), ("gaussian", "Gaussian Blur")],
        initial="pixelate",
    )
    eyes_enabled = forms.BooleanField(required=False)
    smiles_enabled = forms.BooleanField(required=False)
    landmarks_enabled = forms.BooleanField(required=False)
    privacy_enabled = forms.BooleanField(required=False)
    show_confidence = forms.BooleanField(required=False)
    include_crops = forms.BooleanField(required=False)
    align_crops = forms.BooleanField(required=False)

    def clean_image(self):
        image = self.cleaned_data["image"]
        self.image_metadata = validate_image_upload(image)
        return image


class VideoUploadForm(forms.Form):
    video = forms.FileField()
    model_name = forms.ChoiceField(
        required=False,
        choices=[("yunet", "OpenCV YuNet"), ("haar", "Haar Cascade")],
        initial="yunet",
    )
    confidence_threshold = forms.FloatField(
        required=False,
        min_value=0.2,
        max_value=0.9,
        initial=cv_config.DEFAULT_VIDEO_CONFIDENCE_THRESHOLD,
    )
    min_face_size = forms.IntegerField(
        required=False,
        min_value=8,
        max_value=400,
        initial=cv_config.DEFAULT_VIDEO_MIN_FACE_SIZE,
    )
    processing_mode = forms.ChoiceField(
        required=False,
        choices=[
            ("high_accuracy", "High accuracy"),
            ("balanced", "Balanced"),
            ("fast", "Fast"),
        ],
        initial="balanced",
    )
    small_face_mode = forms.BooleanField(required=False)
    frame_skip = forms.IntegerField(
        required=False, min_value=1, max_value=10, initial=1
    )
    box_color = forms.CharField(required=False, max_length=24, initial="sky")
    blur_mode = forms.ChoiceField(
        required=False,
        choices=[("pixelate", "Pixelate"), ("gaussian", "Gaussian Blur")],
        initial="pixelate",
    )
    eyes_enabled = forms.BooleanField(required=False)
    smiles_enabled = forms.BooleanField(required=False)
    landmarks_enabled = forms.BooleanField(required=False)
    privacy_enabled = forms.BooleanField(required=False)
    show_confidence = forms.BooleanField(required=False)

    def clean_video(self):
        video = self.cleaned_data["video"]
        self.video_format = validate_video_header(video)
        return video
