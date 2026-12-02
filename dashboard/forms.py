from django import forms
from django.core.exceptions import ValidationError


class SessionChoiceField(forms.ModelChoiceField):
    def label_from_instance(self, session):
        return (
            f"{session.started_at:%b %d, %Y %H:%M} · "
            f"{session.get_status_display()} · "
            f"{session.total_face_detections} faces"
        )


class SessionComparisonForm(forms.Form):
    first_session = SessionChoiceField(
        queryset=None,
        required=False,
        label="First session",
        empty_label="Choose a session",
    )
    second_session = SessionChoiceField(
        queryset=None,
        required=False,
        label="Second session",
        empty_label="Choose a session",
    )

    def __init__(
        self,
        *args,
        session_queryset,
        require_comparison=False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.require_comparison = require_comparison
        for field in self.fields.values():
            field.queryset = session_queryset
            field.widget.attrs["class"] = "form-select"

    def clean(self):
        cleaned_data = super().clean()
        first = cleaned_data.get("first_session")
        second = cleaned_data.get("second_session")

        if self.require_comparison and not first and not second:
            raise ValidationError("Choose two sessions to compare.")
        if bool(first) != bool(second):
            raise ValidationError("Choose two sessions to compare.")
        if first and second and first.pk == second.pk:
            raise ValidationError("Choose two different sessions to compare.")
        return cleaned_data
