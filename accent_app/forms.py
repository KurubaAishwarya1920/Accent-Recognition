from django.contrib.auth.forms import AuthenticationForm, UserCreationForm


class AccentLoginForm(AuthenticationForm):
    """Session login: binds to Django's AuthenticationForm."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        u = self.fields["username"]
        p = self.fields["password"]
        u.widget.attrs.update({"class": "input", "autocomplete": "username"})
        u.widget.attrs.setdefault("autofocus", True)
        p.widget.attrs.update({"class": "input", "autocomplete": "current-password"})


class AccentUserCreationForm(UserCreationForm):
    """Signup: creates User and works with session login() after save."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for name, field in self.fields.items():
            field.widget.attrs.setdefault("class", "input")
            if name == "username":
                field.widget.attrs["autocomplete"] = "username"
                field.widget.attrs.setdefault("autofocus", True)
            elif name in ("password1", "password2"):
                field.widget.attrs["autocomplete"] = "new-password"
        # Keep UI compact; validators still enforce rules
        self.fields["password1"].help_text = None
        self.fields["password2"].help_text = None
