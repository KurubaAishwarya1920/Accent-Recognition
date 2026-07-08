from django.contrib.auth.views import LogoutView
from django.urls import path

from . import views
from . import api_views
from .views import AccentLoginView

urlpatterns = [
    path("", views.home, name="home"),
    path("login/", AccentLoginView.as_view(), name="login"),
    path("register/", views.register_view, name="register"),
    path("logout/", LogoutView.as_view(), name="logout"),
    path("dashboard/", views.dashboard, name="dashboard"),
    path("upload/", views.upload_audio, name="upload_audio"),
    path("predict_accent/", views.predict_accent, name="predict_accent"),
    path("api/predict_accent/", views.predict_accent_api, name="predict_accent_api"),
    
    # REST API endpoints
    path("api/upload_audio/", api_views.upload_audio, name="api_upload_audio"),
    path("api/predict/", api_views.predict_accent, name="api_predict"),
    path(
        "api/accent/predict/",
        api_views.accent_predict_realtime,
        name="api_accent_predict_realtime",
    ),
    path("api/results/<str:file_id>/", api_views.get_results, name="api_get_results"),
    path("api/files/<str:file_id>/", api_views.delete_file, name="api_delete_file"),
]
