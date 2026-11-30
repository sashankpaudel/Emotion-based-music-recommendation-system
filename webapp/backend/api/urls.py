from django.urls import path

from api import views

urlpatterns = [
    path("health/", views.health, name="health"),
    path("emotion/", views.detect_emotion, name="detect-emotion"),
    path("recommendations/", views.recommendations, name="recommendations"),
]
