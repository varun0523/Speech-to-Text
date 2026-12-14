from django.urls import re_path
from .consumers import (SpeakerTestConsumer,LiveAudioConsumer,)

websocket_urlpatterns = [
    re_path(r"^ws/speaker-test/$",SpeakerTestConsumer.as_asgi()),
    re_path(r"^ws/live-audio/$",LiveAudioConsumer.as_asgi()),
]
