from django.urls import path
from .views import *

urlpatterns=[
    path('speech/',speech_to_text_page),
    path('speechtotext/',speechtotext),
    #path('get/',speech_to_text_page),
    #path('speechtotext/',transcribe_audio),
]