from faster_whisper import WhisperModel


class WhisperService:
    def __init__(self):
        self.model = WhisperModel("base",device="cpu",compute_type="int8")

    def transcribe(self, audio_file):
        segments, info = self.model.transcribe(audio_file)
        text = ""
        for segment in segments:
            text += segment.text
        return {
            "language": info.language,
            "text": text.strip()
        }


whisper_service = WhisperService()


# from faster_whisper import WhisperModel


# class WhisperService:
#     def __init__(self):
#         self.model = WhisperModel( "base",device="cpu",compute_type="int8")

#     def transcribe(self, audio_file, language):
#         segments, info = self.model.transcribe( audio_file, language=language)
#         text = ""
#         for segment in segments:
#             text += segment.text
#         return {
#             "language": language,
#             "text": text.strip()
#         }

# whisper_service = WhisperService()