from rest_framework.decorators import api_view, parser_classes
from rest_framework.parsers import MultiPartParser, FormParser
from rest_framework.response import Response
from django.shortcuts import render
from rest_framework.decorators import api_view
from rest_framework.response import Response
from .services.indicconformer_service import IndicConformerService


# Load model once
model = IndicConformerService()

@api_view(["GET"])
def speech_to_text_page(request):
    return render(request,"speech.html")


@api_view(["POST"])
def speechtotext(request):
    audio_file = request.FILES.get("audio")
    language = request.POST.get("language", "te")
    if not audio_file:
        return Response(
            {
                "success": False,
                "error": "Audio file is required"
            },
            status=400
        )

    if language not in ["te", "hi"]:
        return Response(
            {
                "success": False,
                "error": "Unsupported language"
            },
            status=400
        )

    try:
        text = model.transcribe(audio_file,language)
        return Response({
            "success": True,
            "language": language,
            "text": text
        })

    except Exception as e:
        return Response({
            "success": False,
            "error": str(e)
        }, status=500)









# @api_view(["POST"])
# @parser_classes([MultiPartParser, FormParser])
# def transcribe_audio(request):

#     audio_file = request.FILES.get("audio")

#     if not audio_file:
#         return Response({
#             "status": "error",
#             "message": "Audio file is required"
#         }, status=400)

#     try:
#         result = whisper_service.transcribe(audio_file)

#         return Response({
#             "status": "success",
#             "language": result["language"],
#             "text": result["text"]
#         })

#     except Exception as e:
#         return Response({
#             "status": "error",
#             "message": str(e)
#         }, status=500)





# # @api_view(["POST"])
# # @parser_classes([MultiPartParser, FormParser])
# # def transcribe_audio(request):
# #     audio_file = request.FILES.get("audio")
# #     language = request.POST.get("language")

# #     if not audio_file:
# #         return Response({
# #             "status": "error",
# #             "message": "Audio file is required"
# #         }, status=400)

# #     if language not in ["en", "hi", "te"]:
# #         return Response({
# #             "status": "error",
# #             "message": "Supported languages: en, hi, te"
# #         }, status=400)

# #     try:

# #         result = whisper_service.transcribe(
# #             audio_file,
# #             language
# #         )

# #         return Response({
# #             "status": "success",
# #             "language": result["language"],
# #             "text": result["text"]
# #         })

# #     except Exception as e:

# #         return Response({
# #             "status": "error",
# #             "message": str(e)
# #         }, status=500)