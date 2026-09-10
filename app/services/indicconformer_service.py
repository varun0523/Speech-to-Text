import io
import av
import torch
import numpy as np
import soundfile as sf
from transformers import AutoModel


class IndicConformerService:
    MODEL_NAME = "ai4bharat/indic-conformer-600m-multilingual"
    def __init__(self):
        print("Loading IndicConformer...")
        self.model = AutoModel.from_pretrained(self.MODEL_NAME,trust_remote_code=True)
        self.model.eval()
        print("IndicConformer loaded successfully!")

    def convert_to_16khz_mono(self, audio_file):
        # Read uploaded file into memory
        audio_bytes = audio_file.read()
        # Open WebM/other browser audio using PyAV
        container = av.open(io.BytesIO(audio_bytes))
        stream = container.streams.audio[0]
        # Resample to:
        # 16,000 Hz
        # mono
        # float32
        resampler = av.audio.resampler.AudioResampler(format="fltp",layout="mono",rate=16000)
        frames = []
        for frame in container.decode(stream):
            resampled_frames = resampler.resample(frame)
            if not isinstance(resampled_frames, list):
                resampled_frames = [resampled_frames]

            for resampled_frame in resampled_frames:
                array = resampled_frame.to_ndarray()
                frames.append(array)
        container.close()

        if not frames:
            raise ValueError("No audio data found")

        # Combine audio frames
        audio = np.concatenate(frames, axis=1)
        # Remove channel dimension
        audio = audio.reshape(-1)
        return torch.tensor(audio,dtype=torch.float32)

    def transcribe(self, audio_file, language):
        wav = self.convert_to_16khz_mono(audio_file)
        # IndicConformer expects [batch, samples]
        wav = wav.unsqueeze(0)
        with torch.inference_mode():
            transcription = self.model(wav,language,"ctc")
        return transcription









# import torch
# import soundfile as sf
# from transformers import AutoModel


# class IndicConformerService:
#     MODEL_NAME = "ai4bharat/indic-conformer-600m-multilingual"

#     def __init__(self):
#         print("Loading IndicConformer...")
#         self.model = AutoModel.from_pretrained(self.MODEL_NAME,trust_remote_code=True)
#         self.model.eval()
#         print("IndicConformer loaded successfully!")
#     def transcribe(self, audio_file, language):
#         # Read uploaded audio
#         audio, sample_rate = sf.read(audio_file)
#         # Convert to PyTorch tensor
#         wav = torch.tensor(audio, dtype=torch.float32)
#         # Convert stereo → mono
#         if wav.ndim > 1:
#             wav = wav.mean(dim=1)
#         # Add channel dimension
#         wav = wav.unsqueeze(0)
#         # IndicConformer expects 16 kHz
#         if sample_rate != 16000:
#             raise ValueError(f"Expected 16000 Hz audio, received {sample_rate} Hz")
#         # Run model
#         with torch.no_grad():
#             transcription = self.model(wav,language,"ctc")
#         return transcription