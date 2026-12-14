
import soundfile as sf
import numpy as np
from scipy.signal import resample_poly

from app.services.speaker_service import SpeakerService


def load_audio(path):
    audio, sample_rate = sf.read(path)

    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    if sample_rate != 16000:
        audio = resample_poly(
            audio,
            16000,
            sample_rate
        )

    return np.asarray(audio, dtype=np.float32)


if __name__ == "__main__":

    print("Starting speaker service test...")

    speaker_service = SpeakerService()

    audio = load_audio("test_audio.wav")

    embedding = speaker_service.extract_embedding(audio)

    print("\nSPEAKER MODEL TEST")
    print("-------------------------")
    print("Embedding shape:", embedding.shape)
    print("Embedding size:", embedding.numel())
    print("Model device:", embedding.device)

    print("\nSpeaker embedding generated successfully!")
