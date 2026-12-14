
import numpy as np
import torch
from silero_vad import load_silero_vad


class VADService:
    SAMPLE_RATE = 16000
    CHUNK_SIZE = 512  # Silero requires 512 samples at 16 kHz
    SPEECH_THRESHOLD = 0.5

    def __init__(self):
        torch.set_num_threads(1)

        print("Loading Silero VAD model...")
        self.model = load_silero_vad()
        self.reset()

        print("Silero VAD loaded successfully!")

    def reset(self):
        """Reset model state and any incomplete audio frame."""
        self.model.reset_states()
        self.buffer = np.array([], dtype=np.float32)

    def process_audio(self, audio_samples):
        """
        Accept 16 kHz mono float32 audio.
        Return speech probabilities for each complete 512-sample frame.
        """

        audio_samples = np.asarray(audio_samples, dtype=np.float32)

        self.buffer = np.concatenate((self.buffer, audio_samples))

        results = []

        while len(self.buffer) >= self.CHUNK_SIZE:
            chunk = self.buffer[:self.CHUNK_SIZE]
            self.buffer = self.buffer[self.CHUNK_SIZE:]

            audio_tensor = torch.from_numpy(chunk.copy())

            with torch.inference_mode():
                probability = self.model(
                    audio_tensor,
                    self.SAMPLE_RATE
                ).item()

            results.append({
                "speech_probability": round(probability, 4),
                "is_speech": probability >= self.SPEECH_THRESHOLD
            })

        return results
