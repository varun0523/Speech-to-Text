
import wave
import numpy as np

from app.services.vad_service import VADService


AUDIO_FILE = "test_audio.wav"


def load_audio(file_path):
    with wave.open(file_path, "rb") as wav:
        channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        sample_width = wav.getsampwidth()
        frames = wav.readframes(wav.getnframes())

    if channels != 1:
        raise ValueError("Please provide a mono WAV file.")

    if sample_width != 2:
        raise ValueError("Please provide a 16-bit PCM WAV file.")

    if sample_rate != 16000:
        raise ValueError("Audio must be recorded at 16000 Hz.")

    audio = np.frombuffer(frames, dtype=np.int16)
    audio = audio.astype(np.float32) / 32768.0

    return audio


if __name__ == "__main__":
    vad = VADService()

    audio = load_audio(AUDIO_FILE)

    results = vad.process_audio(audio)

    speech_frames = sum(1 for r in results if r["is_speech"])
    total_frames = len(results)

    print("\nVAD TEST RESULTS")
    print("-------------------------")
    print("Total frames:", total_frames)
    print("Speech frames:", speech_frames)
    print("Non-speech frames:", total_frames - speech_frames)

    print("\nFrame probabilities:")

    for index, result in enumerate(results):
        print(
            f"Frame {index + 1}: "
            f"Probability={result['speech_probability']}, "
            f"Speech={result['is_speech']}"
        )
