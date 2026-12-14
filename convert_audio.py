import soundfile as sf
from scipy.signal import resample_poly
import numpy as np

input_file = r"C:\Users\ADMIN\Downloads\recording.m4a"
output_file = "test_audio.wav"

audio, sample_rate = sf.read(input_file)

# Convert stereo to mono
if audio.ndim == 2:
    audio = np.mean(audio, axis=1)

# Convert to 16 kHz
if sample_rate != 16000:
    audio = resample_poly(audio, 16000, sample_rate)

# Save as 16-bit PCM WAV
sf.write(output_file, audio, 16000, subtype="PCM_16")

print("Converted successfully:", output_file)
