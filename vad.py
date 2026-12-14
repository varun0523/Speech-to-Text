
import torch
from silero_vad import load_silero_vad

torch.set_num_threads(1)

print("Loading Silero VAD...")

vad_model = load_silero_vad()

print("Silero VAD loaded successfully!")

# Silero VAD expects 512 samples at 16 kHz
sample_rate = 16000
chunk_size = 512

# Test 1 second of silence
audio = torch.zeros(sample_rate, dtype=torch.float32)

print("\nTesting audio in 512-sample chunks...")

probabilities = []

with torch.inference_mode():

    for start in range(0, len(audio), chunk_size):

        chunk = audio[start:start + chunk_size]

        if len(chunk) != chunk_size:
            continue

        probability = vad_model(chunk, sample_rate)

        probabilities.append(probability.item())

print("Chunks processed:", len(probabilities))
print("Speech probabilities:", probabilities)

print("\nSilero VAD test completed successfully!")
