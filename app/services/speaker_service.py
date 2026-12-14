
import numpy as np
import torch
import torch.nn.functional as F
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy


class SpeakerService:

    SAMPLE_RATE = 16000
    MIN_AUDIO_SECONDS = 2.0

    def __init__(self):
        torch.set_num_threads(1)

        print("Loading ECAPA-TDNN speaker model...")

        self.model = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="pretrained_models/spkrec-ecapa-voxceleb",
            run_opts={"device": "cpu"},
            local_strategy=LocalStrategy.COPY
        )

        self.model.eval()

        # Temporary profiles for one consultation session.
        self.speaker_profiles = {}

        print("Speaker model loaded successfully!")

    def extract_embedding(self, audio_samples):
        """
        Input:
            Mono float32 audio at 16 kHz.

        Output:
            Normalized speaker embedding.
        """

        audio = np.asarray(audio_samples, dtype=np.float32)

        if audio.ndim != 1:
            raise ValueError("Audio must be mono.")

        if len(audio) < self.SAMPLE_RATE * self.MIN_AUDIO_SECONDS:
            raise ValueError("At least 2 seconds of speech is required.")

        if not np.all(np.isfinite(audio)):
            raise ValueError("Audio contains invalid values.")

        waveform = torch.from_numpy(audio.copy()).unsqueeze(0)

        with torch.inference_mode():
            embedding = self.model.encode_batch(waveform)

        embedding = embedding.squeeze()

        embedding = F.normalize(embedding, p=2, dim=0)

        return embedding.cpu()

    def register_speaker(self, role, audio_samples):
        """
        Register doctor or patient temporarily.
        """

        if role not in ("doctor", "patient"):
            raise ValueError("Role must be doctor or patient.")

        embedding = self.extract_embedding(audio_samples)

        self.speaker_profiles[role] = embedding

        return {
            "role": role,
            "registered": True
        }

    def identify_speaker(self, audio_samples, threshold=0.60):
        """
        Compare incoming speech with temporary profiles.

        Threshold is provisional and must be calibrated
        using real doctor/patient recordings.
        """

        if not self.speaker_profiles:
            return "unknown", 0.0

        current_embedding = self.extract_embedding(audio_samples)

        scores = {}

        for role, registered_embedding in self.speaker_profiles.items():

            similarity = F.cosine_similarity(
                current_embedding.unsqueeze(0),
                registered_embedding.unsqueeze(0)
            ).item()

            scores[role] = similarity

        best_role = max(scores, key=scores.get)
        best_score = scores[best_role]

        if best_score < threshold:
            return "unknown", best_score

        return best_role, best_score

    def clear_profiles(self):
        """Clear temporary speaker profiles."""

        self.speaker_profiles.clear()
