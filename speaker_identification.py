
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

    speaker_service = SpeakerService()

    print("\nLoading voice samples...")

    doctor_register = load_audio("doctor_register.wav")
    patient_register = load_audio("patient_register.wav")

    doctor_test = load_audio("doctor_test.wav")
    patient_test = load_audio("patient_test.wav")

    print("\nRegistering speakers...")

    speaker_service.register_speaker(
        "doctor",
        doctor_register
    )

    speaker_service.register_speaker(
        "patient",
        patient_register
    )

    print("Doctor registered as Person A")
    print("Patient registered as Person B")

    print("\nTesting doctor voice...")

    doctor_result, doctor_score = (
        speaker_service.identify_speaker(
            doctor_test,
            threshold=0.0
        )
    )

    print("Expected: doctor")
    print("Identified:", doctor_result)
    print("Similarity:", round(doctor_score, 4))

    print("\nTesting patient voice...")

    patient_result, patient_score = (
        speaker_service.identify_speaker(
            patient_test,
            threshold=0.0
        )
    )

    print("Expected: patient")
    print("Identified:", patient_result)
    print("Similarity:", round(patient_score, 4))

    print("\nSPEAKER IDENTIFICATION TEST")
    print("---------------------------")

    print(
        "Doctor test:",
        "PASS" if doctor_result == "doctor" else "CHECK"
    )

    print(
        "Patient test:",
        "PASS" if patient_result == "patient" else "CHECK"
    )

    speaker_service.clear_profiles()

    print("\nTemporary speaker profiles cleared.")
