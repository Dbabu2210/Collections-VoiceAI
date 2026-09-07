"""
Testing the Silero VAD model
"""
import os

import soundfile as sf
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

AUDIO_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mic_test.wav")


def main() -> None:
    model = load_silero_vad()
    audio, sample_rate = sf.read(AUDIO_FILE, dtype="float32")
    timestamps = get_speech_timestamps(torch.from_numpy(audio), model, sampling_rate=sample_rate, return_seconds=True)
    print(timestamps)


if __name__ == "__main__":
    main()
