"""
Test for the mic
using pyaudio

Records a few seconds of audio and saves it to a WAV file so the capture
path (device, sample rate, levels) can be verified before wiring it into
VAD/ASR. Sample rate matches the ASR model's expected input.
"""
import wave

import pyaudio

SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK = 1024
RECORD_SECONDS = 5
OUTPUT_WAV = "mic_test.wav"


def list_input_devices(pa: pyaudio.PyAudio) -> None:
    print("Input devices:")
    for i in range(pa.get_device_count()):
        info = pa.get_device_info_by_index(i)
        if info["maxInputChannels"] > 0:
            print(f"  [{i}] {info['name']}")


def record() -> None:
    pa = pyaudio.PyAudio()
    list_input_devices(pa)

    stream = pa.open(
        format=pyaudio.paInt16,
        channels=CHANNELS,
        rate=SAMPLE_RATE,
        input=True,
        frames_per_buffer=CHUNK,
    )

    print(f"\nRecording {RECORD_SECONDS}s at {SAMPLE_RATE}Hz... speak into the mic.")
    frames = []
    for _ in range(int(SAMPLE_RATE / CHUNK * RECORD_SECONDS)):
        data = stream.read(CHUNK, exception_on_overflow=False)
        frames.append(data)
        level = max(abs(int.from_bytes(data[i:i + 2], "little", signed=True)) for i in range(0, len(data), 2))
        bar = "#" * int(level / 1000)
        print(f"\r{bar:<40}", end="", flush=True)

    print("\nDone recording.")
    stream.stop_stream()
    stream.close()
    pa.terminate()

    with wave.open(OUTPUT_WAV, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(pa.get_sample_size(pyaudio.paInt16))
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(b"".join(frames))

    print(f"Saved to {OUTPUT_WAV}")


if __name__ == "__main__":
    record()
