"""Offline checks that a demo call is saved as one shareable WAV, typing sound included."""

import tempfile
import unittest
import wave
from pathlib import Path
from typing import List

import numpy as np

from tools.demo.__main__ import parser
from tools.demo.audio_device import PyAudioDevice, typing_sound
from tools.demo.recorder import CallRecorder


def pcm(*samples: int) -> bytes:
    return np.array(samples, dtype="<i2").tobytes()


def saved_samples(recorder: CallRecorder) -> List[int]:
    """Save through the real writer and read the WAV back, checking its format."""
    with tempfile.TemporaryDirectory() as directory:
        destination = Path(directory) / "audio_files_output" / "CASE123-abc.wav"
        test = unittest.TestCase()
        test.assertEqual(recorder.save(destination), destination)
        test.assertFalse(destination.with_suffix(".wav.tmp").exists())
        with wave.open(str(destination), "rb") as source:
            test.assertEqual(
                (source.getnchannels(), source.getframerate(), source.getsampwidth()),
                (1, 16000, 2),
            )
            return np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").tolist()


class CallRecorderTests(unittest.TestCase):
    def test_both_sides_are_mixed_into_one_mono_16khz_wav(self) -> None:
        recorder = CallRecorder()
        recorder.capture(pcm(100, -200, 30000), pcm(5, 7, 30000))
        recorder.capture(pcm(-30000, 0), pcm(-30000, 9))
        # A loud overlap clips rather than wrapping round into a click.
        self.assertEqual(saved_samples(recorder), [105, -193, 32767, -32768, 9])
        self.assertAlmostEqual(recorder.seconds, 5 / 16000)

    def test_nothing_captured_saves_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "never.wav"
            self.assertIsNone(CallRecorder().save(destination))
            self.assertFalse(destination.exists())


class DeviceTapTests(unittest.TestCase):
    def test_the_callback_records_the_microphone_and_exactly_what_the_speaker_got(self) -> None:
        recorder = CallRecorder()
        device = PyAudioDevice(recorder=recorder)
        speech = pcm(1, 2, 3, 4)
        self.assertTrue(device._playback.write(speech, device._playback.generation))
        played, _ = device._callback(pcm(9, 8, 7, 6), 4, {}, 0)
        self.assertEqual(played, speech)
        self.assertEqual(saved_samples(recorder), [10, 10, 10, 10])

    def test_a_barge_in_silences_the_agent_side_without_losing_step(self) -> None:
        recorder = CallRecorder()
        device = PyAudioDevice(recorder=recorder)
        device._playback.write(pcm(5, 5, 5, 5, 5, 5, 5, 5), device._playback.generation)
        device._callback(pcm(1, 1, 1, 1), 4, {}, 0)
        # The caller cuts in: the rest of the queued speech is dropped, and the next
        # frame on the agent side is silence of the same length, so the sides stay aligned.
        device.interrupt()
        device._callback(pcm(2, 2, 2, 2), 4, {}, 0)
        self.assertEqual(saved_samples(recorder), [6, 6, 6, 6, 2, 2, 2, 2])

    def test_the_typing_sound_under_a_pause_is_in_the_recording(self) -> None:
        recorder = CallRecorder()
        device = PyAudioDevice(recorder=recorder)
        device.load_bed(typing_sound(), 0.3)
        self.assertTrue(device.start_bed())
        # A silent microphone and nothing queued: whatever the file holds is the typing.
        for _ in range(4):
            device._callback(bytes(8000), 4000, {}, 0)
        self.assertGreater(np.count_nonzero(saved_samples(recorder)), 0)

    def test_without_a_recorder_the_callback_still_plays(self) -> None:
        device = PyAudioDevice()
        speech = pcm(1, 2)
        device._playback.write(speech, device._playback.generation)
        self.assertEqual(device._callback(pcm(0, 0), 2, {}, 0)[0], speech)


class RecordingFlagTests(unittest.TestCase):
    def test_calls_are_recorded_by_default_into_audio_files_output(self) -> None:
        args = parser().parse_args([])
        self.assertEqual(args.recording_dir, Path("output/audio_files_output"))
        self.assertFalse(args.no_recording)
        self.assertTrue(parser().parse_args(["--no-recording"]).no_recording)
