"""Tamil-first microphone demo. External calls require interactive consent."""

import argparse
import asyncio
import logging
import re
from dataclasses import replace
from pathlib import Path
from typing import Optional
from uuid import uuid4

from tools.demo.audio_device import typing_sound
from tools.demo.evidence import load_axis_samples
from tools.demo.realtime_transport import RealtimeMicrophoneTransport
from tools.demo.recorder import CallRecorder
from tools.demo.transport import MicrophoneTransport
from voice_agent.config import Settings
from voice_agent.personas.evidence import LocalEvidenceStore
from voice_agent.personas.models import AccountEvidence
from voice_agent.personas.spoken import OPENINGS, opening_line
from voice_agent.runtime import AgentRuntime
from voice_agent.shared.models import CallRequest, Role
from voice_agent.shared.ports import CallTransport
from voice_agent.shared.usage import track_call
from voice_agent.storage.serialization import encode_outcome
from voice_agent.transports.vad import VadSettings


def parser() -> argparse.ArgumentParser:
    """Return local demo options without loading credentials or opening devices."""
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--evidence-file", type=Path, default=Path("sample_data/Axis Cards  AL  PL.xlsx")
    )
    result.add_argument("--sample-rows", type=int, default=3, help="Rows per worksheet, maximum 10")
    result.add_argument(
        "--account-id", default="axis-cards-row-2", help="Masked sample ID from --list-samples"
    )
    result.add_argument(
        "--list-samples",
        action="store_true",
        help="Read and show masked local sample metadata only",
    )
    result.add_argument(
        "--list-devices", action="store_true", help="List audio devices without opening a stream"
    )
    result.add_argument(
        "--language",
        choices=sorted(OPENINGS),
        default="ta-IN",
        help="Opening language, and the prompt the call starts on (ta-IN Tamil, en-IN "
        "English). Both then follow the language the caller actually speaks.",
    )
    result.add_argument("--persona", default="empathetic_collector")
    result.add_argument(
        "--case-id",
        default="",
        help="Business case this run belongs to. Recorded on the session and the outcome "
        "and used to name the output file; each run still gets its own unique call ID.",
    )
    result.add_argument("--input-device", type=int)
    result.add_argument("--output-device", type=int)
    result.add_argument(
        "--silence-ms", type=int, default=704, help="Pause needed to complete a caller utterance"
    )
    result.add_argument(
        "--echo-guard-ms",
        type=int,
        default=250,
        help="Ignore the microphone for this long after agent audio reaches the speaker. "
        "Prevents the agent hearing itself on an open speaker; 0 restores full-duplex "
        "barge-in and requires a headset or an echo-cancelling input device.",
    )
    result.add_argument(
        "--typing-volume",
        type=float,
        default=0.3,
        help="Volume, 0 to 1, of the keyboard typing heard while the agent works out a slow "
        "reply, runs an action, or notes a promise down",
    )
    result.add_argument(
        "--no-typing-sound",
        action="store_true",
        help="Leave those pauses silent instead of playing the typing sound",
    )
    result.add_argument(
        "--asr",
        choices=("realtime", "rest"),
        help="Override ASR_TRANSPORT: realtime streams to Sarvam's VAD, rest uses local Silero",
    )
    result.add_argument(
        "--show-transcripts",
        action="store_true",
        help="Print live partial and final recognition locally (realtime ASR only)",
    )
    result.add_argument(
        "--durable", action="store_true", help="Use Redis/PostgreSQL instead of memory"
    )
    result.add_argument(
        "--output-dir", type=Path, default=Path("output/demo"), help="Local outcome JSON location"
    )
    result.add_argument(
        "--recording-dir",
        type=Path,
        default=Path("output/audio_files_output"),
        help="Where the whole conversation is saved as a mono 16 kHz WAV, named like the "
        "outcome JSON, to share with reviewers",
    )
    result.add_argument(
        "--no-recording", action="store_true", help="Do not save the conversation's audio"
    )
    return result


def _slug(value: str) -> str:
    """Return a filename-safe form of a case ID; the full value stays in the record."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-")[:64] or "case"


def load_evidence(args: argparse.Namespace) -> LocalEvidenceStore:
    """Read the selected local JSON records or a few masked Axis XLSX rows."""
    if args.evidence_file.suffix.lower() == ".json":
        return LocalEvidenceStore.from_file(args.evidence_file)
    return load_axis_samples(args.evidence_file, args.sample_rows)


def selected(evidence: LocalEvidenceStore, account_id: str) -> AccountEvidence:
    """Return the record the demo was asked for; `main` has already validated the ID."""
    return next(record for record in evidence.records() if record.account_id == account_id)


async def run(args: argparse.Namespace, settings: Settings, evidence: LocalEvidenceStore) -> None:
    """Run the approved microphone session; save its result locally and optionally in PostgreSQL."""
    transport: Optional[CallTransport] = None
    request = CallRequest(
        uuid4().hex,
        args.account_id,
        "You are an empathetic AI assistant in a local collections demonstration. "
        "Use the supplied evidence and handling policy. This is not a live bank service. "
        "Never imply access to a payment gateway or an actual transfer capability."
        "Nudge the user for a payment promise, but do not pressure or threaten. ",
        language=args.language,
        # Built from this customer's own record: their name, the bank, the product and
        # the last four digits, in the order TRAI expects them to be disclosed.
        opening=opening_line(
            selected(evidence, args.account_id), args.language, settings.agent_name
        ),
        persona=args.persona,
        case_id=args.case_id,
    )
    # The case prefix groups repeated attempts on one case in a directory listing; the
    # call ID keeps each attempt's files distinct. The outcome JSON and the recording
    # share the name, so each WAV can be matched to its transcript.
    name = (_slug(request.case_id) + "-" if request.case_id else "") + request.call_id
    recorder = None if args.no_recording else CallRecorder()
    try:
        runtime = AgentRuntime(settings, ephemeral=not args.durable, evidence=evidence)
        # Opened here rather than inside the manager because the microphone transport
        # starts streaming to Sarvam before the call is admitted, and a pump started
        # outside the ledger records nothing into it. The manager adopts this one.
        with track_call(request.call_id, request.account_id, request.case_id):
            async with runtime as manager:
                recognizer = runtime.streaming_recognizer
                echo_guard_seconds = args.echo_guard_ms / 1000
                typing = None if args.no_typing_sound else typing_sound()
                if recognizer is not None:
                    transport = await RealtimeMicrophoneTransport.open(
                        recognizer,
                        args.input_device,
                        args.output_device,
                        show_transcripts=args.show_transcripts,
                        echo_guard_seconds=echo_guard_seconds,
                        barge_in_on_partial=settings.barge_in_on_partial,
                        barge_in_min_partial_chars=settings.barge_in_min_partial_chars,
                        typing=typing,
                        typing_volume=args.typing_volume,
                        recorder=recorder,
                    )
                else:
                    transport = await MicrophoneTransport.open(
                        args.input_device,
                        args.output_device,
                        VadSettings(silence_ms=args.silence_ms),
                        echo_guard_seconds=echo_guard_seconds,
                        typing=typing,
                        typing_volume=args.typing_volume,
                        recorder=recorder,
                    )
                print(
                    "Preparing the greeting; microphone is active. "
                    + (
                        "The microphone is ignored while the agent speaks, so wait for a "
                        "pause before replying. For barge-in during agent speech, route "
                        "capture and playback through an echo-cancelled device and pass "
                        "--echo-guard-ms 0 (see docs/echo-cancellation.md)."
                        if args.echo_guard_ms
                        else "Barge-in is live: your speech cancels the agent on the first "
                        "recognised word. The input MUST be echo-cancelled - route both the "
                        "microphone and the speaker through module-echo-cancel (see "
                        "docs/echo-cancellation.md) - or the agent will interrupt itself."
                    )
                    + " Ctrl-C ends the demo.",
                    flush=True,
                )
                try:
                    outcome = await manager.run(request, transport)
                except asyncio.CancelledError:
                    committed = await manager.get_outcome(request.call_id)
                    if committed is None:
                        raise
                    outcome = committed
        args.output_dir.mkdir(parents=True, exist_ok=True)
        destination = args.output_dir / (name + ".json")
        temporary = destination.with_suffix(".json.tmp")
        temporary.write_text(encode_outcome(outcome), encoding="utf-8")
        temporary.replace(destination)
        print(
            "Outcome:",
            outcome.disposition,
            "| Language:",
            outcome.final_language,
            "| Interruptions:",
            outcome.interrupted_turns,
            *(("| Case:", outcome.case_id) if outcome.case_id else ()),
        )
        for action in outcome.tool_calls:
            print("Action:", action.tool, "allowed" if action.allowed else "refused")
        if outcome.promise_to_pay:
            print(
                "Confirmed promise:",
                outcome.promise_to_pay.amount,
                "INR by",
                outcome.promise_to_pay.due_date,
            )
        if outcome.callback_at:
            print("Callback booked:", outcome.callback_at.strftime("%A %d %B %Y, %H:%M IST"))
        print("Local outcome:", destination)
        if not any(message.role is Role.ASSISTANT for message in outcome.messages):
            print(
                "No complete agent speech segment was delivered. Check the stage logs for "
                "TTS readiness, playback, and VAD cancellations. Partial playback is possible."
            )
        if outcome.error_code and outcome.error_code != "cancelled":
            raise SystemExit("Call failed: " + outcome.error_code)
    finally:
        try:
            if transport is not None:
                await transport.close()
        finally:
            # After close, so the audio callback has stopped. A call that failed or was
            # stopped with Ctrl-C is saved too: those are the ones most worth hearing.
            if recorder is not None:
                _save_recording(recorder, args.recording_dir / (name + ".wav"))


def _save_recording(recorder: CallRecorder, destination: Path) -> None:
    """Save the call's audio and say where; a failed write never hides the call's own error."""
    try:
        saved = recorder.save(destination)
    except OSError as exc:
        print("Recording not saved:", exc, flush=True)
        return
    if saved is not None:
        print("Recording:", saved, "(%d:%02d)" % divmod(round(recorder.seconds), 60), flush=True)


def main() -> None:
    """Inspect local setup, ask consent, then start the approved demo on one asyncio loop."""
    args = parser().parse_args()
    if args.list_devices:
        from tools.demo.audio_device import list_devices

        list_devices()
        return
    evidence = load_evidence(args)
    if args.list_samples:
        for record in evidence.records():
            print(
                record.account_id,
                "|",
                record.customer.name if record.customer else "name unknown",
                "| last four:",
                record.last_four or "unknown",
                "| DPD:",
                record.dpd,
                "| payment evidence:",
                record.payment_status.value,
            )
        return
    if args.account_id not in {record.account_id for record in evidence.records()}:
        raise SystemExit("Unknown sample ID; use --list-samples to select an account")
    if args.echo_guard_ms < 0:
        raise SystemExit("--echo-guard-ms must be zero or positive")
    if not 0 <= args.typing_volume <= 1:
        raise SystemExit("--typing-volume must be between 0 and 1")
    settings = Settings.from_env()
    if args.asr:
        settings = replace(settings, asr_transport=args.asr)
    if not settings.sarvam_api_key:
        raise SystemExit("Export SARVAM_API_KEY before starting the demo")
    if settings.output_sample_rate != 16000:
        raise SystemExit("Set OUTPUT_SAMPLE_RATE=16000 for the microphone demo")
    print(
        "This demo opens your microphone and sends audio, transcripts, and selected "
        "account evidence - including the customer's name, so the call can greet them - "
        "to Sarvam for recognition, turn assessment, replies, and speech. "
        "It uses API credits. Local evidence is a historical snapshot, not a live payment check."
    )
    if not args.no_recording:
        print(
            "The whole conversation is recorded to a WAV under "
            + str(args.recording_dir)
            + ", including the customer's name and amounts as the agent says them. "
            "Mind who you share it with."
        )
    if args.durable:
        print("It will also connect to configured Redis/PostgreSQL and store the call outcome.")
    try:
        approved = input("Start this session and allow these API calls? Type yes: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return
    if approved != "yes":
        print("Cancelled. No microphone or external API session was started.")
        return
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        asyncio.run(run(args, settings, evidence))
    except KeyboardInterrupt:
        print("Demo stopped.")


if __name__ == "__main__":
    main()
