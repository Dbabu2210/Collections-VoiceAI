"""Per-call usage and duration accounting, written for later inspection.

Providers are worker-shared, so the call under measurement is carried in a
context variable rather than threaded through every signature. Each call runs in
its own asyncio task, and a task copies the context at creation, so everything a
call spawns records against that call and nothing else.

Nothing here performs network I/O or changes provider behaviour: recording is
in-memory during the call, and one file write happens after it ends. Customer
speech is never stored; only counts, durations, and model identifiers.
"""

import csv
import json
import logging
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from typing import Any, Dict, Iterator, List, Optional, Sequence
from zoneinfo import ZoneInfo

# Reports are read by the operations team in India, so the day and time columns
# are local wall clock. The stored timestamps stay UTC and unambiguous.
REPORT_TIMEZONE = ZoneInfo("Asia/Kolkata")

# Rupees per million tokens for sarvam-105b, from the published price list dated
# August 2026: input, cached input, output. Cached input is the rate the provider
# charges for a prefix it has already seen, at roughly a third of fresh input.
# These are report figures only; nothing here is authoritative for billing.
RUPEES_PER_MILLION_INPUT = 29.28
RUPEES_PER_MILLION_CACHED_INPUT = 10.98
RUPEES_PER_MILLION_OUTPUT = 73.2

# The silence threshold and the peak measurement that applies it live in
# shared/audio.py, with the gate that acts on them.

_LOG = logging.getLogger(__name__)
_CURRENT: ContextVar[Optional["CallUsage"]] = ContextVar("call_usage", default=None)


def current_usage() -> Optional["CallUsage"]:
    """Return the ledger for the call running on this task, or None when untracked."""
    return _CURRENT.get()


@dataclass
class Event:
    """One timed, payload-free occurrence within a call."""

    at: datetime
    offset_seconds: float
    seconds: float
    kind: str
    detail: Dict[str, Any] = field(default_factory=dict)

    def row(self, call_id: str) -> Dict[str, Any]:
        """Return the flat day/time/seconds shape used by the events CSV."""
        local = self.at.astimezone(REPORT_TIMEZONE)
        return {
            "day": local.strftime("%Y-%m-%d"),
            "time": local.strftime("%H:%M:%S"),
            "seconds": round(self.seconds, 3),
            "offset_seconds": round(self.offset_seconds, 3),
            "call_id": call_id,
            "kind": self.kind,
            "detail": json.dumps(self.detail, separators=(",", ":"), sort_keys=True),
        }


@dataclass
class CallUsage:
    """Everything one call spent, in provider units rather than currency.

    Token counts are reported by the provider when it sends them on the final
    streamed chunk; `llm_tokens_measured` says whether that happened. When it did
    not, the character counts are the honest figure and the token columns stay at
    zero rather than carrying an invented estimate.
    """

    call_id: str
    account_id: str = ""
    case_id: str = ""
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    ended_at: Optional[datetime] = None
    duration_seconds: float = 0.0
    status: str = "running"
    disposition: str = ""
    error_code: str = ""
    events: List[Event] = field(default_factory=list)

    turns: int = 0
    turn_seconds: float = 0.0
    interrupted_turns: int = 0

    llm_requests: int = 0
    llm_tool_rounds: int = 0
    llm_prompt_chars: int = 0
    llm_completion_chars: int = 0
    llm_prompt_tokens: int = 0
    llm_cached_prompt_tokens: int = 0
    llm_completion_tokens: int = 0
    llm_total_tokens: int = 0
    llm_tokens_measured: bool = False
    llm_seconds: float = 0.0
    llm_first_delta_seconds: float = 0.0

    asr_stream_sockets: int = 0
    asr_stream_socket_seconds: float = 0.0
    asr_stream_packets: int = 0
    asr_stream_audio_seconds: float = 0.0
    asr_stream_silence_seconds: float = 0.0
    # Captured but never sent, because the gate held it back. Not billed, and the
    # measure of what the gate is worth on this call.
    asr_stream_withheld_seconds: float = 0.0
    asr_rest_requests: int = 0
    asr_rest_audio_seconds: float = 0.0
    asr_rest_seconds: float = 0.0

    tts_sockets: int = 0
    tts_socket_seconds: float = 0.0
    tts_segments: int = 0
    tts_characters: int = 0
    tts_audio_seconds: float = 0.0
    tts_seconds: float = 0.0

    tool_calls: int = 0

    _started: float = field(default_factory=monotonic, repr=False, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, init=False)

    @property
    def elapsed_seconds(self) -> float:
        """Return wall-clock seconds since admission, live or final."""
        return self.duration_seconds or (monotonic() - self._started)

    @property
    def llm_cache_hit_share(self) -> float:
        """Return the fraction of prompt tokens the provider billed as cached."""
        if self.llm_prompt_tokens <= 0:
            return 0.0
        return self.llm_cached_prompt_tokens / self.llm_prompt_tokens

    @property
    def llm_rupees(self) -> float:
        """Return this call's chat spend at the published rates, cache applied."""
        fresh = max(0, self.llm_prompt_tokens - self.llm_cached_prompt_tokens)
        return (
            fresh * RUPEES_PER_MILLION_INPUT
            + self.llm_cached_prompt_tokens * RUPEES_PER_MILLION_CACHED_INPUT
            + self.llm_completion_tokens * RUPEES_PER_MILLION_OUTPUT
        ) / 1_000_000

    @property
    def llm_rupees_uncached(self) -> float:
        """Return what the same tokens would have cost with no prefix reused.

        The comparison the cache is worth is against every prompt token billed at
        the full input rate, which is what an unstable prefix actually produces.
        """
        return (
            self.llm_prompt_tokens * RUPEES_PER_MILLION_INPUT
            + self.llm_completion_tokens * RUPEES_PER_MILLION_OUTPUT
        ) / 1_000_000

    @property
    def asr_speech_seconds(self) -> float:
        """Return streamed audio that actually carried speech."""
        return max(0.0, self.asr_stream_audio_seconds - self.asr_stream_silence_seconds)

    @property
    def asr_silence_share(self) -> float:
        """Return the fraction of streamed realtime audio that was silence."""
        if self.asr_stream_audio_seconds <= 0:
            return 0.0
        return self.asr_stream_silence_seconds / self.asr_stream_audio_seconds

    def record(self, kind: str, seconds: float = 0.0, **detail: Any) -> None:
        """Append one timed event; never raises, so accounting cannot fail a call."""
        with self._lock:
            self.events.append(
                Event(
                    datetime.now(timezone.utc),
                    monotonic() - self._started,
                    seconds,
                    kind,
                    {key: value for key, value in detail.items() if value is not None},
                )
            )

    def llm_request(
        self,
        model: str,
        prompt_chars: int,
        completion_chars: int,
        seconds: float,
        first_delta_seconds: float,
        prompt_tokens: Optional[int] = None,
        completion_tokens: Optional[int] = None,
        total_tokens: Optional[int] = None,
        cached_tokens: Optional[int] = None,
        tool_round: bool = False,
    ) -> None:
        """Record one completion round, including a tool continuation round."""
        with self._lock:
            self.llm_requests += 1
            if tool_round:
                self.llm_tool_rounds += 1
            self.llm_prompt_chars += prompt_chars
            self.llm_completion_chars += completion_chars
            self.llm_seconds += seconds
            if first_delta_seconds and not self.llm_first_delta_seconds:
                self.llm_first_delta_seconds = first_delta_seconds
            if total_tokens is not None:
                self.llm_tokens_measured = True
                self.llm_prompt_tokens += prompt_tokens or 0
                self.llm_cached_prompt_tokens += cached_tokens or 0
                self.llm_completion_tokens += completion_tokens or 0
                self.llm_total_tokens += total_tokens
        self.record(
            "llm.request",
            seconds,
            model=model,
            prompt_chars=prompt_chars,
            completion_chars=completion_chars,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cached_tokens=cached_tokens,
            first_delta_seconds=round(first_delta_seconds, 3) if first_delta_seconds else None,
            tool_round=tool_round or None,
        )

    def asr_packet(self, seconds: float, silent: bool) -> None:
        """Aggregate one streamed capture packet; no event, this runs ~31 times a second."""
        with self._lock:
            self.asr_stream_packets += 1
            self.asr_stream_audio_seconds += seconds
            if silent:
                self.asr_stream_silence_seconds += seconds

    def asr_withheld(self, seconds: float) -> None:
        """Aggregate capture the silence gate kept off the metered stream."""
        with self._lock:
            self.asr_stream_withheld_seconds += seconds

    def asr_socket(self, model: str, seconds: float) -> None:
        """Record one realtime recognition socket and how long it stayed open."""
        with self._lock:
            self.asr_stream_sockets += 1
            self.asr_stream_socket_seconds += seconds
        self.record(
            "asr.socket",
            seconds,
            model=model,
            audio_seconds=round(self.asr_stream_audio_seconds, 2),
            silence_seconds=round(self.asr_stream_silence_seconds, 2),
            packets=self.asr_stream_packets,
        )

    def asr_rest(self, model: str, audio_seconds: float, seconds: float) -> None:
        """Record one request/response transcription and the audio it carried."""
        with self._lock:
            self.asr_rest_requests += 1
            self.asr_rest_audio_seconds += audio_seconds
            self.asr_rest_seconds += seconds
        self.record("asr.rest", seconds, model=model, audio_seconds=round(audio_seconds, 2))

    def tts_segment(
        self,
        model: str,
        characters: int,
        audio_seconds: float,
        seconds: float,
        streaming: bool,
    ) -> None:
        """Record one synthesized segment; characters are the billed unit."""
        with self._lock:
            self.tts_segments += 1
            self.tts_characters += characters
            self.tts_audio_seconds += audio_seconds
            self.tts_seconds += seconds
        self.record(
            "tts.segment",
            seconds,
            model=model,
            characters=characters,
            audio_seconds=round(audio_seconds, 2),
            streaming=streaming or None,
        )

    def tts_socket(self, model: str, language: str, seconds: float) -> None:
        """Record one synthesis socket held for the length of a reply."""
        with self._lock:
            self.tts_sockets += 1
            self.tts_socket_seconds += seconds
        self.record("tts.socket", seconds, model=model, language=language)

    def turn(self, kind: str, seconds: float, **detail: Any) -> None:
        """Record one completed conversational turn, opening included."""
        with self._lock:
            self.turns += 1
            self.turn_seconds += seconds
        self.record("turn." + kind, seconds, **detail)

    def tool(self, name: str, allowed: bool, seconds: float = 0.0) -> None:
        """Record one gated action decision, allowed or refused."""
        with self._lock:
            self.tool_calls += 1
        self.record("tool." + name, seconds, allowed=allowed)

    def finish(
        self, status: str = "completed", disposition: str = "", error_code: str = ""
    ) -> None:
        """Stamp the terminal wall clock and duration exactly once."""
        if self.ended_at is not None:
            return
        self.ended_at = datetime.now(timezone.utc)
        self.duration_seconds = monotonic() - self._started
        self.status = status
        self.disposition = disposition
        self.error_code = error_code

    def summary(self) -> Dict[str, Any]:
        """Return the flat day/time/seconds row this call contributes to a report."""
        start = self.started_at.astimezone(REPORT_TIMEZONE)
        end = (self.ended_at or datetime.now(timezone.utc)).astimezone(REPORT_TIMEZONE)
        return {
            "day": start.strftime("%Y-%m-%d"),
            "weekday": start.strftime("%A"),
            "start_time": start.strftime("%H:%M:%S"),
            "end_time": end.strftime("%H:%M:%S"),
            "seconds": round(self.elapsed_seconds, 2),
            "call_id": self.call_id,
            "case_id": self.case_id,
            "account_id": self.account_id,
            "status": self.status,
            "disposition": self.disposition,
            "error_code": self.error_code,
            "turns": self.turns,
            "interrupted_turns": self.interrupted_turns,
            "turn_seconds": round(self.turn_seconds, 2),
            "llm_requests": self.llm_requests,
            "llm_tool_rounds": self.llm_tool_rounds,
            "llm_prompt_tokens": self.llm_prompt_tokens,
            "llm_cached_prompt_tokens": self.llm_cached_prompt_tokens,
            "llm_cache_hit_pct": round(self.llm_cache_hit_share * 100, 1),
            "llm_completion_tokens": self.llm_completion_tokens,
            "llm_total_tokens": self.llm_total_tokens,
            "llm_tokens_source": "provider" if self.llm_tokens_measured else "not_reported",
            "llm_rupees": round(self.llm_rupees, 4),
            "llm_rupees_without_cache": round(self.llm_rupees_uncached, 4),
            "llm_rupees_saved_by_cache": round(self.llm_rupees_uncached - self.llm_rupees, 4),
            "llm_prompt_chars": self.llm_prompt_chars,
            "llm_completion_chars": self.llm_completion_chars,
            "llm_seconds": round(self.llm_seconds, 2),
            "llm_first_delta_seconds": round(self.llm_first_delta_seconds, 3),
            "asr_stream_audio_seconds": round(self.asr_stream_audio_seconds, 2),
            "asr_stream_speech_seconds": round(self.asr_speech_seconds, 2),
            "asr_stream_silence_seconds": round(self.asr_stream_silence_seconds, 2),
            "asr_stream_silence_pct": round(self.asr_silence_share * 100, 1),
            "asr_stream_withheld_seconds": round(self.asr_stream_withheld_seconds, 2),
            "asr_stream_socket_seconds": round(self.asr_stream_socket_seconds, 2),
            "asr_rest_requests": self.asr_rest_requests,
            "asr_rest_audio_seconds": round(self.asr_rest_audio_seconds, 2),
            "tts_segments": self.tts_segments,
            "tts_characters": self.tts_characters,
            "tts_audio_seconds": round(self.tts_audio_seconds, 2),
            "tts_socket_seconds": round(self.tts_socket_seconds, 2),
            "tool_calls": self.tool_calls,
        }

    def record_json(self) -> Dict[str, Any]:
        """Return the full record: the summary row plus every timed event."""
        return {
            "schema_version": 1,
            "started_at": self.started_at.isoformat(),
            "ended_at": (self.ended_at or datetime.now(timezone.utc)).isoformat(),
            **self.summary(),
            "events": [event.row(self.call_id) for event in self.events],
        }


CALL_COLUMNS: Sequence[str] = tuple(CallUsage("template").summary())
EVENT_COLUMNS: Sequence[str] = (
    "day",
    "time",
    "seconds",
    "offset_seconds",
    "call_id",
    "kind",
    "detail",
)


@contextmanager
def track_call(call_id: str, account_id: str = "", case_id: str = "") -> Iterator[CallUsage]:
    """Make a ledger current for this task and everything it spawns.

    A ledger already open for this same call is adopted rather than replaced. A task
    copies the context when it is created, so a transport whose capture pump starts
    before the call is admitted would otherwise stream audio against no ledger at
    all - which is exactly how a live call recorded zero ASR seconds. Opening the
    ledger around the transport as well puts the pump inside it.
    """
    existing = _CURRENT.get()
    if existing is not None and existing.call_id == call_id:
        yield existing
        return
    usage = CallUsage(call_id, account_id, case_id)
    token = _CURRENT.set(usage)
    try:
        yield usage
    finally:
        _CURRENT.reset(token)


class UsageWriter:
    """Append one finished call to the day's JSONL and the two CSV views.

    One day is one set of files, so a day's cost is a file rather than a query.
    Writes are synchronous and small; callers hand them to a worker thread.
    """

    def __init__(self, directory: Path) -> None:
        """Accept the output directory; create nothing until a call is written."""
        self._directory = Path(directory)
        self._lock = threading.Lock()

    def write(self, usage: CallUsage) -> None:
        """Append the record; log and swallow I/O failure rather than fail a call."""
        try:
            summary = usage.summary()
            day = summary["day"]
            self._directory.mkdir(parents=True, exist_ok=True)
            with self._lock:
                with (self._directory / ("usage-" + day + ".jsonl")).open(
                    "a", encoding="utf-8"
                ) as handle:
                    handle.write(json.dumps(usage.record_json(), sort_keys=True) + "\n")
                self._append(self._directory / ("calls-" + day + ".csv"), CALL_COLUMNS, [summary])
                self._append(
                    self._directory / ("events-" + day + ".csv"),
                    EVENT_COLUMNS,
                    [event.row(usage.call_id) for event in usage.events],
                )
        except OSError as exc:
            _LOG.warning("Usage record not written: %s", type(exc).__name__)

    @staticmethod
    def _append(path: Path, columns: Sequence[str], rows: Sequence[Dict[str, Any]]) -> None:
        if not rows:
            return
        new = not path.exists()
        with path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
            if new:
                writer.writeheader()
            writer.writerows(rows)


def load_records(directory: Path, day: str = "") -> List[Dict[str, Any]]:
    """Read one day's records, or every day found, newest file last."""
    pattern = "usage-" + (day or "*") + ".jsonl"
    records: List[Dict[str, Any]] = []
    for path in sorted(Path(directory).glob(pattern)):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        _LOG.warning("Skipping malformed usage line in %s", path.name)
    return records


def render_report(records: Sequence[Dict[str, Any]]) -> str:
    """Return a fixed-width day/time/seconds table with per-day totals."""
    if not records:
        return "No usage records found."
    header = (
        f"{'day':<10} {'start':<8} {'end':<8} {'secs':>7} {'turns':>5} {'llm':>4} "
        f"{'tokens':>7} {'cache%':>6} {'rupees':>7} {'asr_s':>7} {'sil%':>5} {'tts_ch':>7} "
        f"{'status':<10} call_id"
    )
    lines = [header, "-" * len(header)]
    totals: Dict[str, float] = {}
    for record in sorted(records, key=lambda item: (item["day"], item["start_time"])):
        lines.append(
            f"{record['day']:<10} {record['start_time']:<8} {record['end_time']:<8} "
            f"{record['seconds']:>7.1f} {record['turns']:>5} {record['llm_requests']:>4} "
            f"{record['llm_total_tokens']:>7} {record.get('llm_cache_hit_pct', 0):>6.0f} "
            f"{record.get('llm_rupees', 0):>7.2f} {record['asr_stream_audio_seconds']:>7.1f} "
            f"{record['asr_stream_silence_pct']:>5.0f} {record['tts_characters']:>7} "
            f"{record['status']:<10} {record['call_id'][:12]}"
        )
        for key in (
            "seconds",
            "turns",
            "llm_requests",
            "llm_prompt_tokens",
            "llm_cached_prompt_tokens",
            "llm_total_tokens",
            "llm_rupees",
            "llm_rupees_without_cache",
            "asr_stream_audio_seconds",
            "asr_stream_silence_seconds",
            "asr_stream_withheld_seconds",
            "tts_characters",
            "tts_audio_seconds",
        ):
            # Records written before a column existed simply contribute nothing.
            totals[key] = totals.get(key, 0) + record.get(key, 0)
    silence_pct = 0.0
    if totals.get("asr_stream_audio_seconds"):
        silence_pct = (
            100 * totals["asr_stream_silence_seconds"] / totals["asr_stream_audio_seconds"]
        )
    cache_pct = 0.0
    if totals.get("llm_prompt_tokens"):
        cache_pct = 100 * totals["llm_cached_prompt_tokens"] / totals["llm_prompt_tokens"]
    lines += [
        "-" * len(header),
        f"{len(records)} calls, {totals['seconds'] / 60:.1f} call minutes, "
        f"{int(totals['turns'])} turns",
        f"LLM: {int(totals['llm_requests'])} requests, "
        f"{int(totals['llm_total_tokens'])} tokens reported by the provider",
        f"Prefix cache: {int(totals['llm_cached_prompt_tokens'])} of "
        f"{int(totals['llm_prompt_tokens'])} prompt tokens billed as cached "
        f"({cache_pct:.0f}%)",
        f"Chat spend: Rs {totals['llm_rupees']:.2f}, against Rs "
        f"{totals['llm_rupees_without_cache']:.2f} with no prefix reused "
        f"(saved Rs {totals['llm_rupees_without_cache'] - totals['llm_rupees']:.2f})",
        f"ASR realtime: {totals['asr_stream_audio_seconds']:.0f}s streamed, "
        f"{totals['asr_stream_silence_seconds']:.0f}s of it silence ({silence_pct:.0f}%), "
        f"{totals['asr_stream_withheld_seconds']:.0f}s withheld by the silence gate",
        f"TTS: {int(totals['tts_characters'])} characters, "
        f"{totals['tts_audio_seconds']:.0f}s of audio",
    ]
    return "\n".join(lines)
