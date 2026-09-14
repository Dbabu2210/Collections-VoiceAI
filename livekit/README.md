# LiveKit comparison harness

Runs the **same** per-language collections prompts (`voice_agent/personas/prompts_new.py`)
through LiveKit's session loop with Sarvam STT/LLM/TTS, so the framework's turn-taking and
latency can be compared against the hand-rolled orchestrator in `tools/demo`.

This is not a second product. `agent.py` imports the prompt, the workbook reader, and
`ActionGate` — and nothing from the orchestrator or the promise policy.

## What does and does not carry over

The per-turn gates in `personas/service.py` — the crisis latch, the collection pauses,
the two-step promise confirmation, the days-overdue disclosure — do **not** run here,
because nothing in this harness classifies the turns that would set them. Nothing it
says may be treated as a recorded commitment.

Actions are the exception. The six functions are exposed to the model with
`@function_tool` and every one of them routes through the same `ActionGate` as the main
demo, so the outcomes are identical:

| Request | Result |
| --- | --- |
| `send_payment_link`, `check_payment`, `schedule_callback` | Allowed while collection is not paused |
| `escalate_to_human` | Always allowed, including during a crisis latch |
| `mark_dispute` | Allowed, and pauses collection for the rest of the session |
| `create_promise_to_pay` | **Always refused** — `promises.py` owns commitments |

Every decision is logged when the session ends. `--case-id` records the business case on
the session the gate is bound to.

## Directory-name warning

This directory is named `livekit`, which is also the installed SDK's package name.
With the repository root on `sys.path` it becomes a namespace package that shadows
the real SDK.

- **Do** run it from inside this directory: `cd livekit && python agent.py console`
- **Do not** run `python -m livekit.agent` or `python livekit/agent.py` from the root

`agent.py` fails fast with an explanation if the shadowing happens.

## Setup

Use a separate virtualenv: `livekit-agents` pulls a large dependency tree that the
`voice_agent` runtime does not need, and it must not enter the root
`requirements.txt` or `pyproject.toml`.

```bash
python3 -m venv livekit/.venv
livekit/.venv/bin/python -m pip install -r livekit/requirements.txt
livekit/.venv/bin/python -m pip install --no-deps -e .   # for voice_agent.personas
cp livekit/.env.example livekit/.env                     # then fill in SARVAM_API_KEY
```

## Run

Both consume Sarvam API credits.

```bash
cd livekit
.venv/bin/python agent.py --language ta-IN console   # local terminal, no LiveKit Cloud
.venv/bin/python agent.py --language en-IN console
.venv/bin/python agent.py dev                        # joins a LiveKit room; needs LIVEKIT_*
```

`--language` sets the opening line, the TTS voice language, and the prompt the agent
starts on. Recognition runs with `language="auto"` and `mode="codemix"`, so the caller
can answer in Tamil or English — or mix them — and the reply follows: on a switch the
harness moves both the voice and the instructions to that language's prompt.

## Configuration notes

Taken from Sarvam's LiveKit production guidance:

- `vad=None` with `turn_detection="stt"`. Sarvam endpoints server-side; running Silero
  as well double-triggers speech onset.
- `stream_type="fast"` (500 ms chunks) is the single biggest latency lever — the
  `balanced` default costs a 500 ms floor.
- `vad_min_silence_ms=300` and `min_endpointing_delay=0.25` **add**, they do not
  overlap. Budget both together before lowering either.
- `output_audio_codec="linear16"` skips the MP3 decode hop; `min_buffer_size=30`
  (default 50) starts audio sooner.
- For telephony instead of WebRTC: `sample_rate=8000`, `vad_min_silence_ms=500`,
  `vad_sot_threshold=0.7`, TTS `output_audio_codec="mulaw"`.

Added to match `tools/demo`, not from Sarvam's guidance:

- `user_away_timeout` is `IDLE_PROMPT_SECONDS` (5 s). When LiveKit marks the caller away,
  the agent speaks the same bilingual check-ins as the main demo, then its no-answer
  close, and shuts the session down. The follow-ups are timed by the harness, because
  LiveKit only re-arms its away timer once the caller is listening again.
- `BackgroundAudioPlayer` plays LiveKit's built-in keyboard typing whenever the agent is
  thinking, tool calls included, with no delay threshold. LiveKit plays background audio
  only into a room: in `console` mode it logs a warning and plays nothing, so the typing
  is heard with `dev`.

## What to compare

Sarvam's published targets, measured from `ChatMessage.metrics`:

| Metric | Target |
|---|---|
| `e2e_latency` p50 | under 900 ms |
| `e2e_latency` p95 | under 1.8 s |
| `tts_node_ttfb` p95 | under 350 ms |

Against `tools/demo`, the differences worth watching are barge-in responsiveness,
time-to-first-audio on the opening, and how each handles a mid-call Tamil/English
switch. Note that `tools/demo` also runs a per-turn assessment call and the deterministic
promise policy, which this harness does not — it is not a like-for-like latency race.
