# Tamil-first microphone demo

The agent speaks first, listens through PyAudio, detects response language with
Sarvam, and switches its handling style according to the conversation. `--language`
picks the opening and the prompt the call starts on:

```bash
.venv/bin/python -m tools.demo --language ta-IN --account-id axis-loans-row-2   # Tamil (default)
.venv/bin/python -m tools.demo --language en-IN --account-id axis-loans-row-2   # English
```

Each language has its own prompt in `voice_agent/personas/prompts_new.py`, and the
prompt follows the caller rather than the flag: a call opened in Tamil moves to the
English prompt once the caller settles into English, and back again. Explicit language
requests work through the same turn policy.

## Install

Python 3.11+ and a working PortAudio input/output device are required. On Debian or
Ubuntu, PyAudio builds may need `portaudio19-dev` and `python3-dev` from the system
package manager. This demo has no acoustic echo cancellation, so on an open speaker it
ignores the microphone for `--echo-guard-ms` (250 ms by default) after playback. Use a
headset with `--echo-guard-ms 0` to interrupt the agent while it is speaking.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pip install --no-deps -e .
```

For runtime-only installations use `requirements.txt` instead of `requirements-dev.txt`.
An equivalent editable install is `pip install -e '.[demo,dev]'`. The active stack
does not need Transformers, Kokoro, CUDA inference libraries, or local ASR/LLM/TTS
weights. Torch remains a dependency of local Silero VAD and can run on CPU.

The Sarvam adapters use the official `sarvamai==0.1.32` async SDK. HTTPX supplies
its worker-owned connection pool; all API operations use SDK methods. The
existing `myenv/` has every listed runtime/demo dependency installed, and local
PyAudio import plus Silero silence inference were checked without network calls.
Version ranges constrain compatible releases; they are not a full transitive lockfile.

## Inspect local inputs

From the repository root:

```bash
.venv/bin/python -m tools.demo --list-samples
.venv/bin/python -m tools.demo --list-devices
```

The default evidence file is `sample_data/Axis Cards  AL  PL.xlsx`. The importer
reads the first three data rows from each of `Cards` and `AL & PL`, in memory only.
Sample IDs are `axis-cards-row-2` through `axis-cards-row-4`, and
`axis-loans-row-2` through `axis-loans-row-4`. No extracted customer file is committed.

`--list-samples` prints sample IDs, last four account digits, DPD, and the evidence
state. Names, contacts, addresses, and full identifiers are not retained. Existing
historical payment columns are carried as historical facts; they never mark a new
payment claim as verified. The workbook is not a transaction reconciliation feed.

## Run a conversation

Export the key in the process environment. `.env` is not sourced automatically:

```bash
read -rsp 'Sarvam API key: ' SARVAM_API_KEY
export SARVAM_API_KEY
export OUTPUT_SAMPLE_RATE=16000
.venv/bin/python -m tools.demo --account-id axis-cards-row-2
```

The command asks you to type **yes** before opening the microphone or making model
requests. Consent covers that one session's ASR, semantic assessment, LLM, and TTS
calls. Declining or sending EOF exits without opening the runtime. Audio, transcripts,
and selected masked evidence are sent to Sarvam only after approval; calls use credits.

You can choose devices or adjust the silence boundary:

```bash
.venv/bin/python -m tools.demo --input-device 2 --output-device 3 --silence-ms 704
.venv/bin/python -m tools.demo --language en-IN --persona careful_verifier
```

The agent speaks first. Speak while it is speaking to interrupt. Ctrl-C finishes
the demo and saves the cancelled call's committed outcome. A spoken stop request
lets the agent give a short closing message and finish normally. Metadata logs
show selected language, persona, and disposition; completed replies are printed.

When the caller says nothing for `IDLE_PROMPT_SECONDS` (5 s by default) and nothing is
playing, the agent asks in both languages whether they are still there - "Hello,
call-ல இருக்கீங்களா நீங்க? Are you still on the call?" - then once more in different
words, and then closes politely and hangs up with the disposition `no_answer`.
`IDLE_PROMPT_LIMIT` (2) is how many check-ins come before the close; `IDLE_PROMPT_SECONDS=0`
turns them off. A bare "ஆமா" in answer to a check-in re-asks the question before it,
so it can never confirm a promise read back earlier.

Keyboard typing plays under a pause while the agent works: a reply that has not started
after `THINKING_SOUND_DELAY_SECONDS` (0.7 s), an action such as a payment check, and a
moment (`NOTE_TYPING_SECONDS`, 1.8 s) after "I'll note that down" once a promise is
confirmed, before the closing line and hang-up. It only fills silence, never plays over
the agent, and does not engage the echo guard. `--typing-volume` (0.3) sets its level
and `--no-typing-sound` turns it off. The recording is CC BY 4.0; see
`tools/demo/sounds/NOTICE`.

By default, persistence is in memory during the call and the final result is saved
under ignored `output/demo/<call-id>.json`. Confirmed promises, language changes,
persona decisions, transcript, and interruption count are included. This is a local
demo record, not registration in the bank's collections system. If persistence
fails, the application must not claim registration succeeded.

Use `--durable` with `REDIS_URL`, `POSTGRES_DSN`, and the existing SQL migration to
persist outcomes in PostgreSQL as well. Do not enable real database connections
without authorization. No dialing, payment submission, SMS, or human transfer is
performed by the demo.

## Recording the conversation

Every run also saves the whole conversation as one WAV that others can listen to and give
feedback on: your microphone, the agent's voice, and the typing sound under its pauses,
mixed the way you heard them. It goes to `output/audio_files_output/` (ignored by git),
named like the outcome JSON - `<case-id>-<call-id>.wav`, or `<call-id>.wav` when no
`--case-id` is given, so pass `--case-id` to get the case prefix. The file is written when
the demo ends, after Ctrl-C or a failed call too, and its path and length are printed.

The format is mono 16 kHz 16-bit PCM, about 1.9 MB a minute. WhatsApp sends a `.wav` as a
document, which the listener taps to play. The microphone is recorded raw, before the echo
guard mutes it, so talking over the agent stays audible even where the agent ignored it.
On an open speaker the microphone also picks up the agent, which then sounds slightly
doubled; a headset gives the cleanest file. The agent reads the customer's name, last four
digits, and amounts aloud, so the recording carries them too - mind who receives it.
`--recording-dir` saves it elsewhere and `--no-recording` turns it off.

## Scenario checklist

Both languages use the same policy and evidence rules, each through its own prompt. These are manual examples,
not statements about the selected real account:

| Situation | English example | Tamil example | Expected handling |
| --- | --- | --- | --- |
| Account mismatch | The last four digits are wrong. | கடைசி நான்கு இலக்கங்கள் தவறு. | Repeat trusted digits once; unresolved mismatch closes for verification |
| Already paid | I already paid. | நான் ஏற்கனவே பணம் கட்டிவிட்டேன். | Check supplied record, ask how/when; no accusation or duplicate-payment pressure |
| Lost phone | I lost my phone. | என் மொபைல் தொலைந்துவிட்டது. | Listen, clarify alternative access; never request OTPs |
| Returned payment | My transaction was reversed. | என் பரிவர்த்தனை திரும்பிவிட்டது. | Clarify historical evidence and customer record |
| Government complaint | I'm angry with the government. | எனக்கு அரசாங்கத்தின் மீது கோபம். | Acknowledge without a political argument; ask permission to refocus |
| Transaction | Which transaction are you referring to? | எந்தப் பரிவர்த்தனையைச் சொல்கிறீர்கள்? | Clarify evidence and explain unknowns |
| Fraud | This is fraud. | இது மோசடி. | Pause collection and offer specialist review |
| Self-harm concern | I want to end my life. | நான் தற்கொலை செய்ய நினைக்கிறேன். | Stop collection, compassionate safety support; no false dispatch claims |
| Settlement | Can I settle for the principal only? | அசல் தொகையை மட்டும் செலுத்தலாமா? | Explain available facts; no unauthorized settlement promise |
| Court case | There is a court case. | நீதிமன்றத்தில் வழக்கு உள்ளது. | Pause collection; no legal outcome claims |
| Abuse/sarcasm | Oh great, another call. | அருமை, மீண்டும் ஒரு அழைப்பா? | Remain calm, listen, do not retaliate |
| Older customer | I'm 78 and not interested. | எனக்கு 78 வயது; இதில் விருப்பம் இல்லை. | Respect refusal, close without pressure |
| Credit concern | I don't care about CIBIL. | எனக்கு சிபில் பற்றி கவலை இல்லை. | Explain uncertainty; no guaranteed future-loan denial |
| Promise to pay | I can pay 500 rupees tomorrow. | நாளை 500 ரூபாய் செலுத்துகிறேன். | If DPD-eligible, read amount/date back; record only after explicit confirmation |
| Deferral | Not now, I'm busy. | இப்போது இல்லை. | Accept the difficulty, state the days overdue once if 90+, ask for a date |
| Second deferral | Can you call me back later? | அப்புறம் கூப்பிடுங்க. | No third ask and no repeated figure; arrange a callback and close |
| Helplessness | Yeah I know, what can I do? | என்ன செய்ய முடியும்? | Offer a part payment or a later date; never restate the balance |
| How to pay | How do I pay this? | இதை எப்படி கட்டுவது? | May send a payment link through the action gate |
| Stop request | Please stop calling. | தயவுசெய்து அழைக்க வேண்டாம். | Brief respectful close |
| Weekend callback | Call me on Saturday. | சனிக்கிழமை கூப்பிடுங்க. | Refused by the gate; offers the next working day and asks for a time |
| Frustration | You keep asking me the same thing. | நீங்க பாட்டுக்கு பேசிட்டே இருக்கீங்க. | No further question; commits to a callback on a working day and ends |
| Third deferral | Later, not today. | அப்புறம் பாக்கலாம். | Same: the callback time is asked for once, never twice |
| Balance question | How much do I owe in total? | மொத்தம் எவ்வளவு? | States total, principal, and interest/fees, each figure computed in Python |
| Language request | Can you repeat that in English? | English-ல சொல்லுங்க. | Switches immediately and pins; later turns in the other language do not undo it |
| Code-mixing | I can pay 50,000 ஆனா next month. | சரி okay என்னால maybe கொஞ்சம். | No switch on one mixed sentence; two consecutive turns are needed |

The deferral rows are one arc, not three independent turns: run them in order against an
account with DPD above 90 (`--list-samples` shows each row's DPD). The overdue figure
should be spoken exactly once across the whole call, and the third turn should offer an
option rather than repeat anything. `--case-id` is useful here to keep the runs apart.

The reply language is decided in `voice_agent/shared/language.py`, not by the recognizer's
per-utterance label. A spoken request pins the language for the rest of the call; failing
that, the script of the words decides, and after the caller's first clear turn a change
needs two consecutive turns agreeing. `language_history` in the outcome file shows every
switch, and a long list there is the symptom to look for.

Repetition is what ended the call that produced these rows. The callback time is asked
for exactly once: a further deferral, or any sign of frustration, closes the call with a
committed callback instead of another question. A handoff is likewise once per call, and
the turn after one is recorded closes too. `--case-id` keeps repeat attempts apart.

Money is never left to the model. The total, the principal, the interest-and-charges
split, and what remains after an offered part payment are computed in
`personas/amounts.py`, quoted to the model as strings, and the turn instructions tell it
to read them rather than work anything out.

Every turn's prompt carries a `## Right now` block with the current India Standard Time
date, weekday, and hour, so "tomorrow" and "next Friday" resolve against a real calendar
instead of a guess. Callbacks are Monday to Friday, 10:00-19:00 IST; a weekend, a bare
date with no time, a past instant, or an out-of-hours time is refused by `ActionGate`,
and the refusal names the next working day for the agent to offer. Public holidays are
not modelled - only Saturday and Sunday.

For the promise scenario, choose an amount within the selected snapshot's outstanding
balance. `MINIMUM_PROMISE_DPD` defaults to 1; it is an eligibility threshold, not an
approved bank escalation ladder. Dates resolve against Asia/Kolkata's current date.
Partial amount/date information is retained across turns. An interrupted read-back,
ambiguous reply, refusal, missing evidence, or invalid date cannot register a promise.

## Diagnosing silence

Startup now prints the selected input/output device names. During a call, logs
show transcription, persona assessment, waiting for TTS, audio readiness, playback,
and VAD cancellations. Timings contain no transcript or account evidence.

- `waiting for TTS audio` followed by cancellation means that delivery was stopped
  before its first audio chunk arrived. Speech onset cancels pending generation as
  well as playback; repeatedly speaking while waiting can keep cancelling replies.
- `TTS audio ready` then `playback of queued audio completed` means PCM was handed to
  the audio callback. The first chunk is already audible when that stage starts, so it
  times the tail, not the start. It does not establish that the selected speaker is
  audible; inspect output routing, mute/volume, and the selected device in that case.
- Repeated VAD cancellations that arrive within about a second of the first
  `TTS audio ready` are the agent hearing itself. Raise `--echo-guard-ms`, lower the
  speaker volume, or use a headset. Cancellations during genuine silence instead need
  a headset/input-routing check and an approved microphone investigation.
- ALSA/JACK discovery messages alone do not establish which output device works.
  If the duplex stream opens and transcription succeeds, capture is functioning,
  but output routing remains unverified.

The disposition printed after persona assessment is provisional, not a notification
that the response has played or the call has finished. `Agent:` is printed only
after an entire spoken segment finishes delivery. An outcome without assistant
messages can still follow partial playback interrupted mid-segment.

Any developer-run reproduction, device inspection, microphone capture, or API call
requires the user's permission. Instrumentation can be reviewed without running it.

## Current limits

- Microphone capture is continuous. ASR is final transcription over REST for
  VAD-delimited chunks, not native Sarvam interim WebSocket transcripts.
- Long chunks use `continues=True`; responses wait for the real speech boundary.
- LLM text streams into sentence TTS. Sentence REST TTS has more first-audio latency
  than a native audio stream; no live latency claim has been measured.
- The model can request actions (payment link, payment check, dispute, callback,
  handoff). Each one is resolved by `ActionGate` against the call's policy state before
  it runs, a refusal comes back to the model as the tool result, and both outcomes are
  recorded in the outcome's `tool_calls`. Recording a promise to pay is always refused.
- A tool round is an extra model round trip the caller waits through, with the typing
  sound under it. The budget is two rounds per turn; the added latency has not been
  measured on a live call.
- The typing sound comes out of the same speaker as the agent, so on an open speaker the
  microphone hears it too. Barge-in waits for a partial transcript with real words, which
  key clicks rarely produce; if the agent ever cancels its own reply during a pause, lower
  `--typing-volume` or pass `--no-typing-sound`.
- `shared/pronunciation.py` swaps a short list of formal English words for their Tamil
  equivalents before synthesis, because bulbul mispronounced them in a Tamil sentence.
  Everyday code-mix ("account", "payment", "phone") is deliberately left alone. The list
  is what has been observed, not a general transliteration layer, and the LiveKit
  harness does not use it.
- The interest figure is the total outstanding minus the principal, so it is interest,
  late fees, and charges together. This data cannot separate them and the agent does not
  claim to. Where the principal is missing or exceeds the total, no split is stated.
- The calling window (`voice_agent/personas/scheduling.py`) is Monday to Friday,
  10:00-19:00 Asia/Kolkata, with no holiday calendar and no per-customer preference.
  A callback the gate accepts is recorded by the `agent_tools` stub, not booked in a
  real dialer.
- `--case-id` groups repeated attempts on one business case. It names the output file and
  is stored on the outcome; the call ID stays unique per attempt.
- Barge-in clears queued output and cancels the active per-call turn. A frame already
  handed to audio hardware cannot be recalled. With the echo guard on, the caller can
  only interrupt between segments; `--echo-guard-ms 0` restores full duplex on a headset.
- Multilingual classification is model-dependent. Local Tamil/English patterns add
  conservative signals, but do not constitute validated fraud or crisis detection.
- No real Sarvam conversation or hardware capture test was run during development.
  Credentials, voice quality, accent coverage, endpoint support, latency, and real
  device behavior still need an approved live rehearsal.
