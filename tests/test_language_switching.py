"""Which language the agent answers in, and why it stops flapping between two."""

import json
import pathlib
import unittest
from typing import List

from voice_agent.shared.language import apply_transcript_language as heard
from voice_agent.shared.language import (
    letter_counts,
    requested_language,
    script_language,
)
from voice_agent.shared.models import CallRequest, CallSession, Transcript

# Every one of these failed on a live call: the old patterns only matched
# "speak/talk/reply ... english" word order, in Latin script.
ASKED_FOR_ENGLISH = (
    "can you repeat that in English?",
    "in English please",
    "English please",
    "say it in English",
    "switch to English",
    "English-ல சொல்லுங்க",
    "ஆங்கிலத்தில் சொல்லுங்க",
    "can you tell me the amount in English",
)
ASKED_FOR_TAMIL = (
    "can you speak in Tamil?",
    "in Tamil please",
    "தமிழ்ல பேசுங்க",
    "தமிழில் சொல்லுங்கள்",
    "Tamil-la sollunga",
)
# Naming a language is not asking for one.
NOT_A_REQUEST = (
    "My English is not good",
    "I paid at the English bank branch",
    "can you tell me the amount again",
    "நான் ஒரு 50,000 கட்ட முடியும்",
)


def session(language: str = "ta-IN") -> CallSession:
    return CallSession(CallRequest("call", "account", "Test policy", language=language))


def say(state: CallSession, text: str, detected: str = "unknown") -> None:
    """Feed one caller utterance in, exactly as the transports do."""
    heard(state, Transcript(text, detected))


class RequestTests(unittest.TestCase):
    def test_every_way_a_caller_asks_for_english_is_understood(self) -> None:
        for phrase in ASKED_FOR_ENGLISH:
            with self.subTest(phrase=phrase):
                self.assertEqual(requested_language(phrase), "en-IN")

    def test_the_same_holds_for_tamil(self) -> None:
        for phrase in ASKED_FOR_TAMIL:
            with self.subTest(phrase=phrase):
                self.assertEqual(requested_language(phrase), "ta-IN")

    def test_mentioning_a_language_is_not_asking_for_it(self) -> None:
        for phrase in NOT_A_REQUEST:
            with self.subTest(phrase=phrase):
                self.assertIsNone(requested_language(phrase))


class ScriptTests(unittest.TestCase):
    def test_letters_are_counted_and_digits_are_not(self) -> None:
        # "50,000" belongs to neither language; counting it would look like English.
        self.assertEqual(letter_counts("ஒரு 50,000 கட்ட முடியும்"), (15, 0))
        self.assertEqual(letter_counts("pay 50,000 rupees"), (0, 9))

    def test_a_clear_majority_is_decisive_and_a_mix_is_not(self) -> None:
        self.assertEqual(script_language("Hi yaar, who is this?"), ("en-IN", True))
        self.assertEqual(script_language("வணக்கம், நான் இப்போது பேசுகிறேன்"), ("ta-IN", True))
        self.assertEqual(script_language("சரி okay என்னால maybe இப்போ கொஞ்சம்"), ("ta-IN", False))
        self.assertEqual(script_language("Correct தான். ஆனா I am thinking."), ("en-IN", False))

    def test_a_short_utterance_decides_nothing(self) -> None:
        for filler in ("Yeah", "Um", "சரி", "Hmm", "ok"):
            with self.subTest(filler=filler):
                self.assertEqual(script_language(filler), (None, False))


class SwitchingTests(unittest.TestCase):
    def test_asking_for_english_switches_and_then_holds(self) -> None:
        state = session("ta-IN")
        say(state, "can you repeat that in English?")
        self.assertEqual(state.language, "en-IN")
        self.assertTrue(state.language_pinned)
        # This is the reported bug: Tamil turns kept dragging it back to Tamil.
        for _ in range(3):
            say(state, "சரி, எனக்கு புரியுது, ஆனா கொஞ்சம் நேரம் வேணும்", "ta-IN")
        self.assertEqual(state.language, "en-IN", "A pinned language is the customer's own")
        self.assertEqual(state.language_history, ["ta-IN", "en-IN"])

    def test_only_another_request_moves_a_pinned_language(self) -> None:
        state = session("ta-IN")
        say(state, "in English please")
        say(state, "தமிழ்ல பேசுங்க")
        self.assertEqual(state.language, "ta-IN")
        self.assertTrue(state.language_pinned)

    def test_a_request_wins_over_the_script_it_arrives_in(self) -> None:
        # The request is written in Tamil script and asks for English. English wins.
        state = session("ta-IN")
        say(state, "எனக்கு புரியல, English-ல சொல்லுங்க ப்ளீஸ்", "ta-IN")
        self.assertEqual(state.language, "en-IN")

    def test_the_callers_first_clear_turn_settles_the_language_at_once(self) -> None:
        state = session("ta-IN")
        say(state, "Hi yaar, who is this?")
        self.assertEqual(state.language, "en-IN")
        self.assertTrue(state.language_settled)

    def test_after_that_one_clear_fragment_is_not_enough_to_switch(self) -> None:
        state = session("ta-IN")
        say(state, "Hi yaar, who is this?")
        say(state, "ஒரு நிமிஷம், நான் யோசிச்சு சொல்றேன்", "ta-IN")
        self.assertEqual(state.language, "en-IN", "One fragment is how the flapping started")
        say(state, "இப்ப என்னால கட்ட முடியாது, அடுத்த மாசம் பாக்கலாம்", "ta-IN")
        self.assertEqual(state.language, "ta-IN", "Two consecutive turns is real evidence")

    def test_a_turn_in_the_current_language_resets_the_pending_evidence(self) -> None:
        state = session("ta-IN")
        say(state, "Hi yaar, who is this?")
        say(state, "ஒரு நிமிஷம், நான் யோசிச்சு சொல்றேன்", "ta-IN")
        say(state, "Sorry, I was saying that I can pay something", "en-IN")
        say(state, "இப்ப என்னால கட்ட முடியாது, அடுத்த மாசம்", "ta-IN")
        self.assertEqual(state.language, "en-IN", "The Tamil turns were not consecutive")

    def test_a_genuinely_mixed_sentence_changes_nothing(self) -> None:
        # Half and half: the caller wants the agent to mix too, not to pick a side.
        state = session("en-IN")
        state.language_settled = True
        self.assertEqual(script_language("நான் இப்ப pay பண்ணனும் but I need some time ok")[0], None)
        for _ in range(4):
            say(state, "நான் இப்ப pay பண்ணனும் but I need some time ok", "ta-IN")
        self.assertEqual(state.language, "en-IN")
        self.assertEqual(state.language_history, ["en-IN"])

    def test_short_fillers_never_change_anything(self) -> None:
        state = session("ta-IN")
        for filler in ("Yeah", "Um", "OK", "Hmm"):
            say(state, filler, "en-IN")
        self.assertEqual(state.language, "ta-IN")


class LiveCallReplayTests(unittest.TestCase):
    """Replay the recorded call whose language history has thirteen entries."""

    def setUp(self) -> None:
        record = pathlib.Path("output/demo/04a6739fd1444c499b392065e0ae1bb9.json")
        if not record.exists():  # pragma: no cover - the outcome file is not committed
            self.skipTest("Recorded call not present")
        self.turns: List[str] = [
            message["content"]
            for message in json.loads(record.read_text(encoding="utf-8"))["messages"]
            if message["role"] == "user"
        ]

    def test_the_same_call_now_switches_far_less_and_never_on_one_fragment(self) -> None:
        state = session("ta-IN")
        for text in self.turns:
            say(state, text)
        switches = len(state.language_history) - 1
        self.assertLess(switches, 8, "The live call made twelve")
        # Every entry is a real change, never the same language recorded twice running.
        pairs = list(zip(state.language_history, state.language_history[1:]))
        self.assertFalse([pair for pair in pairs if pair[0] == pair[1]])


class LiveKitParityTests(unittest.TestCase):
    """The harness must switch on the same evidence, and fix the same words."""

    def setUp(self) -> None:
        self.source = pathlib.Path("livekit/agent.py").read_text(encoding="utf-8")

    def test_the_harness_uses_the_shared_decision_and_pushes_it_into_the_voice(self) -> None:
        self.assertIn("apply_transcript_language", self.source)
        self.assertIn("async def on_user_turn_completed", self.source)
        # LiveKit fixes the TTS language at construction; without this the voice
        # stays Tamil after the caller asks for English.
        self.assertIn("update_options(target_language_code=", self.source)
        # And the instructions with it, or a caller who moved to Tamil keeps being
        # steered by the English prompt for the rest of the session.
        self.assertIn("await self.update_instructions(", self.source)

    def test_the_harness_applies_the_pronunciation_fix_before_synthesis(self) -> None:
        self.assertIn("def tts_node", self.source)
        self.assertIn("for_speech(chunk", self.source)

    def test_both_stacks_open_with_the_same_words(self) -> None:
        # Both stacks take the prompt for the caller's language from the same place.
        self.assertIn(
            "from voice_agent.personas.prompts_new import collections_prompt", self.source
        )
        self.assertRegex(
            self.source,
            r"from voice_agent\.personas\.spoken import \(?[^)]*\bAGENT_NAME\b[^)]*\bOPENINGS\b",
        )
        # One spelling of the name, read from where the greeting is written.
        self.assertIn('os.getenv("AGENT_NAME", AGENT_NAME)', self.source)
        # The greeting is built from the account record, in one place, for both stacks.
        self.assertIn("opening_line(record, language", self.source)
        self.assertNotIn('"ta-IN": "வணக்கம்', self.source, "The opening is shared, not copied")


class NamingTwoLanguagesTests(unittest.TestCase):
    """A live call pinned itself to English when the caller asked for Tamil.

    The caller said "Madam தமிழ்ல பேசுங்க Madam எதுக்கு English-ல பேசிட்டு
    இருக்கீங்க" - speak Tamil, why are you speaking English. Both languages are
    named, and dictionary order answered English: the one being complained about.
    Because an explicit request also pins, the call could never return to Tamil.
    """

    COMPLAINT = "Madam தமிழ்ல பேசுங்க Madam எதுக்கு English-ல பேசிட்டு இருக்கீங்க நீங்க"

    def test_the_request_is_the_language_not_being_spoken(self) -> None:
        self.assertEqual(requested_language(self.COMPLAINT, "en-IN"), "ta-IN")

    def test_the_mirror_image_asks_for_english(self) -> None:
        mirror = "என் தமிழ் நல்லா இல்ல, English-ல பேசுங்க"
        self.assertEqual(requested_language(mirror, "ta-IN"), "en-IN")

    def test_one_named_language_is_unaffected_by_what_is_being_spoken(self) -> None:
        for current in ("en-IN", "ta-IN", None):
            with self.subTest(current=current):
                self.assertEqual(requested_language("தமிழ்ல சொல்லுங்க", current), "ta-IN")
                self.assertEqual(requested_language("can you speak in English", current), "en-IN")

    def test_the_saved_call_now_ends_in_tamil(self) -> None:
        # Exactly the utterances from output/demo/fd4b14da…json, which ended en-IN.
        session = CallSession(CallRequest("call", "account", "policy", language="ta-IN"))
        for text in (
            "Hello",
            "When time comes and says",
            self.COMPLAINT,
            "Madam",
            "நான் already pay பண்ணிட்டேன் madam",
            "I do not",
        ):
            heard(session, Transcript(text, "unknown"))
        self.assertEqual(session.language, "ta-IN")
        self.assertTrue(session.language_pinned)
        # English before the request, Tamil after it, and nothing after that.
        self.assertEqual(session.language_history, ["ta-IN", "en-IN", "ta-IN"])

    def test_a_later_english_turn_cannot_unpin_the_request(self) -> None:
        session = CallSession(CallRequest("call", "account", "policy", language="en-IN"))
        heard(session, Transcript(self.COMPLAINT, "unknown"))
        self.assertEqual(session.language, "ta-IN")
        for text in ("I do not have the reference number for that payment", "yes okay fine"):
            heard(session, Transcript(text, "unknown"))
        self.assertEqual(session.language, "ta-IN")


class ReturningToTamilTests(unittest.TestCase):
    """A caller went back to Tamil for the last turn and was answered in English.

    From `output/demo/0a515d30…json`. The turn was a whole sentence and still read as weak
    Tamil, because the two "sir"s and "I think" were a sixth of its letters. And once the
    call had settled, even a decisive turn needed a second one, which a call's last turn
    never gets.
    """

    LAST = "ஆமாம் sir, I think அது பண்ண முடியும்னு நினைக்கிறேன். அப்படி பண்ணலைன்னா என்ன sir ஆகும்?"

    def test_honorifics_do_not_make_a_tamil_sentence_english(self) -> None:
        self.assertEqual(script_language(self.LAST), ("ta-IN", True))
        self.assertEqual(script_language("ஆமா sir சொல்லுங்க sir"), ("ta-IN", True))

    def test_honorifics_alone_still_change_nothing(self) -> None:
        state = session("en-IN")
        state.language_settled = True
        say(state, "okay okay sir madam okay", "ta-IN")
        self.assertEqual(state.language_history, ["en-IN"])

    def test_the_saved_call_now_ends_in_tamil(self) -> None:
        state = session("ta-IN")
        for text in (
            "ஆமா sir சொல்லுங்க sir",
            "இது சார் இது எவ்வளவு நாள் days பாஸ் டியூ சார் இது?",
            "Yes sir, I'm on the call.",
            "And I don't think I'll be able to pay it anytime soon, sir.",
            "And I need to I'm waiting for my salary so I need to see what I can do.",
            "I think probably in like",
            "10, 12 days.",
            "I think I can pay around 25,000, that's okay.",
            self.LAST,
        ):
            say(state, text)
        self.assertEqual(state.language, "ta-IN")
        # English when they moved to it, and Tamil again on the one sentence that came back.
        self.assertEqual(state.language_history, ["ta-IN", "en-IN", "ta-IN"])
