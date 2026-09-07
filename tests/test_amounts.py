"""The money arithmetic, and the words the Tamil voice can actually pronounce."""

import unittest
from datetime import date
from decimal import Decimal
from typing import AsyncGenerator, Optional, Sequence

from voice_agent.calls.agent_manager import AgentManager
from voice_agent.config import Settings
from voice_agent.orchestration.orchestrator import Orchestrator
from voice_agent.personas.amounts import Balance, breakdown
from voice_agent.personas.assessment import LocalTurnAnalyzer
from voice_agent.personas.evidence import LocalEvidenceStore
from voice_agent.personas.models import AccountEvidence, Guidance
from voice_agent.personas.service import PersonaService
from voice_agent.providers.factory import Providers
from voice_agent.shared.models import (
    Audio,
    CallerInput,
    CallRequest,
    CallSession,
    Message,
    Role,
    Transcript,
)
from voice_agent.shared.numbers import in_words, rupees, spoken_date
from voice_agent.shared.ports import ToolGate
from voice_agent.shared.pronunciation import for_speech
from voice_agent.storage.memory import MemoryOutcomeRepository, MemorySessionStore
from voice_agent.transports.scripted import ScriptedTransport


def account(outstanding: Optional[str], principal: Optional[str] = None) -> AccountEvidence:
    return AccountEvidence(
        account_id="sample",
        dpd=120,
        outstanding_amount=Decimal(outstanding) if outstanding else None,
        principal_amount=Decimal(principal) if principal else None,
        source="test fixture",
    )


class BreakdownTests(unittest.TestCase):
    def test_the_split_is_the_total_minus_the_principal(self) -> None:
        # The real workbook row that prompted this: floats arrive as 26524.400000000001.
        result = breakdown(account("26524.400000000001", "21436.880000000001"))
        assert result is not None
        self.assertEqual(result.outstanding, Decimal("26524.40"))
        self.assertEqual(result.principal, Decimal("21436.88"))
        self.assertEqual(result.charges, Decimal("5087.52"))
        # Quoted as strings, so no float repr can reach a prompt or a customer.
        self.assertEqual(result.facts()["interest_fees_and_charges"], "5087.52")

    def test_a_missing_or_impossible_principal_yields_no_split_rather_than_a_guess(self) -> None:
        for principal in (None, "0", "40000"):
            with self.subTest(principal=principal):
                result = breakdown(account("26524.40", principal))
                assert result is not None
                self.assertIsNone(result.charges)
                self.assertNotIn("principal", result.facts())

    def test_no_outstanding_figure_means_nothing_to_state(self) -> None:
        self.assertIsNone(breakdown(account(None)))
        self.assertIsNone(breakdown(account("0")))

    def test_the_remainder_is_computed_and_never_negative(self) -> None:
        result = Balance(Decimal("26524.40"), Decimal("21436.88"), Decimal("5087.52"))
        self.assertEqual(result.remaining_after(Decimal("5000")), Decimal("21524.40"))
        self.assertEqual(result.remaining_after(Decimal("30000")), Decimal("0"))
        facts = result.facts(Decimal("5000"))
        self.assertEqual(facts["customer_offered"], "5000.00")
        self.assertEqual(facts["remaining_after_that_payment"], "21524.40")


class NumberWordsTests(unittest.TestCase):
    """The deterministic sentences are spoken verbatim, so these are heard as written."""

    def test_amounts_use_the_indian_grouping(self) -> None:
        self.assertEqual(in_words(50_000), "fifty thousand")
        self.assertEqual(in_words(103_558), "one lakh three thousand five hundred and fifty-eight")
        self.assertEqual(in_words(10_000_000), "one crore")
        self.assertEqual(
            in_words(12_345_678),
            "one crore twenty-three lakh forty-five thousand six hundred and seventy-eight",
        )

    def test_small_numbers_read_naturally(self) -> None:
        for value, expected in ((0, "zero"), (7, "seven"), (15, "fifteen"), (40, "forty")):
            with self.subTest(value=value):
                self.assertEqual(in_words(value), expected)
        self.assertEqual(in_words(558), "five hundred and fifty-eight")

    def test_paise_are_dropped_and_never_rounded_up(self) -> None:
        # The figure spoken is never larger than the figure recorded.
        self.assertEqual(
            rupees(Decimal("21524.40")), "twenty-one thousand five hundred and twenty-four rupees"
        )
        self.assertEqual(
            rupees(Decimal("21524.99")), "twenty-one thousand five hundred and twenty-four rupees"
        )

    def test_dates_are_spoken_not_serialized(self) -> None:
        self.assertEqual(spoken_date(date(2026, 9, 21)), "September twenty-first")
        self.assertEqual(spoken_date(date(2026, 12, 31)), "December thirty-first")
        for day, expected in ((1, "first"), (2, "second"), (3, "third"), (12, "twelfth")):
            with self.subTest(day=day):
                self.assertTrue(spoken_date(date(2026, 5, day)).endswith(expected))

    def test_every_day_of_a_month_has_a_word(self) -> None:
        for day in range(1, 32):
            with self.subTest(day=day):
                self.assertNotIn("oneth", spoken_date(date(2026, 1, day)))
                self.assertNotIn("twoth", spoken_date(date(2026, 1, day)))


class SpokenAmountTests(unittest.IsolatedAsyncioTestCase):
    """The figures must reach the turn, so the model never does the subtraction."""

    @staticmethod
    def service() -> PersonaService:
        return PersonaService(
            LocalTurnAnalyzer(), LocalEvidenceStore({"sample": account("26524.40", "21436.88")})
        )

    async def say(self, text: str, session: CallSession) -> Guidance:
        session.messages.append(Message(Role.USER, text))
        guidance = await self.service().guide(session)
        session.messages.append(Message(Role.ASSISTANT, "acknowledged"))
        return guidance

    @staticmethod
    def session(language: str = "en-IN") -> CallSession:
        return CallSession(CallRequest("call", "sample", "Test policy", language=language))

    async def test_asking_the_balance_is_answered_with_all_three_figures(self) -> None:
        guidance = await self.say("How much do I owe in total?", self.session())
        turn = guidance.prompt.split("## This turn")[1].split("## Evidence")[0]
        for figure in ("26524.40", "21436.88", "5087.52"):
            self.assertIn(figure, turn)
        self.assertIn("never change a rupee figure", turn)

    async def test_the_balance_is_explained_once_not_on_every_turn(self) -> None:
        session = self.session()
        first = await self.say("How do I pay this?", session)
        self.assertIn("5087.52", first.prompt.split("## This turn")[1])
        self.assertTrue(session.conversation.amount_explained)
        second = await self.say("How do I pay this?", session)
        self.assertNotIn("is the principal", second.prompt.split("## This turn")[1])

    async def test_an_offer_is_answered_with_what_it_leaves(self) -> None:
        guidance = await self.say("I can pay 5000 on 2026-12-01", self.session())
        turn = guidance.prompt.split("## This turn")[1].split("## Evidence")[0]
        self.assertIn("21524.40", turn)
        self.assertIn("do not work the subtraction out yourself", turn)

    async def test_the_read_back_tells_them_what_would_remain(self) -> None:
        for language, expected in (
            (
                "en-IN",
                "That would leave twenty-one thousand five hundred and twenty-four rupees",
            ),
            ("ta-IN", "அப்புறம் twenty-one thousand five hundred and twenty-four rupees"),
        ):
            with self.subTest(language=language):
                guidance = await self.say("I can pay 5000 on 2026-12-01", self.session(language))
                assert guidance.spoken_override is not None
                self.assertTrue(guidance.spoken_override.startswith(expected))
                # The question still comes last, so that is what they answer.
                self.assertTrue(guidance.spoken_override.rstrip().endswith("?"))

    async def test_a_remainder_under_a_rupee_is_not_worth_a_sentence(self) -> None:
        # The amount extractor reads whole rupees, so an offer of the full balance
        # leaves 40 paise. "That would leave zero point four zero rupees" is noise.
        guidance = await self.say("I can pay 26524 on 2026-12-01", self.session())
        assert guidance.spoken_override is not None
        self.assertNotIn("would leave", guidance.spoken_override)
        self.assertTrue(guidance.spoken_override.startswith("So that's"))


class PronunciationTests(unittest.TestCase):
    def test_formal_english_words_become_tamil_before_they_are_voiced(self) -> None:
        self.assertEqual(
            for_speech("ஒரு colleague உங்களை கூப்பிடுவாங்க.", "ta-IN"),
            "ஒரு சக ஊழியர் உங்களை கூப்பிடுவாங்க.",
        )
        self.assertIn("நிபுணர்", for_speech("ஒரு Specialist பார்ப்பாங்க.", "ta-IN"))
        self.assertIn("சக ஊழியர்கள்", for_speech("என் colleagues", "ta-IN"))

    def test_english_replies_are_left_exactly_as_written(self) -> None:
        line = "A colleague will call you back, and a specialist will review it."
        self.assertEqual(for_speech(line, "en-IN"), line)

    def test_ordinary_code_mixed_words_are_left_alone(self) -> None:
        # Substituting these would make the agent sound like a textbook, not a person.
        line = "உங்க account-ல payment வந்துடுச்சு, phone-ல பாருங்க."
        self.assertEqual(for_speech(line, "ta-IN"), line)


class FakeASR:
    async def transcribe(self, audio: Audio, language: str = "unknown") -> Transcript:
        return Transcript("recognized caller", "ta-IN")


class TamilLLM:
    async def stream(
        self, messages: Sequence[Message], gate: Optional[ToolGate] = None
    ) -> AsyncGenerator[str, None]:
        yield "ஒரு colleague உங்களை நாளை கூப்பிடுவாங்க."


class FakeTTS:
    def __init__(self) -> None:
        self.spoken: list[str] = []

    async def synthesize(self, text: str, language: str) -> AsyncGenerator[Audio, None]:
        self.spoken.append(text)
        yield Audio(b"\x00\x00" * 100)


class DeliveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_fix_reaches_the_voice_the_transcript_and_the_history(self) -> None:
        settings = Settings()
        tts = FakeTTS()
        manager = AgentManager(
            MemorySessionStore(),
            MemoryOutcomeRepository(),
            Orchestrator(Providers(FakeASR(), TamilLLM(), tts), settings),
            settings,
        )
        transport = ScriptedTransport([CallerInput(text="எப்படி கட்டுவது?")], True)
        outcome = await manager.run(
            CallRequest("call", "account", "Test policy", language="ta-IN"), transport
        )
        self.assertEqual(tts.spoken, ["ஒரு சக ஊழியர் உங்களை நாளை கூப்பிடுவாங்க."])
        self.assertEqual(transport.text, ["ஒரு சக ஊழியர் உங்களை நாளை கூப்பிடுவாங்க."])
        # The record is what the customer heard, not what the model first wrote.
        self.assertNotIn("colleague", outcome.messages[-1].content)
