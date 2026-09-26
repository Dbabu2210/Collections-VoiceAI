"""The money arithmetic, and the words the Tamil voice can actually pronounce."""

import unittest
from datetime import date, time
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
from voice_agent.personas.spoken import (
    CHECK_INS,
    CIBIL_REMINDER,
    NO_ANSWER_CLOSE,
    PROMISE_NOTED_CLOSE,
    WRONG_NUMBER_CLOSE,
)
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
from voice_agent.shared.numbers import (
    clock_words,
    in_words,
    overdue_phrase,
    rupees,
    spoken_date,
    spoken_rupees,
    spoken_time,
)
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
        # Plural past one, as a caller says it: "two lakhs", not "two lakh".
        self.assertEqual(
            in_words(227_877), "two lakhs twenty-seven thousand eight hundred and seventy-seven"
        )
        self.assertEqual(in_words(20_000_000), "two crores")
        self.assertEqual(
            in_words(12_345_678),
            "one crore twenty-three lakhs forty-five thousand six hundred and seventy-eight",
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

    def test_clock_times_are_spoken_with_the_part_of_the_day(self) -> None:
        # "10.30" reached the voice on a live call and was heard as a decimal.
        for moment, expected in (
            (time(10, 0), "ten o'clock in the morning"),
            (time(10, 5), "ten oh five in the morning"),
            (time(12, 0), "twelve noon"),
            (time(12, 30), "twelve thirty in the afternoon"),
            (time(19, 0), "seven o'clock in the evening"),
            (time(20, 55), "eight fifty-five in the evening"),
            (time(23, 15), "eleven fifteen at night"),
        ):
            with self.subTest(moment=moment.isoformat()):
                self.assertEqual(spoken_time(moment), expected)
        self.assertEqual(clock_words(0, 30), "twelve thirty")


class OverduePeriodTests(unittest.TestCase):
    """The allocation file counts in days; a person does not, past a month or two."""

    def test_the_unit_changes_with_the_size_of_the_number(self) -> None:
        for days, expected in (
            (5, "five days"),
            (59, "fifty-nine days"),
            (120, "about four months"),
            (729, "about twenty-four months"),
            # The real rows: 2029, 6392 and 6900 days past due.
            (2029, "more than five years"),
            (6392, "more than seventeen years"),
        ):
            with self.subTest(days=days):
                self.assertEqual(overdue_phrase(days), expected)

    def test_a_negative_period_is_a_bug_not_a_sentence(self) -> None:
        with self.assertRaises(ValueError):
            overdue_phrase(-1)


class TamilMoneyWordsTests(unittest.TestCase):
    """The dictionary word for money is not the word anybody says on a phone."""

    def test_the_formal_money_nouns_are_swapped_for_the_spoken_english_ones(self) -> None:
        for written, spoken in (
            ("உங்க account-ல நிலுவை இருக்கு", "balance இருக்கு"),
            ("எவ்வளவு தொகை கட்ட முடியும்?", "எவ்வளவு amount கட்ட முடியும்?"),
            ("வட்டி மற்றும் அசல்", "interest மற்றும் principal"),
            ("கடன் அட்டை bill", "credit card bill"),
        ):
            with self.subTest(written=written):
                self.assertIn(spoken, for_speech(written, "ta-IN"))

    def test_a_case_ending_left_on_the_english_word_is_hyphenated(self) -> None:
        # "கணக்குல" carries the locative. Dropping it loses "in"; leaving it attached
        # gives "accountல", which is not how code-mixed Tamil is written or read.
        self.assertEqual(for_speech("உங்க கணக்குல", "ta-IN"), "உங்க account-ல")

    def test_english_replies_are_left_alone(self) -> None:
        self.assertEqual(for_speech("Your balance is due", "en-IN"), "Your balance is due")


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

    async def test_asking_the_balance_is_answered_with_the_total_and_the_split_waits(
        self,
    ) -> None:
        # Recorded calls read the principal and the interest out behind the balance every
        # time it came up. The total is the answer; the split waits in the evidence for
        # the customer who asks what it is made of.
        guidance = await self.say("How much do I owe in total?", self.session())
        block = guidance.full_prompt.split("## This turn")[1]
        turn, evidence = block.split("## Evidence")[0], block.split("## Evidence")[1]
        self.assertIn("twenty-six thousand, five hundred and twenty-four rupees", turn)
        self.assertNotIn("twenty-one thousand, four hundred and thirty-six rupees", turn)
        self.assertIn("Do not add the principal and interest split", turn)
        # The split is still given in words. The charges are the residual of the spoken
        # total, not of the exact one: 21436 and 5087 are each correct to the rupee and
        # add up to a rupee less than the 26524 the customer was just told they owe, and
        # that missing rupee is what a customer actually checks. The exact figures are
        # quoted behind them.
        for figure in (
            "twenty-one thousand, four hundred and thirty-six rupees",
            "five thousand, eighty-eight rupees",
            "26524.40",
            "21436.88",
            "5087.52",
        ):
            self.assertIn(figure, evidence)

    def test_the_two_spoken_halves_always_add_up_to_the_spoken_total(self) -> None:
        # Every real row in the sample workbook, plus the paise combinations that
        # break naive truncation in each direction.
        for total, principal in (
            ("26524.40", "21436.88"),
            ("84488.23", "39877.37"),
            ("227877.03", "98688"),
            ("153558", "111039"),
            ("100.99", "0.99"),
            ("100", "99.99"),
        ):
            with self.subTest(total=total):
                result = breakdown(account(total, principal))
                assert result is not None
                split = result.spoken_split
                assert split is not None
                self.assertEqual(sum(split), int(Decimal(total)))
                # Neither half is ever more than the figure it stands for plus the
                # paise it absorbed, and neither is ever negative.
                self.assertGreaterEqual(min(split), 0)

    async def test_a_part_payment_question_is_answered_from_the_split(self) -> None:
        # The turn a live call refused: asked what would be left if the interest came
        # off, it said it could not give settlement figures - holding both halves.
        guidance = await self.say("If I pay the interest, how much will be left?", self.session())
        turn = guidance.full_prompt.split("## This turn")[1].split("## Evidence")[0]
        self.assertIn("clearing the interest and charges leaves twenty-one thousand", turn)
        self.assertIn("paying the principal leaves five thousand, eighty-eight rupees", turn)
        self.assertIn("do not call it a settlement", turn)

    async def test_the_instruction_never_hands_the_model_digits_to_read_out(self) -> None:
        # "26524.40" in an instruction is read back as digits or, worse, as paise.
        # The words in front of it are the only form a customer should ever hear.
        for question in ("How much do I owe in total?", "What is my POS?"):
            with self.subTest(question=question):
                guidance = await self.say(question, self.session())
                turn = guidance.full_prompt.split("## This turn")[1].split("## Evidence")[0]
                self.assertNotIn("26524", turn)
                self.assertNotIn("21436", turn)

    async def test_the_tamil_balance_is_code_mixed_not_translated(self) -> None:
        # "நிலுவை இருக்கு" is the dictionary sentence nobody says on a phone.
        guidance = await self.say("மொத்தம் எவ்வளவு இருக்கு?", self.session("ta-IN"))
        turn = guidance.full_prompt.split("## This turn")[1].split("## Evidence")[0]
        self.assertIn("rupees balance இருக்கு", turn)
        self.assertNotIn("நிலுவை", turn)

    async def test_the_balance_is_explained_once_not_on_every_turn(self) -> None:
        session = self.session()
        first = await self.say("How do I pay this?", session)
        self.assertIn("five thousand, eighty-eight rupees", first.full_prompt)
        self.assertTrue(session.conversation.amount_explained)
        second = await self.say("How do I pay this?", session)
        self.assertNotIn("Give them the money clearly", second.full_prompt.split("## This turn")[1])

    async def test_a_figure_read_back_to_check_the_balance_is_answered_with_it(self) -> None:
        # A live call asked "is the outstanding ₹2,27,000?" and was told what paying
        # 2,27,000 would leave, then asked for a date.
        service = PersonaService(
            LocalTurnAnalyzer(), LocalEvidenceStore({"sample": account("227877.03", "98688")})
        )
        session = self.session("ta-IN")
        session.messages.append(
            Message(Role.USER, "இது எவ்வளவு சார் இருக்கு amount outstanding ₹2,27,000 இருக்கா?")
        )
        guidance = await service.guide(session)
        turn = guidance.full_prompt.split("## This turn")[1].split("## Evidence")[0]
        balance = "two lakhs, twenty-seven thousand, eight hundred and seventy-seven rupees"
        self.assertIn("Give them the money clearly", turn)
        self.assertIn(balance, turn)
        self.assertNotIn("They have offered", turn)
        self.assertIsNone(guidance.spoken_override)
        self.assertIsNone(session.conversation.proposed_amount)

    async def test_a_part_offer_is_tried_twice_then_answered_with_what_it_leaves(self) -> None:
        session = self.session()
        pushed = await self.say("I can pay 5000 on 2026-12-01", session)
        turn = pushed.full_prompt.split("## This turn")[1].split("## Evidence")[0]
        self.assertIn("further late charges", turn)
        self.assertIn("pay the full amount", turn)
        self.assertNotIn("what that leaves", turn)
        second = await self.say("Only 5000, that's all I can do", session)
        turn = second.full_prompt.split("## This turn")[1].split("## Evidence")[0]
        self.assertIn("support from family", turn)
        self.assertNotIn("what that leaves", turn)
        kept = await self.say("Only 5000, that's all I can do", session)
        turn = kept.full_prompt.split("## This turn")[1].split("## Evidence")[0]
        self.assertIn("twenty-one thousand, five hundred and twenty-four rupees", turn)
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
                session = self.session(language)
                # A part offer gets two tries for the full amount; keeping to it through
                # both is what gets it read back.
                await self.say("I can pay 5000 in 3 days", session)
                keeps = "அவ்வளவு தான் முடியும்" if language == "ta-IN" else "No, that's all I can pay"
                await self.say(keeps, session)
                guidance = await self.say(keeps, session)
                assert guidance.spoken_override is not None
                self.assertTrue(guidance.spoken_override.startswith(expected))
                # The question still comes last, so that is what they answer.
                self.assertTrue(guidance.spoken_override.rstrip().endswith("?"))

    async def test_a_remainder_under_a_rupee_is_not_worth_a_sentence(self) -> None:
        # The amount extractor reads whole rupees, so an offer of the full balance
        # leaves 40 paise. "That would leave zero point four zero rupees" is noise.
        guidance = await self.say("I can pay 26524 in 3 days", self.session())
        assert guidance.spoken_override is not None
        self.assertNotIn("would leave", guidance.spoken_override)
        # December is months off, which is asking for time: the one CIBIL reminder goes first.
        read_back = guidance.spoken_override.removeprefix(CIBIL_REMINDER["en-IN"] + " ")
        self.assertTrue(read_back.startswith("So that's"))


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

    def test_lakhs_are_voiced_as_written_on_a_tamil_turn(self) -> None:
        # "two லட்சம்" inside an English figure sounded wrong on a live call; the
        # caller says "two lakhs", so the figure is voiced as numbers.py wrote it.
        line = "two lakhs, twenty-seven thousand rupees balance இருக்கு"
        self.assertEqual(for_speech(line, "ta-IN"), line)
        self.assertEqual(for_speech("two crores rupees", "ta-IN"), "two crores rupees")

    def test_digit_times_and_ordinals_are_voiced_as_words_in_either_language(self) -> None:
        # The live call's callback window, written the way the model wrote it.
        self.assertEqual(
            for_speech("காலைல 10.30-ல இருந்து மதியம் 12.30-க்குள்ள", "ta-IN"),
            "காலைல ten thirty-ல இருந்து மதியம் twelve thirty-க்குள்ள",
        )
        self.assertEqual(
            for_speech("Monday 14th September அன்னைக்கு", "ta-IN"),
            "Monday fourteenth September அன்னைக்கு",
        )
        self.assertEqual(for_speech("I'll call at 10:30.", "en-IN"), "I'll call at ten thirty.")
        # Figures that are not clock times are left as they were - money above all,
        # where "nine thirty" would be a different figure from "₹9.30".
        for figure in (
            "12,500 ரூபாய்",
            "2,77,000.00",
            "112.30",
            "4 2 7 4",
            "₹9.30",
            "Rs 11.45",
            "9.30 ரூபாய்",
        ):
            with self.subTest(figure=figure):
                self.assertEqual(for_speech(figure, "ta-IN"), figure)
        self.assertEqual(for_speech("1.30 lakh", "en-IN"), "1.30 lakh")

    def test_the_verbatim_closing_line_is_voiced_exactly_as_written(self) -> None:
        # spoken.py writes it so that nothing downstream decides its words.
        for language, line in WRONG_NUMBER_CLOSE.items():
            with self.subTest(language=language):
                self.assertEqual(for_speech(line, language), line)

    def test_the_check_ins_and_closes_are_voiced_exactly_as_written(self) -> None:
        lines = [
            *(pair for check_in in CHECK_INS for pair in check_in.items()),
            *NO_ANSWER_CLOSE.items(),
            *PROMISE_NOTED_CLOSE.items(),
        ]
        for language, line in lines:
            with self.subTest(language=language, line=line):
                self.assertEqual(for_speech(line, language), line)

    def test_money_is_asked_about_with_evvalavu_never_ethana(self) -> None:
        # output/demo/eae5d7d6...json asked both of the first two, with "எவ்வளவு கட்ட
        # முடியும்?" written in its own prompt.
        self.assertEqual(
            for_speech("எத்தன amount இப்போ கட்ட முடியும்னு சொல்லுங்க?", "ta-IN"),
            "எவ்வளவு amount இப்போ கட்ட முடியும்னு சொல்லுங்க?",
        )
        self.assertEqual(
            for_speech("இதுல எத்தன part இப்போ கட்ட முடியும்?", "ta-IN"),
            "இதுல எவ்வளவு இப்போ கட்ட முடியும்?",
        )
        # The money noun is swapped first, and the question word still follows it.
        self.assertEqual(
            for_speech("எத்தனை தொகை கட்டுவீங்க?", "ta-IN"), "எவ்வளவு amount கட்டுவீங்க?"
        )
        self.assertEqual(
            for_speech("எத்தனை ரூபாய் கட்டுவீங்க?", "ta-IN"), "எவ்வளவு ரூபாய் கட்டுவீங்க?"
        )

    def test_things_that_are_counted_keep_ethana(self) -> None:
        for line in (
            "எத்தனை தடவை call பண்ணுவீங்க?",
            "எத்தனை நாள் ஆச்சு?",
            "எத்தன EMI pending?",
            "எத்தனையாவது EMI?",
        ):
            with self.subTest(line=line):
                self.assertEqual(for_speech(line, "ta-IN"), line)
        self.assertEqual(for_speech("எத்தன amount", "en-IN"), "எத்தன amount")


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
        settings = Settings(usage_log_dir="")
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
