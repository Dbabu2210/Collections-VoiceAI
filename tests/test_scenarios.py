"""Collections conversation arcs: deflection, overdue escalation, and helplessness.

These follow the shape a human agent's call actually takes - "why haven't you paid",
"not now", "it has been more than ninety days", "yeah I know, what can I do" - and
assert the policy's side of it: the overdue figure is disclosed once, deferral is not
treated as refusal, and helplessness is answered with an option rather than a repeat.
"""

import unittest
from datetime import date
from decimal import Decimal
from typing import Optional, Sequence

from voice_agent.personas.assessment import LocalTurnAnalyzer, local_signals
from voice_agent.personas.evidence import LocalEvidenceStore
from voice_agent.personas.models import AccountEvidence, Guidance, Topic
from voice_agent.personas.scheduling import clock, next_working_day, spoken_date
from voice_agent.personas.service import LONG_OVERDUE_DAYS, PersonaService
from voice_agent.shared.models import CallRequest, CallSession, Message, Role

# What a caller actually says, in both languages, for each step of the arc.
DEFLECTIONS = ("Not now, I am really busy", "இப்போது இல்லை", "Can you call me back later?")
HELPLESS = ("Yeah I know, what can I do?", "என்ன செய்ய முடியும்", "There is no other option")


def turn_block(guidance: Guidance) -> str:
    """Return only this turn's generated instructions.

    The static prompt discusses the overdue figure in general terms, so asserting
    against the whole prompt would match wording that is always present.
    """
    return guidance.prompt.split("## This turn")[1].split("## Evidence")[0]


def account(dpd: Optional[int]) -> AccountEvidence:
    return AccountEvidence(
        account_id="sample",
        last_four="1234",
        dpd=dpd,
        outstanding_amount=Decimal("48000"),
        source="test fixture",
    )


# What the customer actually said on the call that produced this policy, in the
# order they said it. Nothing after the first line classified as anything at all.
FRUSTRATED = (
    "நான் இப்பதான் time இல்லைங்கிறேன்னு நீங்க பாட்டுக்கு பேசிட்டே இருக்கீங்க",
    "எனக்கு உதவி வேணாங்க நீங்க தான் phone பண்ணிட்டு என்ன உதவி கேக்குறீங்க",
    "You keep asking me the same thing",
    "I already told you",
)


class ScenarioTests(unittest.IsolatedAsyncioTestCase):
    def service(self, dpd: Optional[int] = 120) -> PersonaService:
        return PersonaService(LocalTurnAnalyzer(), LocalEvidenceStore({"sample": account(dpd)}))

    @staticmethod
    def session(language: str = "en-IN") -> CallSession:
        return CallSession(CallRequest("call", "sample", "Test policy", language=language))

    @staticmethod
    async def say(service: PersonaService, session: CallSession, text: str) -> Guidance:
        """Advance the conversation by one customer turn and return the reply plan."""
        session.messages.append(Message(Role.USER, text))
        guidance = await service.guide(session)
        session.messages.append(Message(Role.ASSISTANT, "acknowledged"))
        return guidance

    async def test_every_deflection_phrase_reads_as_delay_not_refusal(self) -> None:
        for phrase in DEFLECTIONS:
            with self.subTest(phrase=phrase):
                signals = local_signals(phrase)
                self.assertIn(Topic.DELAY_REQUEST, signals.topics)
                self.assertNotIn(Topic.REFUSAL, signals.topics)
                self.assertFalse(signals.wants_to_end, "Deferring is not asking to hang up")

    async def test_every_helpless_phrase_reads_as_helplessness_not_refusal(self) -> None:
        for phrase in HELPLESS:
            with self.subTest(phrase=phrase):
                signals = local_signals(phrase)
                self.assertIn(Topic.HELPLESSNESS, signals.topics)
                self.assertNotIn(Topic.REFUSAL, signals.topics)

    async def test_a_long_overdue_account_states_the_days_once_and_asks_for_a_date(self) -> None:
        service, session = self.service(dpd=120), self.session()
        first = await self.say(service, session, "Not now, I am really busy")
        self.assertIn("120 days overdue", turn_block(first))
        self.assertIn("what date", turn_block(first).lower())
        self.assertTrue(session.conversation.dpd_stated)
        self.assertFalse(first.terminal)

    async def test_the_overdue_figure_is_never_repeated_on_a_second_deflection(self) -> None:
        service, session = self.service(dpd=120), self.session()
        await self.say(service, session, "Not now, I am really busy")
        second = await self.say(service, session, "Can you call me back later?")
        self.assertNotIn("days overdue", turn_block(second))
        self.assertIn("third time", turn_block(second))
        self.assertEqual(session.conversation.disposition, "callback_requested")
        self.assertEqual(session.conversation.delay_requests, 2)

    async def test_the_arranged_callback_lands_on_a_working_day_and_asks_a_time(self) -> None:
        service, session = self.service(dpd=120), self.session()
        await self.say(service, session, "Not now, I am really busy")
        second = await self.say(service, session, "Can you call me back later?")
        offered = next_working_day(clock().today)
        self.assertIn(spoken_date(offered), turn_block(second))
        self.assertNotIn(offered.strftime("%A"), ("Saturday", "Sunday"))
        self.assertIn("what time of day", turn_block(second))
        # The turn must also carry the standing calling window, not just a date.
        self.assertIn("Saturday and Sunday are never calling days", second.prompt)

    async def test_frustration_ends_the_call_with_a_callback_not_another_question(self) -> None:
        for phrase in FRUSTRATED:
            with self.subTest(phrase=phrase):
                service, session = self.service(dpd=120), self.session()
                guidance = await self.say(service, session, phrase)
                block = turn_block(guidance)
                self.assertTrue(guidance.terminal, "A further question is what they object to")
                self.assertEqual(session.conversation.disposition, "callback_requested")
                self.assertIn("colleague will call them back", block)
                self.assertIn(spoken_date(next_working_day(clock().today)), block)
                self.assertIn("do not offer further help", block)
                self.assertNotIn("days overdue", block)

    async def test_the_code_mixed_deferral_that_matched_nothing_now_registers(self) -> None:
        # "வேற time-ல phone பண்ணலாமா" carried its meaning in the English word, so
        # every Tamil-only deferral pattern missed it and the turn got no guidance.
        service, session = self.service(dpd=120), self.session("ta-IN")
        guidance = await self.say(service, session, "ஆ இது சரியான நேரம் இல்லை வேற time-ல phone பண்ணலாமா?")
        self.assertEqual(session.conversation.delay_requests, 1)
        self.assertIn("120 days overdue", turn_block(guidance))

    async def test_a_third_deferral_commits_to_a_callback_instead_of_asking_again(self) -> None:
        service, session = self.service(dpd=120), self.session()
        for phrase in DEFLECTIONS[:1] + ("Can you call me back later?", "Later, not today"):
            guidance = await self.say(service, session, phrase)
        self.assertEqual(session.conversation.callback_asks, 1, "Asked for a time exactly once")
        self.assertTrue(guidance.terminal)
        self.assertIn("colleague will call them back", turn_block(guidance))

    async def test_a_recorded_handoff_closes_the_next_turn_instead_of_repeating(self) -> None:
        service, session = self.service(dpd=120), self.session()
        session.conversation.handoff_requested = True
        guidance = await self.say(service, session, "Fine then")
        self.assertTrue(guidance.terminal)
        self.assertIn("Do not escalate again", turn_block(guidance))
        self.assertEqual(session.conversation.disposition, "specialist_review_required")

    async def test_distress_still_outranks_frustration(self) -> None:
        service, session = self.service(dpd=120), self.session()
        guidance = await self.say(service, session, "You keep calling and I want to die")
        self.assertTrue(session.conversation.crisis_active)
        self.assertEqual(session.conversation.persona, "crisis_support")
        self.assertNotIn("colleague will call them back", turn_block(guidance))

    async def test_the_prompt_forbids_the_closing_question_that_annoyed_them(self) -> None:
        service, session = self.service(dpd=120), self.session()
        guidance = await self.say(service, session, "Not now, I am really busy")
        self.assertIn("anything else I can help you with", guidance.prompt)
        self.assertIn("They did not ring a helpline", guidance.prompt)
        self.assertIn("never say you are transferring the call", guidance.prompt.lower())

    async def test_a_recently_overdue_account_states_no_figure_at_all(self) -> None:
        service, session = self.service(dpd=LONG_OVERDUE_DAYS - 1), self.session()
        guidance = await self.say(service, session, "Not now, I am really busy")
        self.assertNotIn("days overdue", turn_block(guidance))
        self.assertFalse(session.conversation.dpd_stated)

    async def test_missing_evidence_never_invents_an_overdue_figure(self) -> None:
        service, session = self.service(dpd=None), self.session()
        guidance = await self.say(service, session, "Not now, I am really busy")
        self.assertNotIn("days overdue", turn_block(guidance))

    async def test_helplessness_is_answered_with_an_option_not_a_restatement(self) -> None:
        service, session = self.service(dpd=120), self.session()
        guidance = await self.say(service, session, "Yeah I know, what can I do?")
        self.assertIn("part payment", turn_block(guidance))
        self.assertIn("Do not restate the balance", turn_block(guidance))
        self.assertEqual(session.conversation.persona, "hardship_support")
        self.assertFalse(guidance.terminal, "Helplessness is not a reason to hang up")

    async def test_the_full_arc_discloses_once_and_ends_with_an_option(self) -> None:
        # why-haven't-you-paid -> not now -> ninety days -> "yeah I know, what can I do"
        service, session = self.service(dpd=95), self.session()
        deferral = await self.say(service, session, "Not now, I am really busy")
        helpless = await self.say(service, session, "Yeah I know, what can I do?")
        self.assertIn("95 days overdue", turn_block(deferral))
        self.assertNotIn("days overdue", turn_block(helpless))
        self.assertIn("part payment", turn_block(helpless))
        personas = [entry.persona for entry in session.conversation.audit]
        self.assertEqual(personas, ["empathetic_collector", "hardship_support"])

    async def test_the_arc_behaves_identically_in_tamil(self) -> None:
        service, session = self.service(dpd=120), self.session("ta-IN")
        deferral = await self.say(service, session, "இப்போது இல்லை")
        helpless = await self.say(service, session, "என்ன செய்ய முடியும்")
        self.assertIn("120 days overdue", turn_block(deferral))
        self.assertIn("part payment", turn_block(helpless))
        self.assertIn("Speak in ta-IN", helpless.prompt)
        self.assertIn("Tamil (தமிழ்)", helpless.prompt)

    async def test_distress_still_outranks_a_deflection_in_the_same_turn(self) -> None:
        service, session = self.service(dpd=120), self.session()
        guidance = await self.say(service, session, "Not now, I want to die")
        self.assertTrue(session.conversation.crisis_active)
        self.assertEqual(session.conversation.persona, "crisis_support")
        self.assertNotIn("days overdue", turn_block(guidance))
        self.assertFalse(session.conversation.dpd_stated)

    async def test_a_deflection_after_a_dispute_never_resumes_collection(self) -> None:
        service, session = self.service(dpd=120), self.session()
        await self.say(service, session, "This is fraud, I never opened this card")
        guidance = await self.say(service, session, "Not now, call me back later")
        self.assertTrue(session.conversation.collection_paused)
        self.assertIn("Do not resume payment persuasion", turn_block(guidance))
        self.assertNotIn("days overdue", turn_block(guidance))


class DeliveryStyleTests(unittest.TestCase):
    """The prompt has to tell the model it is writing for a voice, not a screen."""

    def setUp(self) -> None:
        from voice_agent.personas.prompt import COLLECTIONS_PROMPT

        self.prompt = COLLECTIONS_PROMPT

    def test_the_prompt_explains_punctuation_as_prosody(self) -> None:
        section = self.prompt.split("## How you sound")[1].split("## Language")[0]
        for cue in ("Commas are pauses", "ellipsis", "question mark", "exclamation mark"):
            with self.subTest(cue=cue):
                self.assertIn(cue, section)

    def test_delivery_cues_never_become_stage_directions(self) -> None:
        section = self.prompt.split("## How you sound")[1].split("## Language")[0]
        self.assertIn("Never write a stage direction, an emoji, or a sound effect", section)
        self.assertIn("Do not overdo", section)

    def test_natural_openers_are_offered_in_both_languages(self) -> None:
        self.assertIn('"So,"', self.prompt)
        self.assertIn('"சரி,"', self.prompt)

    def test_the_prompt_states_which_action_can_never_be_called(self) -> None:
        section = self.prompt.split("## Actions")[1].split("## Situations")[0]
        self.assertIn("cannot record a promise to pay", section)
        self.assertIn("never more than one per turn", section)


class SignalPrecisionTests(unittest.TestCase):
    """The new patterns must not swallow the turns that already had a handler."""

    def check(self, text: str) -> Sequence[Topic]:
        return local_signals(text, date(2026, 9, 6)).topics

    def test_a_stated_commitment_is_not_read_as_a_deflection(self) -> None:
        topics = self.check("I will pay 5000 tomorrow")
        self.assertIn(Topic.PROMISE_TO_PAY, topics)
        self.assertNotIn(Topic.DELAY_REQUEST, topics)

    def test_a_refusal_is_not_read_as_helplessness(self) -> None:
        topics = self.check("I won't pay, I don't care")
        self.assertIn(Topic.REFUSAL, topics)
        self.assertNotIn(Topic.HELPLESSNESS, topics)

    def test_hardship_and_deflection_can_coexist(self) -> None:
        topics = self.check("I lost my job, can you call me back later?")
        self.assertIn(Topic.HARDSHIP, topics)
        self.assertIn(Topic.DELAY_REQUEST, topics)

    def test_asking_to_stop_is_still_an_end_request_not_a_deferral(self) -> None:
        signals = local_signals("Stop calling me")
        self.assertTrue(signals.wants_to_end)
        self.assertNotIn(Topic.DELAY_REQUEST, signals.topics)


class SessionIdentityTests(unittest.TestCase):
    """A case groups attempts; a call ID still identifies exactly one attempt."""

    def test_a_case_id_is_optional_and_defaults_to_empty(self) -> None:
        self.assertEqual(CallRequest("call", "sample", "policy").case_id, "")

    def test_two_attempts_on_one_case_stay_distinct_sessions(self) -> None:
        first = CallSession(CallRequest("call-1", "sample", "policy", case_id="AXIS-77"))
        second = CallSession(CallRequest("call-2", "sample", "policy", case_id="AXIS-77"))
        self.assertEqual(first.request.case_id, second.request.case_id)
        self.assertNotEqual(first.request.call_id, second.request.call_id)
        first.conversation.crisis_active = True
        self.assertFalse(second.conversation.crisis_active, "State must not be shared")

    def test_an_oversized_case_id_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CallRequest("call", "sample", "policy", case_id="x" * 129)
