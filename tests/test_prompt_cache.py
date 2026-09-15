"""Request ordering that keeps the provider's reusable prefix long and stable."""

import unittest
from datetime import date
from typing import Sequence

from voice_agent.config import Settings
from voice_agent.orchestration.orchestrator import Orchestrator
from voice_agent.personas.models import Guidance
from voice_agent.personas.prompts_new import ENGLISH_PROMPT, TAMIL_PROMPT
from voice_agent.providers.factory import Providers
from voice_agent.shared.models import CallRequest, CallSession, Message, Role


def _session() -> CallSession:
    return CallSession(CallRequest("call", "account", "Static call policy.", language="en-IN"))


def _engine(position: str = "trailing") -> Orchestrator:
    settings = Settings(turn_prompt_position=position, usage_log_dir="")
    return Orchestrator(Providers(object(), object(), object()), settings)  # type: ignore[arg-type]


def _prefix(first: Sequence[Message], second: Sequence[Message]) -> int:
    """Return how many leading messages the two requests share exactly."""
    shared = 0
    for left, right in zip(first, second):
        if left.role is not right.role or left.content != right.content:
            break
        shared += 1
    return shared


class PromptCacheTests(unittest.TestCase):
    def test_the_static_prompt_leads_and_the_turn_block_trails(self) -> None:
        session = _session()
        session.messages.append(Message(Role.USER, "hello"))
        messages = _engine()._history(session, Guidance(ENGLISH_PROMPT, turn="\n## This turn"))
        self.assertEqual([m.role for m in messages], [Role.SYSTEM, Role.USER, Role.SYSTEM])
        self.assertTrue(messages[0].content.startswith("Static call policy."))
        self.assertIn(ENGLISH_PROMPT, messages[0].content)
        # The volatile half must not appear in the leading message at all: one copy
        # of it there would break the prefix for every later turn.
        self.assertNotIn("## This turn", messages[0].content)
        self.assertEqual(messages[-1].content, "\n## This turn")

    def test_the_prefix_grows_with_the_conversation(self) -> None:
        session = _session()
        engine = _engine()
        session.messages.append(Message(Role.USER, "hello"))
        first = engine._history(
            session, Guidance(ENGLISH_PROMPT, turn="clock 10:15\nask a date")
        )
        session.messages.append(Message(Role.ASSISTANT, "Hello, is now a good time?"))
        session.messages.append(Message(Role.USER, "I can pay five thousand"))
        second = engine._history(
            session, Guidance(ENGLISH_PROMPT, turn="clock 10:16\nread it back")
        )
        # Everything except the new turn block is reused: system prompt plus the
        # whole conversation as it stood on the previous request.
        self.assertEqual(_prefix(first, second), 2)
        self.assertEqual(len(first), 3)
        self.assertEqual(len(second), 5)

    def test_leading_position_reproduces_the_previous_single_message_shape(self) -> None:
        session = _session()
        session.messages.append(Message(Role.USER, "hello"))
        guidance = Guidance(ENGLISH_PROMPT, turn="\n\n## Right now\n10:15")
        messages = _engine("leading")._history(session, guidance)
        self.assertEqual([m.role for m in messages], [Role.SYSTEM, Role.USER])
        self.assertEqual(
            messages[0].content,
            "Static call policy.\n\n" + ENGLISH_PROMPT + "\n\n## Right now\n10:15",
        )

    def test_leading_position_breaks_the_prefix_after_the_system_prompt(self) -> None:
        session = _session()
        engine = _engine("leading")
        session.messages.append(Message(Role.USER, "hello"))
        first = engine._history(session, Guidance(ENGLISH_PROMPT, turn="clock 10:15"))
        session.messages.append(Message(Role.ASSISTANT, "Hello."))
        session.messages.append(Message(Role.USER, "I can pay"))
        second = engine._history(session, Guidance(ENGLISH_PROMPT, turn="clock 10:16"))
        # The very first message already differs, so nothing at all is reused. This
        # is what the old shape cost on every turn of every call.
        self.assertEqual(_prefix(first, second), 0)

    def test_a_guidance_without_a_turn_block_stays_one_system_message(self) -> None:
        session = _session()
        session.messages.append(Message(Role.USER, "hello"))
        messages = _engine()._history(session, Guidance(""))
        self.assertEqual([m.role for m in messages], [Role.SYSTEM, Role.USER])

    def test_an_unknown_position_is_rejected_at_configuration_time(self) -> None:
        with self.assertRaises(ValueError):
            Settings(turn_prompt_position="middle")


class ServiceSplitTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_static_half_holds_no_clock_evidence_or_instructions(self) -> None:
        from voice_agent.personas.assessment import LocalTurnAnalyzer
        from voice_agent.personas.evidence import LocalEvidenceStore
        from voice_agent.personas.models import AccountEvidence
        from voice_agent.personas.service import PersonaService

        evidence = AccountEvidence(account_id="account", last_four="4321", dpd=120)
        service = PersonaService(LocalTurnAnalyzer(), LocalEvidenceStore({"account": evidence}))
        session = _session()
        session.messages.append(Message(Role.USER, "how much do I owe?"))
        guidance = await service.guide(session)

        self.assertEqual(guidance.prompt, ENGLISH_PROMPT)
        # The clock is the reason the old prompt could not be cached for a whole
        # minute, let alone a whole call.
        self.assertNotIn("## Right now", guidance.prompt)
        self.assertIn("## Right now", guidance.turn)
        self.assertIn("## This turn", guidance.turn)
        self.assertIn("## Evidence", guidance.turn)

    async def test_the_static_half_is_identical_across_two_turns(self) -> None:
        from voice_agent.personas.assessment import LocalTurnAnalyzer
        from voice_agent.personas.evidence import LocalEvidenceStore
        from voice_agent.personas.models import AccountEvidence
        from voice_agent.personas.service import PersonaService

        evidence = AccountEvidence(account_id="account", last_four="4321", dpd=120)
        service = PersonaService(LocalTurnAnalyzer(), LocalEvidenceStore({"account": evidence}))
        session = _session()
        session.messages.append(Message(Role.USER, "how much do I owe?"))
        first = await service.guide(session)
        session.messages.append(Message(Role.ASSISTANT, "Fifty thousand rupees."))
        session.messages.append(Message(Role.USER, "I can pay ten thousand"))
        second = await service.guide(session)
        # The static half is what the cache depends on, and it must be byte-identical
        # turn after turn. The volatile half may or may not differ on a given pair of
        # turns; what matters is that none of it leaks into the half above.
        self.assertEqual(first.prompt, second.prompt)
        self.assertEqual(first.prompt, ENGLISH_PROMPT)
        self.assertNotIn("Asia/Kolkata", first.prompt)

    async def test_the_static_half_follows_the_callers_language(self) -> None:
        from voice_agent.personas.assessment import LocalTurnAnalyzer
        from voice_agent.personas.evidence import LocalEvidenceStore
        from voice_agent.personas.models import AccountEvidence
        from voice_agent.personas.service import PersonaService
        from voice_agent.shared.language import apply_transcript_language
        from voice_agent.shared.models import Transcript

        evidence = AccountEvidence(account_id="account", last_four="4321", dpd=120)
        service = PersonaService(LocalTurnAnalyzer(), LocalEvidenceStore({"account": evidence}))
        # Opened in Tamil, as `--language ta-IN` does, to a caller who answers in English.
        session = CallSession(CallRequest("call", "account", "Static call policy.", language="ta-IN"))
        session.messages.append(Message(Role.USER, "வணக்கம்"))
        self.assertEqual((await service.guide(session)).prompt, TAMIL_PROMPT)
        said = "Sorry, I don't follow Tamil, can we talk in English please"
        apply_transcript_language(session, Transcript(said, "en-IN"))
        session.messages.append(Message(Role.USER, said))
        english = await service.guide(session)
        self.assertEqual(session.language, "en-IN")
        # Replaced, not merely re-ordered: nothing of the Tamil prompt is left in front.
        self.assertEqual(english.prompt, ENGLISH_PROMPT)
        # A language with no prompt of its own is answered under the English one.
        session.language = "hi-IN"
        self.assertEqual((await service.guide(session)).prompt, ENGLISH_PROMPT)


if __name__ == "__main__":
    unittest.main()
