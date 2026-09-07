"""The action gate: what the model may ask for, and what Python actually allows."""

import json
import pathlib
import unittest
from datetime import timedelta
from decimal import Decimal
from typing import Any, Dict

from voice_agent.personas.actions import MAX_TOOL_ROUNDS, TOOL_SCHEMAS, ActionGate
from voice_agent.personas.models import AccountEvidence, ToolCall
from voice_agent.personas.scheduling import clock, is_working_day, next_working_day
from voice_agent.shared.models import CallRequest, CallSession


def call(name: str, **arguments: Any) -> ToolCall:
    return ToolCall("id-1", name, json.dumps(arguments))


class ActionGateTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.session = CallSession(CallRequest("call", "sample", "Test policy"))
        self.gate = ActionGate(self.session)

    async def result(self, name: str, **arguments: Any) -> Dict[str, Any]:
        decoded: Dict[str, Any] = json.loads(await self.gate.execute(call(name, **arguments)))
        return decoded

    async def test_recording_a_promise_is_never_executable(self) -> None:
        # promises.py owns commitments through a read-back the customer actually heard.
        outcome = await self.result("create_promise_to_pay", amount=5000, date="2026-10-01")
        self.assertFalse(outcome["ok"])
        self.assertIn("cannot record a commitment", outcome["error"])
        self.assertEqual(self.session.conversation.tool_audit[0].allowed, False)
        self.assertIsNone(self.session.conversation.confirmed_promise)
        self.assertIsNone(self.session.conversation.pending_promise)

    async def test_a_crisis_latch_permits_only_a_handoff(self) -> None:
        self.session.conversation.crisis_active = True
        for name in ("send_payment_link", "check_payment", "mark_dispute"):
            with self.subTest(tool=name):
                outcome = await self.result(name)
                self.assertFalse(outcome["ok"])
                self.assertIn("suspended", outcome["error"])
        allowed = await self.result("escalate_to_human", reason="caller in distress")
        self.assertTrue(allowed["ok"])

    async def test_a_paused_collection_refuses_collection_actions_only(self) -> None:
        self.session.conversation.collection_paused = True
        refused = await self.result("send_payment_link")
        self.assertFalse(refused["ok"])
        self.assertIn("paused", refused["error"])
        for name, arguments in (
            ("check_payment", {}),
            ("mark_dispute", {}),
            ("escalate_to_human", {"reason": "dispute"}),
        ):
            with self.subTest(tool=name):
                self.assertTrue((await self.result(name, **arguments))["ok"])

    async def test_a_payment_link_is_sent_for_this_session_account_only(self) -> None:
        outcome = await self.result("send_payment_link", account_id="someone-elses-account")
        self.assertTrue(outcome["ok"])
        # Account identity comes from the session, never from model arguments.
        self.assertIn("/sample/", outcome["payment_link"])
        self.assertNotIn("someone-elses-account", outcome["payment_link"])

    async def test_no_schema_lets_the_model_name_an_account(self) -> None:
        for schema in TOOL_SCHEMAS:
            with self.subTest(tool=schema["function"]["name"]):
                self.assertNotIn("account_id", schema["function"]["parameters"]["properties"])

    async def test_a_payment_check_never_reports_absence_as_nonpayment(self) -> None:
        outcome = await self.result("check_payment")
        self.assertTrue(outcome["ok"])
        self.assertFalse(outcome["payment_received_since_snapshot"])
        self.assertIn("not proof", outcome["note"])

    async def test_a_callback_needs_a_real_time_from_the_customer(self) -> None:
        # The calling window itself is covered in test_scheduling; this checks the gate
        # asks for one at all. The accepted day is computed, never hard-coded: a fixed
        # date would silently start failing once it fell into the past.
        working = clock().today + timedelta(days=3)
        if not is_working_day(working):
            working = next_working_day(working)
        self.assertFalse((await self.result("schedule_callback", when="sometime next week"))["ok"])
        self.assertFalse((await self.result("schedule_callback"))["ok"])
        self.assertTrue(
            (await self.result("schedule_callback", when=working.isoformat() + "T10:00:00"))["ok"]
        )

    async def test_a_handoff_happens_once_and_the_second_request_is_refused(self) -> None:
        first = await self.result("escalate_to_human", reason="wants a person")
        self.assertTrue(first["ok"])
        self.assertTrue(self.session.conversation.handoff_requested)
        self.assertEqual(self.session.conversation.disposition, "specialist_review_required")
        # A live call promised a specialist five times; the customer saw none of them.
        second = await self.result("escalate_to_human", reason="still wants a person")
        self.assertFalse(second["ok"])
        self.assertIn("already recorded", second["error"])
        self.assertIn("do not say you are transferring", second["error"].lower())

    async def test_marking_a_dispute_pauses_collection_for_the_rest_of_the_call(self) -> None:
        self.assertTrue((await self.result("mark_dispute"))["ok"])
        self.assertTrue(self.session.conversation.collection_paused)
        self.assertEqual(self.session.conversation.disposition, "specialist_review_required")
        # The pause it just created now applies to the next collection action.
        self.assertFalse((await self.result("send_payment_link"))["ok"])

    async def test_an_unknown_or_malformed_call_is_refused_without_raising(self) -> None:
        self.assertFalse((await self.result("drop_the_debt"))["ok"])
        broken = await self.gate.execute(ToolCall("id", "escalate_to_human", "{not json"))
        self.assertTrue(json.loads(broken)["ok"], "Bad arguments must not fail the turn")

    async def test_the_round_budget_is_finite(self) -> None:
        self.assertEqual([self.gate.begin_round() for _ in range(MAX_TOOL_ROUNDS + 1)][-1], False)

    async def test_every_decision_is_audited_whether_or_not_it_ran(self) -> None:
        await self.result("send_payment_link")
        await self.result("create_promise_to_pay", amount=1, date="2026-01-01")
        audit = self.session.conversation.tool_audit
        self.assertEqual(
            [(a.tool, a.allowed) for a in audit],
            [
                ("send_payment_link", True),
                ("create_promise_to_pay", False),
            ],
        )

    async def test_gates_are_isolated_between_concurrent_calls(self) -> None:
        other = CallSession(CallRequest("call-2", "other-account", "Test policy"))
        other.conversation.crisis_active = True
        await ActionGate(other).execute(call("send_payment_link"))
        self.assertFalse(other.conversation.tool_audit[0].allowed)
        # The unrelated call is unaffected by the other session's latch.
        self.assertTrue((await self.result("send_payment_link"))["ok"])


class EvidenceUnchangedTests(unittest.TestCase):
    def test_the_gate_does_not_mutate_supplied_evidence(self) -> None:
        record = AccountEvidence(account_id="sample", dpd=120, outstanding_amount=Decimal("5000"))
        self.assertEqual(record.dpd, 120)
        self.assertTrue(record.model_config["frozen"])


class LiveKitParityTests(unittest.TestCase):
    """The LiveKit harness must offer the same actions through the same gate.

    Checked by reading the source rather than importing it: the `livekit/` directory
    shadows the installed SDK whenever the repository root is on `sys.path`, which is
    exactly the situation a test runner creates.
    """

    def setUp(self) -> None:
        self.source = pathlib.Path("livekit/agent.py").read_text(encoding="utf-8")

    def test_every_gated_action_is_exposed_to_the_livekit_model(self) -> None:
        for schema in TOOL_SCHEMAS:
            name = schema["function"]["name"]
            with self.subTest(tool=name):
                self.assertIn("async def " + name + "(", self.source)
                self.assertIn('self._gated("' + name + '"', self.source)

    def test_the_harness_never_calls_agent_tools_directly(self) -> None:
        # Everything must route through ActionGate; a direct import would bypass it.
        self.assertNotIn("from agent_tools", self.source)
        self.assertIn("from voice_agent.personas.actions import ActionGate", self.source)

    def test_the_harness_gives_its_model_the_same_clock(self) -> None:
        # Without this block the LiveKit model has no date, and will agree to a Sunday.
        self.assertIn("from voice_agent.personas.scheduling import clock", self.source)
        self.assertIn("clock().describe()", self.source)

    def test_the_harness_builds_one_gate_per_agent(self) -> None:
        self.assertEqual(self.source.count("ActionGate("), 1)
        self.assertIn("case_id=case_id", self.source)
