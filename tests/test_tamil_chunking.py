"""Where a streaming Tamil reply is cut, and where it must not be.

Every reply here is the kind a collections turn actually produces: code-mixed, with a
figure in it, and punctuated the way a model punctuates Tamil - which is to say
barely. The assertions are about the seam between two chunks, because that seam is
where the synthesizer restarts its prosody and the customer hears a break.
"""

import unittest
from decimal import Decimal

from voice_agent.shared.numbers import balance_phrase
from voice_agent.shared.streaming import SentenceBuffer, TamilSentenceBuffer, segmenter
from voice_agent.shared.tamil import shape_pauses, strength

# One token at a time is not how deltas arrive, but it is the worst case for a buffer
# that has to decide with only what it has been given so far.
STEP = 7


def stream(buffer: TamilSentenceBuffer, text: str, step: int = STEP) -> list:
    """Feed the text in small deltas; return every segment, tail included."""
    segments = []
    for index in range(0, len(text), step):
        segments.extend(buffer.push(text[index : index + step]))
    tail = buffer.flush()
    if tail:
        segments.append(tail)
    return segments


class TamilChunkingTests(unittest.TestCase):
    def test_a_short_closing_question_is_never_sent_on_its_own(self) -> None:
        # The first sentence is too short to be spoken on its own - that is the floor
        # doing its job - and the next full stop is followed only by a short question.
        # Cut there, the question went out as its own synthesis request and was heard
        # as a statement, so it stays in the same breath as the sentence before it.
        segments = stream(
            TamilSentenceBuffer(min_chars=200),
            "வணக்கம் சார், உங்க credit card-ல இப்ப 12,500 ரூபாய் balance இருக்கு. "
            "இன்னைக்குள்ள minimum due கட்டிடுங்க. நான் details சொல்லட்டுமா?",
        )
        self.assertEqual(len(segments), 1)
        self.assertTrue(segments[0].endswith("கட்டிடுங்க. நான் details சொல்லட்டுமா?"))

    def test_the_recorded_reply_keeps_its_question_with_its_sentence(self) -> None:
        # From a live call: two sentences and a 32-character question, which went out
        # as a second synthesis request.
        reply = (
            "சரி Shankar, இந்த account eighteen years-க்கு மேல overdue-ல இருக்கு. "
            "இப்போதைக்கு எவ்வளவு part payment பண்ண முடியும், இல்ல இந்த month "
            "end-க்குள்ள எந்த date-க்குள்ள கட்ட முடியும்னு சொல்லுங்க. "
            "எது உங்களுக்கு வசதியா இருக்கும்?"
        )
        segments = stream(TamilSentenceBuffer(min_chars=200), reply)
        self.assertEqual(len(segments), 1)
        self.assertTrue(segments[0].endswith("எது உங்களுக்கு வசதியா இருக்கும்?"))

    def test_an_object_is_never_left_hanging_without_its_verb(self) -> None:
        # Tamil puts the verb last, so "5,000 ரூபாய் கட்டணும்" is one intonation unit.
        # Cut between the amount and the verb and the first half rises and stops.
        self.assertEqual(strength("ரூபாய்", "கட்டணும்"), 0)
        self.assertEqual(strength("12,500", "ரூபாய்"), 0)
        self.assertEqual(strength("கட்டி", "இருக்கீங்க"), 0)
        self.assertEqual(strength("உங்க", "balance"), 0)

    def test_a_spoken_amount_survives_its_own_grouping_commas(self) -> None:
        # numbers.grouped_words writes an amount with commas inside it, as pauses for
        # the synthesizer. Read as chunk boundaries they would split the figure across
        # two synthesis requests and the customer would hear two different numbers.
        amount = balance_phrase(Decimal("103558.00"), "ta-IN")
        buffer = TamilSentenceBuffer(min_chars=0, soft_max_chars=24)
        segments = stream(buffer, "உங்க account-ல " + amount + " என்பது தான் நிலைமை. ")
        self.assertEqual(len(segments), 1)
        self.assertIn(amount, segments[0])

    def test_a_conditional_clause_closes_a_chunk_and_gains_its_comma(self) -> None:
        # "-ன்னா" is the whole of "if", carried on the last word of the clause. No
        # model writes a comma there; every Tamil speaker pauses there.
        segments = stream(
            TamilSentenceBuffer(min_chars=0, soft_max_chars=40),
            "இன்னைக்குள்ள கட்டலைன்னா அடுத்த மாசம் late fee சேர்ந்துடும் என்பதால "
            "இப்பவே ஒரு part payment பண்ணிடுங்க. ",
        )
        # The chunk ends on the conditional, so its pause is the seam itself; the
        # comma is written only when the clause is followed in the same breath.
        self.assertTrue(segments[0].endswith("கட்டலைன்னா"))
        self.assertTrue(segments[1].startswith("அடுத்த மாசம்"))
        # "என்பதால" subordinates the clause behind it, so it stays with that clause
        # instead of opening the next chunk the way a connective would.
        self.assertEqual(len(segments), 2)
        self.assertIn("சேர்ந்துடும் என்பதால", segments[1])
        self.assertIn("கட்டலைன்னா, அடுத்த", shape_pauses(" ".join(segments)))

    def test_a_connective_opens_the_next_chunk_rather_than_closing_the_last(self) -> None:
        segments = stream(
            TamilSentenceBuffer(min_chars=0, soft_max_chars=50),
            "உங்க payment எங்க records-ல சரியா update ஆயிடுச்சு ஆனால் இந்த மாசத்து "
            "due இன்னும் pending-ல இருக்கு. ",
        )
        self.assertTrue(segments[0].endswith("ஆயிடுச்சு"))
        self.assertTrue(segments[1].startswith("ஆனால்,"))

    def test_a_boundary_at_the_edge_waits_for_the_words_that_confirm_it(self) -> None:
        # The word after a Tamil clause ending is what says whether the clause really
        # ended, so a boundary with nothing behind it yet is not taken.
        buffer = TamilSentenceBuffer(min_chars=0, soft_max_chars=40)
        self.assertEqual(buffer.push("உங்க கடந்த மாசத்து payment வந்திருக்கு"), [])
        self.assertEqual(
            buffer.push(" இந்த மாசத்துக்கு இன்னும் எதுவும் வரலை"),
            ["உங்க கடந்த மாசத்து payment வந்திருக்கு"],
        )

    def test_the_soft_maximum_gives_way_to_the_nearest_safe_boundary(self) -> None:
        # The clause ends at 63 characters and the next safe place is far past the
        # target, so the segment comes in under the soft maximum rather than being
        # cut at it. Nothing is ever cut at a character count while a boundary exists.
        reply = (
            "இந்த மாசத்து minimum due-வ மட்டும் கட்டினா போதும்னு சொல்றேன் "
            "மீதி amount-க்கு நாம ஒரு EMI plan போட்டுக்கலாம். "
        )
        segments = stream(TamilSentenceBuffer(min_chars=0, soft_max_chars=80), reply)
        self.assertLess(len(segments[0]), 80)
        self.assertTrue(segments[0].endswith("சொல்றேன்"))

    def test_the_first_segment_may_close_early_so_the_caller_hears_something_sooner(
        self,
    ) -> None:
        # Nothing is playing while the first segment is buffered, so the floor that
        # keeps a short reply in one breath is relaxed for that segment alone.
        reply = (
            "வணக்கம் சார், உங்க credit card account-ல இப்ப ஒரு pending due இருக்கு. "
            "அத பத்தி கொஞ்சம் பேசலாமா? இப்ப நேரம் இருந்தா ரெண்டு நிமிஷம் மட்டும் "
            "எடுத்துக்குவேன், promise. "
        )
        first = stream(TamilSentenceBuffer(min_chars=200), reply)[0]
        self.assertTrue(first.endswith("பேசலாமா?"))
        self.assertLess(len(first), 200)
        self.assertEqual(SentenceBuffer(min_chars=200).push(reply), [])

    def test_shaping_moves_punctuation_and_never_a_word(self) -> None:
        reply = "ஆனால் நீங்க இன்னைக்கு கட்டலைன்னா அந்த offer போயிடும்"
        shaped = shape_pauses(reply)
        self.assertEqual(shaped.replace(",", ""), reply)
        self.assertEqual(shaped.count(","), 2)

    def test_an_unbreakable_stretch_still_respects_the_socket_bound(self) -> None:
        buffer = TamilSentenceBuffer(max_chars=32, min_chars=0, soft_max_chars=20)
        parts = buffer.push("க" * 100)
        parts.append(buffer.flush())
        self.assertTrue(all(len(part) <= 32 for part in parts))
        self.assertEqual("".join(parts), "க" * 100)

    def test_only_a_tamil_reply_is_chunked_this_way(self) -> None:
        self.assertIsInstance(segmenter("ta-IN", 200), TamilSentenceBuffer)
        self.assertIsInstance(segmenter("en-IN", 200), SentenceBuffer)
        self.assertIsInstance(segmenter("hi-IN", 200), SentenceBuffer)


if __name__ == "__main__":
    unittest.main()
