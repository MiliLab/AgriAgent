"""Run the public decision-gate checks without model files or a test dataset."""

import unittest

from new_agent.decision import decide
from new_agent.files import config
from new_agent.review import parse_vote


class ReviewDecisionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.aliases = config("answer_aliases.json")
        cls.first = cls.aliases["apple black rot"]
        cls.other = cls.aliases["grape black rot"]
        cls.trace = {
            "prediction": "<think>Comparing candidates.</think><answer>apple black rot</answer>"
        }

    def decide_votes(self, first_letter, second_letter, *, finish="stop", trace=None):
        options = [self.first, self.other]
        votes = []
        for order, letter, reason in [
            (options, first_letter, "stop"),
            (options[::-1], second_letter, finish),
        ]:
            message = {
                "content": f"EVIDENCE: A visible feature differs. \nCHOICE: {letter}"
            }
            votes.append(
                parse_vote({"message": message, "finish_reason": reason}, order)
            )
        review = {"options": [{"code": code} for code in options], "votes": votes}
        return decide(self.trace if trace is None else trace, review, self.aliases)

    def test_reverse_order(self):
        self.assertEqual(
            self.decide_votes("B", "A"),
            {"step1_code": self.first, "final_code": self.other},
        )

    def test_fallback(self):
        for a, b, finish in [
            ("B", "B", "stop"),
            ("B", "UNCLEAR", "stop"),
            ("B", "A", "length"),
            ("?", "A", "stop"),
        ]:
            with self.subTest(a=a, b=b, finish=finish):
                self.assertEqual(
                    self.decide_votes(a, b, finish=finish)["final_code"], self.first
                )
        for flag in ["error", "protocol_error"]:
            trace = {**self.trace, flag: "failed"}
            self.assertEqual(
                self.decide_votes("B", "A", trace=trace)["final_code"], self.first
            )
        for answer in ["apple leaf scab", "INSUFFICIENT_EVIDENCE"]:
            result = self.decide_votes(
                "B", "A", trace={"prediction": f"<answer>{answer}</answer>"}
            )
            self.assertEqual(result["final_code"], self.aliases.get(answer))
        self.assertEqual(decide(self.trace, {}, self.aliases)["final_code"], self.first)


if __name__ == "__main__":
    unittest.main()
