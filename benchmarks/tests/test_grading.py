"""Regression fixtures for the Flint response formats."""

import unittest

from benchmarks.grading import grade


class GradeTests(unittest.TestCase):
    def setUp(self):
        self.trial = {"kind": "coding", "expected": [True, 2]}

    def generated(self, text, **fields):
        return grade(self.trial, {"response": {"response": text, **fields}})

    def test_scores_final_json_after_inline_reasoning(self):
        self.assertEqual(
            self.generated('<think>{"answer": [false, 9]}</think>\n```json\n{"answer": [true, 2]}\n```'),
            "passed",
        )
        self.assertEqual(
            self.generated('Unmarked opening reasoning.\n</think>\n{"answer": [true, 2]}'),
            "passed",
        )

    def test_scores_separate_thinking_response(self):
        self.assertEqual(
            self.generated('{"answer": [true, 2]}', thinking="An intermediate answer"),
            "passed",
        )

    def test_scores_direct_json_from_chat(self):
        trial = {"kind": "reasoning", "answer_format": "json", "expected": [381, 1000]}
        self.assertEqual(
            grade(trial, {"response": {"message": {"content": "[381, 1000]", "thinking": "Working"}}}),
            "passed",
        )
        self.assertEqual(
            grade(trial, {"response": {"message": {"content": '{"answer": [381, 1000]}'}}}),
            "incorrect",
        )

    def test_scores_direct_json_string(self):
        trial = {"kind": "coding", "answer_format": "json", "expected": "green"}
        response = {"message": {"content": '```json\n"green"\n```'}}
        self.assertEqual(grade(trial, {"response": response}), "passed")

    def test_distinguishes_invalid_outcomes(self):
        self.assertEqual(self.generated('<think>{"answer": [true, 2]}', done_reason="length"), "truncated")
        self.assertEqual(self.generated('<think>{"answer": [true, 2]}'), "malformed")
        self.assertEqual(self.generated('{"answer": [1, 2]}'), "incorrect")
        self.assertEqual(grade(self.trial, {"error": "timeout"}), "request_error")

    def test_accepts_structured_tool_argument_encodings(self):
        trial = {
            "kind": "tool",
            "expected": [{"name": "read_file", "arguments": {"path": "demo.py"}}],
        }
        for arguments in ({"path": "demo.py"}, '{"path":"demo.py"}'):
            with self.subTest(arguments=arguments):
                response = {"message": {"tool_calls": [
                    {"function": {"name": "read_file", "arguments": arguments}},
                ]}}
                self.assertEqual(grade(trial, {"response": response}), "passed")
        self.assertEqual(grade(trial, {"response": {"message": {"tool_calls": []}}}), "incorrect")


if __name__ == "__main__":
    unittest.main()
