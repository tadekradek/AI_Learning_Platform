import unittest
from types import SimpleNamespace
from unittest.mock import patch

from finance_notebook.database import ChatEntry, Topic
from finance_notebook.openai_service import create_reply


class OpenAIServiceTests(unittest.TestCase):
    @patch("finance_notebook.openai_service.OpenAI")
    def test_request_includes_topic_context_history_and_token_limit(self, openai_class) -> None:
        openai_class.return_value.responses.create.return_value = SimpleNamespace(
            output_text="A response",
            usage=SimpleNamespace(input_tokens=18, output_tokens=9),
        )
        history = [
            ChatEntry(
                id=1,
                topic_id=2,
                question="Previous question",
                answer="Previous answer",
                model="gpt-4.1",
                input_tokens=5,
                output_tokens=4,
                created_at="2026-01-01T00:00:00+00:00",
            )
        ]

        reply = create_reply(
            api_key="test-key",
            model="gpt-4.1-mini",
            max_output_tokens=384,
            topic_path=[Topic(1, "Linear Regression", None), Topic(2, "OLS", 1)],
            history=history,
            question="Current question",
        )

        openai_class.assert_called_once_with(api_key="test-key")
        request = openai_class.return_value.responses.create.call_args.kwargs
        self.assertEqual(request["model"], "gpt-4.1-mini")
        self.assertEqual(request["max_output_tokens"], 384)
        self.assertIn("Linear Regression / OLS", request["instructions"])
        self.assertIn("Previous question", request["input"])
        self.assertIn("Current question", request["input"])
        self.assertEqual(reply.answer, "A response")
        self.assertEqual(reply.input_tokens, 18)
        self.assertEqual(reply.output_tokens, 9)

    @patch("finance_notebook.openai_service.OpenAI")
    def test_custom_and_blank_instructions_are_sent_verbatim(self, openai_class) -> None:
        openai_class.return_value.responses.create.return_value = SimpleNamespace(
            output_text="A response",
            usage=SimpleNamespace(input_tokens=2, output_tokens=1),
        )

        for instructions in ("Explain briefly.\nUse a simple example.", ""):
            create_reply(
                api_key="test-key",
                model="gpt-4o-mini",
                max_output_tokens=100,
                topic_path=[Topic(1, "Black-Scholes Model", None)],
                history=[],
                question="What is delta?",
                instructions=instructions,
            )

        requests = openai_class.return_value.responses.create.call_args_list
        self.assertEqual(
            [call.kwargs["instructions"] for call in requests],
            ["Explain briefly.\nUse a simple example.", ""],
        )


if __name__ == "__main__":
    unittest.main()
