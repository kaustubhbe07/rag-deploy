import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.main import app
import src.rag_chain as rag_chain
import src.router as router
from src.schemas import SourceCitation


class _FakeLLM:
    """Minimal fake ChatOllama for deterministic router and answer tests."""

    def __init__(self, structured_result=None, raw_text="Fake answer.", stream_tokens=None):
        self.structured_result = structured_result
        self.raw_text = raw_text
        self.stream_tokens = stream_tokens or [raw_text]
        self.invoked_prompts: list[str] = []

    def with_structured_output(self, _schema):
        parent = self

        class _Structured:
            def invoke(self, prompt):
                parent.invoked_prompts.append(prompt)
                if isinstance(parent.structured_result, Exception):
                    raise parent.structured_result
                return parent.structured_result

        return _Structured()

    def invoke(self, prompt):
        self.invoked_prompts.append(prompt)
        return SimpleNamespace(content=self.raw_text)

    def stream(self, prompt):
        self.invoked_prompts.append(prompt)
        for token in self.stream_tokens:
            yield SimpleNamespace(content=token)


class RouterTests(unittest.TestCase):
    def setUp(self):
        router.reset_routes()
        rag_chain.register_default_route_handlers()

    def tearDown(self):
        router.reset_routes()
        rag_chain.register_default_route_handlers()

    def test_fast_path_greeting_routes_to_general_without_llm(self):
        with patch.object(router, "get_router_llm", side_effect=AssertionError("LLM should not be called")):
            decision = router.classify_route("Hello!")
        self.assertEqual(decision.route, "general_query")

    def test_greeting_with_question_does_not_hit_fast_path(self):
        fake_router_llm = _FakeLLM(
            structured_result=router.RouteDecision(route="rag_query", reason="Policy question.")
        )
        with patch.object(router, "get_router_llm", return_value=fake_router_llm):
            decision = router.classify_route("Hi, what is our leave policy?")
        self.assertEqual(decision.route, "rag_query")
        self.assertEqual(len(fake_router_llm.invoked_prompts), 1)

    def test_general_definition_routes_to_general_even_after_rag_history(self):
        history = [
            {"role": "user", "content": "What are the demo standards?"},
            {"role": "assistant", "content": "From Sales_and_Support_Playbook.docx..."},
        ]
        with patch.object(router, "get_router_llm", side_effect=AssertionError("LLM should not be called")):
            decision = router.classify_route(
                "what is the meaning of the staffing level",
                chat_history=history,
            )
        self.assertEqual(decision.route, "general_query")

    def test_anchored_definition_and_pronoun_followup_use_router_llm(self):
        fake_router_llm = _FakeLLM(
            structured_result=router.RouteDecision(route="rag_query", reason="Policy lookup.")
        )
        with patch.object(router, "get_router_llm", return_value=fake_router_llm):
            d1 = router.classify_route("what is the meaning of the staffing level in our policy?")
            d2 = router.classify_route("what does that mean?")
        self.assertEqual(d1.route, "rag_query")
        self.assertEqual(d2.route, "rag_query")
        self.assertEqual(len(fake_router_llm.invoked_prompts), 2)

    def test_explicit_route_override_and_invalid_override(self):
        decision = router.classify_route("Explain TCP", route_override="general_query")
        self.assertEqual(decision.route, "general_query")

        with self.assertRaises(ValueError):
            router.classify_route("Explain TCP", route_override="nonexistent_route")

    def test_unknown_llm_route_falls_back_to_default(self):
        fake_router_llm = _FakeLLM(
            structured_result=router.RouteDecision(route="made_up_route", reason="oops")
        )
        with patch.object(router, "get_router_llm", return_value=fake_router_llm):
            decision = router.classify_route("Tell me about FY2025 revenue")
        self.assertEqual(decision.route, "rag_query")

    def test_registering_new_route_updates_prompt_and_dispatches(self):
        router.register_route(
            router.RouteConfig(
                name="math_helper",
                description="Pure arithmetic or math equation calculations.",
                examples=("Calculate 145 * 28",),
                requires_index=False,
                prepare_fn=lambda q, chat_history=None, k=None: (f"MATH:{q}", [], 0),
            )
        )
        prompt_text = router.format_routes_for_prompt()
        self.assertIn("`math_helper`", prompt_text)

        fake_router_llm = _FakeLLM(
            structured_result=router.RouteDecision(route="math_helper", reason="Arithmetic.")
        )
        fake_answer_llm = _FakeLLM(raw_text="4060")

        with (
            patch.object(router, "get_router_llm", return_value=fake_router_llm),
            patch.object(rag_chain, "get_llm", return_value=fake_answer_llm),
        ):
            res = rag_chain.ask_question("What is 145 * 28?")

        self.assertEqual(res.route, "math_helper")
        self.assertEqual(res.answer, "4060")
        self.assertEqual(res.sources, [])
        self.assertEqual(fake_answer_llm.invoked_prompts[0], "MATH:What is 145 * 28?")

    def test_general_route_works_without_vector_store(self):
        fake_router_llm = _FakeLLM(
            structured_result=router.RouteDecision(route="general_query", reason="General question.")
        )
        fake_answer_llm = _FakeLLM(
            raw_text="TCP is connection-oriented while UDP is connectionless.",
            stream_tokens=["TCP is ", "connection-oriented."],
        )

        with (
            patch.object(router, "get_router_llm", return_value=fake_router_llm),
            patch.object(rag_chain, "get_llm", return_value=fake_answer_llm),
            patch.object(rag_chain, "vector_store_exists", return_value=False),
        ):
            res = rag_chain.ask_question("Difference between TCP and UDP?")
            events = list(rag_chain.ask_question_stream("Difference between TCP and UDP?"))

        self.assertEqual(res.route, "general_query")
        self.assertEqual(res.sources, [])
        self.assertEqual(res.num_chunks, 0)

        self.assertEqual(events[0]["type"], "sources")
        self.assertEqual(events[0]["sources"], [])
        self.assertEqual(events[0]["route"], "general_query")
        self.assertEqual(events[-1]["type"], "done")
        self.assertEqual(events[-1]["route"], "general_query")

    def test_rag_route_uses_retrieval_and_returns_sources(self):
        fake_router_llm = _FakeLLM(
            structured_result=router.RouteDecision(route="rag_query", reason="Document lookup.")
        )
        fake_answer_llm = _FakeLLM(raw_text="Employees get 20 days of annual leave.")
        fake_sources = [SourceCitation(filename="Leave_and_Benefits_Policy.docx", page=1, preview="Annual leave...")]

        with (
            patch.object(router, "get_router_llm", return_value=fake_router_llm),
            patch.object(rag_chain, "get_llm", return_value=fake_answer_llm),
            patch.object(
                rag_chain,
                "_prepare_rag_call",
                return_value=("RAG PROMPT", fake_sources, 1),
            ) as mock_rag,
        ):
            # Re-bind rag_query handler to the patched _prepare_rag_call
            router.bind_route_handler("rag_query", mock_rag)
            res = rag_chain.ask_question("How many annual leave days do we get?")

        self.assertEqual(res.route, "rag_query")
        self.assertEqual(res.num_chunks, 1)
        self.assertEqual(len(res.sources), 1)
        mock_rag.assert_called_once()

    def test_api_query_and_stream_endpoints_expose_route(self):
        fake_answer_llm = _FakeLLM(
            raw_text="Hello! How can I help?",
            stream_tokens=["Hello! ", "How can I help?"],
        )
        client = TestClient(app)

        with patch.object(rag_chain, "get_llm", return_value=fake_answer_llm):
            resp = client.post("/query", json={"question": "Hi!"})
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["route"], "general_query")
            self.assertEqual(body["sources"], [])

            stream_resp = client.post("/query/stream", json={"question": "Hi!"})
            self.assertEqual(stream_resp.status_code, 200)
            self.assertIn("event: sources", stream_resp.text)
            self.assertIn('"route": "general_query"', stream_resp.text)

            bad_resp = client.post("/query", json={"question": "Hi!", "route": "invalid"})
            self.assertEqual(bad_resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
