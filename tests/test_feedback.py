import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from agent.classify import classify, extract_json
from agent.route import route
from evals.run_eval import evaluate_answer
from mcp_server import server
from mcp_server.rate_limiter import SimpleLRUCache, InMemoryRateLimiter
from src import rag
from src.retrieve import embed_query
from src.ingest import embed_batch_with_backoff


class FeedbackTests(unittest.TestCase):
    def test_tool_honors_requested_review_count(self):
        with patch("src.rag.retrieve", return_value=[]) as fetch:
            for k in (3, 5, 99):
                result = server.query_reviews_rag("sample packaging question", top_k=k)
                self.assertTrue(result["success"])
                fetch.assert_called_with("sample packaging question", top_k=min(k, 10))
                self.assertEqual(result["sources"], [])
            self.assertEqual(fetch.call_count, 3)

    def test_empty_context_skips_model(self):
        with patch("src.rag.retrieve", return_value=[]), patch("src.rag.generate_answer") as model:
            self.assertIn("I don't know", rag.ask("test")["answer"])
            model.assert_not_called()

    def test_embedding_format(self):
        client = Mock()
        client.models.embed_content.return_value.embeddings = [Mock(values=[1])]
        self.assertEqual(embed_query(client, " taste "), [1])
        client.models.embed_content.assert_called_once_with(
            model="gemini-embedding-2", contents="task: question answering | query: taste")

    def test_ingestion_preserves_review_boundaries(self):
        client = Mock()
        client.models.embed_content.return_value.embeddings = [Mock(values=[1]), Mock(values=[2])]
        self.assertEqual(embed_batch_with_backoff(client, ["a", "b"]), [[1], [2]])
        inputs = client.models.embed_content.call_args.kwargs["contents"]
        self.assertEqual([x.parts[0].text for x in inputs], ["title: none | text: a", "title: none | text: b"])

    def test_critical_bug_routing(self):
        ticket = dict(sentiment="negative", category="bug", urgency="critical",
                      recommended_team="support", reasoning="Checkout unavailable.")
        self.assertEqual(route(extract_json(json.dumps(ticket))),
                         dict(destination="engineering", queue="P0", priority_score=10))

    def test_invalid_model_output(self):
        for text in ('{}', '[]', '{"category":"bad"}', 'no json'):
            with self.assertRaises(ValueError):
                extract_json(text)

    def test_failed_retry_never_routes(self):
        with patch.dict("os.environ", GOOGLE_API_KEY="dummy"), patch("agent.classify.genai.Client") as factory, patch("agent.classify.time.sleep"):
            generate = factory.return_value.models.generate_content
            generate.return_value.text = "{}"
            with self.assertRaises(ValueError):
                classify("broken", [])
            self.assertEqual(generate.call_count, 2)

    def test_cache_promotes_hits(self):
        cache = SimpleLRUCache(max_entries=2)
        cache.set("a", 1)
        cache.set("b", 2)
        self.assertEqual(cache.get("a"), 1)
        cache.set("c", 3)
        self.assertIsNone(cache.get("b"))
        self.assertEqual(cache.get("a"), 1)

    def test_expiration_and_request_limit(self):
        with patch("mcp_server.rate_limiter.time.monotonic") as clock:
            clock.return_value = 0
            limiter = InMemoryRateLimiter(limit=1, window_seconds=60)
            cache = SimpleLRUCache(ttl_seconds=60)
            cache.set("item", "result")
            self.assertTrue(limiter.is_allowed()[0])
            self.assertFalse(limiter.is_allowed()[0])
            clock.return_value = 60
            self.assertIsNone(cache.get("item"))
            self.assertTrue(limiter.is_allowed()[0])

    def test_offline_batch_metrics(self):
        result = server.get_triage_batch_metrics()
        self.assertTrue(result["success"])
        self.assertEqual(result["total_feedback"], sum(result["category_distribution"].values()))

    def test_errors_and_abstentions_are_distinct(self):
        self.assertTrue(evaluate_answer("Error: Request failed", [], [])["failed"])
        self.assertTrue(evaluate_answer("I don’t know", [], [])["punted"])
        self.assertEqual(evaluate_answer("New box", ["new"], ["box", "seal"])["score"], 0.75)

    def test_saved_run_recomputes(self):
        saved = json.loads(Path("evals/results.json").read_text())
        scores = [evaluate_answer(r["answer"], r["expected_themes"], r["must_mention"])
                  for r in saved["results"]]
        self.assertAlmostEqual(sum(s["score"] for s in scores)/len(scores), saved["summary"]["average_score"])
        self.assertEqual(sum(s["punted"] for s in scores), saved["summary"]["punted_count"])
