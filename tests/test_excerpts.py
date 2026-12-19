import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chromadb

from src.excerpts import search
from src.rag import ask


class ExcerptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.db = Path(cls.tmp.name) / "chroma.sqlite3"
        client = chromadb.PersistentClient(path=cls.tmp.name)
        client.create_collection("reviews").add(
            ids=["food", "ticket", "other"],
            embeddings=[[0.1, 0.2], [0.2, 0.1], [0.2, 0.3]],
            documents=["Nice. Packaging was sturdy.", "Packaging bug", "Perfect coffee."],
            metadatas=[{"Score": 5, "Text": "Nice. Packaging was sturdy.", "Summary": "Good"},
                       {"source": "synthetic"}, {"Score": 4, "Text": "Perfect coffee."}],
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_rated_reviews_only(self):
        self.assertEqual([x["id"] for x in search("PACKAGING?", 5, self.db)], ["food"])
        self.assertEqual(search("zebra", 3, self.db), [])

    def test_failed_provider_returns_evidence_without_leaking_error(self):
        with patch("src.rag.retrieve", side_effect=RuntimeError("API key private-value")), patch(
            "src.excerpts.search", side_effect=lambda q, k: search(q, k, self.db)
        ):
            result = ask("packaging", allow_fallback=True)
            self.assertEqual(result["answer"], "[1] (5/5) Packaging was sturdy.")
            self.assertNotIn("private-value", str(result))
            self.assertEqual(result["mode"], "keyword")
            with self.assertRaises(RuntimeError):
                ask("packaging")

    def test_generation_failure_preserves_semantic_results(self):
        docs = search("coffee", 1, self.db)
        with patch("src.rag.retrieve", return_value=docs), patch("src.rag.generate_answer", side_effect=RuntimeError("429")):
            result = ask("coffee", allow_fallback=True)
            self.assertEqual(result["mode"], "vector_excerpts")
            self.assertEqual(result["sources"], docs)
            self.assertEqual(result["answer"], "[1] (4/5) Perfect coffee.")

    @unittest.skipUnless(Path("chroma_db/chroma.sqlite3").is_file(), "requires bundled index")
    def test_packaging_search_on_bundled_snapshot(self):
        hits = search("What are common complaints about packaging?", 3)
        self.assertGreater(len(hits), 0)
        self.assertLessEqual(len(hits), 3)
        self.assertTrue(all("packaging" in hit["document"].lower() for hit in hits))

    def test_complaint_query_keeps_the_topic(self):
        samples = [
            ("No complaints about the packaging.", 5),
            ("Easy packaging.", 5),
            ("My complaints are about slow service.", 1),
            ("Quick delivery.<br />Packaging ripped open.", 2),
        ]
        rows = [{"document": text, "metadata": {"Score": rating}} for text, rating in samples]
        with patch("src.excerpts.read_reviews", return_value=rows):
            hits = search("What are common complaints about packaging?", 5)
            self.assertEqual(hits, [rows[-1]])
            from src.excerpts import excerpts
            self.assertEqual(excerpts("packaging complaints", hits, "keyword")["answer"],
                             "[1] (2/5) Packaging ripped open.")
