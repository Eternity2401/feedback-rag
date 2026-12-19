"""Read-only lexical retrieval over the bundled Chroma SQLite snapshot."""
from contextlib import closing
import math
import re
import sqlite3
from collections import Counter

from src.retrieve import CHROMA_DIR

STOP = set("a about an and are at be by can common customers do does for from has how i in is it of on or product reviews say the these this to was what where which with would".split())


def words(text):
    return [word for word in re.findall(r"\w+", text.casefold()) if word not in STOP]


def read_reviews(path):
    # No vector client, migrations, API key or downloads needed. Only read rated reviews.
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("""
            SELECT e.embedding_id, body.string_value, title.string_value, score.int_value
            FROM embeddings e
            JOIN embedding_metadata body ON body.id = e.id AND body.key = 'Text'
            JOIN embedding_metadata score ON score.id = e.id AND score.key = 'Score'
            LEFT JOIN embedding_metadata title ON title.id = e.id AND title.key = 'Summary'
            WHERE score.int_value BETWEEN 1 AND 5 AND body.string_value IS NOT NULL
            ORDER BY e.id
        """)
        return [{"id": id_, "document": text, "distance": None,
                 "metadata": {"Summary": title or "Review", "Text": text, "Score": score}}
                for id_, text, title, score in rows]


def search(query, k, path=CHROMA_DIR / "chroma.sqlite3"):
    terms = set(words(query))
    if not terms:
        return []
    reviews = read_reviews(path)
    if not reviews:
        raise ValueError("No rated reviews in this index")
    counts = [Counter(words(r["document"])) for r in reviews]
    df = Counter(term for counts_i in counts for term in terms.intersection(counts_i))
    average = sum(c.total() for c in counts) / len(counts) or 1
    # BM25 with k1=1.2 and b=0.75. An unmatched query must never get arbitrary hits.
    def score(c):
        norm = 1.2 * (0.25 + 0.75 * c.total() / average)
        return sum(math.log((len(reviews) + 1) / (df[t] + 0.5)) * 2.2 * c[t] / (c[t] + norm)
                   for t in sorted(terms) if c[t])

    ranked = sorted(zip(map(score, counts), reviews), key=lambda pair: -pair[0])
    return [r for value, r in ranked if value > 0][:k]


def excerpts(question, reviews, mode):
    terms = set(words(question))
    lines = []
    for i, review in enumerate(reviews, 1):
        text = review["metadata"].get("Text") or review["document"]
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        best = max(sentences, key=lambda s: len(terms.intersection(words(s))))
        lines.append(f"[{i}] {best[:350]}" + ("…" if len(best) > 350 else ""))
    return {"question": question, "mode": mode, "sources": reviews,
            "answer": "\n\n".join(lines) or "No matching reviews found. Try different keywords."}
