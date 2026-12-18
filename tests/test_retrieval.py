import math
import shutil
import tempfile
import unittest
from pathlib import Path

import isolate  # noqa: F401  (must precede any nexus import)

from nexus.loaders import chunk_text
from nexus.retrieve import Retriever, tokenize


def fake_counter(text: str) -> int:
    """Deterministic stand-in for the real tokenizer.

    Chunking invariants shouldn't depend on downloading a model, so these
    tests count whitespace words instead.
    """
    return len(text.split())


class TokenizeTests(unittest.TestCase):
    def test_splits_identifiers_on_punctuation(self):
        # The whole reason for keeping a keyword arm: a query for "router"
        # has to match a chunk that says "router.py".
        self.assertIn("router", tokenize("see router.py for details"))
        self.assertIn("py", tokenize("see router.py for details"))

    def test_lowercases(self):
        self.assertEqual(tokenize("BM25 Hybrid"), ["bm25", "hybrid"])

    def test_drops_punctuation_only_input(self):
        self.assertEqual(tokenize("--- !!! ---"), [])


class ChunkBudgetTests(unittest.TestCase):
    BUDGET = 20

    def _chunks(self, text, overlap=4):
        return chunk_text(
            text, max_tokens=self.BUDGET, overlap_tokens=overlap, count_tokens=fake_counter
        )

    def test_no_chunk_exceeds_the_budget(self):
        # This is the regression that mattered: chunks were sized in
        # characters, silently overflowed the embedder, and the tail of every
        # chunk was dropped before it was ever embedded.
        text = "\n\n".join(" ".join(f"word{i}" for i in range(30)) for _ in range(6))
        for chunk in self._chunks(text):
            self.assertLessEqual(fake_counter(chunk), self.BUDGET)

    def test_long_unbroken_line_is_split(self):
        text = " ".join(f"w{i}" for i in range(200))
        chunks = self._chunks(text)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(fake_counter(chunk), self.BUDGET)

    def test_overlap_carries_context_forward(self):
        lines = [f"line{i} alpha beta gamma delta" for i in range(12)]
        chunks = self._chunks("\n".join(lines), overlap=8)
        self.assertGreater(len(chunks), 1)
        # Something from the tail of chunk 0 should reappear in chunk 1.
        tail = set(tokenize(chunks[0])[-8:])
        self.assertTrue(tail & set(tokenize(chunks[1])))

    def test_short_text_is_one_chunk(self):
        self.assertEqual(self._chunks("just a few words"), ["just a few words"])

    def test_empty_text(self):
        self.assertEqual(self._chunks("   \n\n  "), [])

    def test_every_chunk_is_non_empty(self):
        text = "\n\n".join(f"para {i} " + "x " * 40 for i in range(5))
        self.assertTrue(all(c.strip() for c in self._chunks(text)))


class RetrieverTests(unittest.TestCase):
    """End-to-end against a throwaway Chroma store."""

    DOCS = [
        ("alpha.md", "NEXUS stores embeddings in Chroma and searches them by cosine similarity."),
        ("beta.md", "The pc_toolkit sorts a Downloads folder into category subfolders."),
        ("gamma.md", "Ollama serves llama3.1:8b locally for final answer generation."),
    ]

    @classmethod
    def setUpClass(cls):
        import chromadb

        from nexus.embeddings import get_sentence_transformer

        cls.tmp = tempfile.mkdtemp(prefix="nexus_test_")
        model = get_sentence_transformer()
        client = chromadb.PersistentClient(path=cls.tmp)
        col = client.get_or_create_collection(
            "nexus_documents", metadata={"hnsw:space": "cosine"}
        )
        texts = [t for _, t in cls.DOCS]
        col.add(
            ids=[f"{src}::0" for src, _ in cls.DOCS],
            embeddings=model.encode(texts, normalize_embeddings=True).tolist(),
            documents=texts,
            metadatas=[{"source": src, "chunk_index": 0} for src, _ in cls.DOCS],
        )
        cls.retriever = Retriever(db_dir=cls.tmp)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_indexes_every_document(self):
        self.assertEqual(self.retriever.stats()["chunks"], len(self.DOCS))

    def test_every_hit_carries_its_source(self):
        # Hits found only by BM25 used to come back with meta={}, so the
        # generator cited "unknown" instead of the filename.
        for hit in self.retriever.query("Downloads folder", top_k=3):
            self.assertTrue(hit["meta"].get("source"))

    def test_keyword_only_match_is_found(self):
        hits = self.retriever.query("pc_toolkit", top_k=3)
        self.assertIn("beta.md", [h["meta"]["source"] for h in hits])

    def test_semantic_match_without_shared_words(self):
        hits = self.retriever.query("where are the vectors kept?", top_k=3)
        self.assertEqual(hits[0]["meta"]["source"], "alpha.md")

    def test_results_are_ordered_best_first(self):
        hits = self.retriever.query("local answer generation", top_k=3)
        scores = [h["score"] for h in hits]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_arms_can_be_ablated(self):
        self.assertTrue(self.retriever.query("Chroma", top_k=2, use_bm25=False))
        self.assertTrue(self.retriever.query("Chroma", top_k=2, use_vector=False))

    def test_both_arms_report_their_rank(self):
        hits = self.retriever.query("Chroma cosine similarity", top_k=3, rerank=False)
        self.assertTrue(
            any(h["vector_rank"] is not None and h["bm25_rank"] is not None for h in hits)
        )

    def test_top_k_is_respected(self):
        self.assertLessEqual(len(self.retriever.query("NEXUS", top_k=2)), 2)

    def test_empty_query_does_not_crash(self):
        self.assertIsInstance(self.retriever.query("   ", top_k=3), list)

    def test_reranked_results_share_one_score_scale(self):
        # The reranked head used to be concatenated with an un-reranked tail
        # whose `score` was still an RRF value (~0.02) rather than a
        # cross-encoder logit (roughly -11..+11), so `score` meant two
        # different things inside one list.
        hits = self.retriever.query("Chroma embeddings", top_k=3, rerank=True)
        self.assertTrue(hits)
        for hit in hits:
            self.assertIsNotNone(hit["rerank_score"])
            self.assertEqual(hit["score"], hit["rerank_score"])

    def test_top_k_larger_than_corpus_is_safe(self):
        hits = self.retriever.query("NEXUS", top_k=50)
        self.assertLessEqual(len(hits), len(self.DOCS))


class RetrieverRefreshTests(unittest.TestCase):
    """A long-lived retriever (the UI's) must follow the index as it changes."""

    def setUp(self):
        import chromadb

        from nexus.embeddings import get_sentence_transformer

        self.tmp = Path(tempfile.mkdtemp(prefix="nexus_test_"))
        self.model = get_sentence_transformer()
        self.client = chromadb.PersistentClient(path=str(self.tmp))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self._write({"a.md": "the launcher is called start.bat"})
        self.retriever = Retriever(db_dir=self.tmp)

    def _write(self, docs):
        col = self.client.get_or_create_collection(
            "nexus_documents", metadata={"hnsw:space": "cosine"}
        )
        existing = col.get()["ids"]
        if existing:
            col.delete(ids=existing)
        texts = list(docs.values())
        col.add(
            ids=[f"{src}::0" for src in docs],
            embeddings=self.model.encode(texts, normalize_embeddings=True).tolist(),
            documents=texts,
            metadatas=[{"source": src, "chunk_index": 0} for src in docs],
        )
        # ingest.py rewrites its hash file at the end of every run.
        stamp = self.tmp / "file_hashes.json"
        stamp.write_text(str(len(texts)) + str(texts), encoding="utf-8")
        mtime = stamp.stat().st_mtime_ns + 10_000_000
        import os
        os.utime(stamp, ns=(mtime, mtime))

    def test_same_count_new_content_is_picked_up(self):
        # The chunk count is unchanged, which is all the old freshness check
        # looked at -- BM25 kept serving the replaced text.
        self._write({"a.md": "the launcher is called run.py"})
        texts = [h["text"] for h in self.retriever.query("launcher", top_k=1, rerank=False)]
        self.assertEqual(texts, ["the launcher is called run.py"])

    def test_survives_the_collection_being_rebuilt(self):
        # A full rebuild deletes and recreates the collection, which left the
        # UI holding a handle to a collection that no longer existed.
        self.client.delete_collection("nexus_documents")
        self._write({"b.md": "embeddings live in chroma"})
        hits = self.retriever.query("chroma", top_k=1, rerank=False)
        self.assertEqual(hits[0]["meta"]["source"], "b.md")


if __name__ == "__main__":
    unittest.main()


class CorpusScoreTests(unittest.TestCase):
    """nexus/evaluate_corpus.py: the per-question metrics on the big library."""

    def test_recall_mrr_and_ndcg(self):
        from nexus import evaluate_corpus

        class Ranked:
            def query(self, question, top_k, **kw):
                order = {"q1": ["a.txt", "a.txt", "x.txt", "b.txt"], "q2": ["y.txt", "z.txt"]}[question]
                return [{"meta": {"source": s}} for s in order]

        questions = [{"question": "q1", "sources": ["a.txt", "b.txt"]},   # hits at ranks 1 and 3
                     {"question": "q2", "sources": ["c.txt"]}]            # missed
        r = evaluate_corpus.score(Ranked(), questions)
        self.assertEqual(r["recall@1"], 0.25)      # (1/2 + 0) / 2; the repeated chunk counts once
        self.assertEqual(r["recall@10"], 0.5)
        self.assertEqual(r["mrr"], 0.5)
        ideal = 1 + 1 / math.log2(3)
        self.assertAlmostEqual(r["ndcg@10"], round((1 + 1 / math.log2(4)) / ideal / 2, 4))
        self.assertEqual(r["ndcg@10 per question"][1], 0.0)

    def test_paired_bootstrap(self):
        from nexus.evaluate_corpus import paired_bootstrap

        before = [0.2, 0.5, 0.9, 0.0]
        same = paired_bootstrap(before, before, resamples=200)
        self.assertEqual((same["ndcg@10 gain"], same["ci95"]), (0.0, [0.0, 0.0]))
        # Every question gains exactly 0.1, so every resample does too.
        shifted = paired_bootstrap(before, [x + 0.1 for x in before], resamples=200)
        self.assertEqual((shifted["ndcg@10 gain"], shifted["ci95"]), (0.1, [0.1, 0.1]))
        mixed = paired_bootstrap([0.0] * 50, [0.0, 1.0] * 25, resamples=500)
        low, high = mixed["ci95"]
        self.assertTrue(low < mixed["ndcg@10 gain"] == 0.5 < high)
        with self.assertRaises(ValueError):
            paired_bootstrap([0.1], [0.1, 0.2])
