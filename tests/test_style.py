from __future__ import annotations

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from dafeiyu.domain.style import StyleDomain
from dafeiyu.repositories.sqlite import Database
from dafeiyu.repositories.style_repo import StyleEmbeddingRepository
from dafeiyu.services.style_service import StyleService
from tests.helpers import make_config


class BatchLLM:
    def __init__(self, *, fail: bool = False, inconsistent: bool = False):
        self.fail = fail
        self.inconsistent = inconsistent
        self.calls: list[tuple[str, int]] = []

    async def embed_texts(self, texts, *, purpose=""):
        self.calls.append((purpose, len(texts)))
        if self.fail:
            return None
        vectors = [[1.0, float(index % 3), 0.5] for index in range(len(texts))]
        if self.inconsistent and len(vectors) > 1:
            vectors[-1] = [1.0, 0.0]
        return vectors

    async def embed_text(self, _text, *, purpose=""):
        if self.fail:
            return None
        return [1.0, 0.0, 0.0]


class StyleCacheTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config = make_config(str(Path(self.tmp.name) / "state.db"))
        self.db = Database(self.config.db_path)
        self.db.init_db()
        self.repo = StyleEmbeddingRepository(self.db)

    async def asyncTearDown(self):
        self.tmp.cleanup()

    async def test_initializes_in_batches_and_reuses_complete_cache(self):
        llm = BatchLLM()
        service = StyleService(self.config, StyleDomain(self.config), self.repo, llm)
        await service.initialize()
        self.assertTrue(service.ready)
        phrases = len(service.domain.examples)
        cards = len(service.domain.example_cards)
        expected = phrases + cards
        batches = [min(50, expected - start) for start in range(0, expected, 50)]
        self.assertEqual([size for _purpose, size in llm.calls], batches)
        with self.db.connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM style_embeddings").fetchone()[0]
            dimensions = {
                row[0]
                for row in conn.execute(
                    "SELECT DISTINCT dimension FROM style_embeddings"
                ).fetchall()
            }
        self.assertEqual(count, expected)
        self.assertEqual(dimensions, {3})
        with self.db.connect() as conn:
            type_counts = dict(
                conn.execute(
                    "SELECT embedding_type, COUNT(*) FROM style_embeddings GROUP BY embedding_type"
                ).fetchall()
            )
        self.assertEqual(type_counts, {"catchphrase": phrases, "example_card": cards})
        block, _ = await service.render_examples_block("你懂吗")
        self.assertIn("第一环节", block)
        self.assertIn("第二环节", block)
        self.assertLess(block.index("第一环节"), block.index("第二环节"))

        cached_llm = BatchLLM(fail=True)
        cached_service = StyleService(self.config, StyleDomain(self.config), self.repo, cached_llm)
        await cached_service.initialize()
        self.assertTrue(cached_service.ready)
        self.assertEqual(cached_llm.calls, [])

    async def test_failed_refresh_keeps_last_known_good_cache_and_other_data(self):
        service = StyleService(self.config, StyleDomain(self.config), self.repo, BatchLLM())
        await service.initialize()
        with self.db.connect() as conn:
            conn.execute("INSERT INTO sys_cache(key, val, expires_at) VALUES ('keep', 'yes', 0)")
            before = conn.execute(
                "SELECT example_id, content_hash FROM style_embeddings ORDER BY example_id"
            ).fetchall()

        self.config.style_corpus["examples"][0]["context"] += "（已修改）"
        failed = StyleService(self.config, StyleDomain(self.config), self.repo, BatchLLM(fail=True))
        with self.assertRaises(RuntimeError):
            await failed.initialize()

        with self.db.connect() as conn:
            after = conn.execute(
                "SELECT example_id, content_hash FROM style_embeddings ORDER BY example_id"
            ).fetchall()
            keep = conn.execute("SELECT val FROM sys_cache WHERE key = 'keep'").fetchone()[0]
        self.assertEqual([tuple(row) for row in after], [tuple(row) for row in before])
        self.assertEqual(keep, "yes")

    async def test_inconsistent_dimensions_do_not_replace_cache(self):
        service = StyleService(
            self.config,
            StyleDomain(self.config),
            self.repo,
            BatchLLM(inconsistent=True),
        )
        with self.assertRaises(RuntimeError):
            await service.initialize()
        with self.db.connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM style_embeddings").fetchone()[0]
        self.assertEqual(count, 0)

    async def test_uninitialized_service_uses_lexical_fallback(self):
        service = StyleService(
            self.config,
            StyleDomain(self.config),
            self.repo,
            BatchLLM(fail=True),
        )
        block, _ = await service.render_examples_block("你懂吗")
        self.assertTrue(
            any(
                response in block
                for response in ("这块我还不太懂，不能乱答你。", "这个我不熟，要先弄清楚才行。")
            )
        )


class SchemaVersionTests(unittest.TestCase):
    def test_legacy_style_cache_is_rejected_without_modification(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.db"
            with closing(sqlite3.connect(path)) as conn, conn:
                conn.execute("CREATE TABLE style_embeddings (example_id TEXT PRIMARY KEY)")
                conn.execute("INSERT INTO style_embeddings VALUES ('legacy')")
            before = path.read_bytes()
            with self.assertRaisesRegex(RuntimeError, "not schema 3"):
                Database(path).init_db()
            self.assertEqual(path.read_bytes(), before)
