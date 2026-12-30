import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import ANY, AsyncMock

import httpx

from dafeiyu.integrations.feishu_client import FeishuClient
from dafeiyu.integrations.llm_client import LLMClient
from dafeiyu.tools.reembed import load_cards
from tests.helpers import container
from tests.test_llm_client import make_response


class RuntimeFixTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.c = container(str(Path(temp.name) / "state.db"))
        self.addAsyncCleanup(self.c.runtime.close)
        self.cid = await self.c.conversation_repo.get_or_create_conversation("a")

    async def test_real_caption_interface_and_mime(self):
        incoming = self.c.services.incoming
        llm = LLMClient(self.c.config)
        self.addAsyncCleanup(llm.close)
        incoming.llm = llm
        create = AsyncMock(return_value=make_response("蓝鲸"))
        llm.client.responses.create = create
        incoming.feishu.download_image = AsyncMock(return_value=b"\xff\xd8\xfftest")
        self.assertEqual(await incoming.caption("m", "k", self.cid), "【发了一张图：蓝鲸】")
        image = create.await_args.kwargs["input"][0]["content"][1]["image_url"]
        self.assertTrue(image.startswith("data:image/jpeg;base64,"))
        incoming.feishu.download_image.return_value = b"unknown"
        self.assertIn("没看清", await incoming.caption("m", "k", self.cid))
        create.assert_awaited_once()

    async def test_active_snapshot_status_and_late_embedding(self):
        with self.c.db.connect() as db:
            db.executemany(
                "INSERT INTO memories(id,conversation_id,kind,what,created_at,expires_at,superseded_by) "
                "VALUES(?,?,'reality','test',1,?,?)",
                [(1, self.cid, None, None), (2, self.cid, 1, None), (3, self.cid, None, 1)],
            )
            self.assertEqual([r["id"] for r in load_cards(db)], [1])
        repo = self.c.memory_repo
        self.assertEqual(await repo.embedding_status(), {"total": 1, "ready": 0, "pending": 1})
        await repo.store_embeddings([(i, "test", [1.0]) for i in (1, 2, 3)])
        self.assertEqual(await repo.embedding_status(), {"total": 1, "ready": 1, "pending": 0})
        with self.c.db.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM memory_embeddings").fetchone()[0], 1)
            db.execute("UPDATE memories SET expires_at=1 WHERE id=1")
        self.assertEqual(await repo.embedding_status(), {"total": 0, "ready": 0, "pending": 0})

    async def test_embedding_batches_keep_card_mapping(self):
        size = self.c.config.style_retrieval["embedding_batch_size"]
        rows = [(i, {"what": str(i)}) for i in range(1, size + 2)]
        with self.c.db.connect() as db:
            db.executemany(
                "INSERT INTO memories(id,conversation_id,kind,what,created_at) VALUES(?,?,'reality',?,1)",
                [(mid, self.cid, card["what"]) for mid, card in rows],
            )
        embed = AsyncMock(wraps=self.c.llm.embed_texts)
        self.c.llm.embed_texts = embed
        self.c.services.memory.schedule_embeddings(rows)
        await asyncio.gather(*self.c.runtime.background_tasks)
        self.assertEqual([len(c.args[0]) for c in embed.await_args_list], [size, 1])
        with self.c.db.connect() as db:
            self.assertEqual(
                dict(db.execute("SELECT memory_id,content FROM memory_embeddings")),
                {i: str(i) for i, _ in rows},
            )

    async def test_flush_serializes_writes_per_room(self):
        other = await self.c.conversation_repo.get_or_create_conversation("b")
        repo = self.c.message_repo
        original = repo.append_observer_batch
        started, release = asyncio.Event(), asyncio.Event()

        async def append(cid, items):
            if items[0]["content"] == "A":
                started.set()
                await release.wait()
            await original(cid, items)

        def flush(cid, text):
            self.c.runtime.observer_buffer[cid] = [dict(content=text, ts=1, sender_name="")]
            return self.c.services.observer.flush_observer_buffer(cid)

        repo.append_observer_batch = append
        first = asyncio.create_task(flush(self.cid, "A"))
        await asyncio.wait_for(started.wait(), 2)
        second = asyncio.create_task(flush(self.cid, "B"))
        try:
            self.assertEqual(await asyncio.wait_for(flush(other, "C"), 2), 1)
            self.assertFalse(second.done())
        finally:
            release.set()
            await asyncio.gather(first, second)
        self.assertEqual(
            [r["content"] for r in await repo.recent_messages(self.cid, 10)], ["A", "B"]
        )

    async def test_bot_token_refresh_shared_between_concurrent_requests(self):
        client = FeishuClient(self.c.config, self.c.system_repo, self.c.runtime)
        self.addAsyncCleanup(client.close)
        await self.c.system_repo.set_sys_cache("tenant_access_token", "old")
        client.http.post = AsyncMock(
            return_value=httpx.Response(200, json={"code": 0, "tenant_access_token": "new"})
        )
        client.http.request = AsyncMock(
            side_effect=[
                httpx.Response(401, json={"code": 99991663}),
                httpx.Response(200, json={"code": 0, "bot": {"open_id": "bot"}}),
            ]
        )
        self.assertEqual(
            await asyncio.gather(client.get_bot_open_id(), client.get_bot_open_id()), ["bot", "bot"]
        )
        self.assertEqual(
            [c.kwargs["headers"]["Authorization"] for c in client.http.request.await_args_list],
            ["Bearer old", "Bearer new"],
        )
        client.http.post.assert_awaited_once()

    async def test_meme_send_failure_refreshes_only_on_next_use(self):
        delivery = self.c.services.delivery
        delivery._image_keys["eat_rice"] = "old"
        self.c.feishu.upload_image = AsyncMock(return_value="new")
        self.c.feishu.send_image = AsyncMock(side_effect=[TimeoutError(), "sent"])
        self.assertFalse(
            await delivery._send_meme(self.cid, "a", "eat_rice", lambda: False, linked_id=1)
        )
        self.c.feishu.upload_image.assert_not_awaited()
        self.c.feishu.send_image.assert_awaited_once_with("a", "old", uuid=ANY, thread_parent="")
        self.assertTrue(
            await delivery._send_meme(self.cid, "a", "eat_rice", lambda: False, linked_id=1)
        )
        self.c.feishu.send_image.assert_awaited_with("a", "new", uuid=ANY, thread_parent="")

    def test_history_preserves_people_prefix_and_preassigned_labels(self):
        history = [dict(role="user", content=x, sender_open_id=x) for x in "ABC"]
        context = self.c.conversation_domain
        before = context.base_messages("system", history[:2], {"known": "P1"})
        labels = {"known": "P1"}
        after = context.base_messages("system", history, labels)
        self.assertEqual(before, after[:-1])
        self.assertEqual(labels, {"known": "P1", "A": "P2", "B": "P3", "C": "P4"})
