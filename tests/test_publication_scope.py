"""Corrections are scoped by topic, source message, group and kind of publication."""

from dafeiyu.domain.publication import Materials, merge_materials
from dafeiyu.repositories.publication_repo import save_materials
from dafeiyu.repositories.reflection_repo import write
from tests.test_publication import DAY, DIARY, DREAM, PublicWritingFixture

SUN = "寄存日出"
MAIL = "海底邮局"
MAIL_DIARY = '{"text":"海底邮局要给谁寄信呢？","used":["D1"]}'
MAIL_DREAM = '{"text":"梦里海底邮局用气泡寄信。","used":["D1"],"image_prompt":""}'


class PublicationScopeTests(PublicWritingFixture):
    async def freeze_pair(self, *, before="", next_segment=""):
        # Both topics have the same speaker. A speaker-level block would lose both.
        diary, dreams = [], []
        for topic, source in ((SUN, "sun"), (MAIL, "mail")):
            mid = await self.add(f"我想试试{topic}。", source_message_id=source)
            diary.append(
                dict(
                    kind="shared_moment",
                    human_refs=[f"M{mid}"],
                    assistant_refs=[],
                    public_detail=topic,
                    feeling="好奇",
                    angle="",
                )
            )
            dreams.append(dict(origin="association", refs=[f"M{mid}"], motifs=[topic]))
        proposed = Materials(diary_candidates=diary, dream_candidates=dreams)
        if before:
            await self.add(before)
        materials = merge_materials({}, proposed, self.events, DAY, 8)
        if next_segment:
            await self.add(next_segment)
            materials = merge_materials(
                materials,
                Materials(diary_candidates=[], dream_candidates=[]),
                self.events[-1:],
                DAY,
                8,
            )
        with self.c.db.connect() as conn:
            save_materials(conn, self.cid, DAY, 1, self.events[-1]["mid"], materials, self.now)

    async def diary_input(self, response=DIARY):
        self.c.llm.responses.append(response)
        self.assertTrue(await self.writer.write_diary(self.cid))
        return self.payload()["materials"]

    async def dream_input(self, response=DREAM):
        self.now += 15 * 3600
        self.c.llm.responses.append(response)
        self.assertEqual(await self.publish(), (True, True))
        return self.payload()["materials"]

    async def test_unrelated_cancellation_before_freeze_keeps_both_topics(self):
        await self.freeze_pair(before="我取消了外卖订单")
        for materials in (await self.diary_input(), await self.dream_input()):
            self.assertIn(SUN, str(materials))
            self.assertIn(MAIL, str(materials))
            self.assertNotIn("外卖", str(materials))

    async def test_unrelated_changes_after_freeze_and_after_writing_do_not_cancel_delivery(self):
        await self.freeze_pair()
        await self.add("我取消了外卖订单。")
        self.assertIn(SUN, str(await self.diary_input()))
        await self.add("刚才说错了，是取消了奶茶订单。")
        self.restart()
        self.assertEqual(await self.publish(), (True, True))
        self.assertFalse(self.c.llm.calls)

    async def test_later_segment_withdraws_only_the_named_topic_and_only_from_diary(self):
        await self.freeze_pair(next_segment="别把寄存日出写进日记。")
        diary = await self.diary_input(MAIL_DIARY)
        self.assertNotIn(SUN, str(diary))
        self.assertIn(MAIL, str(diary))
        dream = await self.dream_input()
        self.assertIn(SUN, str(dream))
        self.assertIn(MAIL, str(dream))

    async def test_quoted_refusal_does_not_target_the_more_recent_second_topic(self):
        await self.freeze_pair()
        await self.add("别把这件事写进日记。", parent_id="sun")
        self.restart()
        diary = await self.diary_input(MAIL_DIARY)
        self.assertNotIn(SUN, str(diary))
        self.assertIn(MAIL, str(diary))

    async def test_night_refusal_blocks_one_motif_but_keeps_other_sources(self):
        await self.freeze_pair()
        self.now += 3600
        await self.add("别拿这件事做梦。", parent_id="sun")
        await self.add("今晚有流星。", "bob")
        dream = await self.dream_input(MAIL_DREAM)
        self.assertNotIn(SUN, str(dream))
        self.assertIn(MAIL, str(dream))
        self.assertIn("流星", str(dream))

    async def test_refusal_of_unused_candidate_keeps_finished_diary(self):
        await self.freeze_pair()
        offered = await self.diary_input()
        self.assertIn(MAIL, str(offered))
        self.assertEqual(offered[0]["public_detail"], SUN)
        await self.add("别把这个写进日记。", parent_id="mail")
        self.assertEqual(await self.publish(), (True, True))
        self.assertEqual(len(self.c.llm.calls), 1)

    async def test_refusal_of_used_candidate_still_revokes_finished_diary(self):
        await self.freeze_pair()
        await self.diary_input()
        await self.add("别把这个写进日记。", parent_id="sun")
        self.assertFalse((await self.publish())[1])
        self.assertFalse(self.c.feishu.calls)
        self.assertFalse(self.state("daily_diary")["ready"])

    async def test_same_speaker_in_another_group_cannot_withdraw_the_material(self):
        await self.freeze_pair()
        other = await self.c.conversation_repo.get_or_create_conversation("other")
        await self.c.message_repo.append_message(
            other, "user", "别把寄存日出写进日记。", sender_open_id="alice", parent_id="sun"
        )
        self.assertIn(SUN, str(await self.diary_input()))

    async def test_refusal_does_not_prevent_an_independent_idea_from_being_offered(self):
        self.save_idea()
        await self.freeze_pair(next_segment="别再提寄存日出这个梗了。")
        diary = await self.diary_input(MAIL_DIARY)
        self.assertNotIn(SUN, str(diary))
        self.assertIn(MAIL, str(diary))
        self.assertIn("水母证件照", str(diary))

    async def test_unrelated_volume_does_not_hide_a_late_restriction_or_all_sources(self):
        await self.freeze_pair()
        for _ in range(122):
            await self.add("普通聊天", "bob")
        await self.add("别把我说的寄存日出写进日记。")
        diary = await self.diary_input(MAIL_DIARY)
        self.assertNotIn(SUN, str(diary))
        self.assertIn(MAIL, str(diary))

    async def test_specific_correction_is_personal_until_the_next_review(self):
        await self.freeze_pair()
        await self.add("我取消了寄存日出。", "bob")
        diary = await self.diary_input()
        self.assertIn(SUN, str(diary))
        await self.add("我取消了寄存日出。")
        self.assertFalse((await self.publish())[1])
        dream = await self.dream_input(MAIL_DREAM)
        self.assertNotIn(SUN, str(dream))
        self.assertIn(MAIL, str(dream))

    async def test_explicit_personal_request_filters_only_that_person(self):
        await self.snapshot()
        await self.add("不要把我写进日记。", "alice")
        self.assertIn("寄存", str(await self.diary_input()))
        await self.add("我的话不要写进日记。", "bob")
        self.assertFalse((await self.publish())[1])
        self.assertIn("寄存", str(await self.dream_input()))

    async def test_only_named_work_version_and_related_old_dream_stay_excluded(self):
        self.save_idea()
        await self.add("我也想看彩虹。", "bob")
        for title in ("水母证件照", "海底邮局"):
            await self.c.message_repo.append_message(
                self.cid,
                "assistant",
                "梦见" + title,
                source="dream",
                source_message_id=title,
                ts=self.now - 86400,
            )
        await self.freeze_pair(next_segment="不要再提水母证件照。")
        snapshot = self.state("public_materials")
        self.assertEqual(snapshot["excluded"], {"diary": {"C1": 1}, "dream": {"C1": 1}})
        with self.c.db.connect() as conn:
            save_materials(conn, self.cid, "2026-12-29", 2, snapshot["until"], {}, self.now + 86400)
        self.restart()
        self.now += 86400
        self.c.llm.responses.append('{"text":"梦见海底邮局开张。","used":[],"image_prompt":""}')
        self.now += 15 * 3600
        self.assertEqual(await self.publish(), (True, True))
        self.assertIn("海底邮局", str(self.payload()["recent"]))
        self.assertNotIn("水母证件照", str(self.payload()))

    async def test_quote_of_published_diary_only_excludes_its_actual_source_from_dream(self):
        await self.freeze_pair()
        await self.diary_input()
        self.assertEqual(await self.publish(), (True, True))
        with self.c.db.connect() as conn:
            parent = conn.execute(
                "SELECT source_message_id FROM messages WHERE conversation_id=? AND source='diary'",
                (self.cid,),
            ).fetchone()[0]
        await self.add("别拿这件事做梦。", parent_id=parent)
        self.restart()
        dream = await self.dream_input(MAIL_DREAM)
        self.assertIn(MAIL, str(dream))
        self.assertNotIn(SUN, str(dream))

    async def test_existing_skip_is_not_rewritten_but_no_global_ban_on_new_motifs(self):

        self.save_idea()
        mid = await self.add("我取消了外卖订单")
        with self.c.db.connect() as conn:
            write(
                conn,
                f"public_materials:{self.cid}",
                dict(
                    schema=1,
                    date=DAY,
                    version=1,
                    until=mid,
                    created=self.now,
                    diary_candidates=[],
                    dream_candidates=[],
                    pauses={"diary": mid, "dream": mid},
                    recent=[],
                    excluded={"diary": {"C1": 1}, "dream": {"C1": 1}},
                    dream_floor=mid,
                    status="skipped",
                    calls=0,
                    retry=0,
                ),
            )
        self.assertFalse(await self.writer.write_diary(self.cid))
        await self.add("看月亮呀", "bob")
        dream = await self.dream_input('{"text":"梦见月亮。","used":[],"image_prompt":""}')
        self.assertIn("月亮", str(dream))
        self.assertIn("水母证件照", str(dream))
        self.assertEqual(self.state("public_materials")["status"], "skipped")

    async def test_specific_topic_request_does_not_match_time_words(self):
        await self.freeze_pair()
        await self.add("今天千万不要把寄存日出写进日记。")
        diary = await self.diary_input(MAIL_DIARY)
        self.assertNotIn(SUN, str(diary))
        self.assertIn(MAIL, str(diary))

    async def test_named_topic_before_verb_and_emphasis_still_blocks(self):
        await self.freeze_pair()
        await self.add("寄存日出千万不要写进日记。")
        diary = await self.diary_input(MAIL_DIARY)
        self.assertNotIn(SUN, str(diary))
        self.assertIn(MAIL, str(diary))

    async def test_personal_opt_out_applies_to_recent_themes_without_hiding_other_authors(self):
        mid = await self.add("之前我有个橘子小镇的点子")
        with self.c.db.connect() as conn:
            write(
                conn,
                f"public_materials:{self.cid}",
                dict(date="2026-12-27", recent=[dict(creation="", theme="橘子小镇", refs=[mid])]),
            )
        await self.snapshot()
        await self.add("不要在日记里写我。")
        await self.diary_input()
        self.assertNotIn("橘子小镇", str(self.payload()))
        self.assertIn("寄存", str(self.payload()))
