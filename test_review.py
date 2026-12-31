import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock

from history_io import merge, period, save, stamp
from report import measure, prose
from review import Writer, clean, clip, parse, source, SHORT, LONG


def sample(cid="a", text="test"):
    t = "2025-12-31T16:00:00Z"
    return dict(id=cid, inserted_at=t, title=cid, date="2026-01-01",
                messages=[dict(id=1, inserted_at=t, role="USER",
                               fragments=[dict(type="REQUEST", content=text)])])


class TestReview(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_exports(self):
        c = sample()
        m = c.pop("messages")[0]
        c["mapping"] = {"1": dict(message=m), "2": dict(message=m)}
        path = self.root/"conversations.json"
        save(path, [c, sample("old")])
        z = self.root/"new.zip"
        with zipfile.ZipFile(z, "w") as f:
            f.writestr("chat_sessions/1.json", json.dumps(sample()))
            f.writestr("user.json", "bad")
            f.writestr("chat_sessions/files/extra.json", "bad")
        chats, audit = merge([path, z])
        self.assertEqual((audit["chats"], audit["messages"], audit["repeated_messages"]), (2,3,1))
        self.assertEqual(measure(chats)[0]["提问"], 3)
        self.assertFalse(period(chats, "2025", "2025-12-31"))
        self.assertEqual(len(period(chats, "2026", "2026-12-31")), 2)

    def test_changed(self):
        p = self.root/"history.json"
        save(p, [sample(), sample(text="changed")])
        chats, audit = merge([p])
        self.assertEqual(audit["changed"], 1)
        save(p, chats)
        self.assertEqual(merge([p])[0], chats)
        self.assertIn("previous", chats[0]["messages"][0])

    def test_offset(self):
        self.assertEqual(stamp("2026-01-01T00:00:00+08:00"), stamp("2025-12-31T16:00:00Z"))

    def test_redaction(self):
        self.assertNotIn("12345678901", clean("phone 12345678901"))
        self.assertNotIn("张三", clean("姓名：张三"))
        self.assertNotIn("secret", clean("api_key=secret"))

    def test_only_user(self):
        x = sample()
        x["messages"].append(dict(role="ASSISTANT", fragments=[dict(type="RESPONSE", content="no")]))
        self.assertEqual(source(x), "test")

    def test_safe_html(self):
        self.assertNotIn("<script", prose("<script>alert(1)</script>"))

    def test_clip(self):
        self.assertLessEqual(len(clip("测"*300, 120).encode()),120)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            parse('{"important":"false"}')

    def test_repetition_and_focus(self):
        w = Writer("dummy", "https://example.invalid", "test", 32768, self.root, False)
        self.addCleanup(w.client.close)
        w.ask = Mock(side_effect=lambda task,*args: dict(score=5, important=True,
                     summary="short", tags=[]) if task == SHORT else "long")
        rows = w.summarize([sample("a"),sample("b")], 1, .5)
        self.assertEqual([x["id"] for x in rows], ["a","b"])
        self.assertEqual(sum("detail" in r for r in rows), 1)
        self.assertEqual(sum(c.args[0] == LONG for c in w.ask.call_args_list), 1)
        w.report({}, rows)
        data = w.ask.call_args.args[1]
        self.assertIn("[#1]",data)
        self.assertIn("[#2]",data)

    def test_cache(self):
        w = Writer("dummy", "https://example.invalid", "test", 32768, self.root, True)
        self.addCleanup(w.client.close)
        create = Mock()
        w.client.chat.completions.create = create
        res = create.return_value
        res.choices = [Mock(finish_reason="stop")]
        res.choices[0].message.content = "ok"
        res.usage = None
        for _ in range(2):
            self.assertEqual(w.ask("task","input",100), "ok")
        self.assertEqual(create.call_count,1)
        self.assertEqual(create.call_args.kwargs["extra_body"]["thinking"]["type"],"disabled")

    def test_word_cloud(self):
        from metrics import words
        text = ('一名医学生 医学生 <script>examanswer</script>'
                '<tr><td type="paperitemlist">&nbsp;诊断</td></tr>'
                '<score-partwise><type>quarter</type></score-partwise>')
        freq = words(sample(text=text)["messages"])
        self.assertEqual(freq["医学生"],1)
        self.assertIn("诊断",freq)
        self.assertFalse(set("名医 examanswer tr td type paperitemlist nbsp quarter".split()) & set(freq))

    def test_branch_metrics(self):
        c = sample()
        msgs = c["messages"]
        for k,parent,role in [(2,1,"ASSISTANT"),(3,1,"ASSISTANT"),(4,2,"USER"),
                              (5,2,"USER"),(6,4,"ASSISTANT"),(7,5,"ASSISTANT")]:
            fragment = "THINK" if k == 7 else ("RESPONSE" if role == "ASSISTANT" else "REQUEST")
            msgs.append(dict(id=k,parent_id=parent,role=role,thinking_enabled=False,
                             inserted_at=c["inserted_at"],fragments=[dict(type=fragment,content="test")]))
        stats,extra,_,_ = measure([c])
        self.assertEqual(stats["回答"],3)
        self.assertEqual(extra["纪录"]["重问"]["value"],1)
        self.assertEqual(extra["纪录"]["重答"]["value"],1)
        self.assertEqual(extra["纪录"]["轮数"]["value"],2)
        self.assertEqual(extra["模式"]["普通模式"],2)

    def test_topic_events(self):
        from report import topics
        e={"会话事件":[(5,0),(0,2)]}
        topics([dict(tags=["a","a"]),dict(tags=["b","a"])],e)
        self.assertEqual(e["主题"],{"a":2,"b":1})
        self.assertEqual(e["联网主题"],{"a":1})
        self.assertEqual(e["文件主题"],{"b":1,"a":1})
