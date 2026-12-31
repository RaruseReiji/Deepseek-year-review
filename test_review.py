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
        self.assertNotIn("[#2]",data)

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

    def test_independent_flash_defaults(self):
        from main import options, writer
        key = self.root/"key"
        key.write_text("dummy", encoding="utf8")
        for opt, expected in [([], ("deepseek-flash","deepseek-flash")),
                              (["--model","deepseek-v4-pro"], ("deepseek-v4-pro","deepseek-flash")),
                              (["--letter-model","deepseek-v4-pro"], ("deepseek-flash","deepseek-v4-pro"))]:
            args = options(["test.zip","--ai","--key-file",str(key),*opt])
            w = writer(args,self.root)
            self.addCleanup(w.client.close)
            self.assertEqual((w.model,w.letter_model),expected)

    def test_letter_import_and_isolation(self):
        from main import read_letter
        path = self.root/"old.md"
        path.write_text("旧信测试内容",encoding="utf-8-sig")
        w = Writer("dummy","https://example.invalid","flash",1000000,self.root,True)
        self.addCleanup(w.client.close)
        w.letter_model = "pro"
        create = Mock()
        w.client.chat.completions.create = create
        res = create.return_value
        res.choices = [Mock(finish_reason="stop")]
        res.choices[0].message.content = "信件"
        res.usage = None
        rows=[dict(date="2026-01-01",important=True,summary="例子",tags=[],sampled=False)]
        w.report({},rows)
        w.report({},rows,read_letter(path))
        self.assertEqual(create.call_count,2)
        for i,call in enumerate(create.call_args_list):
            self.assertEqual(call.kwargs["model"],"pro")
            self.assertEqual(call.kwargs["extra_body"]["thinking"]["type"],"enabled")
            self.assertEqual("旧信测试内容" in call.kwargs["messages"][1]["content"], bool(i))

    def test_reuse_only(self):
        from main import run
        from unittest.mock import patch
        with patch("main.reuse", return_value=([dict(tags=[])],{},dict(会话事件=[(0,0)]))), \
             patch("main.writer") as factory, patch("main.render"), patch("main.merge") as merge:
            run(["--ai","--reuse",str(self.root)])
            merge.assert_not_called()
            factory.return_value.summarize.assert_not_called()
            factory.return_value.report.assert_called_once()

    def test_fold_highlights_without_losing_sessions(self):
        from highlights import focus_groups
        def entry(title, summary, date="2026-02-01", important=True):
            return dict(title=title, summary=summary, date=date, important=important, tags=["开发"])
        rows = [entry("编辑器故障","编辑器启动失败排查"),
                entry("新话题","编辑器启动失败排查",important=False),
                entry("编辑器重启","编辑器启动失败排查"),
                entry("编辑器故障","编辑器启动失败排查","2026-02-02"),
                entry("Python 安装","Python 安装模块时遇到依赖冲突"),
                entry("Python 画图","Python 绘制折线图与背景配色")]
        self.assertEqual(focus_groups(rows), [[1,3],[4],[5],[6]])
        self.assertEqual(sum(r["important"] for r in rows),5)

    def test_shared_expansion_slot_and_legacy_letter(self):
        from review import GROUP_LONG, letter_lines, letter_stats
        w = Writer("dummy","https://example.invalid","test",32768,self.root,False)
        self.addCleanup(w.client.close)
        def fake(task, text, *args):
            if task == SHORT:
                return dict(score=5 if text=="two" else 4, important=True,
                            summary="shared" if text!="three" else "different",tags=["tag"])
            return "combined" if task==GROUP_LONG else "single"
        w.ask=Mock(side_effect=fake)
        chats=[sample(x,x) for x in ("one","two","three")]
        rows=w.summarize(chats,1,.5)
        self.assertEqual(rows[0]["group_detail"],"combined")
        self.assertNotIn("detail",rows[1])
        self.assertEqual(rows[2]["detail"],"single")
        self.assertEqual(len(list(letter_lines(rows))),2)
        self.assertEqual(letter_stats("2026",{"提问":3},{},rows)["主题（同组只计一次）"],{"tag":2})
        rows[0].pop("group_detail")
        rows[0]["detail"],rows[1]["detail"]="older","higher"
        lines=list(letter_lines(rows))
        self.assertEqual(len(lines),2)
        self.assertIn("higher",lines[0])
        self.assertNotIn("older",lines[0])
        self.assertEqual(measure(chats)[0]["提问"],3)

    def test_summary_editorial_boundary(self):
        from review import editorial_text, edit_rows
        for s in ["询问挂载目录未显示的原因。","查阅多篇文献，未发现直接证据。","询问文件是否属于临时文件。",
                  "讨论时间不足时的排练安排。","询问网络故障，无法连接服务器。"]:
            self.assertEqual(editorial_text(s),s)
        row=dict(summary="查询支行归属，属一次性查词问答，无长期项目或持续兴趣证据。",
                 detail="整理演出报道。但用户尚未提供现场经过，因此只能据此判断写作方向，不能推断演出效果。",
                 group_detail="比较通知的两版措辞。", score=1, important=False)
        edit_rows([row])
        self.assertEqual(row["summary"],"查询支行归属。")
        self.assertEqual(row["detail"],"整理演出报道。")
        self.assertEqual(row["group_detail"],"比较通知的两版措辞。")
        self.assertEqual(row["score"],1)

    def test_all_redacted_skips_model(self):
        c = sample(text="姓名：测试")
        c["messages"].append(sample(text="病案号：测试")["messages"][0])
        w = Writer("dummy","https://example.invalid","test",32768,self.root,False)
        self.addCleanup(w.client.close)
        w.ask = Mock(side_effect=AssertionError("unexpected model call"))
        rows = w.summarize([c],1,.15)
        w.ask.assert_not_called()
        self.assertNotIn("sampled",rows[0])

    def test_score_consistency(self):
        for score in range(6):
            result = parse(json.dumps(dict(summary="比较两版文字",tags=[],score=score,important=score<4)))
            self.assertEqual(result["important"],score>=4)

    def test_notice_cards(self):
        from report import notice_cards
        extra = {"错误提示":{}, "每日提示":{"繁忙":{}, "拒答":{}}}
        self.assertEqual(notice_cards(extra,0,"2026"),("",[]))
        html,md = notice_cards(extra,4,"2026")
        self.assertIn("从未放弃",html)
        self.assertNotIn("0 次",html)
        self.assertNotIn("对照",html)
        for busy,refused in ((1,0),(0,1),(1,2)):
            extra["错误提示"] = {"繁忙":busy,"拒答":refused}
            html,md = notice_cards(extra,5,"2026")
            for text in [html,"".join(md)]:
                self.assertEqual("真的很忙" in text,bool(busy))
                self.assertEqual("问些啥" in text,bool(refused))
                self.assertNotIn("0 次",text)

    def test_year_comparison(self):
        from metrics import past_notices
        from report import notice_cards
        rows=[dict(messages=[dict(inserted_at="2024-01-01",role="ASSISTANT",
                    fragments=[dict(type="TEMPLATE_RESPONSE",content="服务器繁忙，请稍后再试")])])]
        self.assertIsNone(past_notices(rows,"2026-01-01","2026-02-01"))
        self.assertIsNone(past_notices(rows,"2024-01-01","2024-12-31"))
        prev=past_notices(rows,"2026-01-01","2026-12-31")
        html,md=notice_cards({"往年提示":prev,"错误提示":{}},1,"2026")
        for text in [html,"".join(md)]:
            self.assertIn("2024",text)
            self.assertIn("从 1 次到 0 次",text)

    def test_custom_deepseek_options(self):
        from main import options, writer
        key = self.root/"key"
        key.write_text("dummy", encoding="utf8")
        args = ["example.zip","--ai","--provider","custom","--key-file",str(key),
                "--base-url","https://example.invalid/v1","--model","custom-flash"]
        for enabled in (False,True):
            w = writer(options(args + (["--deepseek-options"] if enabled else [])), self.root)
            self.addCleanup(w.client.close)
            self.assertEqual((w.model,w.letter_model),("custom-flash","custom-flash"))
            create = Mock()
            w.client.chat.completions.create = create
            res = create.return_value
            res.choices = [Mock(finish_reason="stop")]
            res.choices[0].message.content = '{"summary":"example","tags":[],"score":3,"important":false}'
            res.usage = None
            w.ask(SHORT,"test",350,True)
            create.assert_called_once()
            self.assertEqual("extra_body" in create.call_args.kwargs,enabled)
            self.assertEqual("response_format" in create.call_args.kwargs,enabled)
