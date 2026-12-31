"""Local statistics and self-contained HTML."""
import logging
import re
from collections import Counter
from html import escape
from pathlib import Path

from history_io import body, save


def measure(chats):
    users, answers, files, searches = [], [], [], []
    sites, models, errors, branches = Counter(), Counter(), Counter(), Counter()
    turns, spans = [], []
    from datetime import datetime
    for c in chats:
        msgs = c["messages"]
        spans.append((datetime.fromisoformat(msgs[-1]["inserted_at"]) -
                      datetime.fromisoformat(msgs[0]["inserted_at"])).total_seconds())
        turns.append(sum(m["role"] == "USER" for m in msgs))
        children = Counter(str(m.get("parent_id")) for m in msgs)
        for m in msgs:
            (users if m["role"] == "USER" else answers).append(m)
            if m.get("model"):
                models[m["model"]] += 1
            branches[m["role"]] += max(0, children[m["id"]]-1)
            files.extend(m.get("files") or [])
            if m["role"] == "ASSISTANT":
                if "服务器繁忙" in body(m):
                    errors["繁忙"] += 1
                if re.search("暂时无法回答|还没有学会如何思考", body(m)):
                    errors["拒答"] += 1
            for f in m["fragments"]:
                if f["type"] == "FILE":
                    files.extend(f.get("files") or [])
                if f["type"] in ("TOOL_SEARCH", "SEARCH"):
                    searches.append(f)
                    sites.update(r.get("site_name") or "未知" for r in f.get("results") or [])
    dates = Counter(m["inserted_at"][:10] for m in users)
    stats = dict(会话=len(chats), 提问=len(users), 回复节点=len(answers), 提问天数=len(dates),
                 搜索次数=len(searches), 附件数=len(files), 单个会话最多提问=max(turns),
                 最长会话跨度小时=round(max(spans)/3600, 1),
                 月度提问=dict(sorted(Counter(m["inserted_at"][:7] for m in users).items())))
    extra = dict(时段提问=Counter(m["inserted_at"][11:13] for m in users),
                 搜索来源=dict(sites.most_common(15)), 搜索结果数=sum(sites.values()),
                 模型标记=models, 文件类型=Counter(Path(f.get("file_name") or "").suffix or "未知" for f in files),
                 错误提示=errors, 重答分支=branches["USER"], 追问分支=branches["ASSISTANT"])
    return stats, extra, users, answers


def words(messages):
    import jieba
    jieba.setLogLevel(logging.ERROR)
    ignored = set("这个 那个 可以 什么 一个 一些 需要 如何 以及 但是 我们 他们 可能 没有 进行 通过 使用 如果 是否 这样 因为 所以 不是 就是 问题 根据 比如 请问 这些 可以 其中 还是 然后 对于 还有 以下 非常 直接 相关 自己 你们 已经 现在 这里 怎么 应该 这种 情况 主要 其他 作为 http https com the and from".split())
    freq = Counter()
    for m in messages:
        for w in jieba.cut(body(m).lower()):
            if w not in ignored and re.fullmatch(r"[a-z\u4e00-\u9fff]{2,14}", w):
                freq[w] += 1
    return dict(freq.most_common(36))


def bars(data):
    peak = max(data.values(), default=0) or 1
    return "".join(f'<div class="bar"><span>{escape(k)}</span><i style="width:{100*v/peak:.2f}%"></i><b>{v}</b></div>'
                   for k, v in data.items())


def cloud(data):
    peak = max(data.values(), default=1)
    return "".join(f'<span title="{n}" style="font-size:{12+24*(n/peak)**.65:.1f}px">{escape(w)}</span> '
                   for w, n in data.items())


def prose(text):
    out = []
    for line in text.splitlines():
        if not line.strip():
            continue
        tag = "h2" if line.startswith("#") else "p"
        line = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escape(line.lstrip("# ")))
        line = re.sub(r"\[#(\d+)\]", r'<a href="#c\1">[#\1]</a>', line)
        out.append(f"<{tag}>{line}</{tag}>")
    return "\n".join(out)


def render(out, label, stats, extra, rows, essay):
    save(out/"statistic_results.json", {**stats, **extra})
    save(out/"summary_results.json", rows)
    cards = "".join(f"<div><b>{v:,}</b>{k}</div>" for k, v in list(stats.items())[:6])
    brief = " · ".join(f"{k} {v}" for k, v in list(stats.items())[:-1])
    md = [f"# DeepSeek · {label}", brief, essay, "## 对话时间线"]
    items = []
    for i, r in enumerate(rows, 1):
        mark = "★ " if r.get("important") else ""
        title = mark + f"#{i} · " + r["date"] + " · " + r["title"]
        desc = r.get("detail") or r.get("summary", "")
        tags = " / ".join(r.get("tags", []))
        md.extend(["### " + escape(title), escape(tags), escape(desc)])
        items.append(f'<details id="c{i}" class="{"star" if mark else "normal"}"><summary>{escape(title)}</summary>'
                     f'<small>{escape(tags)}</small><p>{escape(desc)}</p></details>')
    (out/"report.md").write_text("\n\n".join(md), encoding="utf8")
    css = Path(__file__).with_name("report.css").read_text(encoding="utf8")
    hours = {str(i).zfill(2):extra["时段提问"].get(str(i).zfill(2), 0) for i in range(24)}
    detail = "　".join(escape(f"{k} {dict(v) if isinstance(v, Counter) else v}") for k,v in list(extra.items())[2:8])
    html = f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>{escape(label)} · DeepSeek 回顾</title><style>{css}</style>
<header><small>DEEPSEEK　 /　 YEAR IN REVIEW</small><h1>{escape(label)} · 对话回顾</h1>
<div class="cards">{cards}</div></header>
<nav><a href="#trend">提问分布</a><a href="#story">年度回顾</a><a href="#list">对话时间线 ↘</a></nav>
<section id="trend"><h2>每月提问</h2>{bars(stats["月度提问"])}
<details><summary>查看时段、搜索与分支统计</summary>{bars(hours)}{bars(extra["搜索来源"])}<p>{detail}</p></details>
<h2>提问中的高频词</h2>{cloud(extra["提问词频"])}
<details><summary>展开回复词云</summary>{cloud(extra["回复词频"])}</details></section>
<section id="story"><small>YEAR IN REVIEW　 /　 {"AI 生成，请核对原始记录" if essay else "仅本地统计"}</small>
{prose(essay)}</section><section id="list"><h2>对话时间线</h2>
<input type="checkbox" id="focus"><label for="focus">只看 ★ 重点会话</label>
{"".join(items)}</section></html>"""
    (out/"report.html").write_text(html, encoding="utf8")
