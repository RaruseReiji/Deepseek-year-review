"""Self-contained HTML and Markdown annual editions."""
import re
import math
from collections import Counter
from html import escape
from pathlib import Path
from history_io import save
from metrics import measure, words
from highlights import focus_groups

PALETTE = ["#193eb7", "#ff805c", "#f4c641", "#53b9a4", "#93aaf8", "#ac6b9b", "#59829d", "#bcc3cf"]


def cover():
    stars = "".join(f'<path transform="translate({x} {y}) scale({s})" d="M0 -10 Q1 0 9 0 Q0 1 0 10 Q-1 0 -9 0 Q0 -1 0 -10" fill="#fff9db"/>'
                    for x,y,s in [(90,93,1.4),(136,34,.65),(34,147,.6),(319,47,.8),(443,106,1.4),(383,20,.45),(206,62,.5),(473,48,.6)])
    waves = "".join(f'<path d="M-20 {y} q60 -25 120 0 t120 0 t120 0 t120 0 t120 0" stroke="#aecaff" opacity=".68" stroke-width="1.4" fill="none"/>'
                    for y in range(222,295,10))
    return f"""<svg class="whale" viewBox="0 0 500 280" aria-hidden="true">
    <circle cx="272" cy="134" r="108" fill="#ffd15a"/>{stars}
    <path fill="#ebf4ff" d="M78 170 C82 114 180 89 262 126 S369 160 385 94 Q344 89 341 46 Q384 48 396 77 Q416 40 465 50 Q448 94 406 96 C383 201 266 239 135 209 Q68 202 78 170"/>
    <path fill="#80abfa" d="M78 170 C82 114 180 89 262 126 S369 160 385 94 Q344 89 341 46 Q384 48 396 77 Q416 40 465 50 Q448 94 406 96 C371 178 291 164 226 161 Q126 150 78 170"/>
    <path d="M78 171 Q125 192 168 165 M95 178 Q104 206 154 212 M116 180 Q126 206 181 216 M138 178 Q153 207 209 216 M157 173 Q179 204 238 215" stroke="#234ab9" stroke-width="2" fill="none" stroke-linecap="round"/>
    <path d="M207 159 Q265 166 313 206 Q239 214 207 159" fill="#4975de"/>
    <circle cx="155" cy="149" r="6" fill="#0e235b"/><circle cx="157" cy="147" r="2" fill="white"/>
    <path d="M159 99 Q156 57 122 61 M166 97 Q176 43 200 37 M164 90 L161 48" fill="none" stroke="#ebf4ff" stroke-width="5" stroke-linecap="round"/>
    {waves}</svg>"""


def bars(data, limit=10):
    peak = max(data.values(), default=0) or 1
    return "".join(f'<div class="bar"><span>{escape(k)}</span><i><u style="width:{100*v/peak:.2f}%"></u></i><b>{v:,}</b></div>'
                   for k,v in Counter(data).most_common(limit)) or "<p>暂无记录</p>"


def pie(data):
    if not data:
        return "<p>今年没有上传过文件。</p>"
    total = sum(data.values())
    parts = Counter(data).most_common(7)
    if len(parts) < len(data):
        parts.append(("其他", total-sum(n for _,n in parts)))
    slices, legend, pos = [], [], 0
    for (k,n), color in zip(parts, PALETTE):
        size = 100*n/total
        slices.append(f"{color} {pos:.4f}% {pos+size:.4f}%")
        legend.append(f'<div><i style="background:{color}"></i>{escape(k)}<b>{n} · {size:.1f}%</b></div>')
        pos += size
    return f'<div class="pie"><div style="background:conic-gradient({",".join(slices)})"><b>{total}</b></div><aside>{"".join(legend)}</aside></div>'


def cloud(data):
    """Pack words in a fixed SVG viewport using estimated glyph widths."""
    boxes, labels = [], []
    peak = max(data.values(), default=1) or 1
    for i,(w,n) in enumerate(data.items()):
        font = min(44, 10+34*(n/peak)**1.4)
        units = sum(.69 if ord(x)<128 else 1 for x in w)
        font = min(font, 365/units)
        for attempt in range(2200):
            if attempt in (700,1400):
                font *= .8
            a = attempt*.39+i*2.4
            radius = (attempt%700)**.5
            x,y = 210+7.6*radius*math.cos(a), 137+4.9*radius*math.sin(a)
            dx,dy = font*units/2+4, font*.56+2
            if x-dx<1 or x+dx>419 or y-dy<1 or y+dy>273:
                continue
            if any(abs(x-bx)<dx+bw and abs(y-by)<dy+bh for bx,by,bw,bh in boxes):
                continue
            boxes.append((x,y,dx,dy))
            color = ("#183dba","#09255c","#c64c31","#336f89")[i%4]
            labels.append(f'<text x="{x:.1f}" y="{y+font*.33:.1f}" font-size="{font:.1f}" fill="{color}" text-anchor="middle"><title>{n} 条消息</title>{escape(w)}</text>')
            break
    return f'<svg viewBox="0 0 420 274">{"".join(labels)}</svg>' if labels else "<p>暂无关键词</p>"


def prose(text):
    out = []
    for line in text.splitlines():
        if not line.strip():
            continue
        tag = "h3" if line.startswith("#") else "p"
        line = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escape(line.lstrip("# ")))
        line = re.sub(r"\[#(\d+)\]", r'<a href="#c\1">#\1</a>', line)
        out.append(f"<{tag}>{line}</{tag}>")
    return "\n".join(out)


def monthplot(data, hourly=False):
    peak = max(data.values(), default=1) or 1
    single = len({k[:4] for k in data}) == 1
    return '<div class="months">' + "".join(
        f'<div><b>{v}</b><i style="height:{92*v/peak:.1f}px"></i>{escape(k[5:] if single and not hourly else k)}{"时" if hourly else "月"}</div>'
        for k,v in data.items()) + "</div>"


def topics(rows, extra):
    counts = [Counter() for _ in range(3)]
    for r,(search,files) in zip(rows,extra["会话事件"]):
        r.update(has_search=bool(search), has_file=bool(files))
        for active, bucket in zip((True,search,files),counts):
            if active:
                bucket.update(dict.fromkeys(r.get("tags", []),1))
    for k, bucket in zip(("主题","联网主题","文件主题"),counts):
        extra[k] = dict(bucket.most_common())


def notice_cards(extra, answers, label):
    cards, notes = [], []
    if not answers:
        return "", notes
    prior = extra.get("往年提示")
    counts = extra["错误提示"]
    for key, quote, remark in [("繁忙","服务器繁忙，请稍后再试","D老师真的很忙啊！"),
                               ("拒答","你好，这个问题我暂时无法回答","所以你平时在问些啥？")]:
        n = counts.get(key, 0)
        if not n:
            continue
        notes.append(f"“{quote}” {n} 次，{remark}")
        chart = "<details><summary>按日期查看</summary>"+bars(extra["每日提示"][key],366)+"</details>"
        cards.append(f'<div><b>“{quote}”</b><p><strong>{n}</strong> 次，{remark}</p>{chart}</div>')
    if not cards:
        when = "这一年" if label.isdigit() else "这段时间"
        title = f"{when}，D老师从未放弃过你。"
        line = "“服务器繁忙”和“暂时无法回答”，这两句一次也没出现。"
        notes.append(f"**{title}**　{line}")
        cards.append(f'<div class="all-clear"><b>{title}</b><p>{line}</p></div>')
    if prior:
        old = prior["错误提示"]
        parts = [f"“{name}”从 {old.get(k,0)} 次到 {counts.get(k,0)} 次"
                 for k,name in (("繁忙","服务器繁忙"),("拒答","暂时无法回答"))
                 if old.get(k,0) or counts.get(k,0)]
        if parts:
            line = f'对照 {prior["年份"]} 年的聊天记录，' + "，".join(parts) + "。"
            notes.append(line)
            cards.append(f'<small>{escape(line)}</small>')
    return '<div class="quotes">' + "".join(cards) + '</div>', notes


def render(out, label, stats, extra, rows, essay):
    out.mkdir(parents=True, exist_ok=True)
    topics(rows, extra)
    save(out/"statistic_results.json", {**stats, **extra})
    save(out/"summary_results.json", rows)
    top = next(iter(extra["主题"].items()), ("暂无标签",0))
    modes = extra["模式"]
    metrics = [("总对话数",stats["会话"]),("总提问 / 回答数",f'{stats["提问"]} / {stats["回答"]}'),
               ("深度思考 / 普通模式", f'{modes.get("深度思考",0)} / {modes.get("普通模式",0)}'),
               ("联网搜索次数",stats["搜索次数"]),("上传文件总数",stats["附件数"])]
    md = [f"# {label} · DeepSeek 对话年报", "## 一、年度概览",
          "\n".join(f"- **{k}**　{v}" for k,v in metrics)]
    cards = "".join(f'<div><span>{k}</span><b>{v}</b></div>' for k,v in metrics)
    if modes.get("未知"):
        md.append(f'另有 {modes["未知"]} 次提问未声明模式。')
        cards += f'<small>{md[-1]}</small>'
    records = []
    for k,name,verb,unit in [("跨度","时间最长的对话","持续了","小时"),("轮数","交流轮数最多的对话","来回了","轮"),
                             ("重问","重新提问最多的对话","重新问了","次"),("重答","要求D老师重新回答最多的对话","重新回答了","次")]:
        r = extra["纪录"][k]
        link = f'<a href="#c{r["index"]}">{escape(r["title"])} ↗</a>'
        title = escape(r["title"])
        if not r["value"] and k != "跨度":
            link = title = "无"
        value = f'{verb} {r["value"]} {unit}'
        records.append(f'<div><small>{name}</small>{link}<b>{value}</b></div>')
        md.append(f"- **{name}**　{title}，{value}")
    records.append(f'<div><small>最常出现主题</small><a href="#topics">{escape(top[0])} ↗</a><b>{top[1]} 次</b></div>')
    md.append(f"- **最常出现主题**　{escape(top[0])}（{top[1]} 次）")
    quips, notes = notice_cards(extra, stats["回答"], label)
    md.extend(notes)
    md.append("## 二、使用行为与偏好分析")
    modules = []
    for index,(name,desc,charts) in enumerate([
        ("提问与回答关键词","字号越大，提到这个词的消息越多。每条消息内的重复词只算一次。",
         [("你的提问","提问词频",cloud),("D老师的回答","回复词频",cloud)]),
        ("对话主题分布","按会话计数，一次对话可以涉及多个主题。",
         [("最常聊的主题","主题",lambda d:bars(d,15))]),
        ("联网搜索行为",f'{extra["联网会话"]} 个会话里发起了 {stats["搜索次数"]} 次搜索，返回 {extra["搜索结果数"]:,} 条结果。',
         [("搜索来源 · 结果数","搜索来源",bars),("联网主题 · 会话数","联网主题",bars)]),
        ("文件投喂",f'{extra["上传会话"]} 个会话，共上传 {stats["附件数"]} 个文件。',
         [("文件类型","文件类型",pie),("文件主题 · 会话数","文件主题",bars)])],1):
        heading = f"{index}. {name}"
        md.extend(["### "+heading, desc])
        panels = []
        for title,key,plot in charts:
            data = extra[key]
            listing = "　".join(f"{escape(k)}（{n}）" for k,n in Counter(data).most_common(15)) or "暂无记录"
            md.append(f"**{title}**　{listing}")
            panels.append(f'<article><h4>{title}</h4>{plot(data)}</article>')
        anchor = ' id="topics"' if index == 2 else ""
        modules.append(f'<h3{anchor}>{heading}</h3><p>{desc}</p><div class="grid">{"".join(panels)}</div>')
    story = ""
    if essay:
        (out / f"{label}_AI_Annual_Report.md").write_text(essay, encoding="utf8")
        story = f'<section id="story"><h2>三、D老师写给你的一封信</h2>{prose(essay)}</section>'
        md.extend(["## 三、D老师写给你的一封信", re.sub(r"(?m)^#+ ", "### ",essay)])
    (out/"年度回顾.md").write_text("\n\n".join(md),encoding="utf8")
    timeline = ("四" if essay else "三")+"、全年对话时间线摘要"
    md.append("## "+timeline)
    groups = focus_groups(rows)
    count = sum(map(len, groups))
    leaders = {g[0]:g for g in groups if len(g)>1}
    followers = {i for g in groups for i in g[1:]}
    items = []
    for i,r in enumerate(rows,1):
        mark = "★ " if r.get("important") else ""
        title = mark + f"#{i} · " + r["date"] + " · " + r["title"]
        desc = r.get("detail") or r.get("summary","")
        if i in leaders and r.get("group_detail"):
            desc = "同组扩写 · " + r["group_detail"] + "\n\n本条摘要 · " + desc
        tags = " / ".join(r.get("tags",[])+[s for s,k in [("联网","has_search"),("附件","has_file")] if r[k]])
        md.extend(["### "+escape(title),escape(tags),escape(desc)])
        style = "normal" if not mark else ("star follow" if i in followers else "star")
        badge = more = ""
        if i in leaders:
            members = leaders[i]
            badge = f'<span class="group-count">{len(members)} 个会话</span>'
            children = []
            seen = {desc}
            for j in members[1:]:
                other = rows[j-1]
                body = other.get("detail") or other.get("summary","")
                note = "与上方摘要相同" if body in seen else escape(body)
                seen.add(body)
                children.append(f'<details><summary>#{j} · {escape(other["title"])}</summary><p>{note}</p></details>')
            more = '<div class="continuations"><small>同日相关会话</small>' + "".join(children) + "</div>"
        items.append(f'<details id="c{i}" class="{style}"><summary>{escape(title)}{badge}</summary>'
                     f'<small>{escape(tags)}</small><p>{escape(desc)}</p>{more}</details>')
    (out/"report.md").write_text("\n\n".join(md),encoding="utf8")
    css = Path(__file__).with_name("report.css").read_text(encoding="utf8")
    html = f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>{escape(label)} · DeepSeek 对话年报</title><style>{css}</style>
<header><div><small>DEEPSEEK　 /　 YEAR IN REVIEW</small>
<h1><em>{escape(label)}</em>对话年报</h1><p>这一年，有 {stats["提问天数"]} 天你向 D老师提了问题。</p></div>{cover()}</header>
<nav><a href="#overview">年度概览</a><a href="#behavior">行为与偏好</a>
{'<a href="#story">D老师的信</a>' if essay else ''}<a href="#list">对话时间线</a></nav>
<main><section id="overview"><h2>一、年度概览</h2><div class="metrics">{cards}</div>
<div class="records">{"".join(records)}</div>{quips}
<h4>每月提问量</h4>{monthplot(stats["月度提问"])}
<details><summary>按小时查看提问量</summary>{monthplot({str(i).zfill(2):extra["时段提问"].get(str(i).zfill(2),0) for i in range(24)}, True)}</details></section>
<section id="behavior"><h2>二、使用行为与偏好分析</h2>{"".join(modules)}</section>
{story}<section id="list"><h2>{timeline}</h2><input type="checkbox" id="focus"><label for="focus">只看 ★ 重点会话</label>
<small class="focus-info">{count} 个会话 · {len(groups)} 组　展开查看同日相关会话</small>
{"".join(items)}</section></main></html>"""
    (out/"report.html").write_text(html, encoding="utf8")
