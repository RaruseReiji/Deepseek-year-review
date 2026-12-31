"""Conversation-tree measures for the annual review."""
import re
import logging
from collections import Counter
from datetime import datetime
from html import unescape
from pathlib import Path
from urllib.parse import urlsplit
from history_io import body


def records(chats):
    best = {}
    for i, c in enumerate(chats, 1):
        msgs = c["messages"]
        nodes = {str(m["id"]): m for m in msgs}
        kids = Counter(str(m["parent_id"]) for m in msgs if m.get("parent_id") is not None)
        values = dict(跨度=round((datetime.fromisoformat(msgs[-1]["inserted_at"]) -
                                datetime.fromisoformat(msgs[0]["inserted_at"])).total_seconds()/3600, 2),
                      轮数=0, 重问=0, 重答=0)
        depth = {}
        for key, m in nodes.items():
            kind = "重答" if m["role"] == "USER" else "重问"
            values[kind] = max(values[kind], kids[key]-1)
            path, seen = [], set()
            while key in nodes and key not in depth and key not in seen:
                seen.add(key)
                path.append(key)
                key = str(nodes[key].get("parent_id"))
            count = depth.get(key, 0)
            for k in reversed(path):
                v = nodes[k]
                parent = nodes.get(str(v.get("parent_id")), {})
                if v["role"] == "ASSISTANT" and body(v).strip() and parent.get("role") == "USER":
                    count += 1
                depth[k] = count
            values["轮数"] = max(values["轮数"], count)
        for k, v in values.items():
            if k not in best or v > best[k]["value"]:
                best[k] = dict(index=i, title=c.get("title") or "无标题", value=v)
    return best


def notices(text):
    if re.search(r"服务器繁忙[，,]?\s*请稍后再试", text):
        yield "繁忙"
    if re.search("你好，这个问题我暂时无法回答|对不起，我还没有学会如何思考这类问题", text):
        yield "拒答"


def past_notices(history, start, end):
    """Use only the nearest earlier year with actual replies, for annual reports."""
    if start[4:] != "-01-01" or end != start[:4] + "-12-31":
        return None
    counts = {}
    for chat in history:
        for m in chat["messages"]:
            year = m["inserted_at"][:4]
            if m["role"] != "ASSISTANT" or year >= start[:4]:
                continue
            text = body(m).strip()
            if text:
                counts.setdefault(year, Counter()).update(notices(text))
    if counts:
        year = max(counts)
        return {"年份": year, "错误提示": dict(counts[year])}
    return None


def measure(chats):
    users, answers, files = [], [], []
    sites, models, errors, branches, modes = (Counter() for _ in range(5))
    days = {"繁忙": Counter(), "拒答": Counter()}
    events = []
    for c in chats:
        msgs = c["messages"]
        children = Counter(str(m.get("parent_id")) for m in msgs)
        searches, before = 0, len(files)
        for m in msgs:
            model = m.get("model")
            if model:
                models[model] += 1
            branches[m["role"]] += max(0, children[str(m["id"])]-1)
            if m["role"] == "USER":
                users.append(m)
                thinking = m.get("thinking_enabled")
                if thinking is None:
                    thinking = {"deepseek-reasoner": True, "deepseek-chat": False}.get(model)
                modes[{True: "深度思考", False: "普通模式", None: "未知"}[thinking]] += 1
            else:
                text = body(m).strip()
                if text:
                    answers.append(m)
                for name in notices(text):
                    errors[name] += 1
                    days[name][m["inserted_at"][:10]] += 1
            attached = []
            for f in m["fragments"]:
                if f["type"] == "FILE":
                    attached.extend(f.get("files") or [])
                if f["type"] in ("TOOL_SEARCH", "SEARCH"):
                    searches += 1
                    for r in f.get("results") or []:
                        site = (r.get("site_name") or "").strip()
                        if not site:
                            try:
                                site = urlsplit(r.get("url") or "").hostname
                            except ValueError:
                                site = None
                        sites[site or "未知"] += 1
            files.extend(attached or m.get("files") or [])
        events.append((searches, len(files)-before))
    dates = Counter(m["inserted_at"][:10] for m in users)
    best = records(chats)
    stats = dict(会话=len(chats), 提问=len(users), 回答=len(answers), 提问天数=len(dates),
                 搜索次数=sum(a for a,b in events), 附件数=len(files),
                 单个会话最多提问=max(sum(m["role"] == "USER" for m in c["messages"]) for c in chats),
                 最长会话跨度小时=round(best["跨度"]["value"], 1),
                 月度提问=dict(sorted(Counter(m["inserted_at"][:7] for m in users).items())))
    extra = dict(时段提问=Counter(m["inserted_at"][11:13] for m in users),
                 搜索来源=dict(sites.most_common(15)), 搜索结果数=sum(sites.values()),
                 模型标记=models, 文件类型=Counter((Path(f.get("file_name") or "").suffix[1:] or "未知").upper() for f in files),
                 错误提示=errors, 重答分支=branches["USER"], 追问分支=branches["ASSISTANT"],
                 模式=modes, 纪录=best, 每日提示=days, 会话事件=events,
                 联网会话=sum(bool(a) for a,b in events), 上传会话=sum(bool(b) for a,b in events))
    return stats, extra, users, answers


def clean_words(text):
    text = unescape(text)
    text = re.sub(r"(?is)<(script|style|svg|score-partwise|score-timewise|head)\b[^>]*>.*?</\1\s*>|<!--.*?-->|\x60{3}.*?\x60{3}", " ", text)
    text = re.sub(r"(?is)</?[a-z!?][^<>]*>|https?://\S+|&\w+;", " ", text)
    return text.replace("一名医学生", "一名 医学生")


def words(messages):
    import jieba
    jieba.setLogLevel(logging.ERROR)
    ignored = set("这个 那个 可以 什么 一个 一些 需要 如何 以及 但是 我们 他们 可能 没有 进行 通过 使用 如果 是否 这样 因为 所以 不是 就是 问题 根据 比如 请问 这些 其中 还是 然后 对于 还有 以下 非常 直接 相关 自己 你们 已经 现在 这里 怎么 应该 这种 情况 主要 其他 作为 http https com the and from of to in on for is by an with or as that it et al class span div style id type name value true false null 你好 认为 一下 给出 分别 里面 之后 关于 通常 导致 建议 核心 出现 影响 不同 存在 包括 结果 具体 常见 进一步 可能性 考虑".split())
    ignored.update("正在 下面 为什么 时候 一般 对应 哪些 几个 一次 关键 这是 完全 因此 同时 部分 重要 尤其 一种 本身 属于 所有 提供 相关 明确 提示 结合 理解 无法 过程 只有 有些 应当 不要 一名 发现 比较 方面 由于 还有 什么样 例如 注意 知道 请帮我 之后 目前 其实 最后 大量".split())
    tokenizer = jieba.Tokenizer()
    tokenizer.add_word("医学生", freq=1000000)
    freq = Counter()
    for m in messages:
        text = clean_words(body(m))
        terms = Counter(w for w in tokenizer.cut(text.lower()) if w not in ignored and
                        re.fullmatch(r"[a-z\u4e00-\u9fff]{2,14}", w))
        freq.update(terms.keys())
    return dict(freq.most_common(36))
