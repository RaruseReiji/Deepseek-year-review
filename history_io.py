"""Read DeepSeek exports without extracting attachments."""
import json
import zipfile
import threading
from datetime import datetime, timezone, timedelta
from pathlib import Path, PurePosixPath

CST = timezone(timedelta(hours=8))


def stamp(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if not dt.tzinfo:
        dt = dt.replace(tzinfo=CST)
    return dt.astimezone(CST).isoformat(timespec="milliseconds")


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf8")
    tmp.replace(path)


def selected(name):
    p = PurePosixPath(name)
    return p.name == "conversations.json" or (
        p.parent.name == "chat_sessions" and p.suffix == ".json")


def documents(path):
    if path.is_dir():
        files = sorted(x for x in path.rglob("*.json") if selected(x.as_posix()))
        for x in files:
            yield json.loads(x.read_bytes())
    elif zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            for item in z.infolist():
                if selected(item.filename):
                    yield json.loads(z.read(item))
    else:
        yield json.loads(path.read_bytes())


def normalize(chat):
    if "messages" not in chat:
        messages = []
        for key, node in chat["mapping"].items():
            if not node.get("message"):
                continue
            m = node["message"].copy()
            if "fragments" not in m:
                raise ValueError("仅支持 DeepSeek 格式")
            m.update(id=str(key), parent_id=node.get("parent"),
                     role="USER" if any(f["type"] == "REQUEST" for f in m["fragments"])
                     else "ASSISTANT")
            messages.append(m)
        chat = {k: v for k, v in chat.items() if k != "mapping"}
        chat["messages"] = messages
    for m in chat["messages"]:
        m["id"] = str(m["id"])
        m["inserted_at"] = stamp(m["inserted_at"])
    chat["inserted_at"] = stamp(chat["inserted_at"])
    chat["updated_at"] = stamp(chat.get("updated_at") or chat["inserted_at"])
    return chat


def body(m):
    return "\n".join(f.get("content") or "" for f in m["fragments"]
                     if f["type"] in ("REQUEST", "RESPONSE", "TEMPLATE_RESPONSE"))


def merge(paths):
    groups = {}
    counts = []
    for path in paths:
        count = 0
        for doc in documents(Path(path)):
            for chat in doc if isinstance(doc, list) else [doc]:
                groups.setdefault(chat["id"], []).append(normalize(chat))
                count += 1
        if not count:
            raise ValueError(f"未找到 DeepSeek 对话：{path}")
        counts.append(count)
    merged = []
    duplicates = conflicts = 0
    for versions in groups.values():
        versions.sort(key=lambda c: (c["updated_at"], "current_message_id" in c))
        messages = {}
        for chat in versions:
            for m in chat["messages"]:
                old = messages.get(m["id"])
                if old:
                    duplicates += 1
                    variants = old.get("previous", []).copy()
                    variants.extend(m.get("previous", []))
                    if body(old) != body(m) or old["role"] != m["role"]:
                        conflicts += 1
                        variants.append({k: v for k, v in old.items() if k != "previous"})
                    if variants:
                        unique = {json.dumps(v, sort_keys=True): v for v in variants}
                        m["previous"] = list(unique.values())
                    if not m.get("model") and old.get("model"):
                        m["model"] = old["model"]
                messages[m["id"]] = m
        merged.append(dict(versions[-1], messages=sorted(messages.values(),
                                                       key=lambda x: x["inserted_at"])))
    merged.sort(key=lambda c: (c["inserted_at"], c["id"]))
    return merged, dict(sources=counts, chats=len(merged), repeated_chats=sum(counts)-len(merged),
                        messages=sum(len(c["messages"]) for c in merged),
                        repeated_messages=duplicates, changed=conflicts)


def period(chats, start, end):
    result = []
    for c in chats:
        messages = [m for m in c["messages"] if start <= m["inserted_at"][:10] <= end]
        if messages:
            result.append(dict(c, messages=messages, date=messages[0]["inserted_at"][:10]))
    return sorted(result, key=lambda c: c["date"])
