"""DeepSeek Year Review 2.0.0"""
import argparse
import json
import getpass
import os
import sys
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urlsplit

from history_io import CST, merge, period, save
from metrics import past_notices
from report import measure, render, words, topics

YEAR = datetime.now(CST).year
PROVIDERS = {
    "deepseek": ("https://api.deepseek.com", "deepseek-flash", "DEEPSEEK_API_KEY", 1000000),
    "openai": ("https://api.openai.com/v1", "gpt-4o-mini", "OPENAI_API_KEY", 128000),
    "custom": ("", "", "REVIEW_API_KEY", 32768),
}


def options(argv):
    parser = argparse.ArgumentParser(description="DeepSeek 年度回顾，默认只做本地统计")
    parser.add_argument("paths", nargs="*", help="导出 ZIP、目录或 JSON，可多选")
    parser.add_argument("--year", type=int, default=YEAR)
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--end", type=date.fromisoformat)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--archive", action="store_true", help="保存全年份合并记录")
    parser.add_argument("--ai", action="store_true", help="发送筛选后的提问给模型，可能收费")
    parser.add_argument("--provider", choices=PROVIDERS, default="deepseek")
    parser.add_argument("--deepseek-options", action="store_true", help="自定义服务启用 DeepSeek thinking 和 JSON 参数")
    parser.add_argument("--base-url", help="仅 custom 使用")
    parser.add_argument("--model", "--summary-model", help="逐条摘要与重点扩写模型")
    parser.add_argument("--letter-model", help="同一供应商的写信模型，DeepSeek 默认 Flash")
    parser.add_argument("--previous-letter", type=Path, help="可选，发送往年信件 Markdown 或 TXT")
    parser.add_argument("--reuse", type=Path, help="直接使用已有 AI 报告目录，只写信")
    parser.add_argument("--context", type=int)
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--focus", type=int, default=15, help="扩写上限百分比，0 关闭")
    parser.add_argument("--version", action="version", version="DeepSeek Year Review 2.0.0")
    a = parser.parse_args(argv)
    if not 0 <= a.focus <= 100 or not 1 <= a.workers <= 32:
        parser.error("扩写比例 0–100，并发 1–32")
    if a.deepseek_options and a.provider != "custom":
        parser.error("--deepseek-options 仅适用于自定义服务")
    if a.base_url and a.provider != "custom":
        parser.error("自定义地址请指定 --provider custom")
    if not argv:
        print("DeepSeek 年度回顾  2.0.0\n输入路径后按回车，可多次添加。直接回车结束选择。")
        while True:
            path = input("ZIP / 文件夹 / JSON（输入 R 复用摘要） > ").strip().strip("\"'")
            if not path:
                break
            if not a.paths and path.lower() == "r":
                a.reuse = Path(input("已有 AI 报告目录 > ").strip().strip("\"'"))
                break
            a.paths.append(path)
        a.year = int(input(f"年份 [{YEAR}] > ") or YEAR)
        a.archive = not a.reuse and input("保存所有年份的合并原文？[y/N] ").lower() == "y"
    if argv and (a.previous_letter or a.reuse) and not a.ai:
        parser.error("复用摘要或导入旧信请显式指定 --ai")
    if a.reuse and (a.paths or a.archive):
        parser.error("--reuse 仅需要已有报告目录，不同时导入原始记录或归档")
    if not a.paths and not a.reuse:
        parser.error("请指定至少一个导出文件或目录")
    return a


def writer(a, cache):
    from review import Writer
    base, model, env, context = PROVIDERS[a.provider]
    if a.provider == "custom":
        base = a.base_url or input("兼容接口 Base URL > ").strip()
        model = a.model or input("模型 ID > ").strip()
        url = urlsplit(base)
        if not a.model:
            if not a.deepseek_options:
                a.deepseek_options = input("接口支持 DeepSeek 思考开关和 JSON 模式？[y/N] ").lower() == "y"
            if a.context is None:
                a.context = int(input("上下文长度 [32768] > ") or 32768)
        if (not model or not url.hostname or url.username or url.password or url.query or url.fragment
                or not (url.scheme == "https" or
                        (url.scheme == "http" and url.hostname in ("127.0.0.1", "localhost", "::1")))):
            raise ValueError("请输入模型名和 HTTPS 地址，仅本机可用 HTTP")
    key = (a.key_file.read_text(encoding="utf-8-sig").strip() if a.key_file
           else os.getenv(env) or getpass.getpass(f"{a.provider} API Key（隐藏输入）> ").strip())
    if not key:
        raise ValueError("未输入 API Key")
    w = Writer(key, base, a.model or model, a.context or context, cache, a.provider == "deepseek" or a.deepseek_options)
    w.letter_model = a.letter_model or ("deepseek-flash" if a.provider == "deepseek" else w.model)
    return w


def read_letter(path):
    if not path:
        return ""
    if path.suffix.lower() not in (".md", ".txt", ".markdown"):
        raise ValueError("请使用 Markdown 或 TXT 格式的往年信件")
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        raise ValueError("往年信件为空")
    return text


def reuse(directory, start, end):
    rows = json.loads((directory/"summary_results.json").read_bytes())
    extra = json.loads((directory/"statistic_results.json").read_bytes())
    if (not rows or len(rows) != extra.get("会话") or len(rows) != len(extra.get("会话事件", []))
            or not all(start <= r["date"] <= end and "summary" in r for r in rows)
            or not any("sampled" in r for r in rows)
            or (extra.get("统计区间") and extra["统计区间"] != [start, end])):
        raise ValueError("请核对已有 AI 报告的版本、日期范围和摘要数量")
    keys = ("会话","提问","回答","提问天数","搜索次数","附件数","单个会话最多提问","最长会话跨度小时","月度提问")
    return rows, {k:extra.pop(k) for k in keys}, extra


def run(argv):
    a = options(argv)
    start = (a.start or date(a.year, 1, 1)).isoformat()
    end = (a.end or date(a.year, 12, 31)).isoformat()
    label = f"{start} 至 {end}" if a.start or a.end else str(a.year)
    if a.reuse:
        rows, stats, extra = reuse(a.reuse, start, end)
        print("复用已有摘要", len(rows))
    else:
        history, audit = merge(a.paths)
        print("合并结果", audit)
        chats = period(history, start, end)
        if not chats:
            raise ValueError("所选日期没有消息，请检查年份或日期范围")
        stats, extra, users, answers = measure(chats)
        extra["往年提示"] = past_notices(history, start, end)
        rows = [dict(date=c["date"], title=c.get("title") or "无标题", id=c["id"]) for c in chats]
    print(label, stats)
    if not argv:
        choice = input("1 本地统计（默认）  2 DeepSeek（摘要 Flash）  3 DeepSeek（摘要 Pro）  4 OpenAI  5 自定义 > ") or "1"
        if choice not in ("1","2","3","4","5"):
            raise ValueError("选项无效")
        a.provider = {"4":"openai", "5":"custom"}.get(choice, "deepseek")
        if choice == "3":
            a.model = "deepseek-v4-pro"
        if choice != "1":
            if a.provider == "deepseek":
                pick = input("写信模型  1 Flash（默认）  2 Pro > ").strip()
                if pick not in ("", "1", "2"):
                    raise ValueError("写信模型选项无效")
                a.letter_model = {"1":"deepseek-flash", "2":"deepseek-v4-pro"}.get(pick)
            else:
                if a.provider == "openai":
                    a.model = input("摘要模型 ID [gpt-4o-mini] > ").strip() or None
                a.letter_model = input("写信模型 ID（回车沿用摘要模型） > ").strip() or None
            path = input("可选：往年信件 .md / .txt 路径（回车跳过） > ").strip().strip("\"'")
            a.previous_letter = Path(path) if path else None
            print("将向所选服务发送摘要、标题、统计和所选旧信全文。新生成摘要时还会发送过滤后的提问。可能含隐私并产生费用。")
            a.ai = input("继续联网？[y/N] ").lower() == "y"
            if not a.ai:
                return
        elif a.reuse:
            return
    previous = read_letter(a.previous_letter)
    root = a.out or Path("AI_Annual_Report_" + label.replace(" 至 ", "_"))
    out = root / (a.provider if a.ai else "local")
    if not a.reuse:
        save(root/"merge_stats.json", audit)
        if a.archive:
            save(root/"history.json", history)
        print("正在统计高频词…")
        extra.update(提问词频=words(users), 回复词频=words(answers))
    extra["统计区间"] = [start, end]
    essay = ""
    if a.ai:
        from review import letter_stats, edit_rows
        w = writer(a, root/"cache")
        try:
            if not a.reuse:
                print("摘要模型", w.model)
                rows = w.summarize(chats, a.workers, a.focus/100)
            edit_rows(rows)
            topics(rows, extra)
            print("写信模型", w.letter_model, "已导入往年信件" if previous else "仅使用本期数据")
            essay = w.report(letter_stats(label, stats, extra, rows), rows, previous)
        finally:
            w.client.close()
    render(out, label, stats, extra, rows, essay)
    print("报告已保存", (out/"report.html").resolve())


if __name__ == "__main__":
    try:
        run(sys.argv[1:])
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as e:
        print("处理失败", e if isinstance(e, (ValueError, RuntimeError, OSError)) else "文件格式错误")
        sys.exit(1)
    except Exception as e:
        print("处理失败", type(e).__name__, getattr(e, "status_code", ""), "请检查导出格式、网络和模型配置")
        sys.exit(1)
    finally:
        if len(sys.argv) == 1 and sys.stdin.isatty():
            input("按回车退出…")
