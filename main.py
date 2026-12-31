"""DeepSeek Year Review 2.0.0"""
import argparse
import getpass
import os
import sys
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urlsplit

from history_io import CST, merge, period, save
from report import measure, render, words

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
    parser.add_argument("--base-url", help="仅 custom 使用")
    parser.add_argument("--model")
    parser.add_argument("--context", type=int)
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--focus", type=int, default=15, help="扩写上限百分比，0 关闭")
    parser.add_argument("--version", action="version", version="DeepSeek Year Review 2.0.0")
    a = parser.parse_args(argv)
    if not 0 <= a.focus <= 100 or not 1 <= a.workers <= 32:
        parser.error("扩写比例 0–100，并发 1–32")
    if a.base_url and a.provider != "custom":
        parser.error("自定义地址请指定 --provider custom")
    if not argv:
        print("DeepSeek 年度回顾  2.0.0\n输入路径后按回车，可多次添加。直接回车结束选择。")
        while True:
            path = input("ZIP / 文件夹 / JSON > ").strip().strip("\"'")
            if not path:
                break
            a.paths.append(path)
        a.year = int(input(f"年份 [{YEAR}] > ") or YEAR)
        a.archive = input("保存所有年份的合并原文？[y/N] ").lower() == "y"
    if not a.paths:
        parser.error("请指定至少一个导出文件或目录")
    return a


def writer(a, cache):
    from review import Writer
    base, model, env, context = PROVIDERS[a.provider]
    if a.provider == "custom":
        base = a.base_url or input("兼容接口 Base URL > ").strip()
        model = a.model or input("模型 ID > ").strip()
        url = urlsplit(base)
        if (not model or not url.hostname or url.username or url.password or url.query or url.fragment
                or not (url.scheme == "https" or
                        (url.scheme == "http" and url.hostname in ("127.0.0.1", "localhost", "::1")))):
            raise ValueError("请输入模型名和 HTTPS 地址，仅本机可用 HTTP")
    key = (a.key_file.read_text(encoding="utf-8-sig").strip() if a.key_file
           else os.getenv(env) or getpass.getpass(f"{a.provider} API Key（隐藏输入）> ").strip())
    if not key:
        raise ValueError("未输入 API Key")
    return Writer(key, base, a.model or model, a.context or context, cache, a.provider == "deepseek")


def run(argv):
    a = options(argv)
    start = (a.start or date(a.year, 1, 1)).isoformat()
    end = (a.end or date(a.year, 12, 31)).isoformat()
    label = f"{start} 至 {end}" if a.start or a.end else str(a.year)
    history, audit = merge(a.paths)
    print("合并结果", audit)
    chats = period(history, start, end)
    if not chats:
        raise ValueError("所选日期没有消息，请检查年份或日期范围")
    stats, extra, users, answers = measure(chats)
    print(label, stats)
    if not argv:
        choice = input("1 本地统计（默认）  2 DeepSeek Flash  3 DeepSeek Pro  4 OpenAI  5 自定义 > ") or "1"
        if choice not in ("1","2","3","4","5"):
            raise ValueError("选项无效")
        a.provider = {"4":"openai", "5":"custom"}.get(choice, "deepseek")
        if choice == "3":
            a.model = "deepseek-v4-pro"
        if choice != "1":
            print("将向所选服务发送提问文本和汇总，可能含隐私并产生费用。过滤不保证匿名。")
            a.ai = input("继续联网？[y/N] ").lower() == "y"
    root = a.out or Path("AI_Annual_Report_" + label.replace(" 至 ", "_"))
    out = root / (a.provider if a.ai else "local")
    save(root/"merge_stats.json", audit)
    if a.archive:
        save(root/"history.json", history)
    rows = [dict(date=c["date"], title=c.get("title") or "无标题", id=c["id"]) for c in chats]
    essay = ""
    if a.ai:
        w = writer(a, root/"cache")
        try:
            rows = w.summarize(chats, a.workers, a.focus/100)
            essay = w.report(stats, rows)
        finally:
            w.client.close()
    print("正在统计高频词…")
    extra.update(提问词频=words(users), 回复词频=words(answers))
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
