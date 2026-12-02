#!/usr/bin/env python3
"""
一鍵建立新的 AI 學習筆記，並自動更新 README.md 索引表。

用法：
  python3 scripts/new_note.py "Transformer Self-Attention 原理" --tags "LLM,Attention"
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = ROOT / "templates" / "daily-note.md"
NOTES_DIR = ROOT / "notes"
README_PATH = ROOT / "README.md"

START_MARKER = "<!-- NOTES_INDEX_START -->"
END_MARKER = "<!-- NOTES_INDEX_END -->"


def slugify(text: str) -> str:
    ascii_part = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return ascii_part or "note"


def update_readme_index(date_str: str, title: str, tags_md: str, rel_note: str, lab: str) -> None:
    content = README_PATH.read_text(encoding="utf-8")
    if START_MARKER not in content or END_MARKER not in content:
        return

    new_row = f"| {date_str} | {title} | {tags_md} | [{Path(rel_note).name}]({rel_note}) | {lab} |"
    if new_row in content:
        return

    before, rest = content.split(START_MARKER, 1)
    table_block, after = rest.split(END_MARKER, 1)
    lines = [line for line in table_block.strip("\n").splitlines() if line.strip()]
    lines.append(new_row)
    updated_block = "\n" + "\n".join(lines) + "\n"
    README_PATH.write_text(f"{before}{START_MARKER}{updated_block}{END_MARKER}{after}", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a new AI learning note.")
    parser.add_argument("title", help="筆記標題")
    parser.add_argument("--tags", default="AI", help="逗號分隔標籤，例如 'LLM,RAG'")
    parser.add_argument("--slug", default="", help="自訂檔名英文代稱")
    parser.add_argument("--lab", default="-", help="對應實驗路徑或說明")
    parser.add_argument("--date", default=dt.date.today().isoformat(), help="日期 YYYY-MM-DD")
    args = parser.parse_args()

    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    slug = args.slug.strip() or slugify(args.title)
    note_filename = f"{args.date}-{slug}.md"
    note_path = NOTES_DIR / note_filename

    if note_path.exists():
        raise SystemExit(f"筆記已存在：{note_path}")

    tags_list = [t.strip() for t in args.tags.split(",") if t.strip()]
    tags_md = " ".join(f"`{t}`" for t in tags_list) or "`AI`"

    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    rendered = (
        template.replace("{{TITLE}}", args.title)
        .replace("{{DATE}}", args.date)
        .replace("{{TAGS}}", tags_md)
        .replace("{{LAB_LINK}}", args.lab)
    )
    note_path.write_text(rendered, encoding="utf-8")

    update_readme_index(args.date, args.title, tags_md, f"notes/{note_filename}", args.lab)
    print(f"已建立筆記：{note_path}")


if __name__ == "__main__":
    main()
