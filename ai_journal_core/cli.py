#!/usr/bin/env python3
"""CLI: python3 -m ai_journal_core.cli evaluate paper.pdf
       python3 -m ai_journal_core.cli evaluate --title "..." --abstract "..."
       python3 -m ai_journal_core.cli evaluate --mock --input examples/sample_input.json
"""
import argparse
import json
import sys

from .core import PaidApiStop, evaluate_paper


def main(argv=None):
    ap = argparse.ArgumentParser(description="AIジャーナル論文評価CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ev = sub.add_parser("evaluate", help="論文1本を評価する")
    ev.add_argument("pdf", nargs="?", help="論文PDFのパス")
    ev.add_argument("--input", help="入力JSONファイル (title/abstract/field/year/category)")
    ev.add_argument("--title")
    ev.add_argument("--abstract")
    ev.add_argument("--field", help="math / cs など（任意）")
    ev.add_argument("--year", type=int)
    ev.add_argument("--category", default="preprint",
                    choices=["research_paper", "paper", "preprint",
                             "masters_thesis", "free_research",
                             "press_release", "other"])
    ev.add_argument("--mock", action="store_true",
                    help="APIキーなしで入出力整形と似た論文検索だけ確認する")
    ev.add_argument("--out", help="出力JSONの保存先（省略時は標準出力）")
    args = ap.parse_args(argv)

    kwargs = {"mock": args.mock, "category": args.category}
    if args.input:
        with open(args.input, encoding="utf-8") as f:
            data = json.load(f)
        kwargs.update({k: data.get(k) for k in
                       ("title", "abstract", "full_text", "field", "year")
                       if data.get(k) is not None})
        if data.get("category"):
            kwargs["category"] = data["category"]
    if args.pdf:
        kwargs["pdf_path"] = args.pdf
    if args.title:
        kwargs["title"] = args.title
    if args.abstract:
        kwargs["abstract"] = args.abstract
    if args.field:
        kwargs["field"] = args.field
    if args.year:
        kwargs["year"] = args.year
    try:
        result = evaluate_paper(**kwargs)
    except PaidApiStop as e:
        print(json.dumps({"error": "paid_api_stop", "detail": str(e)},
                         ensure_ascii=False), file=sys.stderr)
        return 2
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
