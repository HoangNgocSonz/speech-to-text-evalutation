from __future__ import annotations

import argparse
import json
from pathlib import Path

from stt_eval.facts import generate_facts_template_from_transcript


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate a draft <stem>.facts.json from a reference transcript.")
    ap.add_argument("--transcript", required=True, help="Path to reference transcript .txt (ground truth).")
    ap.add_argument("--out", default="", help="Output path for facts.json. Default: alongside transcript as <stem>.facts.json")
    ap.add_argument("--domain", default="healthcare_eldercare", help="Domain label in facts.json (metadata only).")
    ap.add_argument("--force", action="store_true", help="Overwrite output if it exists.")
    args = ap.parse_args()

    transcript_path = Path(args.transcript)
    if not transcript_path.exists():
        raise SystemExit(f"Transcript not found: {transcript_path}")

    text = transcript_path.read_text(encoding="utf-8", errors="replace")

    out_path = Path(args.out) if args.out else transcript_path.with_suffix(".facts.json")
    if out_path.exists() and not args.force:
        raise SystemExit(f"Output exists: {out_path} (use --force to overwrite)")

    template = generate_facts_template_from_transcript(text, domain=args.domain)

    out_path.write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
