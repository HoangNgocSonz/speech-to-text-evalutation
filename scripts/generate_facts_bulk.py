from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

from stt_eval.facts import generate_facts_template_from_transcript


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Generate draft <stem>.facts.json files from existing reference transcripts (.txt)."
    )
    ap.add_argument("--ref_dir", default="reference", help="Directory containing reference .txt transcripts.")
    ap.add_argument("--pattern", default="*.txt", help="Glob pattern for transcripts (default: *.txt).")
    ap.add_argument("--domain", default="healthcare_eldercare", help="Domain label in facts.json (metadata only).")
    ap.add_argument("--force", action="store_true", help="Overwrite facts.json if it exists.")
    ap.add_argument("--dry_run", action="store_true", help="Print what would be done without writing files.")
    args = ap.parse_args()

    ref_dir = Path(args.ref_dir)
    if not ref_dir.exists() or not ref_dir.is_dir():
        raise SystemExit(f"ref_dir not found or not a directory: {ref_dir}")

    transcripts = sorted(ref_dir.glob(args.pattern))
    if not transcripts:
        print(f"No transcripts found in {ref_dir} matching {args.pattern}")
        return 0

    created = 0
    overwritten = 0
    skipped = 0
    errors: List[Tuple[str, str]] = []

    for tpath in transcripts:
        out_path = tpath.with_suffix(".facts.json")
        existed = out_path.exists()
        if existed and not args.force:
            skipped += 1
            continue

        try:
            text = tpath.read_text(encoding="utf-8", errors="replace")
            template = generate_facts_template_from_transcript(text, domain=args.domain)

            if args.dry_run:
                action = "OVERWRITE" if existed else "CREATE"
                print(f"{action}: {out_path}")
                continue

            out_path.write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")
            if existed:
                overwritten += 1
            else:
                created += 1
        except Exception as e:
            errors.append((str(tpath), repr(e)))

    if args.dry_run:
        print(
            f"Dry-run complete. transcripts={len(transcripts)} skipped={skipped} would_write={len(transcripts)-skipped}"
        )
        return 0

    print(
        f"Done. transcripts={len(transcripts)} created={created} overwritten={overwritten} skipped={skipped} errors={len(errors)}"
    )
    if errors:
        print("\nErrors:")
        for p, err in errors[:20]:
            print(f"- {p}: {err}")
        if len(errors) > 20:
            print(f"... {len(errors)-20} more")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
