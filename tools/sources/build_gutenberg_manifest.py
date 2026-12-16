#!/usr/bin/env python3
"""Build a Scriptonait URL-list from a local pgcorpus/gutenberg checkout.

Run pgcorpus/gutenberg's get_data.py and process_data.py first. This script
uses its metadata.csv and cleaned data/text/ files to choose English texts,
apply a conservative EU author-death screen, estimate token counts, and emit
only direct Project Gutenberg .txt URLs.

The generated list is an import manifest, not the corpus itself. The text
files are fetched by Scriptonait when the YAML is loaded.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

TOKEN_FACTOR = 1.35  # rough English BPE estimate per whitespace word
MAX_DEATH_YEAR = 1955  # life + 70 years, using 2026 as the current year
TARGET_DEFAULT = 750_000_000
MIN_TARGET = 500_000_000
MAX_TARGET = 1_000_000_000

WORD_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
EXCLUDE_RE = re.compile(
    r"periodical|newspaper|magazine|cookery|recipe|catalogue|catalog|"
    r"directory|telephone|manual|textbook|school book|grammar exercise|"
    r"commercial register|patent", re.I
)

BUCKETS = {
    "fiction": re.compile(
        r"fiction|novel|short stor|science fiction|detective|mystery|"
        r"horror|ghost stor|thriller|fantasy|gothic|adventure|romance|"
        r"psychological fiction|tales", re.I
    ),
    "drama": re.compile(r"drama|plays|theatre|theater|tragedy|comedy", re.I),
    "psychology": re.compile(
        r"psychology|psychiatry|psychoanalysis|mental health|dreams?|"
        r"consciousness|memory|perception|hallucination|brain|neuroscience", re.I
    ),
    "philosophy": re.compile(
        r"philosophy|metaphysics|epistemology|ethics|logic|aesthetics|"
        r"existentialism|philosophical", re.I
    ),
    "narrative_nonfiction": re.compile(
        r"biography|autobiography|memoir|diaries|letters|travel|"
        r"history|personal narrative|reminiscences", re.I
    ),
}

MIX = {
    "fiction": 0.60,
    "drama": 0.10,
    "psychology": 0.10,
    "philosophy": 0.10,
    "narrative_nonfiction": 0.10,
}

WEIGHTS = {
    "fiction": 2.0,
    "drama": 1.5,
    "psychology": 1.0,
    "philosophy": 0.8,
    "narrative_nonfiction": 0.8,
}


def parse_literal(value):
    if value is None:
        return None
    value = str(value).strip()
    if not value or value.lower() in {"nan", "none", "null"}:
        return None
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def as_list(value):
    value = parse_literal(value)
    if value is None:
        return []
    if isinstance(value, set):
        return sorted(str(x) for x in value if x is not None)
    if isinstance(value, (list, tuple)):
        return [str(x) for x in value if x is not None]
    return [str(value)]


def year_value(value):
    value = parse_literal(value)
    if isinstance(value, (list, tuple, set)):
        years = []
        for item in value:
            try:
                years.append(int(item))
            except (TypeError, ValueError):
                return None
        return min(years) if years else None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def classify(subjects):
    joined = " | ".join(subjects)
    if EXCLUDE_RE.search(joined):
        return None
    for name, pattern in BUCKETS.items():
        if pattern.search(joined):
            return name
    return None


def yaml_quote(value):
    return json.dumps(str(value), ensure_ascii=False)


def load_candidates(metadata_path: Path, text_dir: Path):
    buckets = defaultdict(list)
    missing_text = 0
    excluded_rights = 0
    excluded_language = 0
    excluded_subject = 0

    with metadata_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            raw_id = str(row.get("id", "")).strip()
            match = re.search(r"(\d+)$", raw_id)
            if not match:
                continue
            book_id = int(match.group(1))

            if str(row.get("type", "")).strip().lower() != "text":
                continue

            languages = [x.lower() for x in as_list(row.get("language"))]
            if "en" not in languages and "english" not in languages:
                excluded_language += 1
                continue

            # Conservative German/EU screen: require a known death year no
            # later than 1955. Missing contributor/translator dates are not
            # silently treated as public domain.
            death = year_value(row.get("authoryearofdeath"))
            if death is None or death > MAX_DEATH_YEAR:
                excluded_rights += 1
                continue

            subjects = as_list(row.get("subjects"))
            bucket = classify(subjects)
            if bucket is None:
                excluded_subject += 1
                continue

            text_path = text_dir / f"PG{book_id}_text.txt"
            if not text_path.is_file():
                missing_text += 1
                continue

            try:
                text = text_path.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                missing_text += 1
                continue

            words = len(WORD_RE.findall(text))
            if words < 1_000:
                continue
            estimated_tokens = int(words * TOKEN_FACTOR)
            if estimated_tokens < 1_000:
                continue

            title = str(row.get("title") or f"Project Gutenberg eBook {book_id}").strip()
            author = str(row.get("author") or "Unknown").strip()
            try:
                downloads = int(float(row.get("downloads") or 0))
            except (TypeError, ValueError):
                downloads = 0

            buckets[bucket].append({
                "id": book_id,
                "title": title,
                "author": author,
                "death": death,
                "subjects": subjects,
                "tokens": estimated_tokens,
                "downloads": downloads,
            })

    for values in buckets.values():
        values.sort(key=lambda x: (x["downloads"], x["tokens"], -x["id"]), reverse=True)

    stats = {
        "missing_text": missing_text,
        "excluded_rights": excluded_rights,
        "excluded_language": excluded_language,
        "excluded_subject": excluded_subject,
    }
    return buckets, stats


def select_sources(buckets, target):
    selected = []
    used_ids = set()
    selected_tokens = 0
    bucket_tokens = defaultdict(int)

    for bucket, share in MIX.items():
        quota = int(target * share)
        for item in buckets.get(bucket, []):
            if bucket_tokens[bucket] >= quota:
                break
            if item["id"] in used_ids:
                continue
            selected.append((bucket, item))
            used_ids.add(item["id"])
            bucket_tokens[bucket] += item["tokens"]
            selected_tokens += item["tokens"]

    remaining = []
    for bucket, items in buckets.items():
        for item in items:
            if item["id"] not in used_ids:
                remaining.append((bucket, item))
    remaining.sort(key=lambda pair: (pair[1]["downloads"], pair[1]["tokens"]), reverse=True)

    for bucket, item in remaining:
        if selected_tokens >= target:
            break
        selected.append((bucket, item))
        used_ids.add(item["id"])
        selected_tokens += item["tokens"]
        bucket_tokens[bucket] += item["tokens"]

    return selected, selected_tokens, bucket_tokens


def write_yaml(output_path: Path, selected, target, total_tokens, bucket_tokens):
    lines = [
        "---",
        "type: url-list",
        "# Generated from a local pgcorpus/gutenberg corpus snapshot.",
        f"# Target: {target:,} estimated tokens; selected: {total_tokens:,} estimated tokens.",
        "# Estimate = English word count x 1.35; the app's byte-BPE count will differ.",
        "# Only direct .txt downloads are listed. Source texts are not committed here.",
        "# Rights screen: English + Project Gutenberg Text + known author death <= 1955.",
        "# This is a conservative author-date screen, NOT a complete translator/edition rights audit.",
        "sources:",
    ]
    for bucket, item in selected:
        tags = [bucket, "project-gutenberg", "english", "eu-rights-candidate"]
        subjects = item["subjects"][:4]
        description = f"{bucket.replace('_', ' ')}; subjects: " + "; ".join(subjects)
        book_id = item["id"]
        lines.extend([
            f"  - url: https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",
            f"    # ~{item['tokens']:,} estimated tokens; author death year {item['death']}",
            f"    title: {yaml_quote(item['title'])}",
            f"    description: {yaml_quote(description)}",
            f"    author: {yaml_quote(item['author'])}",
            "    language: en",
            f"    weight: {WEIGHTS[bucket]}",
            f"    tags: [{', '.join(tags)}]",
        ])
    lines.append("---")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=Path("metadata/metadata.csv"))
    parser.add_argument("--text-dir", type=Path, default=Path("data/text"))
    parser.add_argument("--output", type=Path, default=Path("tools/sources/scriptonait-sources-gutenberg.yaml"))
    parser.add_argument("--target-tokens", type=int, default=TARGET_DEFAULT)
    args = parser.parse_args()

    if not args.metadata.is_file():
        raise SystemExit(f"Metadata not found: {args.metadata}. Run pgcorpus/gutenberg/get_data.py first.")
    if not args.text_dir.is_dir():
        raise SystemExit(f"Text directory not found: {args.text_dir}. Run pgcorpus/gutenberg/process_data.py first.")
    if not MIN_TARGET <= args.target_tokens <= MAX_TARGET:
        raise SystemExit(f"Target must be between {MIN_TARGET:,} and {MAX_TARGET:,} tokens for this starter build.")

    buckets, stats = load_candidates(args.metadata, args.text_dir)
    selected, total, bucket_tokens = select_sources(buckets, args.target_tokens)
    write_yaml(args.output, selected, args.target_tokens, total, bucket_tokens)

    print(f"Wrote {len(selected):,} TXT sources to {args.output}")
    print(f"Estimated total: {total:,} tokens (target {args.target_tokens:,})")
    for bucket in MIX:
        print(f"  {bucket}: {bucket_tokens[bucket]:,}")
    print("Candidate counts: " + ", ".join(f"{k}={len(v):,}" for k, v in buckets.items()))
    print("Skipped: " + ", ".join(f"{k}={v:,}" for k, v in stats.items()))
    if total < MIN_TARGET:
        print(
            f"WARNING: only {total:,} estimated tokens met the current filters. "
            "Do not pad with non-English or rights-unclear material; add other verified sources."
        )
    else:
        print("The 500M-token floor is met. Verify a sample of generated URLs before importing.")


if __name__ == "__main__":
    main()
