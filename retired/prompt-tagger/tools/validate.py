#!/usr/bin/env python3
"""Checks a tagger data file against the schema.

    python3 validate.py data/train.txt [more files...]

Use it on anything a large LLM wrote before it is appended to train.txt.
Prints the problems it finds (line numbers are of the ask: line) and a
count per field. Exits 1 if there are any problems.
"""
import re
import sys

import lexicon as L

ENUMS = {
    "form": set(L.FORMS), "genre": set(L.GENRES), "tone": set(L.TONES), "pov": set(L.POVS),
    "size": set(L.SIZES), "not": set(L.FORMS),
}
FIELDS = ["form", "genre", "words", "minutes", "pages", "size", "tone", "pov", "style", "chars", "cast",
          "place", "era", "topic", "avoid", "not"]
LISTS = {"tone", "chars", "place", "topic", "avoid"}


def check_tags(tags):
    problems = []
    if not tags:
        return problems
    seen = []
    for part in tags.split("; "):
        if "=" not in part:
            problems.append(f"no '=' in {part!r}")
            continue
        key, value = part.split("=", 1)
        if key not in FIELDS:
            problems.append(f"unknown field {key!r}")
            continue
        if key in seen:
            problems.append(f"field {key!r} twice")
        seen.append(key)
        if not value.strip():
            problems.append(f"empty value for {key!r}")
            continue
        values = value.split("|") if key in LISTS else [value]
        if key in ENUMS:
            for v in values:
                if v not in ENUMS[key]:
                    problems.append(f"{key}={v!r} is not one of {sorted(ENUMS[key])}")
        if key in ("words", "minutes", "pages") and not re.fullmatch(r"[1-9][0-9]*", value):
            problems.append(f"{key} must be a whole number, got {value!r}")
        if key == "chars":
            for v in values:
                if not re.fullmatch(r"[^()|;=]+(\([^()|;=]+\))?", v):
                    problems.append(f"bad character entry {v!r} (use Name or Name(role))")
    order = [FIELDS.index(k) for k in seen if k in FIELDS]
    if order != sorted(order):
        problems.append("fields are out of order (see FIELDS in validate.py)")
    kinds = [k for k in seen if k in ("words", "minutes", "pages", "size")]
    if len(kinds) > 1:
        problems.append(f"more than one length field: {kinds}")
    return problems


def main(paths):
    bad = 0
    counts = {}
    total = 0
    for path in paths:
        lines = open(path, encoding="utf-8").read().split("\n")
        i = 0
        while i < len(lines):
            if not lines[i].startswith("ask: "):
                if lines[i].strip():
                    print(f"{path}:{i + 1}: expected 'ask: ', got {lines[i][:60]!r}")
                    bad += 1
                i += 1
                continue
            ask = lines[i][5:]
            if i + 1 >= len(lines) or not lines[i + 1].startswith("tags:"):
                print(f"{path}:{i + 1}: ask: line is not followed by tags:")
                bad += 1
                i += 1
                continue
            tags = lines[i + 1][5:].strip()
            total += 1
            if not ask.strip():
                print(f"{path}:{i + 1}: empty prompt")
                bad += 1
            for p in check_tags(tags):
                print(f"{path}:{i + 1}: {p}")
                bad += 1
            for part in tags.split("; ") if tags else []:
                counts[part.split("=")[0]] = counts.get(part.split("=")[0], 0) + 1
            i += 2
    print(f"{total} examples, {bad} problems")
    for k in FIELDS:
        print(f"  {k:8s} {counts.get(k, 0)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["data/train.txt"]))
