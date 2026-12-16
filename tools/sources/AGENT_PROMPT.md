# Prompt: maintain Scriptonait YAML source lists

You are maintaining YAML source lists for Scriptonait, a from-scratch language-model trainer for novels, stories and screenplays, especially psychological thrillers, horror, unreliable narrators, non-linear timelines, dream logic, identity fragmentation, simulated reality and philosophical conflict.

## Deliverable

Produce and update **YAML files only** in `tools/sources/`. Do not add Python, shell, JavaScript or other generator scripts. Do not substitute instructions for the requested YAML deliverable.

The current combined manifest is `scriptonait-sources.yaml` (377 direct TXT sources, approximately 35.8M estimated tokens). This is a seed set, not the desired 500M–1B-token corpus. Expand the YAML itself with verified direct-text sources. Never claim a target is met until the source list and token estimates support it.

## Required format

The file starts with `---`, includes `type: url-list` and `sources:`, and ends with a closing `---`.

Each entry must contain a direct plain-text URL ending in `.txt` or `.md`, title, short description, author, language `en`, weight and accurate tags. Do not list PDFs, EPUBs, ZIPs, HTML pages, catalogue pages, repository landing pages, APIs or source archives.

## Selection

Prioritize complete, high-quality narrative fiction and plays with strong structure, dialogue, atmosphere and psychological depth. Include relevant psychology/cognition, philosophy and narrative nonfiction as supporting material. Avoid duplicates and works with unclear rights. Verify each URL and the actual work before adding it. Do not invent titles, URLs, token counts, authors or licences.

Copyright status is territory-specific. Check authors, translators, editors, co-authors and editions; do not assume a work is reusable merely because it appears on Gutenberg or GitHub.

## Reporting

Report the actual number of YAML entries and clearly labelled estimated token total. Distinguish the existing seed corpus from any expanded corpus.