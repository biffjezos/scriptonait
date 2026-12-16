# Source lists

Curated `type: url-list` files for the Corpus tab (paste or add the file).

## Existing seed sources

- `scriptonait-sources-01.yaml`: 179 TXT sources, about 13.0M estimated tokens.
- `scriptonait-sources-02.yaml`: 198 TXT sources, about 22.9M estimated tokens.
- Together: 377 sources and about 35.8M estimated tokens. This is a **seed corpus only**, not the requested full training corpus. Explicitly post-1928 entries were removed from the seed lists. Remaining legacy entries still need a separate author/translator rights audit; GitHub hosting and a `public-domain` tag do not prove worldwide reuse rights.

## Large corpus target

- First target: **500M–1B estimated English tokens**, aiming for 750M.
- Later expansion to 5B or 20B should happen only after model evaluation demonstrates a benefit.
- Corpus size is not VRAM usage. Start around 30M–60M parameters on a 12 GB Titan Xp-class GPU, then use the app's live memory estimate and machine benchmark before trying larger models.

## Project Gutenberg bulk workflow

- `GUTENBERG_BULK.md`: instructions for using [pgcorpus/gutenberg](https://github.com/pgcorpus/gutenberg) to acquire the current UTF-8 collection and create a much larger source list.
- `build_gutenberg_manifest.py`: reads the pipeline's local `metadata/metadata.csv` and cleaned `data/text/PG<ID>_text.txt` files, selects English fiction, drama, psychology, philosophy and narrative nonfiction, estimates token counts, and writes a Scriptonait URL-list.
- Generated entries use only direct `.txt` downloads. The full texts are not stored in GitHub; the pipeline downloads them locally from Project Gutenberg mirrors.

The generator aims for 60% fiction, 10% plays, 10% psychology/cognition, 10% philosophy and 10% narrative nonfiction. Its 1.35 tokens-per-word estimate is approximate; Scriptonait's byte-BPE tokenizer will report the actual count after import.

**Rights:** the generator requires a known author death year no later than 1955 as a conservative life-plus-70 screen for Germany/EU in 2026. This does not resolve every translator, editor, co-author, edition or work-level right. The legacy hand-curated files are not automatically rights-cleared.

For a large corpus, use the app's server document-import option and keep documents on the server if available. The corpus is sampled during training; it is not all loaded into GPU memory at once.
