# Source lists

Curated `type: url-list` files for the Corpus tab.

## Main combined manifest

- `scriptonait-sources.yaml`: 377 direct TXT sources, approximately 35.8M estimated tokens.
- The combined file merges the two previous seed lists; it is a usable YAML manifest, but it is **not** the previously discussed 500M–1B-token target.
- All source URLs end in `.txt`. The estimate is inherited from the source entries and is not a tokenizer-measured total.
- Review translator, editor, co-author, edition and territory-specific rights before commercial use. A `public-domain` tag or GitHub mirror is not proof of worldwide reuse rights.

The model's corpus size is separate from GPU VRAM. A 12 GB Titan Xp-class GPU still requires a small model and conservative sequence/batch settings; the full corpus is not loaded into VRAM at once.
