# Building the large Project Gutenberg source list

The current two hand-curated manifests are only about 39M estimated tokens. They are a seed set, **not** the requested training corpus.

## Intended scale

- First large-corpus target: **750M estimated English tokens** (acceptable range 500M–1B).
- Long-term expansion: only after a training/evaluation run shows the small model benefits.
- Corpus size is independent of model size and VRAM. A Titan Xp-class 12 GB GPU can train a small model on a much larger corpus over time; the GPU limits model/sequence/batch configuration, not the total number of source tokens stored on disk.
- For the first run, start around 30M–60M parameters and use Scriptonait's live GPU memory estimate and machine benchmark before increasing it.

## Bulk Gutenberg source

Use [pgcorpus/gutenberg](https://github.com/pgcorpus/gutenberg), a reproducible pipeline for fetching current UTF-8 Project Gutenberg texts and building metadata plus cleaned text files. It does **not** store the entire book corpus in its Git repository: \`get_data.py\` fetches books into a local mirror, and \`process_data.py\` creates \`data/text/PG<ID>_text.txt\` and \`metadata/metadata.csv\`.

Run its documented setup and acquisition steps locally, then run the generator from the \`pgcorpus/gutenberg\` directory (or pass paths explicitly):

\`\`\`bash
python get_data.py
python process_data.py
python /path/to/scriptonait/tools/sources/build_gutenberg_manifest.py \\
  --metadata metadata/metadata.csv \\
  --text-dir data/text \\
  --output /path/to/scriptonait/tools/sources/scriptonait-sources-gutenberg.yaml \\
  --target-tokens 750000000
\`\`\`

The generated YAML contains one entry per book and **only direct \`.txt\` URLs**. It does not point the Corpus tab at ZIP files, PDFs, HTML pages, metadata CSVs, or repository landing pages.

## Selection policy

The generator selects English \`Text\` items in these groups, aiming for a balanced mixture:
- 60% fiction: novels, short stories, mystery/detective, horror, speculative fiction, fantasy and adventure.
- 10% drama and plays.
- 10% psychology, psychiatry, dreams, memory, perception and consciousness.
- 10% philosophy.
- 10% narrative nonfiction: biography, memoir, diaries, letters, travel and history.

It uses the locally cleaned text to estimate size (\`English word count × 1.35\`). These are estimates, not the app's actual byte-BPE token counts.

## Rights warning

Project Gutenberg's distribution status is not a worldwide training licence. The generator conservatively requires a known author death year no later than 1955 (life + 70 in 2026) and English language. That is a useful first pass for Germany/EU, but it does not conclusively resolve translators, editors, co-authors with missing dates, editions, or every individual work. Review those rights before commercial use. Unknown-date works are excluded rather than silently treated as public domain.

## Import and training

Import the generated YAML through Corpus → URL list. For a corpus this large, use the app's server document-import option and keep documents on the server if available; a browser-only IndexedDB corpus may not have enough storage. The model still trains on the GPU; the corpus is streamed/sampled as training data, not loaded into VRAM all at once.
