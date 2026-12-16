# Source lists

Curated `type: url-list` files for the Corpus tab (paste or add the file).

- `scriptonait-sources-01.yaml`: 250 TXT sources, about 14.0M estimated tokens.
- `scriptonait-sources-02.yaml`: 239 TXT sources, about 24.8M estimated tokens.
- Together: 489 sources and about 38.8M estimated tokens, a practical starter corpus for the project's small-model target. No PDF or HTML sources are included.
- `AGENT_PROMPT.md`: maintenance brief. Keep the starter corpus around 35M–45M tokens; do not expand toward billions for a Titan Xp-class first run.

`weight` (2 core, 1 ordinary, 0.5 reference) and the technique tags feed Source balance and the instruction line; see `docs/corpus.md`.

GPU note: corpus token count is not the same as GPU memory use. VRAM is driven mainly by model parameters, activations, context length, batch size and the app's f32 optimizer state. On a 12 GB Titan Xp, begin conservatively around 30M–60M parameters and use the app's live memory estimate and machine benchmark before trying larger shapes.
