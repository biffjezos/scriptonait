# Retired: prompt tagger model

Removed from the app. Contents: the Rust reader (`tags.rs`), native trainer and
evaluator (`train_tagger.rs`, `eval_tagger.rs`), data generator and data
(`tools/`), and `prompt-tagger.patch`, the full diff that wired it into the page
(`git apply -R` removes it, `git apply` restores it).
Best result: field F1 0.524, exact match 5%.

The keyword prompt reader (`parse.rs`, the chips under the prompt) was removed
too; the whole prompt is now the subject of the instruction line.
