# Prompt tagger

A very small model that reads a request for writing and writes down the
fields it states: form, genre, length, tone, style, point of view,
characters, places, era, topics and what to avoid. It replaces the keyword
scan that read a prompt for four things (form, word count, subject,
reference) and ignored the rest.

```
ask: a dry noir film script, 10 minutes, two detectives Rey and Mara in 1950s Lisbon
tags: form=screenplay; genre=noir; minutes=10; tone=dry; chars=Rey|Mara; place=Lisbon; era=1950s
```

The page loads it from `frontend/models/tagger.ckpt` when it is there. Without
the file nothing changes: the keyword scan is used. When the model's answer is
not valid (a field or value outside the schema) the keyword scan is used for
that prompt too.

What the writing model receives is still its usual instruction line. The tags
become a sentence the keyword reader understands exactly (`Tags::canonical_prompt`
in `crates/llm-core/src/instruct/tags.rs`): the form, the length in words
(minutes and pages are converted), and a subject that carries the genre, tone,
topics, characters, places, era and what to avoid; the style becomes the
reference. A form the writing model was not trained on (limerick, poem, song,
essay, letter, synopsis) goes into the subject as words.

## Files

| file | what |
|---|---|
| `lexicon.py` | the words the data is built from |
| `generate.py` | builds `data/train.txt`, `data/gold.txt`, `data/gold.jsonl` |
| `validate.py` | checks any data file against the schema |
| `llm-spec.md` | instruction for a large LLM to write more, messier examples |
| `data/train.txt` | the training text, one source |
| `data/gold.txt`, `data/gold.jsonl` | the held-out test set, never trained on |

`python3 generate.py` is deterministic. `--train 20000` makes more examples,
`--seed 2` makes a different set.

The test set uses names, places, topics, styles, wordings and sentence
frames that the training set does not contain, so its score measures what
the model learned rather than what it memorised.

## The schema

Fields in this order, separated by `; `. A field the request does not state is left out.

| field | values |
|---|---|
| `form` | novel, short-story, screenplay, stage-play, limerick, poem, song, dialogue, monologue, fable, essay, letter, scene, synopsis |
| `genre` | noir, sci-fi, fantasy, horror, romance, comedy, thriller, mystery, drama, western, historical, adventure, dystopian, satire, crime, fairy-tale, gothic, cyberpunk, war, slice-of-life |
| `words` `minutes` `pages` | a whole number; at most one of the four length fields |
| `size` | short, medium, long |
| `tone` | one or two of: dry, dark, warm, humorous, melancholic, tense, whimsical, hopeful, bleak, satirical, romantic, eerie, gritty, lyrical, absurd, cheerful |
| `pov` | first, second, third |
| `style` | author or work to imitate, free text |
| `chars` | `Name` or `Name(role)`, joined with `\|` |
| `cast` | unnamed characters, free text |
| `place` `topic` `avoid` | free text, joined with `\|` |
| `era` | free text |
| `not` | a form the request rules out |

A request that states nothing (a greeting) has an empty `tags:` line.
