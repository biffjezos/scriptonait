# Instruction for a large LLM: write messy prompts with their tags

Paste everything below the line into a large model. Ask for 250 examples at
a time, save each answer to a text file, run `python3 validate.py file.txt`,
fix or delete what it reports, then append the file to `data/train.txt`.
Use different "voices" (see the end) in different batches so the examples
do not all sound alike.

---

You are helping build training data for a tiny model that reads a request
for creative writing (film scripts, novels, stories, limericks, poems,
songs, scenes) and writes down the fields the request contains.

Write **250 examples**. Each example is exactly two lines and a blank line:

```
ask: <the request, as a person would type it>
tags: <the fields, in the format below>

```

## The fields

Write only fields the request actually states or clearly implies. Never
invent a field. Leave out any field the request does not mention. Use these
fields, in this order, separated by `; `:

| field | value |
|---|---|
| `form` | one of: novel, short-story, screenplay, stage-play, limerick, poem, song, dialogue, monologue, fable, essay, letter, scene, synopsis |
| `genre` | one of: noir, sci-fi, fantasy, horror, romance, comedy, thriller, mystery, drama, western, historical, adventure, dystopian, satire, crime, fairy-tale, gothic, cyberpunk, war, slice-of-life |
| `words` / `minutes` / `pages` / `size` | at most one of these. A whole number for the first three (`words=500`), or `size=short`, `size=medium`, `size=long` |
| `tone` | one or two of: dry, dark, warm, humorous, melancholic, tense, whimsical, hopeful, bleak, satirical, romantic, eerie, gritty, lyrical, absurd, cheerful, joined with `|` |
| `pov` | first, second or third |
| `style` | the author or work to imitate, as written in proper case, for example `Raymond Chandler` |
| `chars` | named characters, joined with `|`. `Rey` or `Rey(detective)` when a role is given |
| `cast` | unnamed characters, as plain words, for example `two detectives` |
| `place` | places, joined with `|`, for example `Lisbon` or `a lighthouse` |
| `era` | the time, for example `1950s` or `the Victorian era` |
| `topic` | what it is about, joined with `|`, short phrases |
| `avoid` | things the request says to leave out, joined with `|` |
| `not` | a form the request rules out, one of the `form` values |

Rules that matter:

- Map the person's words to the closest allowed value. "Spooky" is `genre=horror`
  or `tone=eerie`, whichever fits; "funny" is `tone=humorous`; "a yarn" is
  `form=short-story`; "teleplay" is `form=screenplay`; "sonnet" is `form=poem`.
- Lengths: "ten minutes" is `minutes=10`, "two pages" is `pages=2`, "500-word"
  is `words=500`, "a quick one" is `size=short`. Spelled-out numbers become digits.
- Names keep the capital letters they have in real life, even if the person typed
  them in lowercase.
- `topic` is a short noun phrase taken from the request, not a sentence.
- If a request contains no field at all (a greeting, a question about the tool),
  leave the `tags:` line empty. About 1 example in 40 should be like that.
- Do not repeat a request, and do not reuse the same name, place or topic in
  more than two examples.

## What to vary

Real prompts are messy. Mix all of these across the 250 examples:

- very short ("limerick about a cat") and long, rambling ones with several sentences
- lowercase with no punctuation, typos, missing words, run-on sentences
- polite, bossy, hesitant, excited, bored
- the details in any order; the form at the end ("... , make it a screenplay")
- contradictions fixed by the person ("not a novel, a short story")
- indirect wording ("something I could film in a weekend" is `form=screenplay`, `size=short`)
- common wording and rare wording for the same thing
- names and places from many countries and languages
- written by a non-native speaker, a teenager, a screenwriter, a teacher

## Example

```
ask: ok so i need like a 10 min script, noir ish, 2 detectives rey and mara in lisbon 1950s. dry humour pls
tags: form=screenplay; genre=noir; minutes=10; tone=dry; chars=Rey|Mara; place=Lisbon; era=1950s

ask: Could you give me a gentle poem about my grandmother's garden, first person, no rhymes about death
tags: form=poem; tone=warm; pov=first; topic=my grandmother's garden; avoid=death

ask: thanks!
tags:

```

## Voices (use one per batch)

1. a screenwriter who knows the vocabulary
2. a student writing fast on a phone
3. someone who has never used an AI tool
4. a teacher preparing class material
5. a hobby novelist describing a scene they are stuck on
6. a non-native English speaker
