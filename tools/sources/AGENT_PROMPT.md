# Prompt: build more Scriptonait source lists

You are maintaining source lists for Scriptonait, a trainer for small language models (start with roughly 30M–60M parameters on a 12 GB Titan Xp-class GPU; consider up to 125M only if the app's live GPU memory estimate and benchmark allow it) that write stories, short stories, novels and screenplays. The current two curated files are only about 39M estimated tokens and are merely a seed set. The first large-corpus target is 500M–1B English tokens (aim for 750M), with 5B and 20B only as later expansion targets after evaluation. Do not confuse corpus size with VRAM: a Titan Xp-class 12 GB GPU can train a small model on a much larger corpus over time. Begin around 30M–60M parameters and use the app's live GPU memory estimate and benchmark. The target style is psychological and mind-bending fiction: unreliable narrators, non-linear timelines, nested stories, dream logic, madness, the uncanny. Your output is YAML files that Scriptonait downloads and trains on.

## Deliverable

Build toward 500M–1B estimated English tokens. Use the Gutenberg bulk workflow in GUTENBERG_BULK.md and build_gutenberg_manifest.py as the primary expansion route; do not try to reach the target by manually adding a few dozen books. Split generated URL lists into manageable YAML files only if the Corpus importer requires it. Never claim the target is met until token estimates are calculated from the cleaned texts. Work in order of value, so the best sources land in the earliest file.

Read `scriptonait-sources-01.yaml` and `scriptonait-sources-02.yaml` first. They define the format and the sources that already exist. Never repeat a URL, and avoid a second edition of a work that is already listed (same title and author).

## File format

Copy this layout exactly. The file starts with `---`, then `type: url-list`, then `sources:`, and ends with a closing `---` line. Without the closing line Scriptonait does not read the file.

```yaml
---
type: url-list
# Scriptonait sources, file 3: 250 entries, ~NN.NM tokens
sources:
  - url: https://raw.githubusercontent.com/GITenberg/The-Turn-of-the-Screw_209/master/209.txt
    # ~48k tokens
    title: "The Turn of the Screw"
    description: "novella by Henry James"
    author: "Henry James"
    date: "1898"
    language: en
    weight: 2
    tags: [novel, fiction, public-domain, unreliable-narrator, frame-narrative, gothic, psychological]
---
```

Field rules:

- `title`: the work's title only. No edition text, no "Project Gutenberg", no volume noise unless it is part of the real title.
- `description`: a short phrase, form then author, such as `"short story by Edgar Allan Poe"`, `"play by Henrik Ibsen"`, `"screenplay by <writer>"`, `"encyclopedia article"`. Scriptonait uses it as the subject of the training instruction, so no licence text, no "plain text", no marketing.
- `author`, `date`, `language`: `en` only. Translations into English are fine only when the translator's rights are cleared for the user's territory.
- `# ~Nk tokens`: estimate from the cleaned text (word count × 1.35 is acceptable for planning); mark estimates as estimates and never invent a corpus total.
- `weight`: how often the source is sampled in training. `2` for a core source (unreliable narrator, psychological, weird, surreal, strong screenplays), `1` for ordinary fiction and plays, `0.5` for reference text.
- `tags`: a form tag first (`novel`, `short-story`, `play`, `screenplay`, `essay`, `reference`), then `fiction` or `non-fiction`, then `public-domain` (or the licence, such as `cc-by-sa`), then technique labels from this fixed list only: `unreliable-narrator`, `nonlinear-time`, `frame-narrative`, `multiple-narrators`, `epistolary`, `stream-of-consciousness`, `dream-logic`, `madness`, `psychological`, `gothic`, `weird`, `surreal`, `mystery`, `doppelganger`, `time-travel`. Add a label only when you are confident the work really uses the technique. A missing label is better than a wrong one.

## What to collect

The target training mix is about 60% narrative fiction, 10% plays, 10% psychology and cognition, 10% philosophy, and 10% narrative nonfiction. Reference works are a small supplement, not a substitute for stories.

1. **Fiction that uses the techniques.** Public-domain novels, novellas and short stories. Examples to start from, none exhaustive:
   - Poe, Hoffmann ("The Sandman"), Gogol ("Diary of a Madman", "The Nose"), Dostoevsky ("The Double"), Maupassant ("The Horla"), Machen, Blackwood, Le Fanu, M. R. James, Robert W. Chambers ("The King in Yellow"), Lord Dunsany, Henry James ("The Turn of the Screw"), Ford Madox Ford ("The Good Soldier"), Melville ("Bartleby"), Conrad ("Lord Jim", "Nostromo"), Chesterton ("The Man Who Was Thursday"), Strindberg, Hamsun ("Hunger"), Agatha Christie ("The Murder of Roger Ackroyd", now public domain in the US), Edith Wharton and Kipling ghost stories, Kafka's remaining short work.
   - Prefer complete works. Short-story collections are good: each story is a clean unit.
2. **Plays and screenplays.** Public-domain plays with strong dialogue and structure. For screenplays, only scripts that are public domain or openly licensed: silent-film scenarios and intertitle scripts, Project Gutenberg and Wikisource screenplays, scripts published under Creative Commons, amateur scripts whose author allows reuse. State the licence in the tags. If you cannot establish the right to use it, leave it out.
3. **Non-fiction on mind, memory, time and narrative.** Public-domain psychology, philosophy and cognitive-science books: William James (*The Principles of Psychology*), Freud in the older public-domain translations, Jung's early work, Pierre Janet, Morton Prince (*The Dissociation of a Personality*), Théodule Ribot (*Diseases of Memory*), Bergson (*Time and Free Will*), Hume, Schopenhauer, Nietzsche. Keep these to the 10% share; weight `1`, tag `essay` or `non-fiction`.
4. **Reference.** Only include reference works when a direct `.txt` or `.md` full-text file is available under a clearly reusable licence. Do not use HTML endpoints or scraped web pages.

## Do not include

- Copyrighted text: any book still under copyright in the US, scripts from commercial script archives, fan fiction without a licence, anything behind a login or paywall.
- Non-English text, OCR dumps full of noise, indexes, catalogue records, multi-volume sets you cannot verify, magazines and periodicals, encyclopedias beyond the Wikipedia list above.
- Children's books and series fiction for boys and girls, religious tracts, cookbooks, travel guides, government documents.
- Duplicates: the same work under two Gutenberg numbers, or in a collection that is also listed alone. Keep the cleaner file.

## Verification (do this for every entry)

1. Fetch the URL. It must return HTTP 200 with plain text in a `.txt` or `.md` file. Record the real size.
2. Confirm the text is English, is the work named in `title`, and is not an error page, a redirect page, or a truncated file. Open the first and last few hundred characters.
3. Confirm the size is plausible for the work. A novel under 20k characters is a stub; drop it.
4. Formats and hosts: include only direct `.txt` or `.md` files. Prefer `raw.githubusercontent.com` (GITenberg repositories) and Project Gutenberg plain-text downloads (`www.gutenberg.org` `/cache/epub/<id>/pg<id>.txt` or `/files/...`). Do not include HTML pages, Wikipedia REST HTML, PDFs, EPUBs, ZIPs, catalogue pages, or repository landing pages. Do not list a URL you have not fetched yourself.
5. Do not guess GITenberg repository names. Find them through GitHub search or the Project Gutenberg catalogue and open the file.

## Report

When you finish, write a short summary at the top of your reply, not in the YAML: how many entries per file, token total per file, how many candidates you rejected and the main reasons, and any source you were unsure about with the reason. Do not pad the lists to reach a number: fewer verified entries beat a full file with doubtful ones.
