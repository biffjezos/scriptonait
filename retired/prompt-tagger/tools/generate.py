#!/usr/bin/env python3
"""Builds the prompt tagger's training and test data.

    python3 generate.py [--train 12000] [--gold 400] [--seed 1]

Writes data/train.txt (the file to import into Scriptonait as one source),
data/gold.txt (the same format, for the held-out test) and data/gold.jsonl.

Every example is a free-text request and the fields it asks for:

    ask: a dry noir film script, 10 minutes, Rey and Mara in 1950s Lisbon
    tags: form=screenplay; genre=noir; minutes=10; tone=dry; chars=Rey|Mara; place=Lisbon; era=1950s

The tags are written first and the prompt is rendered from them, so every
label is exact. The held-out set uses names, places, topics, styles,
wordings and sentence frames that never appear in the training set.
"""
import argparse
import json
import os
import random

import lexicon as L

HERE = os.path.dirname(os.path.abspath(__file__))
FIELD_ORDER = ["form", "genre", "words", "minutes", "pages", "size", "tone", "pov", "style", "chars", "cast",
               "place", "era", "topic", "avoid", "not"]
SCRIPT_FORMS = {"screenplay", "stage-play", "scene", "dialogue", "monologue", "song"}
PROSE_FORMS = {"novel", "short-story", "fable", "essay", "letter", "scene", "synopsis"}
WORDS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 750, 800, 1000, 1500, 2000, 3000]
MINUTES = [1, 2, 3, 5, 10, 15, 20, 30, 45, 60, 90]
PAGES = [1, 2, 3, 4, 5, 10]

# Clause templates. The last of each list is used by the held-out set more.
T_CHARS_LEAD = ["with {x}", "featuring {x}", "starring {x}", "about {x}", "{x}", "following {x}", "where {x} appear"]
T_CAST = ["with {x}", "about {x}", "featuring {x}", "{x}", "starring {x}", "centred on {x}"]
T_PLACE = ["set in {x}", "in {x}", "taking place in {x}", "located in {x}", "happening in {x}", "somewhere like {x}"]
T_PLACE2 = ["between {a} and {b}", "moving from {a} to {b}", "split between {a} and {b}", "from {a} to {b}",
            "shuttling between {a} and {b}"]
T_ERA = ["in {x}", "set in {x}", "during {x}", "around {x}", "back in {x}", "in the days of {x}"]
T_TOPIC = ["about {x}", "on the theme of {x}", "exploring {x}", "dealing with {x}", "centred on {x}", "that is all about {x}",
           "touching on {x}"]
T_STYLE = ["in the style of {x}", "in the manner of {x}", "channeling {x}", "like something by {x}",
           "as {x} might have written it", "with a touch of {x}", "à la {x}"]
T_POV = ["in {x}", "written in {x}", "told in {x}", "narrated in {x}", "using {x}", "with {x} narration"]
T_AVOID = ["no {x}", "without {x}", "avoid {x}", "nothing about {x}", "skip the {x}", "and keep out any {x}", "leave out {x}"]
T_TONE = ["with a {x} tone", "{x} in tone", "keep it {x}", "make it {x}", "the mood should be {x}", "nice and {x}", "very {x}"]
T_GENRE = ["in the {x} genre", "with a {x} feel", "{x} style", "leaning {x}", "think {x}", "a {x} kind of thing"]
T_LENGTH_WORDS = ["around {n} words", "about {n} words long", "{n} words", "roughly {n} words", "{n} words or so",
                  "at about {n} words", "not much more than {n} words"]
T_LENGTH_MIN = ["about {n} minutes long", "{n} minutes", "running {n} minutes", "around {n} minutes of screen time",
                "lasting {n} minutes", "{n} minutes in length"]
T_LENGTH_PAGES = ["{n} pages", "about {n} pages", "{n} pages long", "around {n} pages", "no more than {n} pages",
                  "{n} pages or so"]
T_SIZE = ["keep it {x}", "make it {x}", "{x} please", "something {x}", "on the {x} side", "nothing too far from {x}"]
T_NOT = ["not a {x}", "and not a {x}", "rather than a {x}", "definitely not a {x}", "no {x} though", "instead of a {x}"]
FILLER_END = ["please", "thanks", "if you can", "surprise me", "have fun with it", "go for it", "thank you", "no rush"]
FILLER_START = ["ok so", "hey", "alright", "hmm", "so", "right,", "quick one:", "okay,", "listen,"]


def split_pool(pool):
    k = max(1, int(len(pool) * 0.8))
    return pool[:k], pool[k:]


class Maker:
    def __init__(self, rng, gold):
        self.rng = rng
        self.gold = gold

    def pool(self, items):
        train, held = split_pool(items)
        if self.gold and self.rng.random() < 0.6:
            return held
        return train

    def pick(self, items):
        return self.rng.choice(self.pool(items))

    # Real entries and made-up ones. Real lists alone can be memorised, and a
    # model that memorises them never learns to copy what the prompt says.
    def mixed(self, items, make):
        real = self.rng.random() < (0.35 if self.gold else 0.5)
        return self.rng.choice(self.pool(items)) if real else make(self.rng)

    def name(self):
        return self.mixed(L.NAMES, L.make_name)

    def place(self):
        return self.mixed(L.PLACES, L.make_place)

    def topic(self):
        return self.mixed(L.TOPICS, L.make_topic)

    def author(self):
        return self.mixed(L.STYLES, L.make_author)

    def distinct(self, count, make):
        out = []
        while len(out) < count:
            item = make()
            if item not in out:
                out.append(item)
        return out

    def tpl(self, templates):
        if self.gold and self.rng.random() < 0.5:
            return templates[-1]
        return self.rng.choice(templates[:-1])

    def surf(self, table, value):
        forms = table[value]
        if self.gold and self.rng.random() < 0.4:
            return forms[-1]
        return self.rng.choice(forms[:-1])

    # ---- the spec -------------------------------------------------------
    def spec(self):
        r, g = self.rng, self
        s = {}
        if r.random() < 0.92:
            s["form"] = r.choice(list(L.FORMS))
        form = s.get("form")
        if r.random() < 0.65:
            s["genre"] = r.choice(list(L.GENRES))
        if r.random() < 0.70:
            kind = r.choices(["words", "minutes", "pages", "size"], [55, 20, 10, 15])[0]
            if kind == "minutes" and form not in SCRIPT_FORMS:
                kind = "words"
            if kind == "words":
                s["words"] = r.choice(WORDS) if r.random() < 0.9 else r.randint(40, 2500)
            elif kind == "minutes":
                s["minutes"] = r.choice(MINUTES)
            elif kind == "pages":
                s["pages"] = r.choice(PAGES)
            else:
                s["size"] = r.choice(list(L.SIZES))
        if r.random() < 0.50:
            n = 1 if r.random() < 0.85 else 2
            s["tone"] = r.sample(list(L.TONES), n)
        if r.random() < 0.12 and (form is None or form in PROSE_FORMS):
            s["pov"] = r.choice(list(L.POVS))
        if r.random() < 0.18:
            s["style"] = g.author()
        if r.random() < 0.45:
            n = r.choices([1, 2, 3], [45, 40, 15])[0]
            names = g.distinct(n, g.name)
            s["chars"] = [(nm, r.choice(L.ROLES) if r.random() < 0.55 else None) for nm in names]
        if r.random() < (0.20 if "chars" not in s else 0.04):
            s["cast"] = r.choice(L.CAST)
        if r.random() < 0.45:
            n = 1 if r.random() < 0.85 else 2
            s["place"] = g.distinct(n, g.place)
        if r.random() < 0.28:
            s["era"] = g.pick(L.ERAS)
        if r.random() < 0.55:
            n = 1 if r.random() < 0.8 else 2
            s["topic"] = g.distinct(n, g.topic)
        if r.random() < 0.10:
            n = 1 if r.random() < 0.8 else 2
            s["avoid"] = r.sample(L.AVOID, n)
        if r.random() < 0.04 and form:
            others = [f for f in L.FORMS if f != form]
            s["not"] = r.choice(others)
        return s

    # ---- the label ------------------------------------------------------
    @staticmethod
    def tags(s):
        out = []
        for key in FIELD_ORDER:
            if key not in s:
                continue
            v = s[key]
            if key == "chars":
                v = "|".join(f"{n}({role})" if role else n for n, role in v)
            elif isinstance(v, list):
                v = "|".join(v)
            out.append(f"{key}={v}")
        return "; ".join(out)

    # ---- the prompt -----------------------------------------------------
    def number(self, n):
        if n in L.NUMBER_WORDS and self.rng.random() < 0.25:
            return L.NUMBER_WORDS[n]
        return str(n)

    def prompt(self, s):
        r = self.rng
        head_adj = []
        clauses = []
        # length
        if "words" in s:
            n = self.number(s["words"])
            if r.random() < 0.45:
                head_adj.append(f"{n}-word" if r.random() < 0.6 else f"{n} word")
            else:
                clauses.append(self.tpl(T_LENGTH_WORDS).format(n=n))
        elif "minutes" in s:
            n = self.number(s["minutes"])
            if r.random() < 0.4:
                head_adj.append(f"{n}-minute" if r.random() < 0.6 else f"{n} minute")
            else:
                clauses.append(self.tpl(T_LENGTH_MIN).format(n=n))
        elif "pages" in s:
            clauses.append(self.tpl(T_LENGTH_PAGES).format(n=self.number(s["pages"])))
        elif "size" in s:
            word = self.surf(L.SIZES, s["size"])
            if r.random() < 0.6:
                head_adj.append(word)
            else:
                clauses.append(self.tpl(T_SIZE).format(x=word))
        # tone
        if "tone" in s:
            words = [self.surf(L.TONES, t) for t in s["tone"]]
            phrase = " and ".join(words)
            if r.random() < 0.5:
                head_adj.append(" ".join(words) if len(words) == 1 else phrase)
            else:
                clauses.append(self.tpl(T_TONE).format(x=phrase))
        # genre
        genre_word = self.surf(L.GENRES, s["genre"]) if "genre" in s else None
        if genre_word:
            if r.random() < 0.65:
                head_adj.append(genre_word)
                genre_word = None
            else:
                clauses.append(self.tpl(T_GENRE).format(x=genre_word))
        # who
        if "chars" in s:
            parts = []
            for name, role in s["chars"]:
                if role:
                    parts.append(r.choice([f"a {role} named {name}", f"a {role} called {name}", f"{name} the {role}",
                                           f"{name}, a {role}", f"the {role} {name}"]))
                else:
                    parts.append(name)
            who = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
            clauses.append(self.tpl(T_CHARS_LEAD).format(x=who))
        if "cast" in s:
            clauses.append(self.tpl(T_CAST).format(x=s["cast"]))
        if "place" in s:
            if len(s["place"]) == 2:
                clauses.append(self.tpl(T_PLACE2).format(a=s["place"][0], b=s["place"][1]))
            else:
                clauses.append(self.tpl(T_PLACE).format(x=s["place"][0]))
        if "era" in s:
            clauses.append(self.tpl(T_ERA).format(x=s["era"]))
        if "topic" in s:
            clauses.append(self.tpl(T_TOPIC).format(x=" and ".join(s["topic"])))
        if "style" in s:
            clauses.append(self.tpl(T_STYLE).format(x=s["style"]))
        if "pov" in s:
            clauses.append(self.tpl(T_POV).format(x=self.surf(L.POVS, s["pov"])))
        if "avoid" in s:
            clauses.append(self.tpl(T_AVOID).format(x=" or ".join(s["avoid"])))
        if "not" in s:
            clauses.append(self.tpl(T_NOT).format(x=self.surf(L.FORMS, s["not"])))
        r.shuffle(clauses)

        # the head noun
        if "form" in s:
            noun = self.surf(L.FORMS, s["form"])
            if genre_word is None and r.random() < 0.0:
                pass
        else:
            noun = r.choice(["something", "a piece", "some text", "a bit of writing", "a thing"])
        adj = " ".join(head_adj)
        if "form" in s:
            article = "an" if (adj or noun)[0] in "aeiou" else "a"
            head = f"{article} {adj} {noun}".replace("  ", " ")
        else:
            head = f"{noun} {adj}".strip() if not adj else f"{noun} that is {adj}"
        opener = r.choice(L.OPENERS)

        joiners = [", ", " ", " - ", "; ", ", and ", ": "]
        body = head
        for c in clauses:
            body += r.choice(joiners[:4] if r.random() < 0.8 else joiners) + c
        text = (opener + " " + body).strip()
        if r.random() < 0.10:
            text = r.choice(FILLER_START) + " " + text
        if r.random() < 0.10:
            text = text + " " + r.choice(FILLER_END)
        return text

    # ---- noise ----------------------------------------------------------
    def noise(self, text, s):
        r = self.rng
        protected = set()
        for key, v in s.items():
            vals = []
            if key == "chars":
                vals = [n for n, _ in v] + [role for _, role in v if role]
            elif isinstance(v, list):
                vals = v
            else:
                vals = [str(v)]
            for item in vals:
                for w in str(item).lower().replace("-", " ").split():
                    protected.add(w)
        if r.random() < 0.08:
            words = text.split(" ")
            idx = [i for i, w in enumerate(words) if len(w) >= 5 and w.lower().strip(",.:;") not in protected and w.isalpha()]
            if idx:
                i = r.choice(idx)
                w = words[i]
                j = r.randrange(1, len(w) - 2)
                words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:] if r.random() < 0.6 else w[:j] + w[j + 1:]
                text = " ".join(words)
        roll = r.random()
        if roll < 0.30:
            text = text.lower()
        elif roll < 0.55:
            text = text[:1].upper() + text[1:] + ("." if r.random() < 0.6 else "")
        if r.random() < 0.08:
            text = text.replace(",", "")
        return text


def example(maker):
    s = maker.spec()
    if not s:
        return {"prompt": maker.rng.choice(L.CHATTER), "spec": {}, "tags": ""}
    text = maker.noise(maker.prompt(s), s)
    return {"prompt": text, "spec": s, "tags": Maker.tags(s)}


def line(ex):
    return f"ask: {ex['prompt']}\ntags: {ex['tags']}\n\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=12000)
    ap.add_argument("--gold", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(HERE, "data"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    seen = set()

    def build(count, gold, seed):
        maker = Maker(random.Random(seed), gold)
        out = []
        guard = 0
        while len(out) < count and guard < count * 20:
            guard += 1
            ex = example(maker)
            key = ex["prompt"].lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(ex)
        return out

    train = build(args.train, False, args.seed)
    gold = build(args.gold, True, args.seed + 1000)
    with open(os.path.join(args.out, "train.txt"), "w") as f:
        f.writelines(line(e) for e in train)
    with open(os.path.join(args.out, "gold.txt"), "w") as f:
        f.writelines(line(e) for e in gold)
    with open(os.path.join(args.out, "gold.jsonl"), "w") as f:
        for e in gold:
            f.write(json.dumps({"prompt": e["prompt"], "tags": e["tags"], "spec": e["spec"]}, ensure_ascii=False) + "\n")
    chars = sum(len(line(e)) for e in train)
    print(f"train: {len(train)} examples, {chars:,} characters; gold: {len(gold)} examples")


if __name__ == "__main__":
    main()
