"""Words the prompt tagger's training data is built from.

Every list ends with entries that only the held-out test set uses (see
`generate.py`), so the test measures phrasings, names and topics the model
was never trained on.
"""

# value -> ways to say it. The last entry of each list is held out.
FORMS = {
    "novel": ["novel", "novella", "book chapter", "novel excerpt"],
    "short-story": ["short story", "story", "tale", "yarn", "piece of short fiction"],
    "screenplay": ["screenplay", "film script", "movie script", "script", "script for a film", "teleplay"],
    "stage-play": ["stage play", "play", "one-act play", "theatre piece", "piece for the stage"],
    "limerick": ["limerick", "silly limerick", "limerick or two"],
    "poem": ["poem", "poem in free verse", "verse", "sonnet", "piece of poetry"],
    "song": ["song", "song lyrics", "ballad", "set of lyrics"],
    "dialogue": ["dialogue", "conversation", "exchange between two people", "back-and-forth"],
    "monologue": ["monologue", "soliloquy", "speech by one character", "one-person rant"],
    "fable": ["fable", "parable", "allegory", "myth", "folktale"],
    "essay": ["essay", "op-ed", "article", "reflection", "personal essay"],
    "letter": ["letter", "note", "message", "handwritten letter"],
    "scene": ["scene", "opening scene", "short scene", "key scene", "single scene"],
    "synopsis": ["synopsis", "outline", "treatment", "pitch", "plot summary"],
}

GENRES = {
    "noir": ["noir", "film noir", "hardboiled", "detective-noir"],
    "sci-fi": ["sci-fi", "science fiction", "space opera", "science-fiction"],
    "fantasy": ["fantasy", "high fantasy", "sword and sorcery", "fantasy-adventure"],
    "horror": ["horror", "scary", "creepy", "spine-chilling"],
    "romance": ["romance", "love story", "romantic", "star-crossed romance"],
    "comedy": ["comedy", "comic", "farce", "screwball comedy"],
    "thriller": ["thriller", "suspense", "edge-of-your-seat thriller", "nail-biter"],
    "mystery": ["mystery", "whodunit", "murder mystery", "cozy mystery"],
    "drama": ["drama", "dramatic", "family drama", "character drama"],
    "western": ["western", "wild west", "frontier", "spaghetti western"],
    "historical": ["historical", "period piece", "historical fiction", "costume drama"],
    "adventure": ["adventure", "swashbuckling", "quest", "action-adventure"],
    "dystopian": ["dystopian", "dystopia", "post-apocalyptic", "bleak-future"],
    "satire": ["satire", "satirical", "send-up", "lampoon"],
    "crime": ["crime", "heist", "gangster", "caper"],
    "fairy-tale": ["fairy tale", "fairytale", "once-upon-a-time", "storybook"],
    "gothic": ["gothic", "gothic-horror", "dark romantic", "haunted-house"],
    "cyberpunk": ["cyberpunk", "neon-soaked", "high-tech low-life", "net-noir"],
    "war": ["war", "wartime", "battlefield", "trench"],
    "slice-of-life": ["slice-of-life", "everyday", "quiet realist", "mundane-life"],
}

TONES = {
    "dry": ["dry", "deadpan", "dry humour", "dry wit", "bone-dry"],
    "dark": ["dark", "grim", "sinister", "pitch-black"],
    "warm": ["warm", "heartwarming", "tender", "cosy"],
    "humorous": ["funny", "humorous", "comic", "hilarious", "laugh-out-loud"],
    "melancholic": ["melancholic", "wistful", "sad", "bittersweet", "mournful"],
    "tense": ["tense", "nerve-racking", "gripping", "anxious"],
    "whimsical": ["whimsical", "playful", "quirky", "fanciful"],
    "hopeful": ["hopeful", "uplifting", "optimistic", "sunny"],
    "bleak": ["bleak", "hopeless", "desolate", "cold"],
    "satirical": ["satirical", "biting", "sarcastic", "tongue-in-cheek"],
    "romantic": ["romantic", "passionate", "swoony", "lovelorn"],
    "eerie": ["eerie", "unsettling", "uncanny", "ghostly"],
    "gritty": ["gritty", "raw", "realistic and rough", "street-level"],
    "lyrical": ["lyrical", "poetic", "flowing", "musical"],
    "absurd": ["absurd", "surreal", "nonsensical", "kafkaesque"],
    "cheerful": ["cheerful", "bright", "jolly", "upbeat"],
}

POVS = {
    "first": ["first person", "first-person", "the first person", "first person perspective"],
    "second": ["second person", "second-person", "the second person", "second person perspective"],
    "third": ["third person", "third-person", "the third person", "third person perspective"],
}

SIZES = {
    "short": ["short", "brief", "quick", "tiny", "compact"],
    "medium": ["medium-length", "mid-sized", "moderate", "average-length"],
    "long": ["long", "lengthy", "extended", "sprawling"],
}

NAMES = """Rey Mara Ines Tomas Aiko Dmitri Fatima Lars Priya Hugo Naomi Caleb Sofia Mateo Yuki Omar Elena Jonas
Amara Pavel Greta Ravi Lucia Anders Zainab Felix Noor Oskar Mei Bruno Isla Kofi Tessa Viktor Alma Dario Hana Silas
Petra Idris Wren Nico Leila Barnaby Odette Cormac Yara Emeka Saskia Tobias Marguerite Anselm Dolores Thabo Ingrid
Rafael Beatrix Jun Cosima Alistair Nadia Ptolemy Rosalind Gideon Imani Ludo Verity Casimir Esme Dev Anneliese
Matthias Zora Ezra Colette Murat Philippa Joaquin Winifred Sunny Anatole Bridget Lev Tamsin Orla Kwame Henrietta
Miro Daphne Raoul Sibyl Juno Harlan Cecily Boris Ottoline Anouk Magnus Lorna Quentin Ayesha Rhys Marta Teodor
Vesper Clement Ilse Basil Noemi Gustav Linnea Ansel Perpetua Tarquin Delphine Cass Roman Oriel Fenn Bettina Ulf
Sorcha Leopold Mireille Dashiell Kestrel Ambrose Calliope Hollis Thaddeus Marisol Evander Ottilie Jasper Zelda Wilhelmina""".split()

ROLES = """detective astronaut baker widow sailor priest thief doctor teacher soldier student queen ghost
spy engineer farmer actor judge nurse smuggler poet clerk assassin librarian mechanic lighthouse-keeper
courier innkeeper cartographer botanist journalist bodyguard dancer""".split()

CAST = ["two detectives", "a lonely robot", "three sisters", "an old fisherman", "a retired spy", "two strangers on a train",
        "a runaway bride", "a family of five", "a talking cat", "an ageing rock star", "a pair of rival chefs",
        "a young witch", "a tired night nurse", "two brothers", "a lost astronaut", "a stubborn grandmother",
        "a band of outlaws", "a shy librarian", "twin lighthouse keepers", "a dying king", "a nervous intern",
        "a group of friends", "an exiled princess", "a ghost and a landlord", "a failing magician"]

PLACES = ["Lisbon", "Tokyo", "Cairo", "Reykjavik", "Buenos Aires", "Prague", "Mumbai", "Lagos", "Vancouver", "Naples",
          "Istanbul", "Havana", "Edinburgh", "Marrakesh", "Seoul", "Oslo", "New Orleans", "Venice", "Nairobi", "Kyoto",
          "a lighthouse", "a space station", "a desert motel", "a night train", "a small fishing village", "a floating market",
          "an abandoned mine", "a mountain monastery", "a rainy harbour town", "a moon colony", "an old cinema",
          "a boarding school", "a hospital ward", "a remote island", "a cramped submarine", "a village bakery",
          "Berlin", "Chicago", "Dublin", "Athens", "Montevideo", "Hanoi", "Cape Town", "Bruges", "Santiago", "Kraków",
          "an airship", "a monastery library", "a snowed-in cabin", "a ghost town", "an orbital greenhouse", "Trieste"]

ERAS = ["1920s", "1950s", "1970s", "1980s", "the Victorian era", "the Middle Ages", "ancient Rome", "the near future",
        "the far future", "the Cold War", "the Roaring Twenties", "the Renaissance", "the 1990s", "the Bronze Age",
        "the Edwardian era", "present day", "the 1960s", "post-war Europe", "the Gold Rush", "the Space Age", "the 2040s"]

TOPICS = ["grief", "betrayal", "the invention of the clock", "forgiveness", "a stolen painting", "first love", "memory loss",
          "a long drought", "the last day of summer", "loneliness", "a broken promise", "ambition", "the sea", "an inheritance",
          "a missing sibling", "the cost of fame", "a haunted radio", "friendship across languages", "jealousy", "a failed rebellion",
          "the death of a mentor", "moving to a new country", "an unexpected flood", "a locked door", "time travel gone wrong",
          "a village that forgets its dead", "a letter that arrives too late", "obsession with perfection", "a lost dog", "the end of the world",
          "a secret recipe", "a wedding gone wrong", "borrowed time", "the first snow", "a shared lie", "a chess match",
          "the weight of secrets", "a final performance", "a map to nowhere", "growing old", "two rival families", "a stolen voice",
          "the day the power went out", "learning to forgive a parent", "a wrongful conviction", "an impossible debt", "the night shift",
          "a walled garden", "quiet courage", "a revolution of small things", "the meaning of home", "a train that never arrives"]

STYLES = ["Raymond Chandler", "Terry Pratchett", "Ernest Hemingway", "Jane Austen", "Franz Kafka", "Agatha Christie",
          "Edgar Allan Poe", "Oscar Wilde", "Douglas Adams", "Mark Twain", "Virginia Woolf", "Dashiell Hammett",
          "Anton Chekhov", "Ursula Le Guin", "Charles Dickens", "Samuel Beckett", "Neil Gaiman", "Haruki Murakami",
          "Gabriel Garcia Marquez", "Shirley Jackson", "P. G. Wodehouse", "Cormac McCarthy", "Italo Calvino", "Tove Jansson",
          "George Orwell", "Roald Dahl", "H. P. Lovecraft", "Billy Wilder", "Nora Ephron", "Aaron Sorkin", "Harold Pinter",
          "Tom Stoppard", "Jorge Luis Borges", "Toni Morrison", "Kurt Vonnegut", "Mary Shelley", "Robert Louis Stevenson",
          "Alice Munro", "Stanisław Lem", "Patricia Highsmith", "Daphne du Maurier", "Joan Didion", "Lewis Carroll", "Jack London"]

AVOID = ["violence", "swearing", "cliches", "romance", "gore", "happy endings", "magic", "technology", "flashbacks",
         "talking animals", "dream sequences", "narration", "big words", "politics", "jokes", "death", "love triangles"]

OPENERS = ["write", "write me", "please write", "give me", "i want", "i need", "can you write", "could you write",
           "create", "compose", "draft", "generate", "make", "produce", "let's have", "how about", "i'd like",
           "i would love", "come up with", "tell me", "show me", "invent", "spin me", "craft", ""]

CHATTER = ["hello", "what can you do", "hi there", "thanks", "are you ready", "ok", "test", "help", "what is this",
           "can you hear me", "good morning", "who are you", "how does this work", "one moment", "never mind"]

NUMBER_WORDS = {50: "fifty", 100: "one hundred", 150: "one hundred and fifty", 200: "two hundred", 250: "two hundred and fifty",
                300: "three hundred", 400: "four hundred", 500: "five hundred", 600: "six hundred", 700: "seven hundred",
                750: "seven hundred and fifty", 800: "eight hundred", 1000: "one thousand", 1500: "fifteen hundred",
                2000: "two thousand", 3000: "three thousand",
                1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
                12: "twelve", 15: "fifteen", 20: "twenty", 30: "thirty", 45: "forty-five", 60: "sixty", 90: "ninety"}


# ---------------------------------------------------------------------------
# Made-up names, places, topics and authors. A fixed list can be memorised,
# and a model that memorises a list never learns to copy what the prompt says.
# These are open-ended, so copying is the only thing that gets them right.

_ONSET = ["b", "br", "c", "ch", "d", "dr", "f", "g", "gr", "h", "j", "k", "kl", "l", "m", "n", "p", "pr", "r", "s", "sh",
          "st", "t", "th", "tr", "v", "w", "z", "kr", "fl", "sk"]
_VOWEL = ["a", "e", "i", "o", "u", "ai", "ea", "ia", "io", "ou", "y"]
_CODA = ["", "", "", "n", "r", "l", "s", "m", "k", "th", "nd", "rn", "x", "t", "ng"]
_END_F = ["a", "ia", "ina", "elle", "ette", "ara", "ira", "ana", "ine", "yn", "a", "e"]
_END_M = ["o", "an", "ion", "us", "er", "ik", "in", "on", "el", "ar", "is", "or", "ad"]
_PLACE_PRE = ["Port", "Saint", "Mount", "Lake", "New", "Old", "Fort", "Cape", "North", "South", "East", "West", "Little", "Upper"]
_PLACE_POST = ["ford", "burg", "haven", "stead", "mouth", "field", "wick", "port", "bridge", "ton", "dale", "ham", "gate", "ness"]
_PLACE_GENERIC = ["a lighthouse", "a harbour", "a bakery", "a cinema", "a bridge", "a hotel", "a market", "a factory", "a school",
                  "a library", "a monastery", "a hospital", "a station", "a farm", "an island", "a mine", "a theatre", "a prison",
                  "a ferry", "a cabin", "a tower", "a casino", "a garage", "a tavern", "a greenhouse", "an observatory"]
_PLACE_ADJ = ["abandoned", "tiny", "frozen", "crowded", "flooded", "sunken", "haunted", "floating", "remote", "burning", "silent",
              "overgrown", "windswept", "borrowed", "forgotten", "neon", "crumbling", "hidden"]
_TOPIC_ADJ = ["lost", "stolen", "broken", "secret", "final", "forgotten", "borrowed", "impossible", "quiet", "unlikely", "wrongful",
              "hidden", "last", "first", "false", "second", "dying", "reluctant", "distant", "unfinished", "buried", "silent",
              "cursed", "perfect", "unwanted", "late", "endless", "tiny", "painful", "honest"]
_TOPIC_NOUN = ["promise", "letter", "inheritance", "painting", "voice", "recipe", "map", "confession", "friendship", "rebellion",
               "wedding", "funeral", "summer", "winter", "debt", "marriage", "witness", "key", "harvest", "journey", "dream",
               "lie", "garden", "invention", "apology", "rivalry", "betrayal", "reunion", "melody", "secret", "pilgrimage",
               "photograph", "clock", "bargain", "migration", "illness", "ritual", "storm", "audition", "trial"]
_TOPIC_OF = ["a {adj} {noun}", "the {adj} {noun}", "a {noun} that goes {adv}", "the {noun} of {name}", "a {adj} {noun} in {place}",
             "{noun} and {noun2}", "the cost of a {adj} {noun}", "learning to forgive {name}", "a {noun} nobody wanted"]
_ADV = ["wrong", "missing", "unnoticed", "quiet", "too far", "too late", "astray"]


_SIMPLE_ONSET = ["b", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "br", "tr", "st", "kl", "ch", "sh"]
_SIMPLE_VOWEL = ["a", "e", "i", "o", "u", "a", "e", "o", "ai", "ia", "ou"]
_SIMPLE_CODA = ["", "", "", "n", "r", "l", "s", "m", "k", "d", "x"]
_SUFFIX = ["a", "o", "ia", "an", "el", "ik", "ina", "us", "ette", "ov", "en", "ra", "is", "ar", "ito"]


def _mutate(name, rng):
    """A real name, changed a little: a name nobody has but that looks like one."""
    name = name.lower()
    roll = rng.random()
    if roll < 0.35 and len(name) > 3:
        i = rng.randrange(1, len(name))
        pool = "aeiou" if name[i] in "aeiou" else "bdfgklmnprstvz"
        name = name[:i] + rng.choice(pool) + name[i + 1:]
    elif roll < 0.70:
        name = name.rstrip("aeiouy") + rng.choice(_SUFFIX)
    else:
        name = name[: rng.randint(2, max(2, len(name) - 1))] + rng.choice(_SIMPLE_ONSET) + rng.choice(_SIMPLE_VOWEL) + rng.choice(_SIMPLE_CODA)
    return name.capitalize()


def make_name(rng):
    if rng.random() < 0.55:
        return _mutate(rng.choice(NAMES), rng)
    syllables = rng.choice([2, 2, 3])
    word = "".join(rng.choice(_SIMPLE_ONSET) + rng.choice(_SIMPLE_VOWEL) + rng.choice(_SIMPLE_CODA) for _ in range(syllables))
    return word.capitalize()


def make_place(rng):
    roll = rng.random()
    if roll < 0.35:
        return rng.choice(_PLACE_PRE) + " " + make_name(rng)
    if roll < 0.65:
        return make_name(rng) + rng.choice(_PLACE_POST)
    if roll < 0.75:
        return make_name(rng)
    if roll < 0.90:
        adj = rng.choice(_PLACE_ADJ)
        noun = rng.choice(_PLACE_GENERIC).split(" ", 1)[1]
        return f"{'an' if adj[0] in 'aeiou' else 'a'} {adj} {noun}"
    return rng.choice(_PLACE_GENERIC)


def make_topic(rng):
    tpl = rng.choice(_TOPIC_OF)
    return tpl.format(adj=rng.choice(_TOPIC_ADJ), noun=rng.choice(_TOPIC_NOUN), noun2=rng.choice(_TOPIC_NOUN),
                      adv=rng.choice(_ADV), name=make_name(rng), place=make_place(rng))


def make_author(rng):
    return f"{make_name(rng)} {make_name(rng)}"
