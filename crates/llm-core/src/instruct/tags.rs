//! The prompt tagger's output: the fields a request for writing states,
//! read from a line such as
//!
//! ```text
//! form=screenplay; genre=noir; minutes=10; tone=dry; chars=Rey|Mara(detective); place=Lisbon; era=1950s
//! ```
//!
//! The tagger is a very small model trained in Scriptonait (see
//! `tools/tagger`); this module is everything around it that needs no
//! model: reading and checking its line, and turning the fields into the
//! request the writing model was trained to follow.
//!
//! The writing model's instruction line knows only a form, a length, a
//! subject and a reference (see `Request`). The tags are richer than that,
//! so everything beyond those four is folded into the subject as plain
//! words, which is what the writing model read as `about:` in training.

use crate::generate::{Generator, SamplingConfig};
use crate::model::ModelWeights;
use crate::config::ModelConfig;
use crate::tokenizer::Tokenizer;

use super::parse_prompt;

pub const FORMS: [&str; 14] = [
    "novel", "short-story", "screenplay", "stage-play", "limerick", "poem", "song", "dialogue", "monologue",
    "fable", "essay", "letter", "scene", "synopsis",
];
pub const GENRES: [&str; 20] = [
    "noir", "sci-fi", "fantasy", "horror", "romance", "comedy", "thriller", "mystery", "drama", "western",
    "historical", "adventure", "dystopian", "satire", "crime", "fairy-tale", "gothic", "cyberpunk", "war",
    "slice-of-life",
];
pub const TONES: [&str; 16] = [
    "dry", "dark", "warm", "humorous", "melancholic", "tense", "whimsical", "hopeful", "bleak", "satirical",
    "romantic", "eerie", "gritty", "lyrical", "absurd", "cheerful",
];
pub const POVS: [&str; 3] = ["first", "second", "third"];
pub const SIZES: [&str; 3] = ["short", "medium", "long"];

/// Words in a spoken minute of a script, and on a page of a script and of
/// prose. Rough, and only used to turn a length given in minutes or pages
/// into the word count the writing model's length control works in.
const WORDS_PER_MINUTE: usize = 150;
const WORDS_PER_SCRIPT_PAGE: usize = 180;
const WORDS_PER_PROSE_PAGE: usize = 300;
/// What "short", "medium" and "long" ask for.
const SIZE_WORDS: [(&str, usize); 3] = [("short", 200), ("medium", 500), ("long", 1200)];

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Tags {
    pub form: Option<String>,
    pub genre: Option<String>,
    pub words: Option<usize>,
    pub minutes: Option<usize>,
    pub pages: Option<usize>,
    pub size: Option<String>,
    pub tones: Vec<String>,
    pub pov: Option<String>,
    pub style: Option<String>,
    /// Name and, if given, role.
    pub chars: Vec<(String, Option<String>)>,
    pub cast: Option<String>,
    pub places: Vec<String>,
    pub era: Option<String>,
    pub topics: Vec<String>,
    pub avoid: Vec<String>,
    pub not_form: Option<String>,
}

fn list(value: &str) -> Vec<String> {
    value.split('|').map(|v| v.trim().to_string()).filter(|v| !v.is_empty()).collect()
}

fn choice(value: &str, allowed: &[&str]) -> Option<String> {
    allowed.contains(&value).then(|| value.to_string())
}

impl Tags {
    /// Read a tags line. `None` if anything in it is not part of the
    /// schema — a field it does not have, a value outside a field's list,
    /// a number that is not a number — so a confused model's output is
    /// rejected whole rather than half believed.
    pub fn parse(line: &str) -> Option<Tags> {
        let mut tags = Tags::default();
        let line = line.trim();
        if line.is_empty() {
            return Some(tags);
        }
        for part in line.split(';') {
            let (key, value) = part.trim().split_once('=')?;
            let value = value.trim();
            if value.is_empty() {
                return None;
            }
            match key.trim() {
                "form" => tags.form = Some(choice(value, &FORMS)?),
                "genre" => tags.genre = Some(choice(value, &GENRES)?),
                "words" => tags.words = Some(value.parse().ok().filter(|n| *n > 0)?),
                "minutes" => tags.minutes = Some(value.parse().ok().filter(|n| *n > 0)?),
                "pages" => tags.pages = Some(value.parse().ok().filter(|n| *n > 0)?),
                "size" => tags.size = Some(choice(value, &SIZES)?),
                "tone" => {
                    for tone in list(value) {
                        tags.tones.push(choice(&tone, &TONES)?);
                    }
                }
                "pov" => tags.pov = Some(choice(value, &POVS)?),
                "style" => tags.style = Some(value.to_string()),
                "chars" => {
                    for entry in list(value) {
                        match entry.split_once('(') {
                            Some((name, role)) => {
                                let role = role.strip_suffix(')')?;
                                tags.chars.push((name.trim().to_string(), Some(role.trim().to_string())));
                            }
                            None => tags.chars.push((entry, None)),
                        }
                    }
                }
                "cast" => tags.cast = Some(value.to_string()),
                "place" => tags.places = list(value),
                "era" => tags.era = Some(value.to_string()),
                "topic" => tags.topics = list(value),
                "avoid" => tags.avoid = list(value),
                "not" => tags.not_form = Some(choice(value, &FORMS)?),
                _ => return None,
            }
        }
        Some(tags)
    }

    pub fn is_empty(&self) -> bool {
        *self == Tags::default()
    }

    /// The length in words the fields ask for, if any.
    pub fn target_words(&self) -> Option<usize> {
        if let Some(words) = self.words {
            return Some(words);
        }
        let script = matches!(
            self.form.as_deref(),
            Some("screenplay" | "stage-play" | "scene" | "dialogue" | "monologue" | "song")
        );
        if let Some(minutes) = self.minutes {
            return Some(minutes * WORDS_PER_MINUTE);
        }
        if let Some(pages) = self.pages {
            return Some(pages * if script { WORDS_PER_SCRIPT_PAGE } else { WORDS_PER_PROSE_PAGE });
        }
        let size = self.size.as_deref()?;
        SIZE_WORDS.iter().find(|(name, _)| *name == size).map(|(_, words)| *words)
    }

    /// The subject the writing model reads after `about:`: everything the
    /// fields say that its instruction line has no slot for.
    pub fn subject(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        // A form the writing model was never trained on goes in as words.
        let form_word = match self.form.as_deref() {
            Some("limerick") => Some("a limerick"),
            Some("poem") => Some("a poem"),
            Some("song") => Some("a song"),
            Some("essay") => Some("an essay"),
            Some("letter") => Some("a letter"),
            Some("synopsis") => Some("a synopsis"),
            _ => None,
        };
        if let Some(word) = form_word {
            parts.push(word.to_string());
        }
        let mut flavour: Vec<String> = Vec::new();
        flavour.extend(self.genre.iter().cloned());
        flavour.extend(self.tones.iter().cloned());
        if !flavour.is_empty() {
            parts.push(flavour.join(", "));
        }
        let topic = self.topics.join(" and ");
        if !topic.is_empty() {
            parts.push(topic);
        }
        let mut who: Vec<String> = self
            .chars
            .iter()
            .map(|(name, role)| match role {
                Some(role) => format!("{name}, a {role}"),
                None => name.clone(),
            })
            .collect();
        who.extend(self.cast.iter().cloned());
        if !who.is_empty() {
            parts.push(format!("featuring {}", who.join(" and ")));
        }
        if !self.places.is_empty() {
            parts.push(format!("in {}", self.places.join(" and ")));
        }
        if let Some(era) = &self.era {
            parts.push(format!("in {era}"));
        }
        match self.pov.as_deref() {
            Some(pov) => parts.push(format!("{pov} person")),
            None => {}
        }
        if !self.avoid.is_empty() {
            parts.push(format!("without {}", self.avoid.join(" or ")));
        }
        parts.join("; ")
    }

    /// The fields as a JSON object, for the page: each present field under
    /// its own name, lists as arrays, characters as `{name, role}`.
    pub fn to_json(&self) -> String {
        fn text(s: &str) -> String {
            let mut out = String::from("\"");
            for c in s.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                    c => out.push(c),
                }
            }
            out.push('"');
            out
        }
        fn texts(items: &[String]) -> String {
            format!("[{}]", items.iter().map(|i| text(i)).collect::<Vec<_>>().join(","))
        }
        let mut fields: Vec<String> = Vec::new();
        if let Some(v) = &self.form { fields.push(format!("\"form\":{}", text(v))); }
        if let Some(v) = &self.genre { fields.push(format!("\"genre\":{}", text(v))); }
        if let Some(v) = self.words { fields.push(format!("\"words\":{v}")); }
        if let Some(v) = self.minutes { fields.push(format!("\"minutes\":{v}")); }
        if let Some(v) = self.pages { fields.push(format!("\"pages\":{v}")); }
        if let Some(v) = &self.size { fields.push(format!("\"size\":{}", text(v))); }
        if !self.tones.is_empty() { fields.push(format!("\"tone\":{}", texts(&self.tones))); }
        if let Some(v) = &self.pov { fields.push(format!("\"pov\":{}", text(v))); }
        if let Some(v) = &self.style { fields.push(format!("\"style\":{}", text(v))); }
        if !self.chars.is_empty() {
            let items: Vec<String> = self
                .chars
                .iter()
                .map(|(name, role)| match role {
                    Some(role) => format!("{{\"name\":{},\"role\":{}}}", text(name), text(role)),
                    None => format!("{{\"name\":{}}}", text(name)),
                })
                .collect();
            fields.push(format!("\"chars\":[{}]", items.join(",")));
        }
        if let Some(v) = &self.cast { fields.push(format!("\"cast\":{}", text(v))); }
        if !self.places.is_empty() { fields.push(format!("\"place\":{}", texts(&self.places))); }
        if let Some(v) = &self.era { fields.push(format!("\"era\":{}", text(v))); }
        if !self.topics.is_empty() { fields.push(format!("\"topic\":{}", texts(&self.topics))); }
        if !self.avoid.is_empty() { fields.push(format!("\"avoid\":{}", texts(&self.avoid))); }
        if let Some(v) = &self.not_form { fields.push(format!("\"not\":{}", text(v))); }
        format!("{{{}}}", fields.join(","))
    }

    /// A sentence the keyword reader (`parse_prompt`) understands exactly,
    /// carrying everything these fields say. Used so the writing model gets
    /// its usual instruction line without any change to how generation
    /// builds it.
    pub fn canonical_prompt(&self) -> String {
        let form_word = match self.form.as_deref() {
            Some("screenplay" | "stage-play" | "scene" | "dialogue" | "monologue") => Some("screenplay"),
            Some("novel") => Some("novel"),
            Some("short-story") => Some("story"),
            Some("fable") => Some("fable"),
            _ => None,
        };
        let mut out = String::from("Write ");
        let words = self.target_words();
        match (words, form_word) {
            (Some(n), Some(f)) => out.push_str(&format!("a {n} word {f}")),
            (Some(n), None) => out.push_str(&format!("{n} words")),
            (None, Some(f)) => out.push_str(&format!("a {f}")),
            (None, None) => out.push_str("something"),
        }
        let subject = self.subject();
        if !subject.is_empty() {
            out.push_str(&format!(" about {subject}"));
        }
        if let Some(style) = &self.style {
            out.push_str(&format!(" in the style of {style}"));
        }
        out
    }
}

/// Run a tagger model on a request: the model is given `ask: <request>`
/// and a newline, and writes its `tags:` line. Greedy, so the same request
/// always gets the same fields. Returns the text after `tags:` up to the
/// end of that line.
pub fn complete_tags(
    weights: &ModelWeights,
    config: &ModelConfig,
    tokenizer: &Tokenizer,
    request: &str,
) -> String {
    // The same cleaning the training text had.
    let cleaned = crate::prep::normalize_whitespace(request);
    let text = format!("ask: {}\ntags:", cleaned.replace('\n', " "));
    let prompt = tokenizer.encode(&text);
    let sampling = SamplingConfig {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        repetition_penalty: 1.0,
        ..SamplingConfig::default()
    };
    let mut generator = Generator::new(weights, config, &prompt, 1, None);
    let mut out: Vec<u32> = Vec::new();
    // A line of tags is rarely past 150 tokens; a model that has not
    // learned to stop gets cut off rather than run to the context.
    for _ in 0..200 {
        let Some(token) = generator.step(&sampling) else { break };
        out.push(token);
        if tokenizer.decode(&out).contains('\n') {
            break;
        }
    }
    tokenizer.decode(&out).lines().next().unwrap_or("").trim().to_string()
}

/// Tags for a request, or `None` when the model's line is not valid or says
/// nothing. The caller falls back to the keyword reader then.
pub fn tag_request(
    weights: &ModelWeights,
    config: &ModelConfig,
    tokenizer: &Tokenizer,
    request: &str,
) -> Option<Tags> {
    let tags = Tags::parse(&complete_tags(weights, config, tokenizer, request))?;
    (!tags.is_empty()).then_some(tags)
}

/// What the keyword reader makes of a tags sentence: used by tests, and by
/// the page to show what will be sent.
pub fn reread(tags: &Tags) -> super::Request {
    parse_prompt(&tags.canonical_prompt())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instruct::Form;

    #[test]
    fn reads_every_field() {
        let tags = Tags::parse(
            "form=screenplay; genre=noir; minutes=10; tone=dry|dark; pov=third; style=Raymond Chandler; \
             chars=Rey(detective)|Mara; cast=two ghosts; place=Lisbon|a lighthouse; era=the 1950s; \
             topic=grief|a stolen painting; avoid=violence; not=novel",
        )
        .unwrap();
        assert_eq!(tags.form.as_deref(), Some("screenplay"));
        assert_eq!(tags.tones, vec!["dry", "dark"]);
        assert_eq!(tags.chars, vec![("Rey".into(), Some("detective".into())), ("Mara".into(), None)]);
        assert_eq!(tags.places, vec!["Lisbon", "a lighthouse"]);
        assert_eq!(tags.not_form.as_deref(), Some("novel"));
    }

    #[test]
    fn rejects_anything_outside_the_schema() {
        assert!(Tags::parse("form=telegram").is_none());
        assert!(Tags::parse("colour=red").is_none());
        assert!(Tags::parse("words=lots").is_none());
        assert!(Tags::parse("words=0").is_none());
        assert!(Tags::parse("form=").is_none());
        assert!(Tags::parse("tone=dry|sparkly").is_none());
        assert!(Tags::parse("chars=Rey(detective").is_none());
    }

    #[test]
    fn json_has_every_field_and_escapes() {
        let tags = Tags::parse("form=poem; tone=dry|dark; chars=Rey(detective)|Mara; topic=a \"quoted\" thing").unwrap();
        assert_eq!(
            tags.to_json(),
            "{\"form\":\"poem\",\"tone\":[\"dry\",\"dark\"],\"chars\":[{\"name\":\"Rey\",\"role\":\"detective\"},{\"name\":\"Mara\"}],\"topic\":[\"a \\\"quoted\\\" thing\"]}"
        );
        assert_eq!(Tags::default().to_json(), "{}");
    }

    #[test]
    fn empty_line_is_no_tags() {
        assert!(Tags::parse("").unwrap().is_empty());
    }

    #[test]
    fn lengths_become_words() {
        let t = |s| Tags::parse(s).unwrap().target_words();
        assert_eq!(t("form=novel; words=700"), Some(700));
        assert_eq!(t("form=screenplay; minutes=10"), Some(1500));
        assert_eq!(t("form=screenplay; pages=2"), Some(360));
        assert_eq!(t("form=novel; pages=2"), Some(600));
        assert_eq!(t("form=novel; size=short"), Some(200));
        assert_eq!(t("form=novel"), None);
    }

    #[test]
    fn the_sentence_reads_back_as_the_fields_say() {
        let tags = Tags::parse(
            "form=screenplay; genre=noir; minutes=10; tone=dry; style=Raymond Chandler; \
             chars=Rey(detective)|Mara; place=Lisbon; era=1950s; topic=a stolen painting",
        )
        .unwrap();
        let request = reread(&tags);
        assert_eq!(request.form, Form::Screenplay);
        assert_eq!(request.target_words, Some(1500));
        assert_eq!(request.reference.as_deref(), Some("Raymond Chandler"));
        for word in ["noir", "dry", "stolen painting", "Rey, a detective", "Mara", "Lisbon", "1950s"] {
            assert!(request.subject.contains(word), "{word:?} missing from {:?}", request.subject);
        }
    }

    #[test]
    fn forms_the_writing_model_lacks_go_into_the_subject() {
        let request = reread(&Tags::parse("form=limerick; topic=a lost dog").unwrap());
        assert_eq!(request.form, Form::Unspecified);
        assert_eq!(request.subject, "a limerick; a lost dog");
        let request = reread(&Tags::parse("form=fable; words=300; topic=pride").unwrap());
        assert_eq!(request.form, Form::Allegory);
        assert_eq!(request.target_words, Some(300));
        let request = reread(&Tags::parse("form=short-story; tone=eerie").unwrap());
        assert_eq!(request.form, Form::Novel);
    }

    #[test]
    fn nothing_known_still_gives_a_sentence() {
        let request = reread(&Tags::parse("genre=horror").unwrap());
        assert_eq!(request.form, Form::Unspecified);
        assert_eq!(request.subject, "horror");
    }

    /// The data the tagger is trained on and tested with (tools/tagger) and
    /// this reader must agree on the schema, or a model that has learned it
    /// perfectly would still be rejected.
    #[test]
    fn every_line_of_the_test_data_is_valid() {
        let gold = include_str!("../../../../tools/tagger/data/gold.txt");
        let mut checked = 0;
        for block in gold.split("\n\n") {
            let Some(line) = block.lines().nth(1) else { continue };
            let line = line.strip_prefix("tags:").unwrap_or(line);
            let tags = Tags::parse(line).unwrap_or_else(|| panic!("not valid: {line:?}"));
            let request = reread(&tags);
            if let Some(words) = tags.target_words() {
                assert_eq!(request.target_words, Some(words), "{line}");
            }
            checked += 1;
        }
        assert!(checked >= 100, "only {checked} examples checked");
    }
}
