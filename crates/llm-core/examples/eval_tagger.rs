//! Scores a trained prompt tagger on the held-out test set.
//!
//!   cargo run --release --example eval_tagger -- frontend/models/tagger.ckpt
//!
//! Reads tools/tagger/data/gold.txt (override with TAG_DIR). Prints each
//! field's accuracy, the share of answers that are exactly right and the
//! share that are valid under the schema, then a few mistakes. EVAL_N limits
//! how many of the 400 examples are used (default all).

use std::collections::HashMap;

use llm_core::checkpoint::Checkpoint;
use llm_core::instruct::Tags;

fn env<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn parse_tags(line: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for part in line.split(';') {
        if let Some((k, v)) = part.trim().split_once('=') {
            out.insert(k.trim().to_string(), v.trim().to_lowercase());
        }
    }
    out
}

struct Gold {
    prompt: String,
    tags: String,
}

fn load_gold(dir: &str) -> Vec<Gold> {
    let text = std::fs::read_to_string(format!("{dir}/gold.txt")).expect("gold.txt");
    let mut out = Vec::new();
    for block in text.split("\n\n") {
        let mut lines = block.lines();
        let (Some(a), Some(t)) = (lines.next(), lines.next()) else { continue };
        let Some(prompt) = a.strip_prefix("ask: ") else { continue };
        let tags = t.strip_prefix("tags:").unwrap_or("").trim().to_string();
        out.push(Gold { prompt: prompt.to_string(), tags });
    }
    out
}

fn main() {
    let path = std::env::args().nth(1).expect("usage: eval_tagger <checkpoint>");
    let dir: String = env("TAG_DIR", "tools/tagger/data".to_string());
    let bytes = std::fs::read(&path).expect("checkpoint");
    let ck = Checkpoint::from_bytes(&bytes).expect("checkpoint format");
    println!("{} parameters, step {}, vocabulary {}", ck.config.param_count(), ck.step, ck.config.vocab_size);
    let gold = load_gold(&dir);
    let n: usize = env("EVAL_N", gold.len());
    let mut per_field: HashMap<String, (usize, usize)> = HashMap::new();
    let (mut exact, mut valid, mut shown) = (0usize, 0usize, 0usize);
    let count = gold.len().min(n);
    for g in gold.iter().take(count) {
        let out = llm_core::instruct::tags::complete_tags(&ck.weights, &ck.config, &ck.tokenizer, &g.prompt);
        if Tags::parse(&out).is_some() {
            valid += 1;
        }
        let (p, t) = (parse_tags(&out), parse_tags(&g.tags));
        let same = out.to_lowercase() == g.tags.to_lowercase();
        if same {
            exact += 1;
        }
        let mut keys: Vec<&String> = t.keys().chain(p.keys()).collect();
        keys.sort();
        keys.dedup();
        for k in keys {
            let e = per_field.entry(k.clone()).or_insert((0, 0));
            e.1 += 1;
            if p.get(k) == t.get(k) {
                e.0 += 1;
            }
        }
        if !same && shown < 6 {
            shown += 1;
            println!("  ask:  {}\n  want: {}\n  got:  {}", g.prompt, g.tags, out);
        }
    }
    println!("exact {:.1}%   valid {:.1}%   ({} examples)", exact as f64 * 100.0 / count as f64, valid as f64 * 100.0 / count as f64, count);
    let mut fields: Vec<_> = per_field.into_iter().collect();
    fields.sort_by(|a, b| a.0.cmp(&b.0));
    for (k, (ok, all)) in fields {
        println!("  {k:8} {:5.1}%  ({ok}/{all})", ok as f64 * 100.0 / all as f64);
    }
}
