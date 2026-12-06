//! Trains the prompt tagger natively, the way Scriptonait does, and scores
//! it on the held-out test set. Used to check that tools/tagger's data
//! teaches the task and to pick the model's size; the model the app ships
//! is trained in the app and replaces this one.
//!
//!   cargo run --release --features native-trainer --example train_tagger
//!
//! Settings come from the environment: TAG_DIR (data folder), STEPS, BATCH,
//! LR, VOCAB, LAYERS, HIDDEN, HEADS, KV, CTX, OUT, EVAL_EVERY, EVAL_N.

use std::collections::HashMap;
use std::time::Instant;

use llm_core::checkpoint::{write_checkpoint, WeightDtype};
use llm_core::config::ModelConfig;
use llm_core::corpus::Corpus;
use llm_core::generate::{Generator, SamplingConfig};
use llm_core::tokenizer;
use llm_core::train::{TrainConfig, Trainer};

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

fn complete(trainer: &Trainer, tok: &tokenizer::Tokenizer, prompt: &str) -> String {
    // Same cleaning the corpus applied to the training text.
    let text = format!("ask: {}\ntags:", llm_core::prep::normalize_whitespace(prompt));
    let ids = tok.encode(&text);
    let sampling = SamplingConfig { temperature: 0.0, top_k: 0, top_p: 1.0, repetition_penalty: 1.0, ..Default::default() };
    let mut g = Generator::new(&trainer.weights, &trainer.config, &ids, 1, None);
    let mut out: Vec<u32> = Vec::new();
    for _ in 0..160 {
        let Some(t) = g.step(&sampling) else { break };
        out.push(t);
        let s = tok.decode(&out);
        if s.contains("\n\n") || s.contains("\nask:") {
            break;
        }
    }
    let s = tok.decode(&out);
    s.split('\n').next().unwrap_or("").trim().to_string()
}

fn score(trainer: &Trainer, tok: &tokenizer::Tokenizer, gold: &[Gold], n: usize, show: usize) -> (f64, f64, f64) {
    let (mut exact, mut tp, mut pred, mut truth) = (0usize, 0usize, 0usize, 0usize);
    let count = gold.len().min(n);
    let step = (gold.len() / count.max(1)).max(1);
    let mut shown = 0;
    for g in gold.iter().step_by(step).take(count) {
        let out = complete(trainer, tok, &g.prompt);
        let (p, t) = (parse_tags(&out), parse_tags(&g.tags));
        if out.to_lowercase() == g.tags.to_lowercase() {
            exact += 1;
        }
        for (k, v) in &t {
            truth += 1;
            if p.get(k) == Some(v) {
                tp += 1;
            }
        }
        pred += p.len();
        if shown < show && out.to_lowercase() != g.tags.to_lowercase() {
            shown += 1;
            println!("  ask:  {}\n  want: {}\n  got:  {}", g.prompt, g.tags, out);
        }
    }
    let precision = tp as f64 / pred.max(1) as f64;
    let recall = tp as f64 / truth.max(1) as f64;
    let f1 = if precision + recall > 0.0 { 2.0 * precision * recall / (precision + recall) } else { 0.0 };
    (exact as f64 / count.max(1) as f64, f1, recall)
}

fn main() {
    let dir: String = env("TAG_DIR", "tools/tagger/data".to_string());
    let steps: u64 = env("STEPS", 3000);
    let batch: usize = env("BATCH", 16);
    let lr: f32 = env("LR", 1e-3);
    let vocab: usize = env("VOCAB", 1024);
    let out_path: String = env("OUT", "/tmp/tagger.ckpt".to_string());
    let eval_every: u64 = env("EVAL_EVERY", 500);
    let eval_n: usize = env("EVAL_N", 100);

    let text = std::fs::read_to_string(format!("{dir}/train.txt")).expect("train.txt");
    let gold = load_gold(&dir);
    let mut corpus = Corpus::new();
    corpus.upsert("tagger", &text, false);
    let size = corpus.learn_vocabulary_exact(vocab).expect("vocabulary");
    let config = ModelConfig {
        num_layers: env("LAYERS", 4),
        hidden_dim: env("HIDDEN", 128),
        num_heads: env("HEADS", 4),
        num_kv_heads: env("KV", 2),
        context_len: env("CTX", 192),
        local_window: env("CTX", 192),
        vocab_size: size,
        ..Default::default()
    };
    config.validate().expect("config");
    println!(
        "vocab {size}, params {:.2}M, {} gold examples, {} chars of training text",
        config.param_count() as f64 / 1e6,
        gold.len(),
        text.len()
    );
    let mut trainer = Trainer::new(config.clone(), 7);
    let train = TrainConfig { lr, total_steps: steps, warmup_steps: TrainConfig::warmup_for(steps), ..TrainConfig::default() };
    let tok = corpus.tokenizer().clone();
    let started = Instant::now();
    let mut tokens = 0u64;
    let mut recent = 0.0f32;
    for s in 1..=steps {
        let Some(report) = trainer.train_step_with(&mut corpus, batch, &train) else { panic!("no batch") };
        tokens += report.tokens as u64;
        recent = if s == 1 { report.loss } else { recent * 0.98 + report.loss * 0.02 };
        if s % 50 == 0 {
            let secs = started.elapsed().as_secs_f64();
            println!("step {s} loss {recent:.4} lr {:.2e} {:.0} tok/s {:.0}s", report.lr, tokens as f64 / secs, secs);
        }
        if s % eval_every == 0 || s == steps {
            let (exact, f1, recall) = score(&trainer, &tok, &gold, eval_n, if s == steps { 8 } else { 2 });
            println!("== step {s}: exact {:.1}%  field F1 {:.3}  recall {:.3}", exact * 100.0, f1, recall);
            let bytes = write_checkpoint(&trainer.config, &trainer.weights, &tok, s, tokens, steps as u32, 1.0, WeightDtype::F32);
            std::fs::write(&out_path, bytes).expect("write checkpoint");
        }
    }
}
