//! The one JSON writer for the shapes the page and the server both send.
//! Not a general serializer: this crate has no dependencies, and these are
//! the few shapes that cross to the page.

/// Encode `s` as a JSON string literal, quotes included.
///
/// Not `{:?}` (Rust's `Debug` format for `str`), which every hand-rolled
/// JSON `format!` in this file used to reach for because it happens to
/// look like a JSON string for ordinary text. It isn't one: `Debug`
/// renders some control characters as `\u{1}` — variable-width, curly
/// braces — which is not valid JSON syntax (JSON requires exactly four
/// hex digits, no braces). A source's pasted text needs
/// nothing more exotic than a stray vertical-tab or form-feed byte (not
/// uncommon in text copied out of a PDF) to produce one, and
/// `JSON.parse` on the frontend throws "Bad Unicode escape in JSON" the
/// moment it does — which doesn't just fail that one read, it throws
/// out of whatever call in `worker.js` triggered it, including the
/// training loop's own progress reporting.
pub fn string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// How many of a batch's windows a progress event reports, whatever the batch
/// size. Each excerpt is already cut at the producer (`EXCERPT_TOKENS` in
/// `corpus/sampling.rs`), so an event's size no longer grows with the batch.
pub const MAX_REPORTED_DRAWS: usize = 8;

/// A batch's first `MAX_REPORTED_DRAWS` draws as a JSON array of
/// `{"id":..,"excerpt":..}` objects, in draw order. The browser's trainer and
/// the server's both report a step's batch with exactly this, so the page
/// shows the same thing wherever it trains.
pub fn batch_draws(draws: &[crate::corpus::BatchDraw]) -> String {
    let rows = draws
        .iter()
        .take(MAX_REPORTED_DRAWS)
        .map(|d| format!("{{\"id\":{},\"excerpt\":{}}}", string(&d.source_id), string(&d.excerpt)))
        .collect::<Vec<_>>()
        .join(",");
    format!("[{rows}]")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corpus::BatchDraw;

    #[test]
    fn control_characters_are_escaped_as_four_hex_digits() {
        assert_eq!(string("a\u{1}b\"c\\\n"), "\"a\\u0001b\\\"c\\\\\\n\"");
    }

    #[test]
    fn a_batch_is_an_array_of_id_and_excerpt_in_draw_order() {
        let draws = vec![
            BatchDraw { source_id: "a".into(), excerpt: "one \"two\"".into() },
            BatchDraw { source_id: "b".into(), excerpt: "three".into() },
        ];
        assert_eq!(
            batch_draws(&draws),
            "[{\"id\":\"a\",\"excerpt\":\"one \\\"two\\\"\"},{\"id\":\"b\",\"excerpt\":\"three\"}]"
        );
        assert_eq!(batch_draws(&[]), "[]");
    }

    #[test]
    fn a_large_batch_reports_only_the_first_draws() {
        let draws: Vec<BatchDraw> =
            (0..256).map(|i| BatchDraw { source_id: format!("s{i}"), excerpt: String::new() }).collect();
        assert_eq!(batch_draws(&draws).matches("\"id\"").count(), MAX_REPORTED_DRAWS);
    }
}
