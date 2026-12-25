//! What is still this crate's of text preparation: the HTML pass, and
//! [`prepare`], which runs it. The rest is `hmmly-text`'s.

use hmmly_text::{normalize_whitespace, strip_gutenberg, PreparedStats};
use hmmly_tokenizer::Tokenizer;

/// Very small, dependency-free HTML-to-text pass: drops `<script>`/`<style>`
/// bodies entirely, strips all other tags, and decodes the handful of named
/// entities that show up in ordinary web pages. It is intentionally not a
/// full HTML parser — good enough to keep markup out of the training
/// corpus, not a general-purpose scraper.
pub fn strip_html(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();

    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            // Skip <script ...>...</script> and <style ...>...</style> bodies.
            let lower_tail = input[i..].to_ascii_lowercase();
            if let Some(skip_to) =
                skip_raw_element(&lower_tail, "script").or_else(|| skip_raw_element(&lower_tail, "style"))
            {
                i += skip_to;
                continue;
            }
            // Skip a normal tag.
            if let Some(close) = input[i..].find('>') {
                i += close + 1;
                continue;
            } else {
                // Unterminated '<': treat rest as text.
                out.push_str(&input[i..]);
                break;
            }
        }
        // Copy one char.
        let ch_len = input[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
        out.push_str(&input[i..i + ch_len]);
        i += ch_len;
    }

    decode_entities(&out)
}

fn skip_raw_element(lower_tail: &str, tag: &str) -> Option<usize> {
    let open = format!("<{tag}");
    if !lower_tail.starts_with(&open) {
        return None;
    }
    let close_tag = format!("</{tag}>");
    lower_tail.find(&close_tag).map(|pos| pos + close_tag.len())
}

fn decode_entities(input: &str) -> String {
    input
        .replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
}

/// Clean raw source text and tokenize it in one step.
pub fn prepare(tokenizer: &Tokenizer, raw: &str, is_html: bool) -> (String, Vec<u32>, PreparedStats) {
    let cleaned =
        if is_html { normalize_whitespace(&strip_html(raw)) } else { normalize_whitespace(&strip_gutenberg(raw)) };
    let tokens = crate::tokenizer::encode(tokenizer, &cleaned);
    let stats =
        PreparedStats { char_count: cleaned.chars().count(), byte_count: cleaned.len(), token_count: tokens.len() };
    (cleaned, tokens, stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_basic_tags() {
        let html = "<html><body><h1>Title</h1><p>Hello <b>world</b>!</p></body></html>";
        assert_eq!(strip_html(html), "TitleHello world!");
    }

    #[test]
    fn drops_script_and_style_bodies() {
        let html = "<p>keep</p><script>var x = 1 < 2;</script><style>.a{color:red}</style><p>me</p>";
        assert_eq!(strip_html(html), "keepme");
    }

    #[test]
    fn decodes_common_entities() {
        assert_eq!(strip_html("Fish &amp; Chips &mdash;? &lt;tag&gt;"), "Fish & Chips &mdash;? <tag>");
    }

    #[test]
    fn prepare_end_to_end() {
        let (text, tokens, stats) = prepare(&Tokenizer::byte_level(), "<p>Hi   there</p>", true);
        assert_eq!(text, "Hi there");
        assert_eq!(tokens.len(), stats.token_count);
        assert_eq!(stats.byte_count, "Hi there".len());
        assert_eq!(stats.char_count, 8);
    }

    #[test]
    fn prepare_plain_text_is_not_html_stripped() {
        let (text, _, _) = prepare(&Tokenizer::byte_level(), "a < b and b > c", false);
        assert_eq!(text, "a < b and b > c");
    }
}
