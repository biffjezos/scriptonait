//! Document text extraction for the page: the main content of a web
//! page, the text of a PDF, `hmmly-doc`'s type detection, plain text and page text,
//! and `hmmly-docfile`'s URL lists and saved documents.
//!
//! The pure functions (`main_content_html`, `pdf_text`) are what the
//! tests run natively; the `wasm_bindgen` wrappers at the bottom are the
//! same calls with errors turned into JS exceptions.

use hmmly_doc::plain::{self, DocumentType};
use hmmly_doc::DocError;
use wasm_bindgen::prelude::*;

/// The page's main content as HTML, with navigation, sidebars, footers,
/// comments and ads removed (Mozilla's Readability algorithm). The page
/// flattens it to paragraphs itself, so block structure is kept here.
pub fn main_content_html(html: &str) -> Result<String, String> {
    let mut readability = dom_smoothie::Readability::new(html, None, None).map_err(|e| e.to_string())?;
    let article = readability.parse().map_err(|e| e.to_string())?;
    let content = article.content.to_string();
    if content.trim().is_empty() {
        return Err("no main content found".to_string());
    }
    Ok(content)
}

/// The text of a PDF, line by line, with blank lines between blocks.
pub fn pdf_text(bytes: &[u8]) -> Result<String, String> {
    let text = pdf_extract::extract_text_from_mem(bytes).map_err(|e| e.to_string())?;
    if text.trim().is_empty() {
        return Err("no text found (a scanned PDF has none to extract)".to_string());
    }
    Ok(text)
}

/// `main_content_html`, for the page.
#[wasm_bindgen]
pub fn clean_html(html: &str) -> Result<String, JsValue> {
    main_content_html(html).map_err(|e| JsValue::from_str(&e))
}

/// `pdf_text`, for the page.
#[wasm_bindgen]
pub fn extract_pdf(bytes: &[u8]) -> Result<String, JsValue> {
    pdf_text(bytes).map_err(|e| JsValue::from_str(&e))
}

/// "pdf", "html", "text", or nothing for what cannot be read.
#[wasm_bindgen]
pub fn detect_type(bytes: &[u8], content_type: &str) -> Option<String> {
    plain::detect_type(bytes, content_type).map(|kind| {
        match kind {
            DocumentType::Pdf => "pdf",
            DocumentType::Html => "html",
            DocumentType::Text => "text",
        }
        .to_string()
    })
}

/// Text that keeps its lines, broken to `width`.
#[wasm_bindgen]
pub fn wrap_text(text: &str, width: usize) -> String {
    plain::wrap_text(text, width)
}

/// Extracted text as paragraphs broken to `width`.
#[wasm_bindgen]
pub fn paragraphs(text: &str, width: usize) -> String {
    plain::paragraphs(text, width)
}

/// A whole page as paragraphs broken to `width`; empty if it has no text.
#[wasm_bindgen]
pub fn html_to_text(html: &str, width: usize) -> Result<String, JsValue> {
    match hmmly_doc::html_to_text(html, width) {
        Err(DocError::NoContent) => Ok(String::new()),
        result => result.map_err(failed),
    }
}

fn failed(e: impl ToString) -> JsValue {
    JsValue::from_str(&e.to_string())
}

/// A URL list's entries as JSON, or nothing if the text is not one.
#[wasm_bindgen]
pub fn parse_url_list(text: &str) -> Result<Option<String>, JsValue> {
    let entries = hmmly_docfile::parse_url_list(text).map_err(failed)?;
    entries.map(|e| serde_json::to_string(&e).map_err(failed)).transpose()
}

/// A file's saved documents as JSON, or nothing if it holds none.
#[wasm_bindgen]
pub fn parse_documents(text: &str) -> Result<Option<String>, JsValue> {
    let documents = hmmly_docfile::parse_documents(text).map_err(failed)?;
    documents.map(|d| serde_json::to_string(&d).map_err(failed)).transpose()
}

/// One document, given as JSON, in its saved form.
#[wasm_bindgen]
pub fn format_document(json: &str) -> Result<String, JsValue> {
    let document: hmmly_docfile::Document = serde_json::from_str(json).map_err(failed)?;
    Ok(hmmly_docfile::format_document(&document))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A one-page PDF with two paragraphs, built by hand so the test
    /// needs no fixture file.
    fn tiny_pdf() -> Vec<u8> {
        let content = b"BT /F1 12 Tf 72 720 Td (Hello from a PDF) Tj 0 -14 Td (second line) Tj 0 -50 Td (New paragraph here) Tj ET";
        let objects: Vec<Vec<u8>> = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".to_vec(),
            [format!("<< /Length {} >>\nstream\n", content.len()).as_bytes(), content, b"\nendstream"].concat(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        ];
        let mut out = b"%PDF-1.4\n".to_vec();
        let mut offsets = Vec::new();
        for (i, object) in objects.iter().enumerate() {
            offsets.push(out.len());
            out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
            out.extend_from_slice(object);
            out.extend_from_slice(b"\nendobj\n");
        }
        let xref = out.len();
        out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes());
        for offset in offsets {
            out.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF", objects.len() + 1).as_bytes(),
        );
        out
    }

    #[test]
    fn pdf_text_is_extracted() {
        let text = pdf_text(&tiny_pdf()).expect("the PDF has text");
        assert!(text.contains("Hello from a PDF"), "got: {text:?}");
        assert!(text.contains("New paragraph here"), "got: {text:?}");
    }

    #[test]
    fn something_that_is_not_a_pdf_is_an_error() {
        assert!(pdf_text(b"definitely not a pdf").is_err());
    }

    #[test]
    fn page_chrome_is_dropped_and_the_article_kept() {
        let paragraph = "The allegory of the cave describes prisoners who mistake shadows on a wall \
                         for the whole of reality, and the philosopher who is freed and sees the sun. ";
        let html = format!(
            "<html><head><title>Cave</title></head><body>\
             <nav><ul><li><a href='/'>SIDEBARMENU</a></li><li><a href='/x'>OTHERLINK</a></li></ul></nav>\
             <div class='sidebar'><a href='/ad'>BUY NOW ADVERTISEMENT</a></div>\
             <article><h1>The Cave</h1><p>{p}</p><p>{p}</p><p>{p}</p><p>{p}</p></article>\
             <footer>COPYRIGHT FOOTER TEXT</footer></body></html>",
            p = paragraph.repeat(3)
        );
        let content = main_content_html(&html).expect("an article is found");
        assert!(content.contains("allegory of the cave"));
        assert!(!content.contains("SIDEBARMENU"), "got: {content}");
        assert!(!content.contains("ADVERTISEMENT"), "got: {content}");
        assert!(!content.contains("COPYRIGHT FOOTER"), "got: {content}");
    }
}
