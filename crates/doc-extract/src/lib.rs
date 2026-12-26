//! Document text extraction for the page: the main content of a web
//! page, the text of a PDF, `hmmly-doc`'s type detection, plain text and page text,
//! and `hmmly-docfile`'s URL lists and saved documents.
//!
//! The `wasm_bindgen` wrappers are the page's calls with errors turned
//! into JS exceptions.

use hmmly_doc::plain::{self, DocumentType};
use hmmly_doc::DocError;
use wasm_bindgen::prelude::*;

/// The page's main content as HTML, without navigation, sidebars, footers
/// and the like.
#[wasm_bindgen]
pub fn main_content_html(html: &str) -> Result<String, JsValue> {
    hmmly_doc::main_content_html(html, None).map_err(failed)
}

/// The text of a PDF, line by line, with blank lines between blocks.
#[wasm_bindgen]
pub fn extract_pdf(bytes: &[u8]) -> Result<String, JsValue> {
    hmmly_doc::pdf::pdf_text(bytes).map_err(failed)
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
    /// The page is shipped with the notices of what is built into it.
    #[test]
    fn the_page_ships_the_library_notice() {
        let notices = include_str!("../../../frontend/third-party-notices.txt");
        assert!(notices.contains(hmmly_doc::pdf::ENCODING_RS_NOTICE));
    }
}
