//! Document text extraction for the page: `hmmly-doc`'s type detection and
//! its plain text of a whole document, and `hmmly-docfile`'s URL lists and
//! saved documents.
//!
//! The `wasm_bindgen` wrappers are the page's calls with errors turned
//! into JS exceptions.

use hmmly_doc::plain::{self, DocumentType};
use wasm_bindgen::prelude::*;

/// The plain text of a web page, a PDF file or a text document, with lines
/// broken to `width` characters (0 leaves them as they are).
#[wasm_bindgen]
pub fn document_text(bytes: &[u8], content_type: &str, width: usize) -> Result<String, JsValue> {
    hmmly_doc::document_text(bytes, content_type, width).map_err(failed)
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
        assert!(notices.contains(hmmly_doc::ENCODING_RS_NOTICE));
    }
}
