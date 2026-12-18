//! Downloads on behalf of the page, and the documents kept on the volume.
//!
//! A browser can only read a site that allows cross-origin requests; this
//! server can read any public one. `POST /fetch` downloads a URL and hands
//! the bytes back. With `keep` the same bytes are also written to the
//! volume's `library` folder, where `GET /library` lists them and
//! `GET /library/:id` returns one again.

use std::net::IpAddr;
use std::path::{Path, PathBuf};

use axum::body::Body;
use axum::extract::{Path as UrlPath, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};

use crate::state::AppState;

/// The largest document the server will download.
const MAX_BYTES: usize = 64 * 1024 * 1024;

#[derive(Deserialize)]
pub struct FetchRequest {
    pub url: String,
    #[serde(default)]
    pub keep: bool,
    /// The page's download timeout in seconds; see `effective_timeout`.
    pub timeout_seconds: u64,
}

#[derive(Serialize, Deserialize)]
pub struct Stored {
    pub id: String,
    pub url: String,
    pub bytes: usize,
    pub content_type: String,
    /// Plain UTF-8 text the server can prepare itself (see `plain_text`).
    #[serde(default)]
    pub plain: bool,
}

/// Length in UTF-16 units, the unit the page's `string.length` counts.
fn units(s: &str) -> usize {
    s.encode_utf16().count()
}

/// Break `line` at spaces so no piece is longer than `width`; a single word
/// longer than that stays whole. Mirrors `wrapLine` in `frontend/ingest.js`.
fn wrap_line(line: &str, width: usize) -> Vec<String> {
    if width == 0 || units(line) <= width {
        return vec![line.to_string()];
    }
    let mut pieces = Vec::new();
    let mut current = String::new();
    for word in line.split(' ') {
        if !current.is_empty() && units(&current) + 1 + units(word) > width {
            pieces.push(std::mem::take(&mut current));
            current = word.to_string();
        } else if current.is_empty() {
            current = word.to_string();
        } else {
            current.push(' ');
            current.push_str(word);
        }
    }
    if !current.is_empty() {
        pieces.push(current);
    }
    pieces
}

/// The page's plain-text preparation (`bytesToPlainText` in
/// `frontend/ingest.js`) for a document that is plain UTF-8 text: line
/// endings unified, trailing spaces and tabs dropped, lines longer than
/// `width` broken. `None` for anything else (HTML, PDF, other encodings),
/// which only the page can read.
pub fn plain_text(bytes: &[u8], content_type: &str, width: usize) -> Option<String> {
    let declared = content_type.to_ascii_lowercase();
    if !declared.starts_with("text/plain") {
        return None;
    }
    if let Some(at) = declared.find("charset=") {
        let name = declared[at + 8..].split(';').next().unwrap_or("").trim().trim_matches(|c| c == '"' || c == '\'');
        if name != "utf-8" && name != "utf8" {
            return None;
        }
    }
    let bytes = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    let first = bytes.iter().find(|b| !b.is_ascii_whitespace());
    if first == Some(&b'<') || bytes.starts_with(b"%PDF") {
        return None;
    }
    let text = std::str::from_utf8(bytes).ok()?.replace("\r\n", "\n").replace('\r', "\n");
    let lines: Vec<String> =
        text.split('\n').flat_map(|line| wrap_line(line.trim_end_matches([' ', '\t']), width)).collect();
    let out = lines.join("\n");
    if out.trim().is_empty() {
        None
    } else {
        Some(out)
    }
}

/// A kept document, prepared as plain text for `width`.
pub fn load_plain(dir: &Path, id: &str, width: usize) -> Result<String, String> {
    if !valid_id(id) {
        return Err(format!("{id} is not a document id"));
    }
    let library = dir.join("library");
    let stored: Stored = std::fs::read(library.join(format!("{id}.json")))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .ok_or_else(|| format!("document {id} is not on the server"))?;
    let bytes =
        std::fs::read(library.join(format!("{id}.bin"))).map_err(|_| format!("document {id} is not on the server"))?;
    plain_text(&bytes, &stored.content_type, width).ok_or_else(|| format!("document {id} is not plain text"))
}

fn library_dir(state: &AppState) -> Option<PathBuf> {
    state.data_dir.as_ref().map(|d| d.join("library"))
}

fn fail(status: StatusCode, message: impl Into<String>) -> Response {
    (status, Json(serde_json::json!({ "error": message.into() }))).into_response()
}

fn id_for(url: &str) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in url.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

fn valid_id(id: &str) -> bool {
    id.len() == 16 && id.bytes().all(|b| b.is_ascii_hexdigit())
}

/// An address the server must not be pointed at: its own machine and the
/// private network around it.
fn is_private(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            v4.is_private()
                || v4.is_loopback()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_broadcast()
                || v4.octets()[0] == 100 && (v4.octets()[1] & 0xc0) == 64
        }
        IpAddr::V6(v6) => {
            v6.is_loopback()
                || v6.is_unspecified()
                || (v6.segments()[0] & 0xfe00) == 0xfc00
                || (v6.segments()[0] & 0xffc0) == 0xfe80
                || v6.to_ipv4_mapped().map(|v4| is_private(IpAddr::V4(v4))).unwrap_or(false)
        }
    }
}

/// `Ok` when the URL is http(s) and every address its host resolves to is public.
async fn check_target(url: &reqwest::Url) -> Result<(), String> {
    if url.scheme() != "http" && url.scheme() != "https" {
        return Err("only http and https addresses can be downloaded".to_string());
    }
    let host = url.host_str().ok_or("the address has no host")?;
    let port = url.port_or_known_default().unwrap_or(443);
    let addresses =
        tokio::net::lookup_host((host, port)).await.map_err(|e| format!("could not resolve {host}: {e}"))?;
    let mut any = false;
    for address in addresses {
        any = true;
        if is_private(address.ip()) {
            return Err("that address is on a private network".to_string());
        }
    }
    if any {
        Ok(())
    } else {
        Err(format!("could not resolve {host}"))
    }
}

/// A failed download: the status to answer with and what to tell the page.
type Failure = (StatusCode, String);

/// Download `address`, refusing private targets at every redirect hop.
/// Returns the bytes and the content type the site declared. `timeout_seconds`
/// is the page's choice, bounded by `effective_timeout`.
async fn download(address: &str, timeout_seconds: u64) -> Result<(Vec<u8>, String), Failure> {
    let url =
        reqwest::Url::parse(address).map_err(|e| (StatusCode::BAD_REQUEST, format!("not a valid address: {e}")))?;
    check_target(&url).await.map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    let client = reqwest::Client::builder()
        .timeout(effective_timeout(timeout_seconds))
        // A redirect could point at a private address, so each hop is checked.
        .redirect(reqwest::redirect::Policy::none())
        .user_agent("scriptonait-server")
        .build()
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let mut target = url;
    let mut response = None;
    for _ in 0..5 {
        let reply = client.get(target.clone()).send().await.map_err(download_error)?;
        if reply.status().is_redirection() {
            let next = reply
                .headers()
                .get(header::LOCATION)
                .and_then(|v| v.to_str().ok())
                .ok_or((StatusCode::BAD_GATEWAY, "redirect without a location".to_string()))?;
            target = target.join(next).map_err(|e| (StatusCode::BAD_GATEWAY, format!("bad redirect: {e}")))?;
            check_target(&target).await.map_err(|e| (StatusCode::BAD_REQUEST, e))?;
            continue;
        }
        response = Some(reply);
        break;
    }
    let mut reply = response.ok_or((StatusCode::BAD_GATEWAY, "too many redirects".to_string()))?;
    if !reply.status().is_success() {
        return Err((StatusCode::BAD_GATEWAY, format!("HTTP {}", reply.status().as_u16())));
    }
    let content_type = reply
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/octet-stream")
        .to_string();
    let mut bytes: Vec<u8> = Vec::new();
    while let Some(chunk) = reply.chunk().await.map_err(download_error)? {
        if bytes.len() + chunk.len() > MAX_BYTES {
            return Err((StatusCode::PAYLOAD_TOO_LARGE, "the document is larger than 64 MB".to_string()));
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok((bytes, content_type))
}

/// The longest a download may take, whatever the page asks for.
const MAX_DOWNLOAD_SECONDS: u64 = 600;

/// The page's timeout, never longer than `MAX_DOWNLOAD_SECONDS`. The page
/// uses 0 for "no timeout"; the server reads that as its maximum.
fn effective_timeout(requested: u64) -> std::time::Duration {
    let seconds = if requested == 0 || requested > MAX_DOWNLOAD_SECONDS { MAX_DOWNLOAD_SECONDS } else { requested };
    std::time::Duration::from_secs(seconds)
}

/// The text of a timed-out answer. The page lists a row with this detail
/// as timed out (`TIMED_OUT` in frontend/ingest.js): keep the two equal.
const TIMED_OUT: &str = "timed out";

/// A timeout is told apart from any other failure, so the page can list it as one.
fn download_error(error: reqwest::Error) -> Failure {
    if error.is_timeout() {
        (StatusCode::GATEWAY_TIMEOUT, TIMED_OUT.to_string())
    } else {
        (StatusCode::BAD_GATEWAY, format!("download failed: {error}"))
    }
}

/// Write the document to the volume under the id its address gives.
fn keep_document(dir: &Path, address: &str, bytes: &[u8], content_type: &str, plain: bool) -> Result<(), String> {
    let stored = Stored {
        id: id_for(address),
        url: address.to_string(),
        bytes: bytes.len(),
        content_type: content_type.to_string(),
        plain,
    };
    write_document(dir, &stored, bytes)
}

pub async fn fetch(State(state): State<AppState>, Json(request): Json<FetchRequest>) -> Response {
    let dir = library_dir(&state);
    if request.keep && dir.is_none() {
        return fail(StatusCode::BAD_REQUEST, "this server has no volume to keep documents on");
    }
    let (bytes, content_type) = match download(&request.url, request.timeout_seconds).await {
        Ok(got) => got,
        Err((status, message)) => return fail(status, message),
    };
    if request.keep {
        if let Some(dir) = &dir {
            let plain = plain_text(&bytes, &content_type, 0).is_some();
            if let Err(e) = keep_document(dir, &request.url, &bytes, &content_type, plain) {
                return fail(StatusCode::INTERNAL_SERVER_ERROR, e);
            }
        }
    }
    document_response(bytes, &content_type)
}

#[derive(Deserialize)]
pub struct ImportRequest {
    pub url: String,
    #[serde(default)]
    pub max_line_chars: usize,
    /// The page's download timeout in seconds; see `effective_timeout`.
    pub timeout_seconds: u64,
}

/// The whole pipeline for one document: download it, keep it on the volume
/// for every later run, and answer with its prepared plain text. Only plain
/// UTF-8 text is taken; anything else is refused with its type.
pub async fn import(State(state): State<AppState>, Json(request): Json<ImportRequest>) -> Response {
    let Some(dir) = library_dir(&state) else {
        return fail(StatusCode::BAD_REQUEST, "this server has no volume to keep documents on");
    };
    let (bytes, content_type) = match download(&request.url, request.timeout_seconds).await {
        Ok(got) => got,
        Err((status, message)) => return fail(status, message),
    };
    let Some(text) = plain_text(&bytes, &content_type, request.max_line_chars) else {
        let declared: String = content_type.split(';').next().unwrap_or("").trim().chars().take(60).collect();
        return fail(StatusCode::UNSUPPORTED_MEDIA_TYPE, format!("unsupported type ({declared})"));
    };
    if let Err(e) = keep_document(&dir, &request.url, &bytes, &content_type, true) {
        return fail(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    let mut response = Response::new(Body::from(text));
    response.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("text/plain; charset=utf-8"));
    response
}

fn document_response(bytes: Vec<u8>, content_type: &str) -> Response {
    let mut response = Response::new(Body::from(bytes));
    let value = HeaderValue::from_str(content_type).unwrap_or(HeaderValue::from_static("application/octet-stream"));
    response.headers_mut().insert(header::CONTENT_TYPE, value);
    response
}

fn write_document(dir: &Path, stored: &Stored, bytes: &[u8]) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("could not create {}: {e}", dir.display()))?;
    let body = dir.join(format!("{}.bin", stored.id));
    let tmp = body.with_extension("bin.tmp");
    std::fs::write(&tmp, bytes).map_err(|e| format!("could not write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, &body).map_err(|e| format!("could not move {}: {e}", body.display()))?;
    let meta = serde_json::to_vec(stored).map_err(|e| e.to_string())?;
    std::fs::write(dir.join(format!("{}.json", stored.id)), meta).map_err(|e| format!("could not write the index: {e}"))
}

pub async fn list(State(state): State<AppState>) -> Response {
    let Some(dir) = library_dir(&state) else { return Json(Vec::<Stored>::new()).into_response() };
    let mut documents: Vec<Stored> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().map(|e| e == "json").unwrap_or(false) {
                if let Some(stored) = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice::<Stored>(&b).ok())
                {
                    documents.push(stored);
                }
            }
        }
    }
    documents.sort_by(|a, b| a.url.cmp(&b.url));
    Json(documents).into_response()
}

pub async fn get_document(State(state): State<AppState>, UrlPath(id): UrlPath<String>) -> Response {
    let Some(dir) = library_dir(&state) else { return fail(StatusCode::NOT_FOUND, "no library") };
    if !valid_id(&id) {
        return fail(StatusCode::BAD_REQUEST, "not a document id");
    }
    let content_type = std::fs::read(dir.join(format!("{id}.json")))
        .ok()
        .and_then(|b| serde_json::from_slice::<Stored>(&b).ok())
        .map(|s| s.content_type)
        .unwrap_or_else(|| "application/octet-stream".to_string());
    match std::fs::read(dir.join(format!("{id}.bin"))) {
        Ok(bytes) => document_response(bytes, &content_type),
        Err(_) => fail(StatusCode::NOT_FOUND, "no such document"),
    }
}

pub async fn delete_document(State(state): State<AppState>, UrlPath(id): UrlPath<String>) -> Response {
    let Some(dir) = library_dir(&state) else { return StatusCode::NO_CONTENT.into_response() };
    if !valid_id(&id) {
        return fail(StatusCode::BAD_REQUEST, "not a document id");
    }
    let _ = std::fs::remove_file(dir.join(format!("{id}.bin")));
    let _ = std::fs::remove_file(dir.join(format!("{id}.json")));
    StatusCode::NO_CONTENT.into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_download_never_gets_more_than_the_servers_maximum() {
        let seconds = |requested| effective_timeout(requested).as_secs();
        assert_eq!(seconds(0), MAX_DOWNLOAD_SECONDS);
        assert_eq!(seconds(1), 1);
        assert_eq!(seconds(MAX_DOWNLOAD_SECONDS), MAX_DOWNLOAD_SECONDS);
        assert_eq!(seconds(MAX_DOWNLOAD_SECONDS + 1), MAX_DOWNLOAD_SECONDS);
        assert_eq!(seconds(u64::MAX), MAX_DOWNLOAD_SECONDS);
    }

    #[test]
    fn private_addresses_are_refused() {
        for ip in [
            "127.0.0.1",
            "10.1.2.3",
            "192.168.0.5",
            "172.16.9.9",
            "169.254.1.1",
            "100.64.0.1",
            "::1",
            "fd00::1",
            "fe80::1",
            "::ffff:10.0.0.1",
        ] {
            assert!(is_private(ip.parse().unwrap()), "{ip}");
        }
        for ip in ["8.8.8.8", "151.101.1.1", "2606:4700::1111"] {
            assert!(!is_private(ip.parse().unwrap()), "{ip}");
        }
    }

    #[test]
    fn a_kept_document_comes_back_prepared() {
        let dir = std::env::temp_dir().join(format!("scriptonait-library-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let address = "https://example.org/a.txt";
        let body = b"one two three four\r\nfive  \n";
        keep_document(&dir.join("library"), address, body, "text/plain; charset=utf-8", true).unwrap();
        let text = load_plain(&dir, &id_for(address), 10).unwrap();
        assert_eq!(text, "one two\nthree four\nfive\n");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ids_are_stable_hex() {
        let id = id_for("https://example.org/a.txt");
        assert!(valid_id(&id));
        assert_eq!(id, id_for("https://example.org/a.txt"));
        assert!(!valid_id("../etc/passwd"));
    }
}

#[cfg(test)]
mod parity {
    use super::plain_text;

    /// Expected outputs produced by the page's own `bytesToPlainText`
    /// (`frontend/ingest.js`) for the same bytes and line width.
    #[test]
    fn plain_text_matches_the_pages_preparation() {
        let cases: Vec<serde_json::Value> =
            serde_json::from_str(include_str!("../tests-data/plain-text-parity.json")).unwrap();
        assert!(!cases.is_empty());
        for case in cases {
            let text = case["text"].as_str().unwrap();
            let width = case["width"].as_u64().unwrap() as usize;
            let expected = case["expected"].as_str().unwrap();
            let got = plain_text(text.as_bytes(), "text/plain; charset=utf-8", width).unwrap();
            assert_eq!(got, expected, "width {width} for {text:?}");
        }
    }

    #[test]
    fn only_plain_utf8_text_is_taken() {
        assert!(plain_text(b"hello", "text/html", 0).is_none());
        assert!(plain_text(b"<html>x</html>", "text/plain", 0).is_none());
        assert!(plain_text(b"%PDF-1.4", "text/plain", 0).is_none());
        assert!(plain_text(b"hello", "text/plain; charset=iso-8859-1", 0).is_none());
        assert!(plain_text(b"   \n ", "text/plain", 0).is_none());
        assert!(plain_text(b"hello", "text/plain", 0).is_some());
    }
}
