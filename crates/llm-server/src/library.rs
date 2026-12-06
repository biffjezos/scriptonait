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
}

#[derive(Serialize, Deserialize)]
pub struct Stored {
    pub id: String,
    pub url: String,
    pub bytes: usize,
    pub content_type: String,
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
            v4.is_private() || v4.is_loopback() || v4.is_link_local() || v4.is_unspecified() || v4.is_broadcast()
                || v4.octets()[0] == 100 && (v4.octets()[1] & 0xc0) == 64
        }
        IpAddr::V6(v6) => {
            v6.is_loopback() || v6.is_unspecified() || (v6.segments()[0] & 0xfe00) == 0xfc00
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
    let addresses = tokio::net::lookup_host((host, port)).await.map_err(|e| format!("could not resolve {host}: {e}"))?;
    let mut any = false;
    for address in addresses {
        any = true;
        if is_private(address.ip()) {
            return Err("that address is on a private network".to_string());
        }
    }
    if any { Ok(()) } else { Err(format!("could not resolve {host}")) }
}

pub async fn fetch(State(state): State<AppState>, Json(request): Json<FetchRequest>) -> Response {
    let url = match reqwest::Url::parse(&request.url) {
        Ok(url) => url,
        Err(e) => return fail(StatusCode::BAD_REQUEST, format!("not a valid address: {e}")),
    };
    let dir = library_dir(&state);
    if request.keep && dir.is_none() {
        return fail(StatusCode::BAD_REQUEST, "this server has no volume to keep documents on");
    }
    if let Err(e) = check_target(&url).await {
        return fail(StatusCode::BAD_REQUEST, e);
    }
    let client = match reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(120))
        // A redirect could point at a private address, so each hop is checked.
        .redirect(reqwest::redirect::Policy::none())
        .user_agent("scriptonait-server")
        .build()
    {
        Ok(client) => client,
        Err(e) => return fail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let mut target = url;
    let mut response = None;
    for _ in 0..5 {
        let reply = match client.get(target.clone()).send().await {
            Ok(reply) => reply,
            Err(e) => return fail(StatusCode::BAD_GATEWAY, format!("download failed: {e}")),
        };
        if reply.status().is_redirection() {
            let Some(next) = reply.headers().get(header::LOCATION).and_then(|v| v.to_str().ok()) else {
                return fail(StatusCode::BAD_GATEWAY, "redirect without a location");
            };
            target = match target.join(next) {
                Ok(next) => next,
                Err(e) => return fail(StatusCode::BAD_GATEWAY, format!("bad redirect: {e}")),
            };
            if let Err(e) = check_target(&target).await {
                return fail(StatusCode::BAD_REQUEST, e);
            }
            continue;
        }
        response = Some(reply);
        break;
    }
    let Some(mut reply) = response else { return fail(StatusCode::BAD_GATEWAY, "too many redirects") };
    if !reply.status().is_success() {
        return fail(StatusCode::BAD_GATEWAY, format!("HTTP {}", reply.status().as_u16()));
    }
    let content_type = reply
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/octet-stream")
        .to_string();
    let mut bytes: Vec<u8> = Vec::new();
    loop {
        match reply.chunk().await {
            Ok(Some(chunk)) => {
                if bytes.len() + chunk.len() > MAX_BYTES {
                    return fail(StatusCode::PAYLOAD_TOO_LARGE, "the document is larger than 64 MB");
                }
                bytes.extend_from_slice(&chunk);
            }
            Ok(None) => break,
            Err(e) => return fail(StatusCode::BAD_GATEWAY, format!("download failed: {e}")),
        }
    }
    if request.keep {
        if let Some(dir) = &dir {
            let stored = Stored { id: id_for(&request.url), url: request.url.clone(), bytes: bytes.len(), content_type: content_type.clone() };
            if let Err(e) = write_document(dir, &stored, &bytes) {
                return fail(StatusCode::INTERNAL_SERVER_ERROR, e);
            }
        }
    }
    document_response(bytes, &content_type)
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
                if let Some(stored) = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice::<Stored>(&b).ok()) {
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
    fn private_addresses_are_refused() {
        for ip in ["127.0.0.1", "10.1.2.3", "192.168.0.5", "172.16.9.9", "169.254.1.1", "100.64.0.1", "::1", "fd00::1", "fe80::1", "::ffff:10.0.0.1"] {
            assert!(is_private(ip.parse().unwrap()), "{ip}");
        }
        for ip in ["8.8.8.8", "151.101.1.1", "2606:4700::1111"] {
            assert!(!is_private(ip.parse().unwrap()), "{ip}");
        }
    }

    #[test]
    fn ids_are_stable_hex() {
        let id = id_for("https://example.org/a.txt");
        assert!(valid_id(&id));
        assert_eq!(id, id_for("https://example.org/a.txt"));
        assert!(!valid_id("../etc/passwd"));
    }
}
