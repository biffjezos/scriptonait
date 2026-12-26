//! Bearer-token check, applied to every route except `/health` (a
//! reachability/GPU-info probe has to work before the caller even knows
//! whether it has the right token — that's what "Test Connection" is
//! for). The token rules and the comparison are hmmly-security's.

use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::{header, StatusCode};
use axum::middleware::Next;
use axum::response::Response;
use hmmly_auth_core::{bearer, StaticToken, MIN_STATIC_TOKEN_CHARS};

use crate::state::AppState;

/// Token values written in this repository or its history that are long enough
/// to pass the length check. There are none; anyone could use one.
const PUBLISHED_TOKENS: [&str; 0] = [];

/// The server's token. There is no server without one.
pub fn server_token(value: Option<String>) -> Result<Arc<StaticToken>, String> {
    StaticToken::new(value, &PUBLISHED_TOKENS).map(Arc::new).map_err(|_| {
        format!(
            "set LLM_SERVER_TOKEN (or --token) to a secret of your own: at least {MIN_STATIC_TOKEN_CHARS} \
             characters, no spaces (openssl rand -hex 32 makes one)"
        )
    })
}

/// Whether an `Authorization` header value carries the token, as a Bearer token.
fn admits(token: &StaticToken, header_value: &str) -> bool {
    let presented = bearer(header_value);
    presented != header_value.trim() && token.matches(presented)
}

pub async fn require_token(State(state): State<AppState>, req: Request, next: Next) -> Result<Response, StatusCode> {
    let header = req.headers().get(header::AUTHORIZATION).and_then(|value| value.to_str().ok());
    if header.is_some_and(|value| admits(&state.token, value)) {
        Ok(next.run(req).await)
    } else {
        Err(StatusCode::UNAUTHORIZED)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Made at run time, so no accepted token is written in the repository.
    fn test_token() -> String {
        let nanos = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        format!("{nanos:032x}")
    }

    #[test]
    fn refuses_a_missing_short_or_spaced_token() {
        let token = test_token();
        assert!(server_token(None).is_err());
        assert!(server_token(Some(token[1..].to_string())).is_err());
        assert!(server_token(Some(format!("{token} x"))).is_err());
        assert!(server_token(Some(token)).is_ok());
    }

    #[test]
    fn admits_only_the_token_sent_as_a_bearer_token() {
        let token = test_token();
        let server = server_token(Some(token.clone())).unwrap();
        assert!(admits(&server, &format!("Bearer {token}")));
        assert!(!admits(&server, &token));
        assert!(!admits(&server, &format!("Basic {token}")));
        assert!(!admits(&server, &format!("Bearer {token}0")));
        assert!(!admits(&server, "Bearer "));
    }
}
