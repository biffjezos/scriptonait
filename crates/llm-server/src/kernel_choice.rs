//! Which kernel variant this server's card runs, kept on its volume.
//!
//! The Benchmark job writes it; starting the server reads it. One file, one
//! reader, one writer. A choice made for another class of card is ignored
//! rather than applied.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct Choice {
    class: String,
    variant: String,
}

fn path(dir: &Path) -> PathBuf {
    dir.join("kernel-variant.json")
}

/// The stored variant, if one was stored for a card of `class`.
pub fn load(dir: &Path, class: &str) -> Option<String> {
    let text = std::fs::read_to_string(path(dir)).ok()?;
    let choice: Choice = serde_json::from_str(&text).ok()?;
    (choice.class == class).then_some(choice.variant)
}

pub fn save(dir: &Path, class: &str, variant: &str) -> Result<(), String> {
    let text =
        serde_json::to_string(&Choice { class: class.into(), variant: variant.into() }).map_err(|e| e.to_string())?;
    let target = path(dir);
    let temp = target.with_extension("json.tmp");
    std::fs::write(&temp, text).map_err(|e| e.to_string())?;
    std::fs::rename(&temp, &target).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_choice_applies_only_to_its_own_class() {
        let dir = std::env::temp_dir().join(format!("kernel-choice-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(load(&dir, "pascal"), None, "nothing stored yet");
        save(&dir, "pascal", "tile_128x128_8x8_bk8").unwrap();
        assert_eq!(load(&dir, "pascal").as_deref(), Some("tile_128x128_8x8_bk8"));
        assert_eq!(load(&dir, "ampere"), None, "another class's card ignores it");
        std::fs::write(path(&dir), "not json").unwrap();
        assert_eq!(load(&dir, "pascal"), None, "a damaged file is no choice");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
