//! Lexical validation for portable checkpoint basenames.
//!
//! This conservative ASCII token policy accepts 1–128 bytes of letters, digits,
//! `_`, `-`, and `.`. Names must start with an alphanumeric or `_`/`-`, end
//! with an alphanumeric, and must not be a Windows device name. This check does
//! no filesystem I/O and cannot defend against symlinks or reparse points.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidCheckpointName;

/// Validate one portable checkpoint basename and return the unchanged token.
pub fn validate_checkpoint_name(name: &str) -> Result<&str, InvalidCheckpointName> {
    let bytes = name.as_bytes();
    if bytes.is_empty()
        || bytes.len() > 128
        || !matches!(bytes[0], b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-')
        || !bytes.last().is_some_and(u8::is_ascii_alphanumeric)
        || !bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(*b, b'_' | b'-' | b'.'))
    {
        return Err(InvalidCheckpointName);
    }
    let upper = name
        .split('.')
        .next()
        .unwrap_or_default()
        .to_ascii_uppercase();
    let reserved = matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || ["COM", "LPT"].iter().any(|prefix| {
            upper
                .strip_prefix(prefix)
                .is_some_and(|s| s.len() == 1 && matches!(s.as_bytes()[0], b'1'..=b'9'))
        });
    if reserved {
        return Err(InvalidCheckpointName);
    }
    Ok(name)
}

#[cfg(test)]
mod tests {
    use super::validate_checkpoint_name;

    #[test]
    fn accepts_portable_basename_tokens() {
        for name in ["checkpoint", "run_01", "tick-42", "a.b", "_save", "-save"] {
            assert_eq!(validate_checkpoint_name(name), Ok(name));
        }
    }

    #[test]
    fn rejects_empty_and_non_token_characters() {
        for name in [
            "",
            ".",
            "..",
            "has space",
            "semi;colon",
            "é",
            "a\0b",
            "a\nb",
        ] {
            assert!(validate_checkpoint_name(name).is_err(), "{name:?}");
        }
    }

    #[test]
    fn rejects_path_and_reparse_syntax() {
        for name in [
            "/rooted",
            "\\rooted",
            "../parent",
            "..\\parent",
            "C:\\save",
            "C:save",
            "\\\\server\\share",
            "a/b",
            "a\\b",
            "file:stream",
            "a*",
            "a?",
            "a<",
            "a>",
            "a|",
            "a\"b",
        ] {
            assert!(validate_checkpoint_name(name).is_err(), "{name:?}");
        }
    }

    #[test]
    fn rejects_windows_device_names_even_with_extensions() {
        for name in [
            "CON",
            "con.txt",
            "PRN.backup",
            "AUX",
            "NUL.json",
            "COM1",
            "com9.data",
            "LPT1",
            "lpt9.foo",
        ] {
            assert!(validate_checkpoint_name(name).is_err(), "{name:?}");
        }
        for name in ["COM0", "COM10", "CONSOLE", "NULx"] {
            assert!(validate_checkpoint_name(name).is_ok(), "{name:?}");
        }
    }

    #[test]
    fn rejects_trailing_periods_spaces_and_oversized_names() {
        for name in ["name.", "name ", "name..", "a".repeat(129).as_str()] {
            assert!(validate_checkpoint_name(name).is_err(), "{name:?}");
        }
        assert!(validate_checkpoint_name(&"a".repeat(128)).is_ok());
    }
}
