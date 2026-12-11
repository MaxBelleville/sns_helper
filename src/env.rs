//! Small, panic-free helpers for reading environment overrides.
//!
//! These helpers only parse values; callers keep their own variable names and
//! domain-specific defaults.

use crate::structs::Vec3;
use std::str::FromStr;

/// True only when the variable is exactly `1`.
pub fn env_flag_eq_1(name: &str) -> bool {
    std::env::var(name).as_deref() == Ok("1")
}

/// True unless the variable is exactly `0` (including when it is absent).
pub fn env_bool_default_true(name: &str) -> bool {
    std::env::var(name).as_deref() != Ok("0")
}

/// Parses a boolean-like value, falling back to `default` when absent or
/// unrecognized. Accepts `1/0`, `true/false`, `yes/no`, and `on/off` (ignoring
/// ASCII case and surrounding whitespace).
pub fn env_bool(name: &str, default: bool) -> bool {
    std::env::var(name)
        .ok()
        .and_then(|value| parse_bool_value(&value))
        .unwrap_or(default)
}

fn parse_bool_value(value: &str) -> Option<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// Parses a value, returning `default` when absent or invalid.
pub fn env_parse<T: FromStr>(name: &str, default: T) -> T {
    env_parse_opt(name).unwrap_or(default)
}

/// Parses a value, returning `None` when absent or invalid.
pub fn env_parse_opt<T: FromStr>(name: &str) -> Option<T> {
    std::env::var(name).ok()?.parse::<T>().ok()
}

/// Parses a comma-separated `x,y,z` override. Every component must be a finite
/// `f32`; trailing commas and extra components are rejected.
pub fn env_vec3(name: &str) -> Option<Vec3> {
    parse_vec3_value(&std::env::var(name).ok()?)
}

fn parse_vec3_value(value: &str) -> Option<Vec3> {
    let mut components = value.split(',');
    let x = components.next()?.trim().parse::<f32>().ok()?;
    let y = components.next()?.trim().parse::<f32>().ok()?;
    let z = components.next()?.trim().parse::<f32>().ok()?;
    if components.next().is_some() || !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return None;
    }
    Some(Vec3::new(x, y, z))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_bool_value_accepts_common_spellings() {
        assert_eq!(parse_bool_value("1"), Some(true));
        assert_eq!(parse_bool_value(" FALSE "), Some(false));
        assert_eq!(parse_bool_value("yes"), Some(true));
        assert_eq!(parse_bool_value("maybe"), None);
    }

    #[test]
    fn parse_vec3_value_requires_exactly_three_finite_components() {
        let vector = parse_vec3_value(" 1, 2,3 ").unwrap();
        assert_eq!((vector.x, vector.y, vector.z), (1.0, 2.0, 3.0));
        assert!(parse_vec3_value("1,2").is_none());
        assert!(parse_vec3_value("1,2,3,4").is_none());
        assert!(parse_vec3_value("1,NaN,3").is_none());
    }

    #[test]
    fn missing_variables_return_defaults() {
        assert!(env_parse::<i32>("SNS_HELPER_MISSING_TEST_VAR", 7) == 7);
        assert!(env_bool("SNS_HELPER_MISSING_TEST_VAR", true));
        assert!(env_vec3("SNS_HELPER_MISSING_TEST_VAR").is_none());
    }
}
