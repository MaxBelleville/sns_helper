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
