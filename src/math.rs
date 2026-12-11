use super::structs::{IVec2, IVec3, UVec3, Vec2, Vec3};
#[cfg(feature = "bevy")]
use super::structs::{Mat4, Vec4};

#[inline]
pub fn div_floor(a: i32, b: i32) -> i32 {
    let d = a / b;
    let r = a % b;
    if (r != 0) && ((r < 0) != (b < 0)) {
        d - 1
    } else {
        d
    }
}

#[inline]
pub fn div_floor_vec3(a: IVec3, b: i32) -> IVec3 {
    IVec3::new(div_floor(a.x, b), div_floor(a.y, b), div_floor(a.z, b))
}

#[inline]
pub fn voxel_to_index(voxel: UVec3, dimensions: UVec3) -> u32 {
    assert!(dimensions.x > 0 && dimensions.y > 0 && dimensions.z > 0);

    let x = voxel.x % dimensions.x;
    let y = voxel.y % dimensions.y;
    let z = voxel.z % dimensions.z;

    x + dimensions.x * y + dimensions.x * dimensions.y * z
}

#[inline]
pub fn index_to_voxel(index: u32, dimensions: UVec3) -> UVec3 {
    assert!(dimensions.x > 0 && dimensions.y > 0 && dimensions.z > 0);

    let plane = dimensions.x * dimensions.y;
    UVec3::new(
        index % dimensions.x,
        (index / dimensions.x) % dimensions.y,
        index / plane,
    )
}

pub fn flip_y_vec(vec: UVec3, scale: u32) -> UVec3 {
    UVec3::new(vec.x, flip_y(vec.y, scale), vec.z)
}

#[inline]
pub fn flip_y(y: u32, height: u32) -> u32 {
    assert!(height > 0 && y < height);
    height - 1 - y
}

#[inline]
pub fn box_dim(min: UVec3, max: UVec3) -> UVec3 {
    UVec3::new(max.x - min.x + 1, max.y - min.y + 1, max.z - min.z + 1)
}

#[inline]
pub fn oob(point: IVec3, dimensions: IVec3) -> bool {
    point.x < 0
        || point.y < 0
        || point.z < 0
        || point.x >= dimensions.x
        || point.y >= dimensions.y
        || point.z >= dimensions.z
}

#[inline]
pub fn oob_range(min: IVec3, max: IVec3, dimensions: IVec3) -> bool {
    max.x < 0
        || max.y < 0
        || max.z < 0
        || min.x >= dimensions.x
        || min.y >= dimensions.y
        || min.z >= dimensions.z
}

#[inline]
pub fn past_roof(point: IVec3, dimensions: IVec3) -> bool {
    // True only when a coordinate is strictly beyond the last valid index.
    point.x >= dimensions.x || point.y >= dimensions.y || point.z >= dimensions.z
}

#[inline]
pub fn clamp_to_pos(point: IVec3, dimensions: IVec3) -> UVec3 {
    assert!(dimensions.x > 0 && dimensions.y > 0 && dimensions.z > 0);

    UVec3::new(
        point.x.clamp(0, dimensions.x - 1) as u32,
        point.y.clamp(0, dimensions.y - 1) as u32,
        point.z.clamp(0, dimensions.z - 1) as u32,
    )
}

/// Floored modulo: the result has the same sign as `b`.
pub fn mod_floor(a: i32, b: i32) -> i32 {
    ((a % b) + b) % b
}

#[inline]
pub fn mod_floor_vec3(a: IVec3, b: i32) -> IVec3 {
    IVec3::new(mod_floor(a.x, b), mod_floor(a.y, b), mod_floor(a.z, b))
}

#[inline]
pub fn hash_str(s: &str, seed: i32) -> u32 {
    let mut h = seed as u32;
    for &byte in s.as_bytes() {
        h ^= byte as u32;
        h = h.wrapping_mul(0x9E3779B9);
    }

    h = h.wrapping_mul(0xC2B2AE35);
    h
}

#[inline]
pub fn hash_id(id: u32, seed: i32) -> u32 {
    let mut h = seed as u32;

    for &byte in id.to_be_bytes().iter() {
        h ^= byte as u32;
        h = h.wrapping_mul(0x9E3779B9);
    }

    h = h.wrapping_mul(0xC2B2AE35);
    h
}

#[inline]
pub fn hash_str_vec2(s: &str, seed: i32) -> Vec2 {
    let h = hash_str(s, seed);
    Vec2::new(
        (h & 0xFFFF) as f32 / 65535.0,
        ((h >> 16) & 0xFFFF) as f32 / 65535.0,
    )
}

#[inline]
pub fn hash_id_vec2(id: u32, seed: i32) -> Vec2 {
    let h = hash_id(id, seed);
    Vec2::new(
        (h & 0xFFFF) as f32 / 65535.0,
        ((h >> 16) & 0xFFFF) as f32 / 65535.0,
    )
}

#[inline]
pub fn hash2(coord: IVec2, seed: i32) -> u32 {
    let mut h = seed as u32;
    h ^= coord.x as u32 * 0x9E3779B9;
    h ^= coord.y as u32 * 0x85EBCA6B;
    h = h.wrapping_mul(0xC2B2AE35);
    h
}

#[inline]
pub fn hash_vec2(coord: IVec2, seed: i32) -> Vec2 {
    let h = hash2(coord, seed);
    Vec2::new(
        (h & 0xFFFF) as f32 / 65535.0,
        ((h >> 16) & 0xFFFF) as f32 / 65535.0,
    )
}
#[inline]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + t * (b - a)
}

#[inline]
pub fn smoothstep(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}
#[inline]
pub fn dir_from_angle(angle: f32) -> Vec3 {
    Vec3::new(angle.cos(), angle.sin(), 0.0)
}

#[inline]
pub fn morton_split(mut x: u32) -> u32 {
    x &= 0x000003ff;
    x = (x | (x << 16)) & 0xff0000ff;
    x = (x | (x << 8)) & 0x0300f00f;
    x = (x | (x << 4)) & 0x030c30c3;
    x = (x | (x << 2)) & 0x09249249;
    x
}
#[inline]
pub fn morton3(x: u32, y: u32, z: u32) -> u32 {
    morton_split(x) | (morton_split(y) << 1) | (morton_split(z) << 2)
}
#[inline]
pub fn next_pow2(x: usize) -> usize {
    x.next_power_of_two()
}

/// Inclusive dimension of a signed AABB.
pub fn checked_box_dim_ivec3(min: IVec3, max: IVec3) -> Option<UVec3> {
    fn component(min: i32, max: i32) -> Option<u32> {
        if max < min {
            return None;
        }
        let span = i64::from(max).checked_sub(i64::from(min))?.checked_add(1)?;
        u32::try_from(span).ok()
    }
    Some(UVec3::new(
        component(min.x, max.x)?,
        component(min.y, max.y)?,
        component(min.z, max.z)?,
    ))
}

/// Non-negative offset of `point` from `origin`.
pub fn checked_local_ivec3(origin: IVec3, point: IVec3) -> Option<UVec3> {
    fn component(origin: i32, point: i32) -> Option<u32> {
        let offset = i64::from(point).checked_sub(i64::from(origin))?;
        u32::try_from(offset).ok()
    }
    Some(UVec3::new(
        component(origin.x, point.x)?,
        component(origin.y, point.y)?,
        component(origin.z, point.z)?,
    ))
}

/// Linear index of `local` in a `dims`-sized z-major grid.
pub fn checked_grid_index(local: UVec3, dims: UVec3) -> Option<u32> {
    if dims.x == 0
        || dims.y == 0
        || dims.z == 0
        || local.x >= dims.x
        || local.y >= dims.y
        || local.z >= dims.z
    {
        return None;
    }
    let x = u64::from(local.x);
    let y = u64::from(local.y);
    let z = u64::from(local.z);
    let dx = u64::from(dims.x);
    let dy = u64::from(dims.y);
    let plane = dx.checked_mul(dy)?;
    let index = x
        .checked_add(dx.checked_mul(y)?)?
        .checked_add(plane.checked_mul(z)?)?;
    u32::try_from(index).ok()
}

/// Greatest common divisor, floored at 1 so the result is always a valid divisor
pub fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    a.max(1)
}

/// Rounds `value` up to a multiple of `align`. An `align` of 0 or 1 is treated as 1;
pub fn align_up(value: usize, align: usize) -> usize {
    if align <= 1 {
        return value;
    }
    let remainder = value % align;
    if remainder == 0 {
        value
    } else {
        value.saturating_add(align - remainder)
    }
}

/// Number of set bits strictly below `bit`. Bits at or beyond 64 are all included in `mask`.
pub fn popcount_below(mask: u64, bit: u32) -> u32 {
    if bit >= 64 {
        return mask.count_ones();
    }
    (mask & (1u64 << bit).wrapping_sub(1)).count_ones()
}

/// Iterates set-bit positions across a slice of `u64` words, least-significant bit first within each word.
pub fn iter_set_bits(bits: &[u64]) -> impl Iterator<Item = usize> + '_ {
    bits.iter().enumerate().flat_map(|(word_index, &word)| {
        let mut remaining = word;
        std::iter::from_fn(move || {
            if remaining == 0 {
                return None;
            }
            let bit = remaining.trailing_zeros() as usize;
            remaining &= remaining - 1;
            Some(word_index * 64 + bit)
        })
    })
}

/// Bilinear interpolation. `c00`/`c10` are the x ends at y = 0 and `c01`/`c11` are the x ends at y = 1.
pub fn bilerp(c00: f32, c10: f32, c01: f32, c11: f32, tx: f32, ty: f32) -> f32 {
    lerp(lerp(c00, c10, tx), lerp(c01, c11, tx), ty)
}

/// Trilinear interpolation. Corner order is x-major within each y row:
/// `[000, 100, 010, 110, 001, 101, 011, 111]`.
pub fn trilerp(c: [f32; 8], t: Vec3) -> f32 {
    let x00 = lerp(c[0], c[1], t.x);
    let x10 = lerp(c[2], c[3], t.x);
    let x01 = lerp(c[4], c[5], t.x);
    let x11 = lerp(c[6], c[7], t.x);
    lerp(lerp(x00, x10, t.y), lerp(x01, x11, t.y), t.z)
}

/// Polynomial smooth minimum. `k <= 0` degrades to `min(a, b)`.
pub fn smooth_min(a: f32, b: f32, k: f32) -> f32 {
    if k <= 0.0 {
        return a.min(b);
    }
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    lerp(b, a, h) - k * h * (1.0 - h)
}

/// Polynomial smooth maximum, the negation of [`smooth_min`] on negated inputs.
pub fn smooth_max(a: f32, b: f32, k: f32) -> f32 {
    -smooth_min(-a, -b, k)
}

/// Signed distance to a sphere at the origin; negative inside.
pub fn sphere_sdf(p: Vec3, radius: f32) -> f32 {
    (p.x * p.x + p.y * p.y + p.z * p.z).sqrt() - radius
}

/// Signed distance to an axis-aligned box; negative inside.
pub fn box_sdf(p: Vec3, min: Vec3, max: Vec3) -> f32 {
    let half_x = (max.x - min.x) * 0.5;
    let half_y = (max.y - min.y) * 0.5;
    let half_z = (max.z - min.z) * 0.5;
    let qx = (p.x - (max.x + min.x) * 0.5).abs() - half_x;
    let qy = (p.y - (max.y + min.y) * 0.5).abs() - half_y;
    let qz = (p.z - (max.z + min.z) * 0.5).abs() - half_z;
    let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2) + qz.max(0.0).powi(2)).sqrt();
    outside + qx.max(qy.max(qz)).min(0.0)
}

/// Chebyshev distance in the x/z plane.
pub fn chebyshev_ivec2(a: IVec2, b: IVec2) -> i32 {
    (a.x - b.x).abs().max((a.y - b.y).abs())
}

/// Chebyshev distance in three dimensions.
pub fn chebyshev_ivec3(a: IVec3, b: IVec3) -> i32 {
    (a.x - b.x)
        .abs()
        .max((a.y - b.y).abs())
        .max((a.z - b.z).abs())
}

/// Coordinates on square rings whose Chebyshev distance from `center` is in `inner..=outer`.
pub fn chebyshev_ring_coords(center: IVec2, inner: i32, outer: i32) -> impl Iterator<Item = IVec2> {
    let inner = inner.max(0);
    let extent = outer.max(0);
    (outer >= inner)
        .then(|| {
            (-extent..=extent).flat_map(move |dz| {
                (-extent..=extent).filter_map(move |dx| {
                    let distance = dz.abs().max(dx.abs());
                    (distance >= inner && distance <= outer)
                        .then(|| IVec2::new(center.x.wrapping_add(dx), center.y.wrapping_add(dz)))
                })
            })
        })
        .into_iter()
        .flatten()
}

/// SplitMix64 finalizer, useful for turning a hashed value into a well-mixed `u64`.
pub fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// Folds one entry into a fingerprint using the same XOR-plus-rotate-left-23 step as the brickhub allocation fingerprint.
pub fn mix_u64_entry(hash: u64, entry: u64) -> u64 {
    (hash ^ entry).wrapping_add(entry.rotate_left(23))
}

/// Order-independent 64-bit collection fingerprint: the sum of avalanched entry hashes.
pub fn mix_u64_collection(seed: u64, entries: impl IntoIterator<Item = u64>) -> u64 {
    entries
        .into_iter()
        .fold(seed, |hash, entry| hash.wrapping_add(mix64(entry)))
}

/// Maps a signed value in `[-scale, scale]` to `u8`, with zero at code 128.
pub fn quantize_u8_signed(value: f32, scale: f32) -> u8 {
    if !scale.is_finite() || scale <= 0.0 {
        return 128;
    }
    let step = scale / 128.0;
    let code = (value / step).round().clamp(-128.0, 127.0) as i32;
    (code + 128) as u8
}

/// Inverse of [`quantize_u8_signed`]. Non-finite or non-positive scales yield 0.
pub fn dequantize_u8_signed(code: u8, scale: f32) -> f32 {
    if !scale.is_finite() || scale <= 0.0 {
        return 0.0;
    }
    (i16::from(code) - 128) as f32 * (scale / 128.0)
}

/// Linearly interpolated percentile of an already-sorted slice, with `p` in `[0, 1]`.

pub fn percentile(sorted: &[f32], p: f32) -> Option<f32> {
    if sorted.is_empty() || !p.is_finite() {
        return None;
    }
    let rank = p.clamp(0.0, 1.0) * (sorted.len() - 1) as f32;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    if lo == hi {
        Some(sorted[lo])
    } else {
        Some(lerp(sorted[lo], sorted[hi], rank - lo as f32))
    }
}

/// Up vector for a light direction: `Z` when the direction is near vertical, otherwise `Y`.
pub fn safe_up(dir: Vec3) -> Vec3 {
    if dir.y.abs() > 0.99 {
        Vec3::new(0.0, 0.0, 1.0)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    }
}

/// Right-handed orthographic projection mapping depth to `[0, 1]`
#[cfg(feature = "bevy")]
pub fn orthographic_zero_to_one(extent: f32, near: f32, far: f32) -> Mat4 {
    Mat4::from_cols(
        Vec4::new(1.0 / extent, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 1.0 / extent, 0.0, 0.0),
        Vec4::new(0.0, 0.0, -1.0 / (far - near), 0.0),
        Vec4::new(0.0, 0.0, -near / (far - near), 1.0),
    )
}
