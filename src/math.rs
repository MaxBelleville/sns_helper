use super::structs::{IVec2, IVec3, UVec3, Vec2, Vec3};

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

fn mod_floor(a: i32, b: i32) -> i32 {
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
