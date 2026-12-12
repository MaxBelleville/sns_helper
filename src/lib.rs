#[cfg(feature = "bevy_gpu")]
pub mod bevy_gpu;
pub mod env;
mod gpu;
mod math;
pub mod metrics;
mod noise;

#[cfg(feature = "simdnoise")]
mod simdnoise;

mod structs;
mod validation;

extern crate self as sns_helper;

pub trait IterableField<T> {
    fn iter(&self) -> std::vec::IntoIter<&T>;
    fn iter_mut(&mut self) -> std::vec::IntoIter<&mut T>;
    fn try_iter(&self) -> std::vec::IntoIter<Option<&T>>;
    fn try_iter_mut(&mut self) -> std::vec::IntoIter<Option<&mut T>>;
}

pub mod prelude {
    // Curated: every name below is deliberate public surface. Prefer
    // extending this list explicitly over new glob re-exports (the one
    // exception is `structs`, a passthrough of bevy_math's prelude).
    pub use crate::IterableField;
    #[cfg(feature = "bevy_gpu")]
    pub use crate::bevy_gpu::{
        AsyncReadback, BevyGpuDevice, CachedBindGroup, CachedBinding, EmptyBindGroup,
        GpuPoolLimits, attachments, bindings, clear_color, clear_depth, color_target,
        depth_stencil, load_color, load_depth, pipeline, readback, triangles,
    };
    pub use crate::env::{
        env_bool, env_bool_default_true, env_flag_eq_1, env_parse, env_parse_opt, env_vec3,
    };
    pub use crate::gpu::{
        Allocation, BatchUploadBuilder, GpuBuffer, GpuBufferHandle, GpuBufferUsage, GpuCompletion,
        GpuDevice, GpuError, GpuRange, GrowableGpuBuffer, GrowthPolicy, InFlightTracker,
        RangeAllocator, UploadRange, aligned_growth_capacity, coalesce_upload_ranges,
        diff_u32_ranges,
    };
    pub use crate::math::{
        align_up, bilerp, box_dim, box_sdf, chebyshev_ivec2, chebyshev_ivec3,
        chebyshev_ring_coords, checked_box_dim_ivec3, checked_grid_index, checked_local_ivec3,
        clamp_to_pos, dequantize_u8_signed, dir_from_angle, div_floor, div_floor_vec3, flip_y,
        flip_y_vec, gcd, hash_id, hash_id_vec2, hash_str, hash_str_vec2, hash_vec2, hash2,
        index_to_voxel, iter_set_bits, lerp, mix_u64_collection, mix_u64_entry, mix64, mod_floor,
        mod_floor_vec3, morton_split, morton3, next_pow2, oob, oob_range, orthographic_zero_to_one,
        past_roof, percentile, popcount_below, quantize_u8_signed, safe_up, smooth_max, smooth_min,
        smoothstep, sphere_sdf, trilerp, voxel_to_index,
    };
    pub use crate::metrics::{AtomicDurationWindow, DurationSnapshot};
    pub use crate::noise::{
        Cell2D, Cell3D, Fbm2D, Fbm3D, Gradient2D, Gradient3D, Noise2d, Noise3d, NoiseKind2d,
        NoiseKind3d, NoiseSampler, NoiseSettings, Ridge2D, Ridge3D, SampledNoise2d, SampledNoise3d,
        Turbulence2D, Turbulence3D, TwoCell2D, TwoCell3D,
    };
    #[cfg(feature = "simdnoise")]
    pub use crate::simdnoise::SimdNoiseBackend;
    pub use crate::structs::*;
    pub use crate::validation::{
        check_btree, check_f32_opt, check_f32_values, check_vec, check_vec_msg, check_vec_opt,
    };
    pub use macros::{FieldMath, FieldValidate, IterableFields};
}
