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
    pub use crate::IterableField;
    #[cfg(feature = "bevy_gpu")]
    pub use crate::bevy_gpu::*;
    pub use crate::env::*;
    pub use crate::gpu::*;
    pub use crate::math::*;
    pub use crate::metrics::*;
    pub use crate::noise::*;
    #[cfg(feature = "simdnoise")]
    pub use crate::simdnoise::SimdNoiseBackend;
    pub use crate::structs::*;
    pub use crate::validation::*;
    pub use macros::*;
}
