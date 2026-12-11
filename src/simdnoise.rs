use crate::noise::*;
use simdnoise::{
    Cellular2Settings, CellularSettings, FbmSettings, GradientSettings, NoiseBuilder,
    RidgeSettings, TurbulenceSettings,
};

/// The built-in simdnoise implementation for the generic noise interface.
#[derive(Clone, Copy, Debug, Default)]
pub struct SimdNoiseBackend;

trait ConfigureSettings {
    fn configure(&mut self, settings: &NoiseSettings, seed: i32);
}

impl ConfigureSettings for CellularSettings {
    fn configure(&mut self, settings: &NoiseSettings, seed: i32) {
        self.with_seed(seed).with_freq(settings.frequency);
    }
}

impl ConfigureSettings for Cellular2Settings {
    fn configure(&mut self, settings: &NoiseSettings, seed: i32) {
        self.with_seed(seed).with_freq(settings.frequency);
    }
}

impl ConfigureSettings for FbmSettings {
    fn configure(&mut self, settings: &NoiseSettings, seed: i32) {
        self.with_seed(seed)
            .with_freq(settings.frequency)
            .with_octaves(settings.octaves)
            .with_gain(settings.gain)
            .with_lacunarity(settings.lacunarity);
    }
}

impl ConfigureSettings for RidgeSettings {
    fn configure(&mut self, settings: &NoiseSettings, seed: i32) {
        self.with_seed(seed)
            .with_freq(settings.frequency)
            .with_octaves(settings.octaves)
            .with_gain(settings.gain)
            .with_lacunarity(settings.lacunarity);
    }
}

impl ConfigureSettings for TurbulenceSettings {
    fn configure(&mut self, settings: &NoiseSettings, seed: i32) {
        self.with_seed(seed)
            .with_freq(settings.frequency)
            .with_octaves(settings.octaves)
            .with_gain(settings.gain)
            .with_lacunarity(settings.lacunarity);
    }
}

impl ConfigureSettings for GradientSettings {
    fn configure(&mut self, settings: &NoiseSettings, seed: i32) {
        self.with_seed(seed).with_freq(settings.frequency);
    }
}

macro_rules! impl_noise_2d {
    ($kind:ty, $constructor:ident) => {
        impl Noise2d<$kind> for SimdNoiseBackend {
            fn sample_point_2d(&self, x: f32, y: f32, seed: i32, settings: &NoiseSettings) -> f32 {
                let mut builder = NoiseBuilder::$constructor(x, 1, y, 1);
                builder.configure(settings, seed);
                builder.generate().0[0]
            }

            fn sample_2d(
                &self,
                x: f32,
                y: f32,
                w: usize,
                h: usize,
                seed: i32,
                settings: &NoiseSettings,
            ) -> SampledNoise2d {
                let mut builder = NoiseBuilder::$constructor(x, w, y, h);
                builder.configure(settings, seed);
                SampledNoise2d::new(
                    builder.generate_scaled(settings.range.x, settings.range.y),
                    w,
                    h,
                )
            }
        }
    };
}

macro_rules! impl_noise_3d {
    ($kind:ty, $constructor:ident) => {
        impl Noise3d<$kind> for SimdNoiseBackend {
            fn sample_point_3d(
                &self,
                x: f32,
                y: f32,
                z: f32,
                seed: i32,
                settings: &NoiseSettings,
            ) -> f32 {
                let mut builder = NoiseBuilder::$constructor(x, 1, y, 1, z, 1);
                builder.configure(settings, seed);
                builder.generate().0[0]
            }

            fn sample_3d(
                &self,
                x: f32,
                y: f32,
                z: f32,
                w: usize,
                h: usize,
                d: usize,
                seed: i32,
                settings: &NoiseSettings,
            ) -> SampledNoise3d {
                let mut builder = NoiseBuilder::$constructor(x, w, y, h, z, d);
                builder.configure(settings, seed);
                SampledNoise3d::new(
                    builder.generate_scaled(settings.range.x, settings.range.y),
                    w,
                    h,
                    d,
                )
            }
        }
    };
}

impl_noise_2d!(Cell2D, cellular_2d_offset);
impl_noise_3d!(Cell3D, cellular_3d_offset);
impl_noise_2d!(TwoCell2D, cellular2_2d_offset);
impl_noise_3d!(TwoCell3D, cellular2_3d_offset);
impl_noise_2d!(Fbm2D, fbm_2d_offset);
impl_noise_3d!(Fbm3D, fbm_3d_offset);
impl_noise_2d!(Ridge2D, ridge_2d_offset);
impl_noise_3d!(Ridge3D, ridge_3d_offset);
impl_noise_2d!(Turbulence2D, turbulence_2d_offset);
impl_noise_3d!(Turbulence3D, turbulence_3d_offset);
impl_noise_2d!(Gradient2D, gradient_2d_offset);
impl_noise_3d!(Gradient3D, gradient_3d_offset);
