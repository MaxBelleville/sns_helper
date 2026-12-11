//! Small caches for bind-group-heavy render passes.

use bevy_render::render_resource::{BindGroup, BindGroupLayout};
use bevy_render::renderer::RenderDevice;

/// Caches one value alongside the key that produced it, rebuilding only when
/// the key changes. Keys only need [`PartialEq`]; values need no bounds.
#[derive(Debug)]
pub struct CachedBinding<K, V> {
    entry: Option<(K, V)>,
}

impl<K, V> Default for CachedBinding<K, V> {
    fn default() -> Self {
        Self { entry: None }
    }
}

impl<K: PartialEq, V> CachedBinding<K, V> {
    /// Returns the cached value for `key`, calling `build` when there is no
    /// entry or the key differs from the cached one.
    pub fn get_or_create(&mut self, key: K, build: impl FnOnce() -> V) -> &V {
        let matches = self
            .entry
            .as_ref()
            .is_some_and(|(cached, _)| *cached == key);
        if !matches {
            self.entry = None;
        }
        &self.entry.get_or_insert_with(|| (key, build())).1
    }

    pub fn get(&self) -> Option<&V> {
        self.entry.as_ref().map(|(_, value)| value)
    }

    pub fn clear(&mut self) {
        self.entry = None;
    }
}

/// Convenience alias for cached bind groups keyed by whatever identifies the
/// bound resources (for example a `BufferId` or a composite of buffer IDs).
pub type CachedBindGroup<K> = CachedBinding<K, BindGroup>;

/// Caches the single empty bind group shared by passes that leave sparse
/// group slots unfilled.
#[derive(Default)]
pub struct EmptyBindGroup {
    group: Option<BindGroup>,
}

impl EmptyBindGroup {
    /// Returns the cached group, creating it from `layout` on first use.
    /// `BindGroup` is cheap to clone, so callers can keep mutating their own
    /// surrounding caches.
    pub fn get(&mut self, device: &RenderDevice, layout: &BindGroupLayout) -> BindGroup {
        self.group
            .get_or_insert_with(|| {
                device.create_bind_group("sns_helper_empty_bind_group", layout, &[])
            })
            .clone()
    }

    pub fn clear(&mut self) {
        self.group = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn get_or_create_rebuilds_only_when_key_changes() {
        let mut cache = CachedBinding::<u32, u32>::default();
        let builds = Cell::new(0);
        let build = || {
            builds.set(builds.get() + 1);
            builds.get() * 10
        };

        assert_eq!(*cache.get_or_create(1, build), 10);
        assert_eq!(*cache.get_or_create(1, || panic!("must not rebuild")), 10);
        assert_eq!(*cache.get_or_create(2, build), 20);
        assert_eq!(builds.get(), 2);
    }

    #[test]
    fn get_and_clear_expose_cached_value() {
        let mut cache = CachedBinding::<u32, u32>::default();
        assert!(cache.get().is_none());

        cache.get_or_create(7, || 70);
        assert_eq!(cache.get(), Some(&70));

        cache.clear();
        assert!(cache.get().is_none());
    }

    #[test]
    fn default_does_not_require_key_or_value_to_implement_default() {
        #[derive(PartialEq)]
        struct NoDefault;

        let cache = CachedBinding::<NoDefault, NoDefault>::default();

        assert!(cache.get().is_none());
    }
}
