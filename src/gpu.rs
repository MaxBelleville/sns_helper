use bytemuck::NoUninit;
use std::hash::Hash;
use std::marker::PhantomData;
use std::mem::size_of;
use std::ops::Range as StdRange;

/// Owns a backend buffer handle. This type intentionally does not implement `Clone` or `Copy`.
pub struct GpuBuffer<T> {
    /// Backend-specific handle (VkBuffer, CUdeviceptr, wgpu::Buffer, etc.)
    handle: GpuBufferHandle,

    /// Number of elements allocated on GPU
    capacity: usize,

    /// Usage flags (storage, transfer, etc.)
    usage: GpuBufferUsage,

    _marker: PhantomData<T>,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Hash)]
pub struct GpuBufferHandle {
    raw: u64, // opaque backend handle
}
impl GpuBufferHandle {
    pub fn new(raw: u64) -> Self {
        Self { raw }
    }

    pub fn raw(&self) -> u64 {
        self.raw
    }
}

#[derive(Clone, Copy, Default)]
pub struct GpuBufferUsage {
    pub storage: bool,
    pub transfer_src: bool,
    pub transfer_dst: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuError {
    CapacityOverflow,
    RangeOutOfBounds {
        start: usize,
        end: usize,
        capacity: usize,
    },
    InvalidRange {
        start: usize,
        end: usize,
    },
    OverlappingCopy {
        src_start: usize,
        dst_start: usize,
        len: usize,
    },
    MissingUsage(&'static str),
    BlockingWaitUnsupported,
    Backend(String),
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CapacityOverflow => write!(f, "GPU buffer byte size overflow"),
            Self::RangeOutOfBounds {
                start,
                end,
                capacity,
            } => write!(
                f,
                "GPU element range {start}..{end} exceeds capacity {capacity}"
            ),
            Self::InvalidRange { start, end } => {
                write!(f, "invalid GPU element range {start}..{end}")
            }
            Self::OverlappingCopy {
                src_start,
                dst_start,
                len,
            } => write!(
                f,
                "same-buffer copy ranges starting at {src_start} and {dst_start} with length {len} overlap",
            ),
            Self::MissingUsage(usage) => write!(f, "GPU buffer is missing {usage} usage"),
            Self::BlockingWaitUnsupported => {
                write!(
                    f,
                    "blocking GPU completion waits are unsupported on this target"
                )
            }
            Self::Backend(message) => write!(f, "GPU backend error: {message}"),
        }
    }
}
impl std::error::Error for GpuError {}

/// Completion status for a submitted upload or copy.
///
/// Implementations may report errors that occur after successful submission.
pub trait GpuCompletion: Send {
    fn is_complete(&self) -> Result<bool, GpuError>;
    fn wait(&self) -> Result<(), GpuError>;
}

struct NoopCompletion;
impl GpuCompletion for NoopCompletion {
    fn is_complete(&self) -> Result<bool, GpuError> {
        Ok(true)
    }

    fn wait(&self) -> Result<(), GpuError> {
        Ok(())
    }
}

struct MultiCompletion {
    completions: Vec<Box<dyn GpuCompletion>>,
}

impl GpuCompletion for MultiCompletion {
    fn is_complete(&self) -> Result<bool, GpuError> {
        for completion in &self.completions {
            if !completion.is_complete()? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn wait(&self) -> Result<(), GpuError> {
        for completion in &self.completions {
            completion.wait()?;
        }
        Ok(())
    }
}

/// A validated half-open range of buffer elements.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuRange(StdRange<usize>);
impl GpuRange {
    pub fn new(range: StdRange<usize>, capacity: usize) -> Result<Self, GpuError> {
        if range.start > range.end {
            return Err(GpuError::InvalidRange {
                start: range.start,
                end: range.end,
            });
        }
        if range.end > capacity {
            return Err(GpuError::RangeOutOfBounds {
                start: range.start,
                end: range.end,
                capacity,
            });
        }
        Ok(Self(range))
    }
    pub fn len(&self) -> usize {
        self.0.end - self.0.start
    }
    pub fn is_empty(&self) -> bool {
        self.0.start == self.0.end
    }
    pub fn start(&self) -> usize {
        self.0.start
    }
    pub fn end(&self) -> usize {
        self.0.end
    }
}

/// A half-open element range `[base, base + count)` in an arena buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Allocation {
    base: usize,
    count: usize,
}

impl Allocation {
    pub const fn new(base: usize, count: usize) -> Self {
        Self { base, count }
    }

    pub const fn base(&self) -> usize {
        self.base
    }

    pub const fn count(&self) -> usize {
        self.count
    }
}

/// First-fit sub-allocator for an arena. Freed ranges are sorted and merged with
/// adjacent blocks on every free; new space is appended at [`Self::capacity`].
#[derive(Clone, Debug, Default)]
pub struct RangeAllocator {
    next: usize,
    free: Vec<Allocation>,
}

impl RangeAllocator {
    /// Reserves `count` elements. A zero-sized allocation is permitted and consumes
    /// no space, matching arena bookkeeping that skips absent ranges.
    pub fn alloc(&mut self, count: usize) -> Result<Allocation, GpuError> {
        if let Some((index, range)) = self
            .free
            .iter()
            .enumerate()
            .find(|(_, range)| range.count >= count)
        {
            let base = range.base;
            if range.count == count {
                self.free.swap_remove(index);
            } else {
                self.free[index].base += count;
                self.free[index].count -= count;
            }
            return Ok(Allocation { base, count });
        }

        let base = self.next;
        self.next = self
            .next
            .checked_add(count)
            .ok_or(GpuError::CapacityOverflow)?;
        Ok(Allocation { base, count })
    }

    /// Returns a range to the free list, coalescing adjacent blocks. Ranges that
    /// would overflow an end offset are kept separate.
    pub fn free(&mut self, allocation: Allocation) {
        self.free.push(allocation);
        self.free.sort_by_key(|range| range.base);

        let mut merged: Vec<Allocation> = Vec::with_capacity(self.free.len());
        for range in self.free.drain(..) {
            if let Some(last) = merged.last_mut() {
                if last.base.checked_add(last.count) == Some(range.base) {
                    if let Some(count) = last.count.checked_add(range.count) {
                        last.count = count;
                        continue;
                    }
                }
            }
            merged.push(range);
        }
        self.free = merged;
    }

    /// Number of elements ever appended to the arena.
    pub fn capacity(&self) -> usize {
        self.next
    }

    /// Sum of all free block sizes.
    pub fn total_free(&self) -> usize {
        self.free.iter().map(|range| range.count).sum()
    }

    /// Size of the largest free block, or 0 when none are free.
    pub fn largest_free_block(&self) -> usize {
        self.free.iter().map(|range| range.count).max().unwrap_or(0)
    }

    /// True when enough total space is free but no single block can satisfy `size`.
    pub fn is_fragmented_for(&self, size: usize) -> bool {
        self.total_free() >= size && self.largest_free_block() < size
    }
}

/// One typed upload awaiting device submission. `dest` is an element offset;
/// `meta` carries caller-defined data (e.g. the set of contributing cell keys).
pub struct UploadRange<T, M> {
    pub dest: usize,
    pub data: Vec<T>,
    pub meta: M,
}

/// Sorts uploads by destination and merges exactly-adjacent ranges, concatenating
/// payloads and folding metadata with `union_meta`. Overlapping ranges stay
/// separate in destination order.
pub fn coalesce_upload_ranges<T: Copy, M>(
    mut uploads: Vec<UploadRange<T, M>>,
    mut union_meta: impl FnMut(&mut M, &M),
) -> Vec<UploadRange<T, M>> {
    uploads.sort_by_key(|upload| upload.dest);
    let mut coalesced: Vec<UploadRange<T, M>> = Vec::with_capacity(uploads.len());
    for upload in uploads {
        match coalesced.last_mut() {
            Some(last)
                if last
                    .dest
                    .checked_add(last.data.len())
                    .is_some_and(|end| end == upload.dest) =>
            {
                union_meta(&mut last.meta, &upload.meta);
                last.data.extend(upload.data);
            }
            _ => coalesced.push(upload),
        }
    }
    coalesced
}

/// Accumulates typed range uploads and forwards them to
/// [`GpuDevice::upload_ranges_batch`] as one byte-level batch.
pub struct BatchUploadBuilder<'a> {
    ranges: Vec<(GpuBufferHandle, usize, &'a [u8])>,
}

impl<'a> Default for BatchUploadBuilder<'a> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> BatchUploadBuilder<'a> {
    pub fn new() -> Self {
        Self { ranges: Vec::new() }
    }

    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    pub fn len(&self) -> usize {
        self.ranges.len()
    }

    /// Adds `data` at element offset `dest`, validating against the buffer's
    /// capacity before taking the byte view.
    pub fn push<T: NoUninit>(
        &mut self,
        buffer: &GpuBuffer<T>,
        dest: usize,
        data: &'a [T],
    ) -> Result<(), GpuError> {
        let end = dest
            .checked_add(data.len())
            .ok_or(GpuError::CapacityOverflow)?;
        if end > buffer.capacity() {
            return Err(GpuError::RangeOutOfBounds {
                start: dest,
                end,
                capacity: buffer.capacity(),
            });
        }
        let byte_offset = dest
            .checked_mul(size_of::<T>())
            .ok_or(GpuError::CapacityOverflow)?;
        self.ranges
            .push((buffer.handle(), byte_offset, bytemuck::cast_slice(data)));
        Ok(())
    }

    /// Submits all accumulated ranges in one batch.
    pub fn submit(self, device: &dyn GpuDevice) -> Result<Box<dyn GpuCompletion>, GpuError> {
        device.upload_ranges_batch(&self.ranges)
    }
}

/// Coalesced u32-word ranges `[start, end)` that differ between two byte
/// serializations. Missing bytes (including a partial trailing word) read as 0,
/// so a shrinking table produces a trailing zeroing range.
pub fn diff_u32_ranges(old: &[u8], new: &[u8]) -> Vec<(usize, usize)> {
    fn word_at(bytes: &[u8], index: usize) -> u32 {
        let byte = |offset: usize| bytes.get(offset).copied().unwrap_or(0);
        let base = index * 4;
        u32::from_le_bytes([byte(base), byte(base + 1), byte(base + 2), byte(base + 3)])
    }

    let total_words = old.len().max(new.len()).div_ceil(4);
    let mut ranges = Vec::new();
    let mut run_start: Option<usize> = None;
    for index in 0..total_words {
        if word_at(old, index) != word_at(new, index) {
            if run_start.is_none() {
                run_start = Some(index);
            }
        } else if let Some(start) = run_start.take() {
            ranges.push((start, index));
        }
    }
    if let Some(start) = run_start {
        ranges.push((start, total_words));
    }
    ranges
}

/// Tracks GPU submissions by monotonic sequence number and the keys they touch,
/// so callers can ask whether a resource is idle before freeing its ranges.
pub struct InFlightTracker<K: Eq + Hash> {
    entries: Vec<InFlightEntry<K>>,
    next_seq: u64,
}

impl<K: Eq + Hash> Default for InFlightTracker<K> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            next_seq: 0,
        }
    }
}

struct InFlightEntry<K> {
    seq: u64,
    keys: std::collections::HashSet<K>,
    completion: Box<dyn GpuCompletion>,
}

impl<K: Eq + Hash> InFlightTracker<K> {
    /// Records a submission covering `keys`.
    pub fn push(&mut self, keys: impl IntoIterator<Item = K>, completion: Box<dyn GpuCompletion>) {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.entries.push(InFlightEntry {
            seq,
            keys: keys.into_iter().collect(),
            completion,
        });
    }

    /// Polls the newest submission first: while it is incomplete, only the
    /// completed head prefix is dropped. Once it completes, every confirmed
    /// complete entry is removed; errors are retained so they can still surface
    /// through [`Self::is_key_idle`].
    pub fn prune_completed(&mut self) {
        let Some(newest_seq) = self.entries.last().map(|entry| entry.seq) else {
            return;
        };
        debug_assert!(
            self.entries
                .windows(2)
                .all(|pair| pair[0].seq < pair[1].seq),
            "in-flight sequence numbers must be strictly increasing"
        );
        let newest_complete = self
            .entries
            .last()
            .is_some_and(|entry| matches!(entry.completion.is_complete(), Ok(true)));
        if newest_complete {
            debug_assert_eq!(self.entries.last().map(|entry| entry.seq), Some(newest_seq));
            self.entries
                .retain(|entry| !matches!(entry.completion.is_complete(), Ok(true)));
            return;
        }
        let prefix = self
            .entries
            .iter()
            .take_while(|entry| matches!(entry.completion.is_complete(), Ok(true)))
            .count();
        if prefix > 0 {
            self.entries.drain(..prefix);
        }
    }

    /// True when no incomplete submission touches `key`. An error from a
    /// submission touching `key` is returned after all entries are examined.
    pub fn is_key_idle(&mut self, key: &K) -> Result<bool, GpuError> {
        self.prune_completed();
        let mut remaining = Vec::with_capacity(self.entries.len());
        let mut first_error = None;
        let mut idle = true;

        for entry in self.entries.drain(..) {
            if entry.keys.contains(key) {
                match entry.completion.is_complete() {
                    Ok(true) => {}
                    Ok(false) => {
                        idle = false;
                        remaining.push(entry);
                    }
                    Err(error) => {
                        idle = false;
                        first_error.get_or_insert(error);
                        remaining.push(entry);
                    }
                }
            } else {
                remaining.push(entry);
            }
        }

        self.entries = remaining;
        match first_error {
            Some(error) => Err(error),
            None => Ok(idle),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Backend adapter for GPU buffers. This trait has no Bevy dependency: a Bevy render-world
/// resource can implement it by mapping handles to backend resources and wrapping queue
/// submissions in [`GpuCompletion`] tokens.
pub trait GpuDevice {
    fn create_buffer(
        &self,
        size_bytes: usize,
        usage: GpuBufferUsage,
    ) -> Result<GpuBufferHandle, GpuError>;
    /// Must be safe immediately after submissions that reference this handle. Asynchronous
    /// backends defer actual reclamation until those submissions finish.
    fn destroy_buffer(&self, handle: GpuBufferHandle) -> Result<(), GpuError>;
    /// Backend offsets and data lengths are bytes.
    fn upload_buffer(
        &self,
        handle: GpuBufferHandle,
        offset_bytes: usize,
        data: &[u8],
    ) -> Result<Box<dyn GpuCompletion>, GpuError>;
    /// Uploads several byte ranges as one batch. Each tuple is `(handle, byte offset, data)`.
    ///
    /// The returned completion means all ranges are visible once it completes. Backends should
    /// pre-validate every range before submitting anything; the default implementation falls back
    /// to one [`Self::upload_buffer`] call per range, which preserves that guarantee only for
    /// backends whose `upload_buffer` validates before submitting.
    fn upload_ranges_batch(
        &self,
        uploads: &[(GpuBufferHandle, usize, &[u8])],
    ) -> Result<Box<dyn GpuCompletion>, GpuError> {
        if uploads.is_empty() {
            return Ok(Box::new(NoopCompletion));
        }
        let mut completions = Vec::with_capacity(uploads.len());
        for &(handle, offset_bytes, data) in uploads {
            completions.push(self.upload_buffer(handle, offset_bytes, data)?);
        }
        Ok(Box::new(MultiCompletion { completions }))
    }

    /// Backend offsets and size are bytes. Same-buffer overlapping copies must be rejected by
    /// the backend unless that backend explicitly supports them.
    fn copy_buffer(
        &self,
        src: GpuBufferHandle,
        src_offset_bytes: usize,
        dst: GpuBufferHandle,
        dst_offset_bytes: usize,
        size_bytes: usize,
    ) -> Result<Box<dyn GpuCompletion>, GpuError>;

    /// Retires a buffer handle for deferred destruction. Backends may keep the underlying
    /// allocation alive until [`Self::flush_retired_buffers`] or until GPU work referencing it
    /// completes. This reduces allocation churn when buffers are grown and replaced during a frame.
    fn retire_buffer(&self, handle: GpuBufferHandle) -> Result<(), GpuError> {
        self.destroy_buffer(handle)
    }

    /// Reclaims or pools buffers previously passed to [`Self::retire_buffer`]. Call at a safe point
    /// where no submitted GPU work still references the retired buffers, such as after a frame
    /// boundary. Implementations may keep the allocations for reuse by later `create_buffer` calls.
    fn flush_retired_buffers(&self) -> Result<(), GpuError> {
        Ok(())
    }
}

impl<T> GpuBuffer<T> {
    pub fn new(
        device: &dyn GpuDevice,
        capacity: usize,
        usage: GpuBufferUsage,
    ) -> Result<Self, GpuError> {
        let size_bytes = capacity
            .checked_mul(size_of::<T>())
            .ok_or(GpuError::CapacityOverflow)?;
        let handle = device.create_buffer(size_bytes, usage)?;
        Ok(Self {
            handle,
            capacity,
            usage,
            _marker: PhantomData,
        })
    }
    pub fn destroy(self, device: &dyn GpuDevice) -> Result<(), GpuError> {
        device.destroy_buffer(self.handle)
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn handle(&self) -> GpuBufferHandle {
        self.handle
    }

    /// Copies elements from `source` to this destination buffer. Offsets and lengths are elements.
    pub fn copy_from(
        &self,
        device: &dyn GpuDevice,
        source: &GpuBuffer<T>,
        src_offset: usize,
        dst_offset: usize,
        len: usize,
    ) -> Result<Box<dyn GpuCompletion>, GpuError> {
        if !source.usage.transfer_src {
            return Err(GpuError::MissingUsage("transfer_src"));
        }
        if !self.usage.transfer_dst {
            return Err(GpuError::MissingUsage("transfer_dst"));
        }
        let src_end = src_offset
            .checked_add(len)
            .ok_or(GpuError::CapacityOverflow)?;
        let dst_end = dst_offset
            .checked_add(len)
            .ok_or(GpuError::CapacityOverflow)?;
        let src = GpuRange::new(src_offset..src_end, source.capacity)?;
        let dst = GpuRange::new(dst_offset..dst_end, self.capacity)?;
        if source.handle.raw() == self.handle.raw()
            && src.start() < dst.end()
            && dst.start() < src.end()
        {
            return Err(GpuError::OverlappingCopy {
                src_start: src_offset,
                dst_start: dst_offset,
                len,
            });
        }
        let element_size = size_of::<T>();
        let src_bytes = src
            .start()
            .checked_mul(element_size)
            .ok_or(GpuError::CapacityOverflow)?;
        let dst_bytes = dst
            .start()
            .checked_mul(element_size)
            .ok_or(GpuError::CapacityOverflow)?;
        let size_bytes = src
            .len()
            .checked_mul(element_size)
            .ok_or(GpuError::CapacityOverflow)?;
        device.copy_buffer(source.handle, src_bytes, self.handle, dst_bytes, size_bytes)
    }
    /// Alias for [`GpuBuffer::copy_from`].
    pub fn copy_range_from(
        &self,
        device: &dyn GpuDevice,
        source: &GpuBuffer<T>,
        src_offset: usize,
        dst_offset: usize,
        len: usize,
    ) -> Result<Box<dyn GpuCompletion>, GpuError> {
        self.copy_from(device, source, src_offset, dst_offset, len)
    }
    pub fn copy_range(
        &self,
        device: &dyn GpuDevice,
        src_offset: usize,
        dst_offset: usize,
        len: usize,
    ) -> Result<Box<dyn GpuCompletion>, GpuError> {
        self.copy_from(device, self, src_offset, dst_offset, len)
    }

    /// Copies a range within this buffer, returning `None` when the copy cannot
    /// change device memory: a zero length or an identity copy. Those cases are
    /// not validated or submitted, so out-of-range identity offsets are ignored
    /// just as they are by callers that guard copies manually.
    pub fn copy_range_or_noop(
        &self,
        device: &dyn GpuDevice,
        src_offset: usize,
        dst_offset: usize,
        len: usize,
    ) -> Result<Option<Box<dyn GpuCompletion>>, GpuError> {
        if len == 0 || src_offset == dst_offset {
            return Ok(None);
        }
        self.copy_from(device, self, src_offset, dst_offset, len)
            .map(Some)
    }
    /// Uploads elements at `offset`. Buffer offsets and lengths are elements.
    pub fn upload_range(
        &self,
        device: &dyn GpuDevice,
        offset: usize,
        data: &[T],
    ) -> Result<Box<dyn GpuCompletion>, GpuError>
    where
        T: NoUninit,
    {
        let end = offset
            .checked_add(data.len())
            .ok_or(GpuError::CapacityOverflow)?;
        GpuRange::new(offset..end, self.capacity)?;
        let byte_offset = offset
            .checked_mul(size_of::<T>())
            .ok_or(GpuError::CapacityOverflow)?;
        data.len()
            .checked_mul(size_of::<T>())
            .ok_or(GpuError::CapacityOverflow)?;
        device.upload_buffer(self.handle, byte_offset, bytemuck::cast_slice(data))
    }
    /// Grows storage, returning the copy completion token when existing data was copied.
    ///
    /// The previous buffer handle is retired through [`GpuDevice::retire_buffer`]; call
    /// [`GpuDevice::flush_retired_buffers`] at a safe point after dependent GPU work completes.
    /// The allocation is sized exactly to `new_capacity`; use [`GpuBuffer::ensure_capacity`] when
    /// geometric headroom is preferred to reduce reallocation frequency.
    pub fn grow(
        &mut self,
        device: &dyn GpuDevice,
        new_capacity: usize,
        copy_existing: bool,
    ) -> Result<Option<Box<dyn GpuCompletion>>, GpuError> {
        if new_capacity <= self.capacity {
            return Err(GpuError::InvalidRange {
                start: self.capacity,
                end: new_capacity,
            });
        }
        let new_size = new_capacity
            .checked_mul(size_of::<T>())
            .ok_or(GpuError::CapacityOverflow)?;
        let new_handle = device.create_buffer(new_size, self.usage)?;
        let completion = if copy_existing {
            if !self.usage.transfer_src || !self.usage.transfer_dst {
                let _ = device.destroy_buffer(new_handle);
                return Err(GpuError::MissingUsage(if !self.usage.transfer_src {
                    "transfer_src"
                } else {
                    "transfer_dst"
                }));
            }
            let copy_bytes = match self.capacity.checked_mul(size_of::<T>()) {
                Some(size) => size,
                None => {
                    let _ = device.destroy_buffer(new_handle);
                    return Err(GpuError::CapacityOverflow);
                }
            };
            match device.copy_buffer(self.handle, 0, new_handle, 0, copy_bytes) {
                Ok(token) => Some(token),
                Err(error) => {
                    let _ = device.destroy_buffer(new_handle);
                    return Err(error);
                }
            }
        } else {
            None
        };
        if let Err(error) = device.retire_buffer(self.handle) {
            let _ = device.destroy_buffer(new_handle);
            return Err(error);
        }
        self.handle = new_handle;
        self.capacity = new_capacity;
        Ok(completion)
    }

    /// Ensures the buffer can hold at least `min_capacity` elements, growing geometrically when
    /// needed. This reduces allocation churn compared to growing to the exact required size, and
    /// is the recommended way to size buffers that may grow repeatedly during a frame.
    ///
    /// Returns the copy completion token when existing data was copied into a newly allocated
    /// buffer. The previous buffer handle is retired through [`GpuDevice::retire_buffer`]; call
    /// [`GpuDevice::flush_retired_buffers`] at a safe point after dependent GPU work completes.
    pub fn ensure_capacity(
        &mut self,
        device: &dyn GpuDevice,
        min_capacity: usize,
        copy_existing: bool,
    ) -> Result<Option<Box<dyn GpuCompletion>>, GpuError> {
        if min_capacity <= self.capacity {
            return Ok(None);
        }
        let grown = geometric_growth_capacity(self.capacity, min_capacity);
        self.grow(device, grown, copy_existing)
    }

    /// Like [`GpuBuffer::ensure_capacity`], but rejects growth beyond `max_capacity`. This gives
    /// callers a hard VRAM budget for a single buffer, which is useful when a workload (such as
    /// blocky voxel meshing) can otherwise request very large slabs.
    pub fn ensure_capacity_within(
        &mut self,
        device: &dyn GpuDevice,
        min_capacity: usize,
        max_capacity: usize,
        copy_existing: bool,
    ) -> Result<Option<Box<dyn GpuCompletion>>, GpuError> {
        if min_capacity <= self.capacity {
            return Ok(None);
        }
        if min_capacity > max_capacity || max_capacity <= self.capacity {
            return Err(GpuError::CapacityOverflow);
        }
        let grown = geometric_growth_capacity(self.capacity, min_capacity).min(max_capacity);
        self.grow(device, grown, copy_existing)
    }
}

fn geometric_growth_capacity(current: usize, min_capacity: usize) -> usize {
    let doubled = current.saturating_mul(2).max(1);
    doubled.max(min_capacity)
}

/// Controls headroom, alignment and VRAM bounds for [`GrowableGpuBuffer`].
#[derive(Clone, Copy, Debug)]
pub struct GrowthPolicy {
    /// Headroom divisor: 4 means 25% of the current (or required) capacity.
    pub headroom_divisor: usize,
    /// Minimum headroom in elements, even for small buffers.
    pub min_headroom: usize,
    /// Hard per-buffer byte budget. Defaults to wgpu's whole-buffer binding limit
    /// (2 GiB - 4), so the allocation can still be bound in full.
    pub max_bytes: usize,
    /// Maximum number of unpolled growth copies retained at once. This bounds
    /// completion-token memory when a backend is slow to report completion.
    pub max_pending: usize,
}

impl Default for GrowthPolicy {
    fn default() -> Self {
        Self {
            headroom_divisor: 4,
            min_headroom: 4096,
            max_bytes: 2_147_483_644,
            max_pending: 8,
        }
    }
}

/// Capacity used by [`GrowableGpuBuffer`]: headroom, 4-byte copy alignment, and
/// the byte budget are applied before returning the element count.
pub fn aligned_growth_capacity<T>(
    required: usize,
    current: usize,
    policy: &GrowthPolicy,
) -> Result<usize, GpuError> {
    let element_bytes = size_of::<T>();
    if element_bytes == 0 {
        return Err(GpuError::Backend("zero-sized GPU buffer elements".into()));
    }
    let max_elements = policy.max_bytes / element_bytes;
    let headroom_base = if current == 0 { required } else { current };
    let headroom = (headroom_base / policy.headroom_divisor.max(1)).max(policy.min_headroom);
    let target = if current == 0 {
        required.checked_add(headroom)
    } else {
        Some(current.saturating_add(headroom).max(required))
    }
    .ok_or(GpuError::CapacityOverflow)?;
    let align_elements = 4 / crate::math::gcd(4, element_bytes as u32) as usize;
    Ok(crate::math::align_up(target, align_elements).min(max_elements))
}

/// Lazily initialized `GpuBuffer<T>` whose growth copies are tracked instead of
/// waited on. Call [`Self::poll_pending`] (or [`Self::ensure_capacity`], which
/// polls first) at a safe point so no lock is held across a GPU wait.
pub struct GrowableGpuBuffer<T> {
    buffer: Option<GpuBuffer<T>>,
    usage: GpuBufferUsage,
    policy: GrowthPolicy,
    pending_growths: Vec<Box<dyn GpuCompletion>>,
}

impl<T> GrowableGpuBuffer<T> {
    pub fn new(policy: GrowthPolicy) -> Self {
        Self::with_usage(
            policy,
            GpuBufferUsage {
                storage: true,
                transfer_src: true,
                transfer_dst: true,
            },
        )
    }

    pub fn with_usage(policy: GrowthPolicy, usage: GpuBufferUsage) -> Self {
        Self {
            buffer: None,
            usage,
            policy,
            pending_growths: Vec::new(),
        }
    }

    pub fn buffer(&self) -> Option<&GpuBuffer<T>> {
        self.buffer.as_ref()
    }

    pub fn pending_count(&self) -> usize {
        self.pending_growths.len()
    }

    pub fn into_inner(self) -> Option<GpuBuffer<T>> {
        self.buffer
    }

    /// Drops completed growth copies and surfaces each error once, keeping the
    /// rest pending. Errors are retained nowhere: the handle already swapped,
    /// so later submissions target the new buffer.
    pub fn poll_pending(&mut self) -> Result<(), GpuError> {
        let mut first_error = None;
        let mut remaining = Vec::with_capacity(self.pending_growths.len());
        for completion in std::mem::take(&mut self.pending_growths) {
            match completion.is_complete() {
                Ok(true) => {}
                Ok(false) => remaining.push(completion),
                Err(error) => {
                    first_error.get_or_insert(error);
                }
            }
        }
        self.pending_growths = remaining;
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Ensures room for `required` elements, growing with headroom and alignment
    /// when needed. A zero requirement leaves the buffer uninitialized.
    pub fn ensure_capacity(
        &mut self,
        device: &dyn GpuDevice,
        required: usize,
        copy_existing: bool,
    ) -> Result<(), GpuError> {
        self.poll_pending()?;
        if required == 0 {
            return Ok(());
        }
        if self.pending_growths.len() >= self.policy.max_pending {
            return Err(GpuError::Backend(
                "too many pending GPU growth copies".into(),
            ));
        }

        if let Some(existing) = self.buffer.as_mut() {
            let current = existing.capacity();
            if required <= current {
                return Ok(());
            }
            let new_capacity = aligned_growth_capacity::<T>(required, current, &self.policy)?;
            if new_capacity <= current || new_capacity < required {
                return Err(GpuError::CapacityOverflow);
            }
            if let Some(completion) = existing.grow(device, new_capacity, copy_existing)? {
                self.pending_growths.push(completion);
            }
        } else {
            let capacity = aligned_growth_capacity::<T>(required, 0, &self.policy)?;
            if capacity < required {
                return Err(GpuError::CapacityOverflow);
            }
            self.buffer = Some(GpuBuffer::new(device, capacity, self.usage)?);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    struct Immediate;

    impl GpuCompletion for Immediate {
        fn is_complete(&self) -> Result<bool, GpuError> {
            Ok(true)
        }

        fn wait(&self) -> Result<(), GpuError> {
            Ok(())
        }
    }

    struct Pending(Arc<AtomicBool>);

    impl GpuCompletion for Pending {
        fn is_complete(&self) -> Result<bool, GpuError> {
            Ok(self.0.load(Ordering::Acquire))
        }

        fn wait(&self) -> Result<(), GpuError> {
            if self.is_complete()? {
                Ok(())
            } else {
                Err(GpuError::Backend("pending".into()))
            }
        }
    }

    struct ErrorCompletion;

    impl GpuCompletion for ErrorCompletion {
        fn is_complete(&self) -> Result<bool, GpuError> {
            Err(GpuError::Backend("failed".into()))
        }

        fn wait(&self) -> Result<(), GpuError> {
            self.is_complete().map(|_| ())
        }
    }

    #[derive(Default)]
    struct MockState {
        next: u64,
        buffers: HashMap<u64, usize>,
        retired: Vec<u64>,
        destroyed: Vec<u64>,
        copies: Vec<(u64, usize, u64, usize, usize)>,
        uploads: Vec<(u64, usize, usize)>,
        defer_completions: bool,
        completion_flags: Vec<Arc<AtomicBool>>,
    }

    #[derive(Clone, Default)]
    struct MockDevice {
        state: Arc<Mutex<MockState>>,
    }

    impl MockDevice {
        fn retired(&self) -> Vec<u64> {
            self.state.lock().unwrap().retired.clone()
        }

        fn destroyed(&self) -> Vec<u64> {
            self.state.lock().unwrap().destroyed.clone()
        }

        fn uploads(&self) -> Vec<(u64, usize, usize)> {
            self.state.lock().unwrap().uploads.clone()
        }

        fn copies(&self) -> Vec<(u64, usize, u64, usize, usize)> {
            self.state.lock().unwrap().copies.clone()
        }

        fn defer_completions(&self) {
            self.state.lock().unwrap().defer_completions = true;
        }

        fn complete_all(&self) {
            for flag in &self.state.lock().unwrap().completion_flags {
                flag.store(true, Ordering::Release);
            }
        }
    }

    impl GpuDevice for MockDevice {
        fn create_buffer(
            &self,
            size_bytes: usize,
            _usage: GpuBufferUsage,
        ) -> Result<GpuBufferHandle, GpuError> {
            let mut state = self.state.lock().unwrap();
            state.next += 1;
            let id = state.next;
            state.buffers.insert(id, size_bytes);
            Ok(GpuBufferHandle::new(id))
        }

        fn destroy_buffer(&self, handle: GpuBufferHandle) -> Result<(), GpuError> {
            let mut state = self.state.lock().unwrap();
            state
                .buffers
                .remove(&handle.raw())
                .ok_or_else(|| GpuError::Backend("unknown".into()))?;
            state.destroyed.push(handle.raw());
            Ok(())
        }

        fn upload_buffer(
            &self,
            handle: GpuBufferHandle,
            offset_bytes: usize,
            data: &[u8],
        ) -> Result<Box<dyn GpuCompletion>, GpuError> {
            self.state
                .lock()
                .unwrap()
                .uploads
                .push((handle.raw(), offset_bytes, data.len()));
            Ok(Box::new(Immediate))
        }

        fn copy_buffer(
            &self,
            src: GpuBufferHandle,
            src_offset_bytes: usize,
            dst: GpuBufferHandle,
            dst_offset_bytes: usize,
            size_bytes: usize,
        ) -> Result<Box<dyn GpuCompletion>, GpuError> {
            let mut state = self.state.lock().unwrap();
            state.copies.push((
                src.raw(),
                src_offset_bytes,
                dst.raw(),
                dst_offset_bytes,
                size_bytes,
            ));
            if state.defer_completions {
                let flag = Arc::new(AtomicBool::new(false));
                state.completion_flags.push(Arc::clone(&flag));
                Ok(Box::new(Pending(flag)))
            } else {
                Ok(Box::new(Immediate))
            }
        }

        fn retire_buffer(&self, handle: GpuBufferHandle) -> Result<(), GpuError> {
            let mut state = self.state.lock().unwrap();
            state
                .buffers
                .remove(&handle.raw())
                .ok_or_else(|| GpuError::Backend("unknown".into()))?;
            state.retired.push(handle.raw());
            Ok(())
        }

        fn flush_retired_buffers(&self) -> Result<(), GpuError> {
            let mut state = self.state.lock().unwrap();
            let drained: Vec<_> = state.retired.drain(..).collect();
            state.destroyed.extend(drained);
            Ok(())
        }
    }

    fn test_usage() -> GpuBufferUsage {
        GpuBufferUsage {
            storage: true,
            transfer_src: true,
            transfer_dst: true,
        }
    }

    #[test]
    fn grow_uses_requested_capacity_and_retires_old_buffer() {
        let device = MockDevice::default();
        let mut buffer = GpuBuffer::<u32>::new(&device, 4, test_usage()).unwrap();
        let old = buffer.handle();

        buffer.grow(&device, 5, true).unwrap();

        assert_eq!(buffer.capacity(), 5);
        assert_ne!(buffer.handle(), old);
        assert_eq!(device.retired(), vec![old.raw()]);
        assert!(device.destroyed().is_empty());
        device.flush_retired_buffers().unwrap();
        assert_eq!(device.destroyed(), vec![old.raw()]);
    }

    #[test]
    fn ensure_capacity_grows_geometrically_and_noops_when_sufficient() {
        let device = MockDevice::default();
        let mut buffer = GpuBuffer::<u32>::new(&device, 4, test_usage()).unwrap();

        let none = buffer.ensure_capacity(&device, 4, true).unwrap();
        assert!(none.is_none());
        assert_eq!(buffer.capacity(), 4);

        buffer.ensure_capacity(&device, 5, true).unwrap();
        assert_eq!(buffer.capacity(), 8);

        let none = buffer.ensure_capacity(&device, 8, true).unwrap();
        assert!(none.is_none());
        assert_eq!(buffer.capacity(), 8);
    }

    #[test]
    fn geometric_growth_caps_to_at_least_requested() {
        assert_eq!(geometric_growth_capacity(0, 3), 3);
        assert_eq!(geometric_growth_capacity(4, 5), 8);
        assert_eq!(geometric_growth_capacity(8, 32), 32);
    }

    #[test]
    fn ensure_capacity_within_respects_budget() {
        let device = MockDevice::default();
        let mut buffer = GpuBuffer::<u32>::new(&device, 4, test_usage()).unwrap();

        buffer.ensure_capacity_within(&device, 5, 6, true).unwrap();
        assert_eq!(buffer.capacity(), 6);

        assert!(buffer.ensure_capacity_within(&device, 7, 6, true).is_err());
        assert_eq!(buffer.capacity(), 6);
    }

    #[test]
    fn upload_ranges_batch_default_calls_upload_buffer_for_every_range() {
        let device = MockDevice::default();
        let first = [0u8; 4];
        let second = [0u8; 8];

        let completion = device
            .upload_ranges_batch(&[
                (GpuBufferHandle::new(7), 0, &first),
                (GpuBufferHandle::new(9), 4, &second),
            ])
            .unwrap();

        assert_eq!(device.uploads(), vec![(7, 0, 4), (9, 4, 8)]);
        assert!(completion.is_complete().unwrap());
    }

    #[test]
    fn upload_ranges_batch_default_returns_immediate_completion_for_empty_batch() {
        let device = MockDevice::default();

        let completion = device.upload_ranges_batch(&[]).unwrap();

        assert!(device.uploads().is_empty());
        assert!(completion.is_complete().unwrap());
        assert!(completion.wait().is_ok());
    }

    #[test]
    fn multi_completion_only_completes_when_every_component_completes() {
        let first = Arc::new(AtomicBool::new(false));
        let second = Arc::new(AtomicBool::new(false));
        let completion = MultiCompletion {
            completions: vec![
                Box::new(Pending(Arc::clone(&first))),
                Box::new(Pending(Arc::clone(&second))),
            ],
        };

        assert!(!completion.is_complete().unwrap());
        assert!(completion.wait().is_err());

        first.store(true, Ordering::Release);
        assert!(!completion.is_complete().unwrap());

        second.store(true, Ordering::Release);
        assert!(completion.is_complete().unwrap());
        assert!(completion.wait().is_ok());
    }

    #[test]
    fn range_allocator_reuses_and_coalesces_adjacent_blocks() {
        let mut allocator = RangeAllocator::default();
        let first = allocator.alloc(4).unwrap();
        let second = allocator.alloc(4).unwrap();

        allocator.free(first);
        allocator.free(second);

        assert_eq!(allocator.total_free(), 8);
        assert_eq!(allocator.largest_free_block(), 8);
        let reused = allocator.alloc(8).unwrap();
        assert_eq!(reused, Allocation::new(0, 8));
        assert_eq!(allocator.total_free(), 0);
        assert_eq!(allocator.capacity(), 8);
    }

    #[test]
    fn range_allocator_detects_fragmentation() {
        let mut allocator = RangeAllocator::default();
        let first = allocator.alloc(4).unwrap();
        let _middle = allocator.alloc(4).unwrap();
        let third = allocator.alloc(4).unwrap();
        allocator.free(first);
        allocator.free(third);

        assert!(allocator.is_fragmented_for(8));
        assert!(!allocator.is_fragmented_for(4));
    }

    #[test]
    fn coalesce_upload_ranges_merges_adjacent_and_unions_metadata() {
        let uploads = vec![
            UploadRange {
                dest: 0,
                data: vec![1u32, 2],
                meta: vec![1u32],
            },
            UploadRange {
                dest: 2,
                data: vec![3, 4],
                meta: vec![2],
            },
            UploadRange {
                dest: 8,
                data: vec![5],
                meta: vec![3],
            },
        ];

        let merged =
            coalesce_upload_ranges(uploads, |meta, other| meta.extend(other.iter().copied()));

        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].dest, 0);
        assert_eq!(merged[0].data, vec![1, 2, 3, 4]);
        assert_eq!(merged[0].meta, vec![1, 2]);
        assert_eq!(merged[1].meta, vec![3]);
    }

    #[test]
    fn coalesce_upload_ranges_keeps_overlapping_ranges_separate() {
        let uploads = vec![
            UploadRange {
                dest: 0,
                data: vec![1u32, 2, 3, 4],
                meta: 0u32,
            },
            UploadRange {
                dest: 2,
                data: vec![5, 6],
                meta: 1,
            },
        ];

        let merged = coalesce_upload_ranges(uploads, |_, _| {});

        assert_eq!(merged.len(), 2);
    }

    #[test]
    fn batch_upload_builder_converts_element_offsets_to_bytes() {
        let device = MockDevice::default();
        let buffer = GpuBuffer::<u32>::new(&device, 16, test_usage()).unwrap();
        let data = [1u32, 2];
        let handle = buffer.handle();

        let mut builder = BatchUploadBuilder::new();
        builder.push(&buffer, 4, &data).unwrap();
        builder.submit(&device).unwrap();

        assert_eq!(device.uploads(), vec![(handle.raw(), 16, 8)]);
    }

    #[test]
    fn batch_upload_builder_rejects_ranges_beyond_capacity() {
        let device = MockDevice::default();
        let buffer = GpuBuffer::<u32>::new(&device, 4, test_usage()).unwrap();
        let data = [1u32, 2];
        let mut builder = BatchUploadBuilder::new();

        assert_eq!(
            builder.push(&buffer, 3, &data),
            Err(GpuError::RangeOutOfBounds {
                start: 3,
                end: 5,
                capacity: 4,
            })
        );
    }

    #[test]
    fn diff_u32_ranges_coalesces_and_zero_fills_trailing_words() {
        let words = |values: &[u32]| bytemuck::cast_slice(values).to_vec();

        assert_eq!(
            diff_u32_ranges(&words(&[1, 2, 3]), &words(&[1, 9, 3])),
            vec![(1, 2)]
        );
        assert_eq!(
            diff_u32_ranges(&words(&[1, 2, 3, 4, 5]), &words(&[9, 9, 3, 9, 5])),
            vec![(0, 2), (3, 4)]
        );
        assert_eq!(
            diff_u32_ranges(&words(&[1, 2, 3, 4]), &words(&[1, 2])),
            vec![(2, 4)]
        );
        assert_eq!(diff_u32_ranges(&[], &words(&[7, 8])), vec![(0, 2)]);
    }

    #[test]
    fn in_flight_tracker_drops_completed_prefix_while_newest_pending() {
        let first = Arc::new(AtomicBool::new(true));
        let second = Arc::new(AtomicBool::new(false));
        let third = Arc::new(AtomicBool::new(false));
        let mut tracker = InFlightTracker::default();
        tracker.push([1u32], Box::new(Pending(Arc::clone(&first))));
        tracker.push([2u32], Box::new(Pending(Arc::clone(&second))));
        tracker.push([3u32], Box::new(Pending(Arc::clone(&third))));

        tracker.prune_completed();

        assert_eq!(tracker.len(), 2);
        assert!(tracker.is_key_idle(&1).unwrap());
        assert!(!tracker.is_key_idle(&2).unwrap());

        third.store(true, Ordering::Release);
        tracker.prune_completed();

        assert_eq!(tracker.len(), 1);
        assert!(tracker.is_key_idle(&3).unwrap());
    }

    #[test]
    fn in_flight_tracker_surfaces_errors_for_the_touched_key() {
        let mut tracker = InFlightTracker::default();
        tracker.push([7u32], Box::new(ErrorCompletion));

        assert!(tracker.is_key_idle(&7).is_err());
        assert!(tracker.is_key_idle(&8).unwrap());
        assert_eq!(tracker.len(), 1);
    }

    #[test]
    fn copy_range_or_noop_skips_identity_and_zero_length_copies() {
        let device = MockDevice::default();
        let buffer = GpuBuffer::<u32>::new(&device, 8, test_usage()).unwrap();

        assert!(
            buffer
                .copy_range_or_noop(&device, 2, 2, 4)
                .unwrap()
                .is_none()
        );
        assert!(
            buffer
                .copy_range_or_noop(&device, 0, 4, 0)
                .unwrap()
                .is_none()
        );
        assert!(device.copies().is_empty());

        assert!(
            buffer
                .copy_range_or_noop(&device, 0, 4, 2)
                .unwrap()
                .is_some()
        );
        assert_eq!(device.copies().len(), 1);
    }

    #[test]
    fn growable_buffer_allocates_lazily_with_aligned_headroom() {
        let device = MockDevice::default();
        let policy = GrowthPolicy {
            headroom_divisor: 4,
            min_headroom: 4,
            max_bytes: usize::MAX,
            max_pending: 8,
        };
        let mut buffer = GrowableGpuBuffer::<u32>::new(policy);

        assert!(buffer.buffer().is_none());
        buffer.ensure_capacity(&device, 5, false).unwrap();

        assert_eq!(buffer.buffer().unwrap().capacity(), 9);
    }

    #[test]
    fn growable_buffer_polls_pending_growths_without_blocking() {
        let device = MockDevice::default();
        device.defer_completions();
        let policy = GrowthPolicy {
            headroom_divisor: 4,
            min_headroom: 4,
            max_bytes: usize::MAX,
            max_pending: 8,
        };
        let mut buffer = GrowableGpuBuffer::<u32>::new(policy);
        buffer.ensure_capacity(&device, 4, false).unwrap();
        buffer.ensure_capacity(&device, 12, true).unwrap();

        assert_eq!(buffer.pending_count(), 1);
        buffer.ensure_capacity(&device, 12, true).unwrap();
        assert_eq!(buffer.pending_count(), 1);

        device.complete_all();
        buffer.poll_pending().unwrap();
        assert_eq!(buffer.pending_count(), 0);
    }

    #[test]
    fn aligned_growth_capacity_respects_byte_budget() {
        let policy = GrowthPolicy {
            max_bytes: 64,
            ..GrowthPolicy::default()
        };
        assert_eq!(aligned_growth_capacity::<u32>(100, 0, &policy).unwrap(), 16);
    }
}
