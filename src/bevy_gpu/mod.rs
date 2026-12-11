//! Bevy GPU adapter and renderer-agnostic render-state and attachment helpers.

pub mod attachments;
pub mod bindings;
pub mod pipeline;
pub mod readback;

pub use attachments::{clear_color, clear_depth, load_color, load_depth};
pub use bindings::{CachedBindGroup, CachedBinding, EmptyBindGroup};
pub use pipeline::{color_target, depth_stencil, triangles};
pub use readback::AsyncReadback;

use crate::gpu::{GpuBufferHandle, GpuBufferUsage, GpuCompletion, GpuDevice, GpuError};
use bevy_render::render_resource::{
    Buffer, BufferDescriptor, BufferUsages, CommandEncoderDescriptor, PollType,
};
use bevy_render::renderer::{RenderDevice, RenderQueue};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

static NEXT_HANDLE: AtomicU64 = AtomicU64::new(1);

struct RegisteredBuffer {
    buffer: Buffer,
    size_bytes: usize,
    usage: BufferUsages,
}

struct StagingBuffer {
    buffer: Buffer,
    size_bytes: usize,
}

/// Bounds on how much VRAM the adapter may hold in retired/recycled buffers.
#[derive(Clone, Copy, Debug)]
pub struct GpuPoolLimits {
    pub max_buffers: usize,
    pub max_bytes: usize,
    pub max_single_buffer_bytes: usize,
}

impl Default for GpuPoolLimits {
    fn default() -> Self {
        Self {
            max_buffers: 4,
            max_bytes: 128 * 1024 * 1024,
            max_single_buffer_bytes: 64 * 1024 * 1024,
        }
    }
}

/// A [`GpuDevice`] implementation backed by Bevy's render device and queue.
///
/// Construct this in the render world with its `RenderDevice` and `RenderQueue` resources:
///
/// ```ignore
/// let gpu = BevyGpuDevice::new((*render_device).clone(), (*render_queue).clone());
/// let gpu_buffer = GpuBuffer::<u32>::new(&gpu, 256, usage)?;
/// let render_buffer = gpu.buffer(gpu_buffer.handle())?;
/// ```
/// Handles returned by this adapter are IDs into a synchronized resource registry and should
/// only be passed back to the same adapter instance.
///
/// Retired buffers are kept alive until [`GpuDevice::flush_retired_buffers`] is called at a safe
/// point, such as after a frame boundary. At that point eligible buffers are moved into a bounded
/// reusable pool so subsequent allocations can recycle VRAM instead of requesting more. Pool size
/// is limited by [`GpuPoolLimits`]; large buffers from a growth ladder are not retained. Buffer
/// growth does not destroy GPU allocations that may still be referenced by in-flight work.
///
/// Batched uploads use one grow-only staging buffer, kept for the lifetime of the adapter, so a
/// flush needs a single `write_buffer` and a single command-buffer submission.
///
/// Completion polling is available on native and WebGPU targets. `wait` blocks through Bevy's
/// device polling on native targets; on WebGPU it returns
/// [`GpuError::BlockingWaitUnsupported`] until the queue callback has completed, since blocking
/// the browser event loop would prevent that callback from running.
pub struct BevyGpuDevice {
    render_device: RenderDevice,
    render_queue: RenderQueue,
    buffers: Mutex<HashMap<u64, RegisteredBuffer>>,
    retired_buffers: Mutex<Vec<RegisteredBuffer>>,
    recycled_buffers: Mutex<Vec<RegisteredBuffer>>,
    pool_limits: Mutex<GpuPoolLimits>,
    staging_buffer: Mutex<Option<StagingBuffer>>,
}

impl BevyGpuDevice {
    pub fn new(render_device: RenderDevice, render_queue: RenderQueue) -> Self {
        Self::with_pool_limits(render_device, render_queue, GpuPoolLimits::default())
    }

    /// Constructs the adapter with custom bounds on retained/recycled buffers.
    pub fn with_pool_limits(
        render_device: RenderDevice,
        render_queue: RenderQueue,
        pool_limits: GpuPoolLimits,
    ) -> Self {
        Self {
            render_device,
            render_queue,
            buffers: Mutex::new(HashMap::new()),
            retired_buffers: Mutex::new(Vec::new()),
            recycled_buffers: Mutex::new(Vec::new()),
            pool_limits: Mutex::new(pool_limits),
            staging_buffer: Mutex::new(None),
        }
    }

    /// Updates the pool limits. Excess pooled buffers are dropped immediately.
    pub fn set_pool_limits(&self, limits: GpuPoolLimits) {
        *self.pool_limits.lock().unwrap() = limits;
        let mut pool = self.recycled_buffers.lock().unwrap();
        trim_pool(&mut pool, limits, |entry: &RegisteredBuffer| {
            entry.size_bytes
        });
    }

    /// Clones a Bevy buffer resource for use in render bindings or command encoders.
    /// The returned clone shares the same underlying GPU allocation.
    pub fn buffer(&self, handle: GpuBufferHandle) -> Result<Buffer, GpuError> {
        let buffers = self
            .buffers
            .lock()
            .map_err(|_| GpuError::Backend("GPU buffer registry lock poisoned".into()))?;
        buffers
            .get(&handle.raw())
            .map(|registered| registered.buffer.clone())
            .ok_or_else(|| GpuError::Backend(format!("unknown GPU buffer handle {}", handle.raw())))
    }

    fn completion(&self) -> Box<dyn GpuCompletion> {
        let complete = Arc::new(AtomicBool::new(false));
        let callback_flag = Arc::clone(&complete);
        self.render_queue
            .on_submitted_work_done(move || callback_flag.store(true, Ordering::Release));
        Box::new(BevyGpuCompletion {
            render_device: self.render_device.clone(),
            complete,
        })
    }

    /// Returns a reusable upload staging buffer with at least `required_bytes` capacity.
    ///
    /// The allocation grows geometrically and is never shrunk. The previous buffer is dropped;
    /// wgpu keeps it alive until in-flight work referencing it completes.
    fn staging_buffer(&self, required_bytes: usize) -> Result<Buffer, GpuError> {
        let mut staging = self
            .staging_buffer
            .lock()
            .map_err(|_| GpuError::Backend("upload staging buffer lock poisoned".into()))?;
        if let Some(existing) = staging.as_ref() {
            if existing.size_bytes >= required_bytes {
                return Ok(existing.buffer.clone());
            }
        }
        let size_bytes = match staging
            .as_ref()
            .and_then(|existing| existing.size_bytes.checked_mul(2))
        {
            Some(doubled) => doubled.max(required_bytes),
            None => required_bytes,
        };
        let size = u64::try_from(size_bytes).map_err(|_| GpuError::CapacityOverflow)?;
        let max_buffer_size = self.render_device.limits().max_buffer_size;
        if size > max_buffer_size {
            return Err(GpuError::Backend(format!(
                "upload staging buffer size {size} exceeds Bevy device limit {max_buffer_size}"
            )));
        }
        let buffer = self.render_device.create_buffer(&BufferDescriptor {
            label: Some("sns_helper batched upload staging"),
            size,
            usage: BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        *staging = Some(StagingBuffer {
            buffer: buffer.clone(),
            size_bytes,
        });
        Ok(buffer)
    }

    /// Moves retired GPU buffers into the reusable pool. Call at a safe point after GPU work that
    /// may reference retired buffers has completed, such as after a frame boundary.
    pub fn compact(&self) -> Result<(), GpuError> {
        <Self as GpuDevice>::flush_retired_buffers(self)
    }

    /// Drops all pooled buffers, truly releasing their GPU memory. Use when VRAM must be
    /// reclaimed and buffer reuse is not desired.
    pub fn trim_recycled_buffers(&self) -> Result<(), GpuError> {
        self.recycled_buffers
            .lock()
            .map_err(|_| GpuError::Backend("recycled GPU buffer pool lock poisoned".into()))?
            .clear();
        Ok(())
    }
}

struct BevyGpuCompletion {
    render_device: RenderDevice,
    complete: Arc<AtomicBool>,
}

impl GpuCompletion for BevyGpuCompletion {
    fn is_complete(&self) -> Result<bool, GpuError> {
        if self.complete.load(Ordering::Acquire) {
            return Ok(true);
        }
        self.render_device
            .poll(PollType::Poll)
            .map_err(|error| GpuError::Backend(error.to_string()))?;
        Ok(self.complete.load(Ordering::Acquire))
    }

    fn wait(&self) -> Result<(), GpuError> {
        if self.complete.load(Ordering::Acquire) {
            return Ok(());
        }
        #[cfg(target_arch = "wasm32")]
        {
            Err(GpuError::BlockingWaitUnsupported)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.render_device
                .poll(PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .map_err(|error| GpuError::Backend(error.to_string()))?;
            if self.complete.load(Ordering::Acquire) {
                Ok(())
            } else {
                Err(GpuError::Backend(
                    "GPU poll returned before completion callback ran".into(),
                ))
            }
        }
    }
}

impl GpuDevice for BevyGpuDevice {
    fn create_buffer(
        &self,
        size_bytes: usize,
        usage: GpuBufferUsage,
    ) -> Result<GpuBufferHandle, GpuError> {
        if size_bytes == 0 {
            return Err(GpuError::Backend(
                "Bevy GPU buffers must have non-zero size".into(),
            ));
        }
        let size = u64::try_from(size_bytes).map_err(|_| GpuError::CapacityOverflow)?;
        let bevy_usage = convert_usage(usage)?;
        let max_buffer_size = self.render_device.limits().max_buffer_size;
        if size > max_buffer_size {
            return Err(GpuError::Backend(format!(
                "buffer size {size} exceeds Bevy device limit {max_buffer_size}"
            )));
        }

        let id = allocate_handle_id()?;
        let recycled = {
            let mut pool = self
                .recycled_buffers
                .lock()
                .map_err(|_| GpuError::Backend("recycled GPU buffer pool lock poisoned".into()))?;
            let index = pool
                .iter()
                .enumerate()
                .filter(|(_, entry)| entry.size_bytes >= size_bytes && entry.usage == bevy_usage)
                .min_by_key(|(_, entry)| entry.size_bytes)
                .map(|(index, _)| index);
            index.map(|index| pool.remove(index))
        };
        let registered = match recycled {
            Some(entry) => entry,
            None => RegisteredBuffer {
                buffer: self.render_device.create_buffer(&BufferDescriptor {
                    label: Some("sns_helper GPU buffer"),
                    size,
                    usage: bevy_usage,
                    mapped_at_creation: false,
                }),
                size_bytes,
                usage: bevy_usage,
            },
        };
        let mut buffers = self
            .buffers
            .lock()
            .map_err(|_| GpuError::Backend("GPU buffer registry lock poisoned".into()))?;
        buffers.insert(id, registered);
        Ok(GpuBufferHandle::new(id))
    }

    fn destroy_buffer(&self, handle: GpuBufferHandle) -> Result<(), GpuError> {
        let removed = self
            .buffers
            .lock()
            .map_err(|_| GpuError::Backend("GPU buffer registry lock poisoned".into()))?
            .remove(&handle.raw());
        removed
            .map(drop)
            .ok_or_else(|| GpuError::Backend(format!("unknown GPU buffer handle {}", handle.raw())))
    }

    fn upload_buffer(
        &self,
        handle: GpuBufferHandle,
        offset_bytes: usize,
        data: &[u8],
    ) -> Result<Box<dyn GpuCompletion>, GpuError> {
        validate_copy_alignment(offset_bytes, data.len())?;
        let offset = u64::try_from(offset_bytes).map_err(|_| GpuError::CapacityOverflow)?;
        let buffers = self
            .buffers
            .lock()
            .map_err(|_| GpuError::Backend("GPU buffer registry lock poisoned".into()))?;
        let registered = buffers.get(&handle.raw()).ok_or_else(|| {
            GpuError::Backend(format!("unknown GPU buffer handle {}", handle.raw()))
        })?;
        if !registered.usage.contains(BufferUsages::COPY_DST) {
            return Err(GpuError::MissingUsage("transfer_dst"));
        }
        let end = offset_bytes
            .checked_add(data.len())
            .ok_or(GpuError::CapacityOverflow)?;
        if end > registered.size_bytes {
            return Err(GpuError::RangeOutOfBounds {
                start: offset_bytes,
                end,
                capacity: registered.size_bytes,
            });
        }
        if data.is_empty() {
            return Ok(Box::new(ImmediateCompletion));
        }
        self.render_queue
            .write_buffer(&registered.buffer, offset, data);
        self.render_queue.submit([]);
        Ok(self.completion())
    }

    fn upload_ranges_batch(
        &self,
        uploads: &[(GpuBufferHandle, usize, &[u8])],
    ) -> Result<Box<dyn GpuCompletion>, GpuError> {
        if uploads.is_empty() {
            return Ok(Box::new(ImmediateCompletion));
        }

        let buffers = self
            .buffers
            .lock()
            .map_err(|_| GpuError::Backend("GPU buffer registry lock poisoned".into()))?;
        let (copies, total_bytes) = plan_batch(uploads, |handle| {
            buffers
                .get(&handle.raw())
                .map(|entry| (entry.size_bytes, entry.usage))
        })?;
        if copies.is_empty() {
            return Ok(Box::new(ImmediateCompletion));
        }
        let destinations = copies
            .into_iter()
            .map(|copy| {
                let buffer = buffers
                    .get(&copy.handle.raw())
                    .ok_or_else(|| {
                        GpuError::Backend(format!(
                            "unknown GPU buffer handle {}",
                            copy.handle.raw()
                        ))
                    })?
                    .buffer
                    .clone();
                Ok((buffer, copy))
            })
            .collect::<Result<Vec<_>, GpuError>>()?;
        drop(buffers);

        let staging = self.staging_buffer(total_bytes)?;
        let mut packed = Vec::with_capacity(total_bytes);
        for &(_, _, data) in uploads {
            packed.extend_from_slice(data);
        }
        self.render_queue.write_buffer(&staging, 0, &packed);

        let mut encoder = self
            .render_device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("sns_helper batched upload copy"),
            });
        for (destination, copy) in &destinations {
            encoder.copy_buffer_to_buffer(
                &staging,
                copy.staging_offset,
                destination,
                copy.dst_offset,
                copy.size,
            );
        }
        self.render_queue.submit([encoder.finish()]);
        Ok(self.completion())
    }

    fn copy_buffer(
        &self,
        src: GpuBufferHandle,
        src_offset_bytes: usize,
        dst: GpuBufferHandle,
        dst_offset_bytes: usize,
        size_bytes: usize,
    ) -> Result<Box<dyn GpuCompletion>, GpuError> {
        validate_copy_alignment(src_offset_bytes, size_bytes)?;
        validate_copy_alignment(dst_offset_bytes, size_bytes)?;
        let src_end = src_offset_bytes
            .checked_add(size_bytes)
            .ok_or(GpuError::CapacityOverflow)?;
        let dst_end = dst_offset_bytes
            .checked_add(size_bytes)
            .ok_or(GpuError::CapacityOverflow)?;
        let buffers = self
            .buffers
            .lock()
            .map_err(|_| GpuError::Backend("GPU buffer registry lock poisoned".into()))?;
        let source = buffers
            .get(&src.raw())
            .ok_or_else(|| GpuError::Backend(format!("unknown GPU buffer handle {}", src.raw())))?;
        let destination = buffers
            .get(&dst.raw())
            .ok_or_else(|| GpuError::Backend(format!("unknown GPU buffer handle {}", dst.raw())))?;
        if !source.usage.contains(BufferUsages::COPY_SRC) {
            return Err(GpuError::MissingUsage("transfer_src"));
        }
        if !destination.usage.contains(BufferUsages::COPY_DST) {
            return Err(GpuError::MissingUsage("transfer_dst"));
        }
        validate_byte_range(src_offset_bytes, src_end, source.size_bytes)?;
        validate_byte_range(dst_offset_bytes, dst_end, destination.size_bytes)?;
        if size_bytes == 0 {
            return Ok(Box::new(ImmediateCompletion));
        }

        let mut encoder = self
            .render_device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("sns_helper GPU buffer copy"),
            });
        if src.raw() == dst.raw() {
            if src_offset_bytes < dst_end && dst_offset_bytes < src_end {
                return Err(GpuError::OverlappingCopy {
                    src_start: src_offset_bytes,
                    dst_start: dst_offset_bytes,
                    len: size_bytes,
                });
            }
            let size = u64::try_from(size_bytes).map_err(|_| GpuError::CapacityOverflow)?;
            let temporary = self.render_device.create_buffer(&BufferDescriptor {
                label: Some("sns_helper same-buffer copy staging"),
                size,
                usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            encoder.copy_buffer_to_buffer(
                &source.buffer,
                u64::try_from(src_offset_bytes).map_err(|_| GpuError::CapacityOverflow)?,
                &temporary,
                0,
                size,
            );
            encoder.copy_buffer_to_buffer(
                &temporary,
                0,
                &destination.buffer,
                u64::try_from(dst_offset_bytes).map_err(|_| GpuError::CapacityOverflow)?,
                size,
            );
            self.render_queue.submit([encoder.finish()]);
            drop(temporary);
        } else {
            encoder.copy_buffer_to_buffer(
                &source.buffer,
                u64::try_from(src_offset_bytes).map_err(|_| GpuError::CapacityOverflow)?,
                &destination.buffer,
                u64::try_from(dst_offset_bytes).map_err(|_| GpuError::CapacityOverflow)?,
                u64::try_from(size_bytes).map_err(|_| GpuError::CapacityOverflow)?,
            );
            self.render_queue.submit([encoder.finish()]);
        }
        drop(buffers);
        Ok(self.completion())
    }

    fn retire_buffer(&self, handle: GpuBufferHandle) -> Result<(), GpuError> {
        let registered = self
            .buffers
            .lock()
            .map_err(|_| GpuError::Backend("GPU buffer registry lock poisoned".into()))?
            .remove(&handle.raw())
            .ok_or_else(|| {
                GpuError::Backend(format!("unknown GPU buffer handle {}", handle.raw()))
            })?;
        let limits = *self
            .pool_limits
            .lock()
            .map_err(|_| GpuError::Backend("pool limits lock poisoned".into()))?;
        {
            let mut retired = self.retired_buffers.lock().map_err(|_| {
                GpuError::Backend("retired GPU buffer registry lock poisoned".into())
            })?;
            retired.push(registered);
            trim_pool(&mut retired, limits, |entry: &RegisteredBuffer| {
                entry.size_bytes
            });
        }
        Ok(())
    }

    fn flush_retired_buffers(&self) -> Result<(), GpuError> {
        let limits = *self
            .pool_limits
            .lock()
            .map_err(|_| GpuError::Backend("pool limits lock poisoned".into()))?;
        let drained: Vec<_> = self
            .retired_buffers
            .lock()
            .map_err(|_| GpuError::Backend("retired GPU buffer registry lock poisoned".into()))?
            .drain(..)
            .collect();
        {
            let mut pool = self
                .recycled_buffers
                .lock()
                .map_err(|_| GpuError::Backend("recycled GPU buffer pool lock poisoned".into()))?;
            pool.extend(drained);
            trim_pool(&mut pool, limits, |entry: &RegisteredBuffer| {
                entry.size_bytes
            });
        }
        Ok(())
    }
}

struct ImmediateCompletion;
impl GpuCompletion for ImmediateCompletion {
    fn is_complete(&self) -> Result<bool, GpuError> {
        Ok(true)
    }
    fn wait(&self) -> Result<(), GpuError> {
        Ok(())
    }
}

fn validate_copy_alignment(offset: usize, size: usize) -> Result<(), GpuError> {
    const ALIGNMENT: usize = 4;
    if offset % ALIGNMENT != 0 || size % ALIGNMENT != 0 {
        return Err(GpuError::Backend(format!(
            "Bevy GPU buffer offsets and sizes must be multiples of {ALIGNMENT} bytes"
        )));
    }
    Ok(())
}

#[derive(Debug)]
struct BatchCopy {
    handle: GpuBufferHandle,
    dst_offset: u64,
    staging_offset: u64,
    size: u64,
}

fn plan_batch(
    uploads: &[(GpuBufferHandle, usize, &[u8])],
    lookup: impl Fn(GpuBufferHandle) -> Option<(usize, BufferUsages)>,
) -> Result<(Vec<BatchCopy>, usize), GpuError> {
    let mut copies = Vec::with_capacity(uploads.len());
    let mut staging_offset = 0usize;
    for &(handle, offset_bytes, data) in uploads {
        validate_copy_alignment(offset_bytes, data.len())?;
        let (capacity, usage) = lookup(handle).ok_or_else(|| {
            GpuError::Backend(format!("unknown GPU buffer handle {}", handle.raw()))
        })?;
        if !usage.contains(BufferUsages::COPY_DST) {
            return Err(GpuError::MissingUsage("transfer_dst"));
        }
        let end = offset_bytes
            .checked_add(data.len())
            .ok_or(GpuError::CapacityOverflow)?;
        if end > capacity {
            return Err(GpuError::RangeOutOfBounds {
                start: offset_bytes,
                end,
                capacity,
            });
        }
        if data.is_empty() {
            continue;
        }
        copies.push(BatchCopy {
            handle,
            dst_offset: u64::try_from(offset_bytes).map_err(|_| GpuError::CapacityOverflow)?,
            staging_offset: u64::try_from(staging_offset)
                .map_err(|_| GpuError::CapacityOverflow)?,
            size: u64::try_from(data.len()).map_err(|_| GpuError::CapacityOverflow)?,
        });
        staging_offset = staging_offset
            .checked_add(data.len())
            .ok_or(GpuError::CapacityOverflow)?;
    }
    Ok((copies, staging_offset))
}

fn allocate_handle_id() -> Result<u64, GpuError> {
    let mut current = NEXT_HANDLE.load(Ordering::Relaxed);
    loop {
        let next = current.checked_add(1).ok_or(GpuError::CapacityOverflow)?;
        match NEXT_HANDLE.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed)
        {
            Ok(_) => return Ok(current),
            Err(actual) => current = actual,
        }
    }
}

fn convert_usage(usage: GpuBufferUsage) -> Result<BufferUsages, GpuError> {
    let mut converted = BufferUsages::empty();
    if usage.storage {
        converted |= BufferUsages::STORAGE;
    }
    if usage.transfer_src {
        converted |= BufferUsages::COPY_SRC;
    }
    if usage.transfer_dst {
        converted |= BufferUsages::COPY_DST;
    }
    if converted.is_empty() {
        return Err(GpuError::Backend(
            "Bevy GPU buffers require at least one usage flag".into(),
        ));
    }
    Ok(converted)
}

fn validate_byte_range(start: usize, end: usize, capacity: usize) -> Result<(), GpuError> {
    if end > capacity {
        return Err(GpuError::RangeOutOfBounds {
            start,
            end,
            capacity,
        });
    }
    Ok(())
}

/// Drops buffers that are too large to pool, trims oldest-first til the pool fits count and byte budgets.
fn trim_pool<T>(pool: &mut Vec<T>, limits: GpuPoolLimits, size_of: impl Fn(&T) -> usize) {
    pool.retain(|entry| size_of(entry) <= limits.max_single_buffer_bytes);
    let mut total: usize = pool
        .iter()
        .fold(0, |sum, entry| sum.saturating_add(size_of(entry)));
    while !pool.is_empty() && (pool.len() > limits.max_buffers || total > limits.max_bytes) {
        let removed = pool.remove(0);
        total = total.saturating_sub(size_of(&removed));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lookup(
        capacity: usize,
        usage: BufferUsages,
    ) -> impl Fn(GpuBufferHandle) -> Option<(usize, BufferUsages)> {
        move |_| Some((capacity, usage))
    }

    #[test]
    fn plan_batch_rejects_unaligned_offset() {
        let data = [0u8; 4];

        let error = plan_batch(
            &[(GpuBufferHandle::new(1), 2, &data)],
            lookup(16, BufferUsages::COPY_DST),
        )
        .unwrap_err();

        assert!(error.to_string().contains("multiples of 4"));
    }

    #[test]
    fn plan_batch_rejects_unknown_handle() {
        let data = [0u8; 4];

        let error = plan_batch(&[(GpuBufferHandle::new(7), 0, &data)], |_| None).unwrap_err();

        assert_eq!(
            error,
            GpuError::Backend("unknown GPU buffer handle 7".into())
        );
    }

    #[test]
    fn plan_batch_rejects_destination_without_copy_dst() {
        let data = [0u8; 4];

        let error = plan_batch(
            &[(GpuBufferHandle::new(1), 0, &data)],
            lookup(16, BufferUsages::COPY_SRC),
        )
        .unwrap_err();

        assert_eq!(error, GpuError::MissingUsage("transfer_dst"));
    }

    #[test]
    fn plan_batch_rejects_range_beyond_destination_capacity() {
        let data = [0u8; 8];

        let error = plan_batch(
            &[(GpuBufferHandle::new(1), 12, &data)],
            lookup(16, BufferUsages::COPY_DST),
        )
        .unwrap_err();

        assert_eq!(
            error,
            GpuError::RangeOutOfBounds {
                start: 12,
                end: 20,
                capacity: 16,
            }
        );
    }

    #[test]
    fn plan_batch_packs_nonempty_payloads_contiguously() {
        let first = [1u8; 4];
        let empty: [u8; 0] = [];
        let second = [2u8; 8];

        let (copies, total) = plan_batch(
            &[
                (GpuBufferHandle::new(1), 0, &first),
                (GpuBufferHandle::new(2), 8, &empty),
                (GpuBufferHandle::new(3), 4, &second),
            ],
            lookup(16, BufferUsages::COPY_DST),
        )
        .unwrap();

        assert_eq!(total, 12);
        assert_eq!(copies.len(), 2);
        assert_eq!(
            copies
                .iter()
                .map(|copy| (copy.staging_offset, copy.dst_offset, copy.size))
                .collect::<Vec<_>>(),
            vec![(0, 0, 4), (4, 4, 8)]
        );
    }
}
