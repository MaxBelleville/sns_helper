//! Non-blocking multi-frame staging-buffer readback.

use bevy_render::render_resource::{
    Buffer, BufferAsyncError, BufferDescriptor, BufferUsages, MapMode, PollType,
};
use bevy_render::renderer::RenderDevice;
use std::sync::Mutex;
use std::sync::mpsc::{self, Receiver};

/// Frame/state transitions of [`AsyncReadback`], kept separate so they can be
/// tested without a GPU device.
#[derive(Debug, Default)]
struct ReadbackState {
    copy_done: bool,
    map_requested: bool,
    frames_waited: u32,
}

impl ReadbackState {
    fn can_copy(&self) -> bool {
        !self.copy_done && !self.map_requested
    }

    fn mark_copied(&mut self) {
        self.copy_done = true;
        self.map_requested = false;
        self.frames_waited = 0;
    }

    fn advance_frame(&mut self) {
        if self.copy_done {
            self.frames_waited = self.frames_waited.saturating_add(1);
        }
    }

    fn should_request_map(&self) -> bool {
        self.copy_done && !self.map_requested && self.frames_waited >= 2
    }

    fn mark_map_requested(&mut self) {
        self.map_requested = true;
    }

    fn has_pending_map(&self) -> bool {
        self.copy_done && self.map_requested
    }

    fn reset(&mut self) {
        self.copy_done = false;
        self.map_requested = false;
        self.frames_waited = 0;
    }
}

/// A reusable `MAP_READ | COPY_DST` buffer plus the state machine that waits two
/// frames after a copy submission before mapping it. Polling is non-blocking:
/// each call advances the state by at most one map request / one `poll`.
#[derive(Debug)]
pub struct AsyncReadback {
    buffer: Buffer,
    state: ReadbackState,
    receiver: Option<Mutex<Receiver<Result<(), BufferAsyncError>>>>,
    last_error: Option<String>,
}

impl AsyncReadback {
    pub fn new(device: &RenderDevice, label: &'static str, size: u64) -> Self {
        Self {
            buffer: device.create_buffer(&BufferDescriptor {
                label: Some(label),
                size,
                usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            state: ReadbackState::default(),
            receiver: None,
            last_error: None,
        }
    }

    /// Staging buffer handle for encoding `copy_buffer_to_buffer` into it.
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// True when no copy is armed and no map is pending, so the caller may
    /// encode another copy into the staging buffer.
    pub fn can_copy(&self) -> bool {
        self.state.can_copy()
    }

    /// Arms the readback after a copy was submitted. The map is requested after
    /// two subsequent poll calls so the buffer is not mapped while a copy might
    /// still be in flight.
    pub fn mark_copied(&mut self) {
        self.state.mark_copied();
        self.last_error = None;
    }

    /// Descriptive text for the last failed poll/map attempt, if any. This is
    /// for caller-side diagnostics; the helper itself never logs.
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    /// Advances the readback by one frame, returning the mapped bytes once the
    /// buffer is available. Returns `None` while waiting or after an error.
    pub fn poll_bytes(&mut self, device: &RenderDevice, label: &str) -> Option<Vec<u8>> {
        if !self.state.copy_done {
            return None;
        }
        self.state.advance_frame();
        if self.state.should_request_map() {
            let (sender, receiver) = mpsc::channel();
            device.map_buffer(&self.buffer.slice(..), MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            self.receiver = Some(Mutex::new(receiver));
            self.state.mark_map_requested();
        }
        if !self.state.has_pending_map() {
            return None;
        }
        let receiver = self.receiver.take()?;

        if let Err(error) = device.poll(PollType::Poll) {
            self.last_error = Some(format!("{label} readback poll failed: {error:?}"));
            self.state.reset();
            return None;
        }

        let outcome = match receiver.lock() {
            Ok(guard) => match guard.try_recv() {
                Ok(Ok(())) => Ok(true),
                Ok(Err(error)) => Err(format!("{error:?}")),
                Err(mpsc::TryRecvError::Empty) => Ok(false),
                Err(mpsc::TryRecvError::Disconnected) => Err("channel disconnected".to_owned()),
            },
            Err(_) => Err("mutex poisoned".to_owned()),
        };

        match outcome {
            Ok(true) => {
                let range = match self.buffer.get_mapped_range(..) {
                    Ok(range) => range,
                    Err(error) => {
                        self.last_error = Some(format!(
                            "{label} readback get_mapped_range failed: {error:?}"
                        ));
                        self.state.reset();
                        return None;
                    }
                };
                let bytes = range.to_vec();
                drop(range);
                self.buffer.unmap();
                self.state.reset();
                Some(bytes)
            }
            Ok(false) => {
                self.receiver = Some(receiver);
                None
            }
            Err(error) => {
                self.last_error = Some(format!("{label} readback map failed: {error}"));
                self.state.reset();
                None
            }
        }
    }

    /// Convenience wrapper interpreting mapped bytes as little-endian `u32`
    /// words. Incomplete trailing bytes are ignored.
    pub fn poll_u32_words(&mut self, device: &RenderDevice, label: &str) -> Option<Vec<u32>> {
        let bytes = self.poll_bytes(device, label)?;
        Some(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| u32::from_le_bytes(*chunk))
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn can_copy_only_while_idle() {
        let mut state = ReadbackState::default();
        assert!(state.can_copy());

        state.mark_copied();
        assert!(!state.can_copy());

        state.reset();
        assert!(state.can_copy());
    }

    #[test]
    fn map_is_requested_after_two_polled_frames() {
        let mut state = ReadbackState::default();
        state.mark_copied();

        state.advance_frame();
        assert!(!state.should_request_map());
        state.advance_frame();
        assert!(state.should_request_map());

        state.mark_map_requested();
        assert!(!state.should_request_map());
        assert!(state.has_pending_map());
    }

    #[test]
    fn reset_clears_pending_map_state() {
        let mut state = ReadbackState::default();
        state.mark_copied();
        state.advance_frame();
        state.advance_frame();
        state.mark_map_requested();

        state.reset();

        assert!(state.can_copy());
        assert!(!state.has_pending_map());
        assert_eq!(state.frames_waited, 0);
    }
}
