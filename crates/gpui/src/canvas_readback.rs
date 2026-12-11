//! Bounded asynchronous RGBA8 readback for an intermediate Canvas stage.

use crate::Size;
use std::{
    future::poll_fn,
    sync::{Arc, Mutex},
    task::{Poll, Waker},
};

const MAX_BYTES: usize = 16 * 1024 * 1024;
const ROW_ALIGNMENT: usize = 256;

/// Tightly packed, top-origin RGBA8 shader output.
#[derive(Debug)]
pub struct CanvasReadbackImage {
    /// Width and height in texels.
    pub size: Size<u32>,
    /// Four consecutive bytes per texel with no row padding.
    pub rgba: Vec<u8>,
}

type ReadbackResult = Result<CanvasReadbackImage, String>;

enum State {
    Ready(Option<Waker>),
    InFlight(Option<Waker>),
    Complete(ReadbackResult),
    Taken,
}

/// One asynchronous read of an RGBA8 scratch stage. Clones share the same
/// request, so a cached capture replay submits a GPU copy at most once.
#[derive(Clone)]
pub struct CanvasStageReadback {
    stage: usize,
    state: Arc<Mutex<State>>,
}

impl std::fmt::Debug for CanvasStageReadback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CanvasStageReadback")
            .field("stage", &self.stage)
            .finish_non_exhaustive()
    }
}

impl CanvasStageReadback {
    /// Creates a request for the given intermediate stage index.
    pub fn new(stage: usize) -> Self {
        Self {
            stage,
            state: Arc::new(Mutex::new(State::Ready(None))),
        }
    }

    /// The intermediate stage to copy.
    pub fn stage(&self) -> usize {
        self.stage
    }

    /// Maximum-copy row pitch, rounded to the native WGPU alignment.
    pub fn row_pitch(size: Size<u32>) -> Option<usize> {
        if size.width == 0 || size.height == 0 {
            return None;
        }
        let row = (size.width as usize).checked_mul(4)?;
        let aligned = row.checked_add(ROW_ALIGNMENT - 1)? & !(ROW_ALIGNMENT - 1);
        (aligned.checked_mul(size.height as usize)? <= MAX_BYTES).then_some(aligned)
    }

    /// Staging allocation after row alignment, if this size fits the budget.
    pub fn bytes(size: Size<u32>) -> Option<usize> {
        Self::row_pitch(size)?.checked_mul(size.height as usize)
    }

    /// Waits for the single consumer result. This does not block a render thread.
    pub async fn wait(&self) -> ReadbackResult {
        poll_fn(|cx| {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            match &mut *state {
                State::Ready(waker) | State::InFlight(waker) => {
                    *waker = Some(cx.waker().clone());
                    Poll::Pending
                }
                State::Complete(_) => {
                    let State::Complete(result) = std::mem::replace(&mut *state, State::Taken)
                    else {
                        unreachable!()
                    };
                    Poll::Ready(result)
                }
                State::Taken => {
                    Poll::Ready(Err("Canvas stage readback was already consumed".into()))
                }
            }
        })
        .await
    }

    /// Called by the active backend just before it encodes a copy.
    #[doc(hidden)]
    pub fn begin(&self) -> Option<CanvasReadbackSubmission> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let State::Ready(waker) = &mut *state else {
            return None;
        };
        *state = State::InFlight(waker.take());
        Some(CanvasReadbackSubmission(Some(self.clone())))
    }

    /// Reports a rejected capture without racing an in-flight GPU copy.
    #[doc(hidden)]
    pub fn fail_pending(&self, error: impl Into<String>) {
        self.finish(Err(error.into()), false);
    }

    fn finish(&self, result: ReadbackResult, submitted: bool) {
        let waker = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let waker = match &mut *state {
                State::Ready(waker) if !submitted => waker.take(),
                State::InFlight(waker) if submitted => waker.take(),
                _ => return,
            };
            *state = State::Complete(result);
            waker
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }

    /// Copies mapped rows into a tight top-origin buffer.
    #[doc(hidden)]
    pub fn unpack(size: Size<u32>, pitch: usize, bytes: &[u8]) -> ReadbackResult {
        let width = (size.width as usize)
            .checked_mul(4)
            .ok_or("Canvas readback row overflow")?;
        if Self::row_pitch(size).is_none()
            || pitch < width
            || pitch
                .checked_mul(size.height as usize)
                .is_none_or(|len| bytes.len() < len)
        {
            return Err("invalid mapped Canvas readback data".into());
        }
        let mut rgba = Vec::new();
        rgba.try_reserve_exact(width * size.height as usize)
            .map_err(|_| "Canvas readback byte allocation failed")?;
        for row in bytes.chunks_exact(pitch).take(size.height as usize) {
            rgba.extend_from_slice(&row[..width]);
        }
        Ok(CanvasReadbackImage { size, rgba })
    }
}

// A renderer holds this token while GPU commands own the staging resource.
// Dropping an abandoned command wakes the consumer with an error.
#[doc(hidden)]
pub struct CanvasReadbackSubmission(Option<CanvasStageReadback>);

impl CanvasReadbackSubmission {
    pub fn complete(mut self, result: ReadbackResult) {
        if let Some(request) = self.0.take() {
            request.finish(result, true);
        }
    }
}

impl Drop for CanvasReadbackSubmission {
    fn drop(&mut self) {
        if let Some(request) = self.0.take() {
            request.finish(Err("Canvas readback submission was abandoned".into()), true);
        }
    }
}
