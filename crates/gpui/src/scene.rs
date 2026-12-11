// todo("windows"): remove
#![cfg_attr(windows, allow(dead_code))]

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    AtlasTextureId, AtlasTile, Background, Bounds, ContentMask, Corners, Edges, HitboxId, Hsla,
    NativeViewId, Path, PathTiles, Pixels, Point, Radians, ScaledPixels, SharedString, Size,
    TimedTransformation, bounds_tree::BoundsTree,
};
use smallvec::SmallVec;
use std::{
    collections::VecDeque, fmt::Debug, iter::Peekable, ops::Range, rc::Rc, slice, sync::Arc,
    time::Duration,
};

#[expect(missing_docs)]
pub type DrawOrder = u32;

/// A boolean stored as a `u32` so that GPU-facing structs contain no
/// compiler-inserted padding bytes, which would be undefined behavior to
/// reinterpret as `&[u8]` when writing instance buffers. Guaranteed to be
/// `0` or `1` by construction; shaders read it as a `u32`/`uint`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct PaddedBool32(u32);

impl From<bool> for PaddedBool32 {
    fn from(value: bool) -> Self {
        PaddedBool32(value as u32)
    }
}

impl PaddedBool32 {
    /// The wrapped boolean.
    pub fn as_bool(self) -> bool {
        self.0 != 0
    }
}

struct Layer {
    primitives: SmallVec<[Range<usize>; 1]>,
    bounds: Bounds<ScaledPixels>,
    max_kind: PrimitiveKind,
    max_shared_kind: PrimitiveKind,
    /// Whether a native view was painted in the layer, which then can't be
    /// drawn as one: what was painted after the view has to cover it.
    has_native_view: bool,
}

/// Stable identifier for a Canvas subtree capture range within a frame.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct CanvasCaptureId(pub u64);

/// Stable identifier for a custom Canvas GPU effect pass.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct CanvasEffectId(pub u64);

/// Native GPU backend driving Canvas subtree capture and custom effect passes.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum CanvasBackendKind {
    /// Apple Metal renderer (macOS / iOS).
    Metal,
    /// Windows DirectX renderer.
    DirectX,
    /// Cross-platform WGPU renderer (Linux / portable).
    Wgpu,
    /// Backend does not support native Canvas subtree capture.
    #[default]
    Unsupported,
}

/// Runtime capabilities and resource limits advertised by the active GPUI renderer.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CanvasCapabilities {
    /// Active native GPU backend kind.
    pub backend: CanvasBackendKind,
    /// Whether offscreen subtree capture is available on this backend.
    pub supports_subtree_capture: bool,
    /// Whether custom effect shader passes can sample captured subtrees.
    pub supports_custom_effects: bool,
    /// Maximum physical capture width/height in device pixels.
    pub max_capture_dimension: u32,
    /// Maximum total capture allocation budget in bytes.
    pub max_capture_bytes: usize,
    /// Maximum concurrent active captures in a single scene frame.
    pub max_active_captures: usize,
}

impl CanvasCapabilities {
    /// Default Metal capabilities on macOS Apple Silicon / Intel GPUs.
    pub const fn metal_default() -> Self {
        Self {
            backend: CanvasBackendKind::Metal,
            supports_subtree_capture: true,
            supports_custom_effects: true,
            max_capture_dimension: 4096,
            max_capture_bytes: 64 * 1024 * 1024,
            max_active_captures: 8,
        }
    }

    /// Canvas subtree capture through the native Direct3D renderer.
    pub const fn directx_default() -> Self {
        Self {
            backend: CanvasBackendKind::DirectX,
            supports_subtree_capture: true,
            supports_custom_effects: true,
            max_capture_dimension: 4096,
            max_capture_bytes: 64 * 1024 * 1024,
            max_active_captures: 8,
        }
    }

    /// Canvas subtree capture through the native WGPU renderer.
    pub const fn wgpu_default() -> Self {
        Self {
            backend: CanvasBackendKind::Wgpu,
            supports_subtree_capture: true,
            supports_custom_effects: true,
            max_capture_dimension: 4096,
            max_capture_bytes: 64 * 1024 * 1024,
            max_active_captures: 8,
        }
    }

    /// Unsupported backend capabilities (e.g. WASM or headless dummy platform).
    pub const fn unsupported() -> Self {
        Self {
            backend: CanvasBackendKind::Unsupported,
            supports_subtree_capture: false,
            supports_custom_effects: false,
            max_capture_dimension: 0,
            max_capture_bytes: 0,
            max_active_captures: 0,
        }
    }
}

/// Custom GPU shader pass executed over a captured GPUI subtree texture.
/// The texture contains premultiplied RGBA in full drawable coordinates,
/// including when the effect covers a smaller child. Convert child-local
/// sample positions to drawable coordinates before reading the capture.
/// The fragment shader must return premultiplied RGBA for source-over composition.
#[derive(Clone, Debug)]
pub struct CanvasEffectPass {
    /// Stable identifier for this effect pass instance.
    pub id: CanvasEffectId,
    /// Capture range whose offscreen texture is bound as `texture(0)`.
    pub capture_id: CanvasCaptureId,
    /// Destination bounds in scaled device pixels.
    pub bounds: Bounds<ScaledPixels>,
    /// Active content clip mask in scaled device pixels.
    pub content_mask: ContentMask<ScaledPixels>,
    /// Human-readable shader label for diagnostics and pipeline cache keys.
    pub shader_label: SharedString,
    /// Metal Shading Language source compiled on Apple backends.
    pub metal_source: Option<SharedString>,
    /// WGSL source compiled on WGPU backends. Group 0 contains the uniforms,
    /// captured texture, and sampler at bindings 0, 1, and 2 respectively.
    /// The renderer draws a fullscreen triangle, clipped to the effect bounds.
    pub wgsl_source: Option<SharedString>,
    /// HLSL source compiled on Direct3D 11. The renderer draws a clipped
    /// fullscreen triangle with the captured texture at `t0`, linear clamp
    /// sampler at `s0`, and the uniform constant buffer at `b0`.
    pub hlsl_source: Option<SharedString>,
    /// Vertex shader entry point name (e.g. `"vs_main"`).
    pub vertex_entry: SharedString,
    /// Fragment shader entry point name (e.g. `"fs_main"`).
    pub fragment_entry: SharedString,
    /// Raw std140/Metal C-aligned uniform bytes bound at `buffer(0)`.
    pub uniforms: Vec<u8>,
    /// When true, the captured base subtree remains visible beneath the effect pass.
    pub transparent_overlay: bool,
}

/// Unblended texture format for an intermediate Canvas filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CanvasStageFormat {
    /// Four normalized unsigned 8-bit channels.
    Rgba8Unorm,
    /// Four half-precision floating-point channels.
    Rgba16Float,
}

impl CanvasStageFormat {
    /// Returns the bytes in one texel, without row padding.
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgba8Unorm => 4,
            Self::Rgba16Float => 8,
        }
    }
}

/// A fullscreen shader stage in a linear Canvas filter chain.
///
/// Stage zero samples the capture as its first input. Later stages and the
/// composite sample the preceding output as their first input. The live
/// capture is also available as the second input throughout the chain.
/// The capture uses full drawable coordinates. Intermediate and history
/// textures use their declared dimensions with a local origin.
/// Metal and Direct3D 11 bind the inputs at texture indices 0 and 1. WGPU binds them at
/// group 0 bindings 1 and 3. A retained history binds the previous step at
/// texture index 2 on Metal and Direct3D 11 or group 0 binding 4 on native WGPU.
/// The sampler and uniforms use the existing Canvas ABI. Intermediate outputs
/// are written without blending. The composite uses
/// the premultiplied source-over ABI of [`CanvasEffectPass`].
#[derive(Clone, Debug)]
pub struct CanvasEffectStage {
    /// Output size in physical pixels.
    pub size: Size<u32>,
    /// Intermediate output format.
    pub format: CanvasStageFormat,
    /// Name used in diagnostics and the pipeline cache.
    pub shader_label: SharedString,
    /// Optional Metal shader.
    pub metal_source: Option<SharedString>,
    /// WGSL representation for renderers implementing this chain.
    pub wgsl_source: Option<SharedString>,
    /// HLSL representation for renderers implementing this chain.
    pub hlsl_source: Option<SharedString>,
    /// Fullscreen vertex shader entry point.
    pub vertex_entry: SharedString,
    /// Filter fragment shader entry point.
    pub fragment_entry: SharedString,
    /// Raw 16-byte-aligned shader arguments.
    pub uniforms: Vec<u8>,
}

impl CanvasEffectStage {
    /// Returns the texel payload size, excluding backend padding.
    pub fn texture_bytes(&self) -> Option<usize> {
        (self.size.width as usize)
            .checked_mul(self.size.height as usize)?
            .checked_mul(self.format.bytes_per_pixel())
    }
}

/// A live subtree capture, zero or more linear filters, and a final composition pass.
#[derive(Clone, Debug)]
pub struct CanvasEffectChain {
    /// Texture levels requested for the original subtree capture.
    pub sampling: CanvasCaptureSampling,
    /// Intermediate filters ordered from the capture to the composite.
    pub stages: Vec<CanvasEffectStage>,
    /// Final pass drawn into the normal window composition.
    pub composite: CanvasEffectPass,
}

/// Retains the result of one Canvas filter stage between simulation steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CanvasFrameHistory {
    /// Index of the intermediate stage whose output is retained.
    pub stage: usize,
    /// Starts a transparent history when changed. Use it for effect resource resets.
    pub generation: u64,
    /// Advances history when increased. Repainting the same step reads the same prior result.
    /// A lower step starts a new transparent history.
    pub step: u64,
}

/// Immutable data shared by the vertex and fragment stages of a Canvas capture.
///
/// Each record is a tightly packed group of four 32-bit floats. The native
/// backends expose the same records as an MSL `device const float4*` in
/// buffer slot 1, a read-only WGSL storage buffer at group 0 binding 5,
/// or HLSL `StructuredBuffer<float4>` at `t3`.
#[derive(Clone, Debug)]
pub struct CanvasShaderBuffer(Arc<[[f32; 4]]>);

impl CanvasShaderBuffer {
    /// Takes a shared slice so cached paint can replay the buffer without
    /// copying the data on the CPU.
    pub fn new(records: Arc<[[f32; 4]]>) -> Self {
        Self(records)
    }

    /// The tightly packed record bytes for the native renderer.
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: Records are initialized f32 arrays with no padding. Their
        // lifetime matches the shared slice, and u8 needs no additional alignment.
        unsafe { slice::from_raw_parts(self.0.as_ptr().cast(), std::mem::size_of_val(&*self.0)) }
    }
}

/// Draws an instanced triangle list in one intermediate Canvas stage.
///
/// The shader supplies positions from its vertex and instance indices. The
/// optional depth attachment uses the 0–1 range with smaller depths nearer.
/// Counterclockwise triangles are front-facing on all Canvas mesh backends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CanvasMeshDraw {
    /// Intermediate stage to draw with this geometry instead of the fullscreen triangle.
    pub stage: usize,
    /// Vertex count per instance. Each consecutive group of three is a triangle.
    pub vertices: u32,
    /// Number of instances.
    pub instances: u32,
    /// Enables depth testing and writes in this stage.
    pub depth: bool,
    /// Blends the premultiplied fragment color over earlier fragments in this stage.
    pub blend: bool,
}

/// Visual-only paint of a second subtree, sampled separately from the active child.
#[derive(Clone)]
pub struct CanvasPreviewScene(std::sync::Arc<Scene>);

impl CanvasPreviewScene {
    /// Finishes an ordinary scene for use as a visual-only Canvas input.
    pub fn from_scene(mut scene: Scene) -> Result<Self, &'static str> {
        if !scene.canvas_captures.is_empty() || !scene.native_views.is_empty() {
            return Err("Canvas preview requires ordinary GPUI paint without nested captures");
        }
        scene.finish();
        Ok(Self(std::sync::Arc::new(scene)))
    }

    /// The finished, independent scene rendered by the Canvas backend.
    pub fn scene(&self) -> &Scene {
        &self.0
    }
}

impl std::fmt::Debug for CanvasPreviewScene {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CanvasPreviewScene")
            .field("operations", &self.0.paint_operation_count())
            .finish()
    }
}

/// Optional GPU resources and geometry attached to one live Canvas capture.
#[derive(Clone, Debug, Default)]
pub struct CanvasEffectResources {
    /// Retained history for one intermediate stage.
    pub history: Option<CanvasFrameHistory>,
    /// Immutable data available to each shader in the chain.
    pub shader_buffer: Option<CanvasShaderBuffer>,
    /// Optional geometry for one intermediate stage.
    pub mesh: Option<CanvasMeshDraw>,
    /// Geometry for other intermediate stages. Each stage can draw one mesh.
    pub additional_meshes: Vec<CanvasMeshDraw>,
    /// Scratch stage whose output is sampled through a generated mip chain.
    pub mipmapped_stage: Option<usize>,
    /// Earlier stage available to later fragment passes as a separate input.
    ///
    /// The output is bound at Metal texture index 3, WGSL group 0 binding 6,
    /// and HLSL `t4`. Before this stage runs, that binding holds the capture.
    pub auxiliary_stage: Option<usize>,
    /// Explicit stage reads for each intermediate pass and the final composite.
    ///
    /// If present, there must be one entry per pass in draw order. Each slot
    /// can name only a stage that has already rendered. Empty slots bind the
    /// original capture. The first slot uses the auxiliary binding, and the
    /// second uses Metal texture 4, WGSL group 0 binding 7, or HLSL `t5`.
    /// This mapping replaces `auxiliary_stage` when provided.
    pub pass_inputs: Vec<[Option<usize>; 2]>,
    /// Optional visual-only subtree bound in place of the second auxiliary
    /// slot's default capture. Uses the capture's sampling levels.
    pub preview: Option<CanvasPreviewScene>,
    /// Optional asynchronous read of one bounded RGBA8 scratch stage.
    pub readback: Option<crate::CanvasStageReadback>,
}

/// Recorded subtree operation range captured offscreen and composited through an effect pass.
#[derive(Clone, Debug)]
pub struct CanvasCaptureRange {
    /// Stable identifier for this capture region.
    pub id: CanvasCaptureId,
    /// Capture region bounds in scaled device pixels.
    pub bounds: Bounds<ScaledPixels>,
    /// Active content mask in scaled device pixels.
    pub content_mask: ContentMask<ScaledPixels>,
    /// Display scale factor active during capture.
    pub scale_factor: f32,
    /// Slice of `Scene::paint_operations` belonging to the captured subtree.
    pub operation_range: Range<usize>,
    /// Effect pass that consumes the captured subtree texture.
    pub effect_pass: CanvasEffectPass,
    /// Texture levels requested by the effect for sampling the captured child.
    pub sampling: CanvasCaptureSampling,
    /// Ordered intermediate writes before the composite samples the final stage.
    pub stages: Vec<CanvasEffectStage>,
    /// Optional retained stage output from the previous simulation step.
    pub history: Option<CanvasFrameHistory>,
    /// Optional read-only data shared by every pass in the chain.
    pub shader_buffer: Option<CanvasShaderBuffer>,
    /// Optional triangle geometry for one intermediate stage.
    pub mesh: Option<CanvasMeshDraw>,
    /// Geometry for other intermediate stages.
    pub additional_meshes: Vec<CanvasMeshDraw>,
    /// Scratch stage that generates lower levels before the next pass.
    pub mipmapped_stage: Option<usize>,
    /// Output retained for separate sampling by later stages and the composite.
    pub auxiliary_stage: Option<usize>,
    /// Earlier stage reads for each pass, including the final composite.
    pub pass_inputs: Vec<[Option<usize>; 2]>,
    /// Independent visual-only subtree, if requested.
    pub preview: Option<CanvasPreviewScene>,
    /// Optional asynchronous read of one bounded RGBA8 scratch stage.
    pub readback: Option<crate::CanvasStageReadback>,
}

impl CanvasCaptureRange {
    fn mesh_draws(&self) -> impl Iterator<Item = CanvasMeshDraw> + '_ {
        self.mesh
            .into_iter()
            .chain(self.additional_meshes.iter().copied())
    }

    /// Instanced geometry assigned to a particular intermediate stage.
    pub fn mesh_for_stage(&self, stage: usize) -> Option<CanvasMeshDraw> {
        self.mesh_draws().find(|mesh| mesh.stage == stage)
    }

    /// Separate bindings from earlier stages, with the usual global auxiliary
    /// selection when no per-pass inputs were supplied.
    pub fn inputs_for_pass(&self, pass: usize) -> [Option<usize>; 2] {
        self.pass_inputs
            .get(pass)
            .copied()
            .unwrap_or_else(|| [self.auxiliary_stage.filter(|&stage| stage < pass), None])
    }

    /// Whether this stage writes the retained current result.
    pub fn is_history_stage(&self, index: usize) -> bool {
        self.history.is_some_and(|history| history.stage == index)
    }

    /// The stages that can reuse transient scratch targets.
    pub fn scratch_stages(&self) -> impl Iterator<Item = &CanvasEffectStage> {
        self.scratch_stages_with_sampling().map(|(stage, _)| stage)
    }

    /// Scratch targets together with the sampling levels each must allocate.
    pub fn scratch_stages_with_sampling(
        &self,
    ) -> impl Iterator<Item = (&CanvasEffectStage, CanvasCaptureSampling)> {
        self.stages
            .iter()
            .enumerate()
            .filter(|(index, _)| !self.is_history_stage(*index))
            .map(|(index, stage)| (stage, self.stage_sampling(index)))
    }

    /// Sampling requested for this stage's texture.
    pub fn stage_sampling(&self, index: usize) -> CanvasCaptureSampling {
        if self.mipmapped_stage == Some(index) {
            CanvasCaptureSampling::Mipmapped
        } else {
            CanvasCaptureSampling::Base
        }
    }

    /// Texel bytes for scratch stages and both targets of a retained history pair.
    pub fn stage_texture_bytes(&self) -> Option<usize> {
        self.stages
            .iter()
            .enumerate()
            .try_fold(0_usize, |total, (index, stage)| {
                let count = if self.is_history_stage(index) { 2 } else { 1 };
                let bytes = self.stage_sampling(index).texture_bytes(
                    stage.size.width,
                    stage.size.height,
                    stage.format.bytes_per_pixel() as u32,
                )?;
                total.checked_add(bytes.checked_mul(count)?)
            })
    }

    /// Payload bytes beyond the original capture texture.
    pub fn additional_gpu_bytes(&self) -> Option<usize> {
        let bytes = self.stage_texture_bytes()?.checked_add(
            self.shader_buffer
                .as_ref()
                .map_or(0, |data| data.bytes().len()),
        )?;
        let bytes = match &self.readback {
            Some(readback) => bytes.checked_add(crate::CanvasStageReadback::bytes(
                self.stages.get(readback.stage())?.size,
            )?)?,
            None => bytes,
        };
        self.mesh_draws()
            .filter(|mesh| mesh.depth)
            .try_fold(bytes, |total, mesh| {
                let extent = self.stages.get(mesh.stage)?.size;
                let depth_bytes = (extent.width as usize)
                    .checked_mul(extent.height as usize)?
                    .checked_mul(4)?;
                total.checked_add(depth_bytes)
            })
    }
}

/// Renderer storage for a retained history, independent of GPU resource types.
pub struct CanvasHistoryPair<T> {
    descriptor: CanvasFrameHistory,
    /// Input from the last successfully completed simulation step.
    pub previous: T,
    /// Output for the current simulation step.
    pub current: T,
    current_valid: bool,
}

impl<T> CanvasHistoryPair<T> {
    /// Starts a new history. The renderer initializes `previous` to transparent.
    pub fn new(descriptor: CanvasFrameHistory, previous: T, current: T) -> Self {
        Self {
            descriptor,
            previous,
            current,
            current_valid: false,
        }
    }

    /// Whether this history can accept the next plan if its texture still matches.
    pub fn accepts(&self, next: CanvasFrameHistory) -> bool {
        self.descriptor.stage == next.stage
            && self.descriptor.generation == next.generation
            && self.descriptor.step <= next.step
    }

    /// Selects a monotonic step after the renderer checks [`Self::accepts`].
    pub fn select_step(&mut self, step: u64) {
        if self.descriptor.step != step {
            if self.current_valid {
                std::mem::swap(&mut self.previous, &mut self.current);
                self.current_valid = false;
            }
            self.descriptor.step = step;
        }
    }

    /// Records a successful render into the current result.
    pub fn mark_rendered(&mut self) {
        self.current_valid = true;
    }
}

/// Sampling levels for the texture containing a Canvas subtree.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CanvasCaptureSampling {
    /// Capture only the original drawable resolution.
    #[default]
    Base,
    /// Generate lower-resolution levels from the live premultiplied pixels.
    Mipmapped,
}

impl CanvasCaptureSampling {
    /// Number of texture levels, including the original extent.
    pub fn mip_levels(self, width: u32, height: u32) -> u32 {
        match self {
            Self::Base => 1,
            Self::Mipmapped => u32::BITS - width.max(height).max(1).leading_zeros(),
        }
    }

    /// Byte size of the texel payload for these levels. Backends may add alignment overhead.
    pub fn texture_bytes(self, width: u32, height: u32, bytes_per_pixel: u32) -> Option<usize> {
        (0..self.mip_levels(width, height)).try_fold(0_usize, |total, level| {
            let width = (width >> level).max(1) as usize;
            let height = (height >> level).max(1) as usize;
            let level_bytes = width
                .checked_mul(height)?
                .checked_mul(bytes_per_pixel as usize)?;
            total.checked_add(level_bytes)
        })
    }
}

/// Per-frame GPU diagnostics recorded by the renderer for Canvas capture passes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CanvasFrameDiagnostics {
    /// Number of active Canvas captures rendered in the last frame.
    pub active_captures: usize,
    /// Number of live offscreen capture textures currently retained by the renderer.
    pub live_targets: usize,
    /// Total allocated bytes across retained capture textures.
    pub capture_alloc_bytes: usize,
    /// CPU-side GPU command encoding duration for Canvas passes in microseconds.
    pub last_gpu_encode_us: u64,
    /// Number of GPU readbacks issued during normal presentation (must remain 0).
    pub readback_count: usize,
    /// Non-fatal shader compilation or capture errors recorded during the frame.
    pub errors: Vec<String>,
}

/// Timings and Canvas target ownership for one submitted desktop frame.
#[cfg(feature = "bench-support")]
#[derive(Clone, Debug)]
pub struct CanvasWindowFrameProfile {
    /// Monotonic draw time in the process clock domain.
    pub draw_started_at: std::time::Instant,
    /// CPU wall time from the start of renderer drawing through submission.
    pub renderer_draw: std::time::Duration,
    /// Execution duration of the submitted GPU command buffer, when timed by the driver.
    pub gpu_execution: Option<std::time::Duration>,
    /// Monotonic host time of presentation in seconds, if reported by the drawable.
    /// Use differences between these timestamps to measure presentation cadence.
    pub presented_host_seconds: Option<f64>,
    /// Whether the GPU command buffer finished with an error.
    pub command_failed: bool,
    /// Capture diagnostics at submission, before processing the next frame.
    pub canvas: CanvasFrameDiagnostics,
}

/// Records returned by one nonblocking poll of a desktop window renderer.
#[cfg(feature = "bench-support")]
#[derive(Default, Debug)]
pub struct CanvasWindowProfileBatch {
    /// Completed frames in submission order.
    pub frames: Vec<CanvasWindowFrameProfile>,
    /// Samples evicted from the bounded queue since the last poll.
    pub evicted: usize,
    /// Submissions still waiting for GPU completion or presentation.
    pub pending: usize,
}

#[derive(Default)]
#[expect(missing_docs)]
pub struct Scene {
    pub(crate) paint_operations: Vec<PaintOperation>,
    primitive_bounds: BoundsTree,
    layer_stack: Vec<usize>,
    layers: VecDeque<Layer>,
    pub shadows: Vec<Shadow>,
    pub quads: Vec<Quad>,
    pub paths: Vec<PaintedPath>,
    pub underlines: Vec<Underline>,
    pub monochrome_sprites: Vec<MonochromeSprite>,
    pub subpixel_sprites: Vec<SubpixelSprite>,
    pub polychrome_sprites: Vec<PolychromeSprite>,
    pub surfaces: Vec<PaintSurface>,
    pub native_views: Vec<PaintNativeView>,
    pub canvas_captures: Vec<CanvasCaptureRange>,
    animations: Vec<SpriteAnimation>,
}

#[expect(missing_docs)]
impl Scene {
    pub fn clear(&mut self) {
        self.paint_operations.clear();
        self.primitive_bounds.clear();
        self.layer_stack.clear();
        self.layers.clear();
        self.paths.clear();
        self.shadows.clear();
        self.quads.clear();
        self.underlines.clear();
        self.monochrome_sprites.clear();
        self.subpixel_sprites.clear();
        self.polychrome_sprites.clear();
        self.surfaces.clear();
        self.native_views.clear();
        self.canvas_captures.clear();
        self.animations.clear();
    }

    /// Marks the start of a Canvas subtree capture in the current frame's paint operations.
    pub fn begin_canvas_capture(&self) -> usize {
        self.paint_operations.len()
    }

    /// Finalizes a Canvas subtree capture range and registers its custom effect pass.
    ///
    /// Rejects nested/overlapping captures, excessive concurrent capture counts, or
    /// oversized capture dimensions cleanly with a typed error so the caller can fall
    /// back to ordinary uncaptured painting without panicking.
    pub fn end_canvas_capture(
        &mut self,
        start_op: usize,
        id: CanvasCaptureId,
        bounds: Bounds<ScaledPixels>,
        content_mask: ContentMask<ScaledPixels>,
        scale_factor: f32,
        effect_pass: CanvasEffectPass,
    ) -> Result<(), &'static str> {
        self.end_canvas_capture_with_sampling(
            start_op,
            id,
            bounds,
            content_mask,
            scale_factor,
            effect_pass,
            CanvasCaptureSampling::Base,
        )
    }

    /// Finalizes a Canvas subtree capture with the given texture sampling levels.
    #[allow(clippy::too_many_arguments)]
    pub fn end_canvas_capture_with_sampling(
        &mut self,
        start_op: usize,
        id: CanvasCaptureId,
        bounds: Bounds<ScaledPixels>,
        content_mask: ContentMask<ScaledPixels>,
        scale_factor: f32,
        effect_pass: CanvasEffectPass,
        sampling: CanvasCaptureSampling,
    ) -> Result<(), &'static str> {
        self.end_canvas_capture_with_chain(
            start_op,
            id,
            bounds,
            content_mask,
            scale_factor,
            CanvasEffectChain {
                sampling,
                stages: Vec::new(),
                composite: effect_pass,
            },
        )
    }

    /// Registers the capture and an ordered list of intermediate filters.
    pub fn end_canvas_capture_with_chain(
        &mut self,
        start_op: usize,
        id: CanvasCaptureId,
        bounds: Bounds<ScaledPixels>,
        content_mask: ContentMask<ScaledPixels>,
        scale_factor: f32,
        chain: CanvasEffectChain,
    ) -> Result<(), &'static str> {
        self.end_canvas_capture_with_history(
            start_op,
            id,
            bounds,
            content_mask,
            scale_factor,
            chain,
            None,
        )
    }

    /// Registers an ordered filter chain that reads a previous intermediate output.
    #[allow(clippy::too_many_arguments)]
    pub fn end_canvas_capture_with_history(
        &mut self,
        start_op: usize,
        id: CanvasCaptureId,
        bounds: Bounds<ScaledPixels>,
        content_mask: ContentMask<ScaledPixels>,
        scale_factor: f32,
        chain: CanvasEffectChain,
        history: Option<CanvasFrameHistory>,
    ) -> Result<(), &'static str> {
        self.end_canvas_capture_with_resources(
            start_op,
            id,
            bounds,
            content_mask,
            scale_factor,
            chain,
            history,
            None,
        )
    }

    /// Registers a capture with optional retained history and read-only shader data.
    #[allow(clippy::too_many_arguments)]
    pub fn end_canvas_capture_with_resources(
        &mut self,
        start_op: usize,
        id: CanvasCaptureId,
        bounds: Bounds<ScaledPixels>,
        content_mask: ContentMask<ScaledPixels>,
        scale_factor: f32,
        chain: CanvasEffectChain,
        history: Option<CanvasFrameHistory>,
        shader_buffer: Option<CanvasShaderBuffer>,
    ) -> Result<(), &'static str> {
        self.end_canvas_capture_with_resource_plan(
            start_op,
            id,
            bounds,
            content_mask,
            scale_factor,
            chain,
            CanvasEffectResources {
                history,
                shader_buffer,
                ..Default::default()
            },
        )
    }

    /// Registers a capture with its optional shader data, history and geometry.
    #[allow(clippy::too_many_arguments)]
    pub fn end_canvas_capture_with_resource_plan(
        &mut self,
        start_op: usize,
        id: CanvasCaptureId,
        bounds: Bounds<ScaledPixels>,
        content_mask: ContentMask<ScaledPixels>,
        scale_factor: f32,
        chain: CanvasEffectChain,
        resources: CanvasEffectResources,
    ) -> Result<(), &'static str> {
        self.register_canvas_capture(CanvasCaptureRange {
            id,
            bounds,
            content_mask,
            scale_factor,
            operation_range: start_op..self.paint_operations.len(),
            effect_pass: chain.composite,
            sampling: chain.sampling,
            stages: chain.stages,
            history: resources.history,
            shader_buffer: resources.shader_buffer,
            mesh: resources.mesh,
            additional_meshes: resources.additional_meshes,
            mipmapped_stage: resources.mipmapped_stage,
            auxiliary_stage: resources.auxiliary_stage,
            pass_inputs: resources.pass_inputs,
            preview: resources.preview,
            readback: resources.readback,
        })
    }

    fn register_canvas_capture(&mut self, capture: CanvasCaptureRange) -> Result<(), &'static str> {
        let caps = CanvasCapabilities::metal_default();
        if self.canvas_captures.len() >= caps.max_active_captures {
            return Err("exceeded maximum active canvas captures per frame");
        }
        if !capture.scale_factor.is_finite() || capture.scale_factor <= 0.0 {
            return Err("invalid canvas capture scale factor");
        }
        if capture.effect_pass.uniforms.len() > 4096 {
            return Err("canvas effect uniforms exceed 4096 bytes");
        }
        let w = capture.bounds.size.width.0;
        let h = capture.bounds.size.height.0;
        if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
            return Err("empty or non-finite canvas capture bounds");
        }
        let pw = w.ceil() as u64;
        let ph = h.ceil() as u64;
        if pw > caps.max_capture_dimension as u64 || ph > caps.max_capture_dimension as u64 {
            return Err("canvas capture dimensions exceed backend limit");
        }
        if capture.stages.len() > 16 {
            return Err("Canvas effect chains support up to sixteen intermediate stages");
        }
        for stage in &capture.stages {
            let extent = 1..=caps.max_capture_dimension;
            if !extent.contains(&stage.size.width) || !extent.contains(&stage.size.height) {
                return Err("invalid Canvas intermediate target dimensions");
            }
            if stage.uniforms.len() > 4096 {
                return Err("canvas stage uniforms exceed 4096 bytes");
            }
        }
        if capture
            .history
            .is_some_and(|history| history.stage >= capture.stages.len())
        {
            return Err("invalid Canvas history stage");
        }
        if capture
            .mipmapped_stage
            .is_some_and(|stage| stage >= capture.stages.len() || capture.is_history_stage(stage))
        {
            return Err("Canvas mipmaps require a scratch stage");
        }
        if capture
            .auxiliary_stage
            .is_some_and(|stage| stage >= capture.stages.len())
        {
            return Err("invalid Canvas auxiliary stage");
        }
        if !capture.pass_inputs.is_empty()
            && (capture.pass_inputs.len() != capture.stages.len() + 1
                || capture
                    .pass_inputs
                    .iter()
                    .enumerate()
                    .any(|(pass, inputs)| inputs.iter().flatten().any(|&source| source >= pass)))
        {
            return Err("Canvas pass inputs must reference completed stages");
        }
        if let Some(readback) = &capture.readback {
            let stage = readback.stage();
            if capture.is_history_stage(stage)
                || !capture.stages.get(stage).is_some_and(|stage| {
                    stage.format == CanvasStageFormat::Rgba8Unorm
                        && crate::CanvasStageReadback::bytes(stage.size).is_some()
                })
            {
                return Err("Canvas readback requires a bounded RGBA8 scratch stage");
            }
        }
        if capture
            .shader_buffer
            .as_ref()
            .is_some_and(|data| data.bytes().is_empty())
        {
            return Err("empty Canvas shader buffer");
        }
        let mut mesh_stages = 0_u16;
        let mut mesh_work = 0_u64;
        for mesh in capture.mesh_draws() {
            if mesh.stage >= capture.stages.len() {
                return Err("invalid Canvas mesh stage");
            }
            let stage = 1 << mesh.stage;
            if mesh_stages & stage != 0 {
                return Err("Canvas mesh stages must be unique");
            }
            mesh_stages |= stage;
            // Bound shader work without losing exact float32 mesh/instance indexing.
            mesh_work =
                mesh_work.saturating_add(u64::from(mesh.vertices) * u64::from(mesh.instances));
            if mesh.vertices == 0
                || mesh.vertices % 3 != 0
                || mesh.instances == 0
                || mesh_work > (1 << f32::MANTISSA_DIGITS)
            {
                return Err("invalid Canvas mesh draw extent");
            }
        }
        let bytes = capture
            .sampling
            .texture_bytes(pw as u32, ph as u32, 4)
            .and_then(|primary| {
                let capture_size = if capture.preview.is_some() {
                    primary.checked_mul(2)?
                } else {
                    primary
                };
                capture_size.checked_add(capture.additional_gpu_bytes()?)
            });
        if !bytes.is_some_and(|bytes| bytes <= caps.max_capture_bytes) {
            return Err("canvas capture allocation exceeds backend byte budget");
        }
        let range = &capture.operation_range;
        let operations = self
            .paint_operations
            .get(range.clone())
            .ok_or("invalid canvas capture operation range")?;
        if operations
            .iter()
            .any(|op| matches!(op, PaintOperation::Primitive(Primitive::NativeView(_))))
        {
            return Err("native platform views cannot be captured by Canvas");
        }
        for existing in &self.canvas_captures {
            if capture.id == existing.id {
                return Err("duplicate canvas capture ID");
            }
            if range.start < existing.operation_range.end
                && existing.operation_range.start < range.end
            {
                return Err("nested or overlapping canvas captures are unsupported");
            }
        }
        self.canvas_captures.push(capture);
        Ok(())
    }

    /// Returns all recorded Canvas subtree capture ranges in paint order.
    pub fn canvas_captures(&self) -> &[CanvasCaptureRange] {
        &self.canvas_captures
    }

    /// Replays a slice of `paint_operations` into a standalone finished [`Scene`].
    pub fn build_subscene(&self, op_range: Range<usize>) -> Scene {
        let mut sub = Scene::default();
        if let Some(operations) = self.paint_operations.get(op_range) {
            for operation in operations {
                // A capture boundary can split an enclosing paint layer.
                if matches!(operation, PaintOperation::EndLayer) && sub.layer_stack.is_empty() {
                    continue;
                }
                sub.replay_operation(operation, self);
            }
            while !sub.layer_stack.is_empty() {
                sub.pop_layer();
            }
            sub.finish();
        }
        sub
    }

    /// Returns the total number of recorded paint operations in this scene.
    pub fn paint_operation_count(&self) -> usize {
        self.paint_operations.len()
    }

    /// Inserts a sprite that [`Self::advance_animations`] keeps moving. The
    /// sprite's color is taken as its color before the animation's alpha.
    pub(crate) fn insert_animated_sprite(
        &mut self,
        mut sprite: MonochromeSprite,
        mut animation: SpriteAnimation,
    ) {
        sprite.animation = SpriteAnimationId(self.animations.len() as u32);
        animation.base_color = sprite.color;
        if self.try_insert_primitive(sprite.into()) {
            self.animations.push(animation);
        }
    }

    /// How long the window may wait between presents of this scene while only
    /// its animations need a frame: `None` when nothing in it animates, and
    /// zero when an animation wants every frame.
    pub(crate) fn animation_frame_interval(&self) -> Option<Duration> {
        self.animations
            .iter()
            .map(|animation| {
                animation
                    .transformation
                    .min_frame_interval()
                    .unwrap_or_default()
            })
            .min()
    }

    /// Moves every animated sprite to its pose at `elapsed` time on the app's
    /// synced animation clock, without the scene being rebuilt.
    pub(crate) fn advance_animations(&mut self, elapsed: Duration) {
        for animation in &self.animations {
            let Some(sprite) = self.monochrome_sprites.get_mut(animation.sprite_index) else {
                continue;
            };
            let pose = animation.transformation.at(elapsed);
            sprite.transformation = pose.into_matrix(animation.center, animation.scale_factor);
            sprite.color = animation.base_color.opacity(pose.alpha_factor());
        }
    }

    pub fn len(&self) -> usize {
        self.paint_operations.len()
    }

    pub fn push_layer(&mut self) {
        self.layer_stack.push(self.layers.len());
        self.layers.push_back(Layer {
            primitives: SmallVec::new(),
            bounds: Bounds::default(),
            max_kind: PrimitiveKind::Shadow,
            max_shared_kind: PrimitiveKind::NativeView,
            has_native_view: false,
        });
        self.paint_operations.push(PaintOperation::StartLayer);
    }

    pub fn pop_layer(&mut self) {
        self.layer_stack.pop();
        if self.layer_stack.is_empty() {
            while let Some(layer) = self.layers.pop_front() {
                self.insert_layer(layer);
            }
        }
        self.paint_operations.push(PaintOperation::EndLayer);
    }

    fn insert_layer(&mut self, layer: Layer) {
        if layer.primitives.is_empty() {
            return;
        }
        if layer.has_native_view {
            self.insert_layer_around_native_views(layer);
            return;
        }
        let order =
            self.primitive_bounds
                .insert(layer.bounds, layer.max_kind, layer.max_shared_kind);
        for index in layer.primitives.into_iter().flatten() {
            if let PaintOperation::Primitive(primitive) = &self.paint_operations[index] {
                let primitive = primitive.clone();
                self.push_primitive(primitive, order);
            }
        }
    }

    /// Inserts a layer that a native view was painted in.
    ///
    /// A layer's primitives share one place in the drawing order, where they
    /// are drawn by kind and not in the order they were painted. A native
    /// view erases what is drawn before it, so the layer is inserted in parts:
    /// what was painted before each view, the view, and what was painted after.
    fn insert_layer_around_native_views(&mut self, layer: Layer) {
        let mut part = Vec::new();
        for index in layer.primitives.into_iter().flatten() {
            let PaintOperation::Primitive(primitive) = &self.paint_operations[index] else {
                continue;
            };
            let primitive = primitive.clone();
            if primitive.kind() == PrimitiveKind::NativeView {
                self.insert_layer_part(std::mem::take(&mut part));
                self.insert_layer_part(vec![primitive]);
            } else {
                part.push(primitive);
            }
        }
        self.insert_layer_part(part);
    }

    fn insert_layer_part(&mut self, primitives: Vec<Primitive>) {
        let Some(first) = primitives.first() else {
            return;
        };
        let mut bounds = first.clipped_bounds();
        let mut max_kind = PrimitiveKind::Shadow;
        let mut max_shared_kind = PrimitiveKind::NativeView;
        for primitive in &primitives {
            let kind = primitive.kind();
            bounds = bounds.join(&primitive.clipped_bounds());
            max_kind = max_kind.max(kind);
            max_shared_kind = max_shared_kind.min(kind.max_shared_kind());
        }
        let order = self
            .primitive_bounds
            .insert(bounds, max_kind, max_shared_kind);
        for primitive in primitives {
            self.push_primitive(primitive, order);
        }
    }

    pub fn insert_primitive(&mut self, primitive: impl Into<Primitive>) {
        self.try_insert_primitive(primitive.into());
    }

    /// Returns whether the primitive was kept, rather than clipped away.
    fn try_insert_primitive(&mut self, primitive: Primitive) -> bool {
        let clipped_bounds = primitive.clipped_bounds();
        if clipped_bounds.is_empty() {
            return false;
        }

        let kind = primitive.kind();
        if let Some(&layer) = self.layer_stack.last()
            && let Some(layer) = self.layers.get_mut(layer)
        {
            layer.bounds = layer.bounds.join(&clipped_bounds);
            layer.max_kind = layer.max_kind.max(kind);
            layer.max_shared_kind = layer.max_shared_kind.min(kind.max_shared_kind());
            layer.has_native_view |= kind == PrimitiveKind::NativeView;
            let index = self.paint_operations.len();
            match layer.primitives.last_mut() {
                Some(range) if range.end == index => range.end += 1,
                _ => layer.primitives.push(index..index + 1),
            }
        } else {
            let order = self
                .primitive_bounds
                .insert(clipped_bounds, kind, kind.max_shared_kind());
            self.push_primitive(primitive.clone(), order);
        }
        self.paint_operations
            .push(PaintOperation::Primitive(primitive));
        true
    }

    fn push_primitive(&mut self, primitive: Primitive, order: DrawOrder) {
        match primitive {
            Primitive::Shadow(shadow) => self.shadows.push(Shadow { order, ..shadow }),
            Primitive::Quad(quad) => self.quads.push(Quad { order, ..quad }),
            Primitive::Path(mut path) => {
                path.order = order;
                self.paths.push(path);
            }
            Primitive::Underline(underline) => {
                self.underlines.push(Underline { order, ..underline })
            }
            Primitive::MonochromeSprite(sprite) => self
                .monochrome_sprites
                .push(MonochromeSprite { order, ..sprite }),
            Primitive::SubpixelSprite(sprite) => self
                .subpixel_sprites
                .push(SubpixelSprite { order, ..sprite }),
            Primitive::PolychromeSprite(sprite) => self
                .polychrome_sprites
                .push(PolychromeSprite { order, ..sprite }),
            Primitive::Surface(mut surface) => {
                surface.order = order;
                self.surfaces.push(surface);
            }
            Primitive::NativeView(native_view) => self.native_views.push(PaintNativeView {
                order,
                ..native_view
            }),
        }
    }

    pub fn replay(&mut self, range: Range<usize>, prev_scene: &Scene) {
        let start = self.paint_operations.len();
        for operation in &prev_scene.paint_operations[range.clone()] {
            self.replay_operation(operation, prev_scene);
        }
        for capture in &prev_scene.canvas_captures {
            let capture_range = &capture.operation_range;
            if range.start <= capture_range.start && capture_range.end <= range.end {
                let mut capture = capture.clone();
                capture.operation_range = (start + (capture_range.start - range.start))
                    ..(start + (capture_range.end - range.start));
                let _ = self.register_canvas_capture(capture);
            }
        }
    }

    fn replay_operation(&mut self, operation: &PaintOperation, prev_scene: &Scene) {
        match operation {
            PaintOperation::Primitive(primitive) => {
                // Animation ids index the scene they were inserted into.
                if let Primitive::MonochromeSprite(sprite) = primitive
                    && let Some(animation) = prev_scene.animations.get(sprite.animation.0 as usize)
                {
                    self.insert_animated_sprite(*sprite, *animation);
                } else {
                    self.insert_primitive(primitive.clone());
                }
            }
            PaintOperation::StartLayer => self.push_layer(),
            PaintOperation::EndLayer => self.pop_layer(),
        }
    }

    pub fn finish(&mut self) {
        debug_assert!(self.layer_stack.is_empty(), "unbalanced scene layers");
        let keys = &mut Vec::new();
        sort_in_place(&mut self.shadows, keys, |shadow| (shadow.order, 0));
        sort_in_place(&mut self.quads, keys, |quad| (quad.order, 0));
        self.paths.sort_by_key(|path| path.order);
        sort_in_place(&mut self.underlines, keys, |underline| (underline.order, 0));
        sort_in_place(&mut self.monochrome_sprites, keys, |sprite| {
            (sprite.order, sprite.tile.texture_id.index)
        });
        sort_in_place(&mut self.subpixel_sprites, keys, |sprite| {
            (sprite.order, sprite.tile.texture_id.index)
        });
        sort_in_place(&mut self.polychrome_sprites, keys, |sprite| {
            (sprite.order, sprite.tile.texture_id.index)
        });
        self.surfaces.sort_by_key(|surface| surface.order);
        self.native_views
            .sort_by_key(|native_view| native_view.order);
        self.keep_first_painted_native_views();

        // Sorting moved the sprites, so animations learn where theirs ended up.
        if !self.animations.is_empty() {
            for (index, sprite) in self.monochrome_sprites.iter().enumerate() {
                if let Some(animation) = self.animations.get_mut(sprite.animation.0 as usize) {
                    animation.sprite_index = index;
                }
            }
        }
    }

    /// Drops every occurrence of a native view but the one painted first,
    /// because a platform view can only be in one place.
    ///
    /// That is the occurrence whose hitbox takes the view's mouse input. It
    /// isn't always the first in the drawing order, which depends on what each
    /// occurrence overlaps.
    fn keep_first_painted_native_views(&mut self) {
        let native_views = &self.native_views;
        let is_repeated = native_views.iter().enumerate().any(|(index, native_view)| {
            native_views[..index]
                .iter()
                .any(|earlier| earlier.id == native_view.id)
        });
        if !is_repeated {
            return;
        }
        let mut first_painted: Vec<(NativeViewId, HitboxId)> = Vec::new();
        for operation in &self.paint_operations {
            if let PaintOperation::Primitive(Primitive::NativeView(native_view)) = operation
                && !first_painted.iter().any(|(id, _)| *id == native_view.id)
            {
                first_painted.push((native_view.id, native_view.hitbox_id));
            }
        }
        self.native_views
            .retain(|native_view| first_painted.contains(&(native_view.id, native_view.hitbox_id)));
    }

    #[cfg_attr(
        all(
            any(target_os = "linux", target_os = "freebsd"),
            not(any(feature = "x11", feature = "wayland"))
        ),
        allow(dead_code)
    )]
    pub fn batches(&self) -> impl Iterator<Item = PrimitiveBatch> + '_ {
        BatchIterator {
            shadows_start: 0,
            shadows_iter: self.shadows.iter().peekable(),
            quads_start: 0,
            quads_iter: self.quads.iter().peekable(),
            paths_start: 0,
            paths_iter: self.paths.iter().peekable(),
            underlines_start: 0,
            underlines_iter: self.underlines.iter().peekable(),
            monochrome_sprites_start: 0,
            monochrome_sprites_iter: self.monochrome_sprites.iter().peekable(),
            subpixel_sprites_start: 0,
            subpixel_sprites_iter: self.subpixel_sprites.iter().peekable(),
            polychrome_sprites_start: 0,
            polychrome_sprites_iter: self.polychrome_sprites.iter().peekable(),
            surfaces_start: 0,
            surfaces_iter: self.surfaces.iter().peekable(),
            native_views_start: 0,
            native_views_iter: self.native_views.iter().peekable(),
        }
    }
}

/// Sorts small `(key, index)` pairs instead of the primitives themselves, then moves each
/// primitive into place once. Primitives are large, so a comparison sort that shuffles them
/// directly spends most of its time copying. Ties keep insertion order, as `sort_by_key`
/// does, because the index is part of what is sorted.
fn sort_in_place<T: Copy>(
    primitives: &mut [T],
    keys: &mut Vec<(u64, u32)>,
    key: impl Fn(&T) -> (u32, u32),
) {
    if primitives.is_sorted_by_key(&key) {
        return;
    }
    keys.clear();
    keys.extend(primitives.iter().enumerate().map(|(index, primitive)| {
        let (major, minor) = key(primitive);
        ((major as u64) << 32 | minor as u64, index as u32)
    }));
    keys.sort_unstable();

    // `keys[target].1` is the source index for `target`. Follow each cycle of that
    // permutation, marking visited slots by pointing them at themselves.
    for start in 0..primitives.len() {
        if keys[start].1 as usize == start {
            continue;
        }
        let displaced = primitives[start];
        let mut target = start;
        loop {
            let source = keys[target].1 as usize;
            keys[target].1 = target as u32;
            if source == start {
                primitives[target] = displaced;
                break;
            }
            primitives[target] = primitives[source];
            target = source;
        }
    }
}

/// The depth step between consecutive quads in a frame with `quad_count` quads.
pub fn quad_depth_scale(quad_count: usize) -> f32 {
    let denominator = (quad_count.min((1 << 24) - 1) + 1).next_power_of_two();
    1.0 / denominator as f32
}

/// Maps a quad's index in [`Scene::quads`] to depth, with greater values closer.
pub fn quad_depth(quad_id: u32, scale: f32) -> f32 {
    ((quad_id + 1) as f32 * scale).min(1.0)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Default)]
#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
pub(crate) enum PrimitiveKind {
    Shadow,
    #[default]
    Quad,
    Path,
    Underline,
    MonochromeSprite,
    SubpixelSprite,
    PolychromeSprite,
    Surface,
    NativeView,
}

impl PrimitiveKind {
    /// We guarantee that overlapping primitives are drawn in paint order.
    /// But, to improve GPU draw batching, the renderer sorts primitives that
    /// share a draw order by kind, then by atlas texture, and only then in
    /// paint order. So, a primitive can only share the draw order of the
    /// topmost primitive it overlaps if that primitive's kind is at most the
    /// one returned here. Otherwise, it needs a new draw order.
    fn max_shared_kind(self) -> Self {
        match self {
            Self::MonochromeSprite => Self::Underline,
            Self::SubpixelSprite => Self::MonochromeSprite,
            Self::PolychromeSprite => Self::SubpixelSprite,
            kind => kind,
        }
    }
}

pub(crate) enum PaintOperation {
    Primitive(Primitive),
    StartLayer,
    EndLayer,
}

#[derive(Clone)]
#[expect(missing_docs)]
pub enum Primitive {
    Shadow(Shadow),
    Quad(Quad),
    Path(PaintedPath),
    Underline(Underline),
    MonochromeSprite(MonochromeSprite),
    SubpixelSprite(SubpixelSprite),
    PolychromeSprite(PolychromeSprite),
    Surface(PaintSurface),
    NativeView(PaintNativeView),
}

#[expect(missing_docs)]
impl Primitive {
    pub(crate) fn kind(&self) -> PrimitiveKind {
        match self {
            Primitive::Shadow(_) => PrimitiveKind::Shadow,
            Primitive::Quad(_) => PrimitiveKind::Quad,
            Primitive::Path(_) => PrimitiveKind::Path,
            Primitive::Underline(_) => PrimitiveKind::Underline,
            Primitive::MonochromeSprite(_) => PrimitiveKind::MonochromeSprite,
            Primitive::SubpixelSprite(_) => PrimitiveKind::SubpixelSprite,
            Primitive::PolychromeSprite(_) => PrimitiveKind::PolychromeSprite,
            Primitive::Surface(_) => PrimitiveKind::Surface,
            Primitive::NativeView(_) => PrimitiveKind::NativeView,
        }
    }

    pub fn bounds(&self) -> &Bounds<ScaledPixels> {
        match self {
            Primitive::Shadow(shadow) => &shadow.bounds,
            Primitive::Quad(quad) => &quad.bounds,
            Primitive::Path(path) => &path.bounds,
            Primitive::Underline(underline) => &underline.bounds,
            Primitive::MonochromeSprite(sprite) => &sprite.bounds,
            Primitive::SubpixelSprite(sprite) => &sprite.bounds,
            Primitive::PolychromeSprite(sprite) => &sprite.bounds,
            Primitive::Surface(surface) => &surface.bounds,
            Primitive::NativeView(native_view) => &native_view.bounds,
        }
    }

    fn transformation(&self) -> TransformationMatrix {
        match self {
            Primitive::MonochromeSprite(sprite) => sprite.transformation,
            Primitive::SubpixelSprite(sprite) => sprite.transformation,
            _ => TransformationMatrix::unit(),
        }
    }

    fn clipped_bounds(&self) -> Bounds<ScaledPixels> {
        self.transformation()
            .transform_bounds(*self.bounds())
            .intersect(&self.content_mask().bounds)
    }

    pub fn content_mask(&self) -> &ContentMask<ScaledPixels> {
        match self {
            Primitive::Shadow(shadow) => &shadow.content_mask,
            Primitive::Quad(quad) => &quad.content_mask,
            Primitive::Path(path) => &path.paint.content_mask,
            Primitive::Underline(underline) => &underline.content_mask,
            Primitive::MonochromeSprite(sprite) => &sprite.content_mask,
            Primitive::SubpixelSprite(sprite) => &sprite.content_mask,
            Primitive::PolychromeSprite(sprite) => &sprite.content_mask,
            Primitive::Surface(surface) => &surface.content_mask,
            Primitive::NativeView(native_view) => &native_view.content_mask,
        }
    }
}

#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
struct BatchIterator<'a> {
    shadows_start: usize,
    shadows_iter: Peekable<slice::Iter<'a, Shadow>>,
    quads_start: usize,
    quads_iter: Peekable<slice::Iter<'a, Quad>>,
    paths_start: usize,
    paths_iter: Peekable<slice::Iter<'a, PaintedPath>>,
    underlines_start: usize,
    underlines_iter: Peekable<slice::Iter<'a, Underline>>,
    monochrome_sprites_start: usize,
    monochrome_sprites_iter: Peekable<slice::Iter<'a, MonochromeSprite>>,
    subpixel_sprites_start: usize,
    subpixel_sprites_iter: Peekable<slice::Iter<'a, SubpixelSprite>>,
    polychrome_sprites_start: usize,
    polychrome_sprites_iter: Peekable<slice::Iter<'a, PolychromeSprite>>,
    surfaces_start: usize,
    surfaces_iter: Peekable<slice::Iter<'a, PaintSurface>>,
    native_views_start: usize,
    native_views_iter: Peekable<slice::Iter<'a, PaintNativeView>>,
}

impl<'a> Iterator for BatchIterator<'a> {
    type Item = PrimitiveBatch;

    fn next(&mut self) -> Option<Self::Item> {
        let mut orders_and_kinds = [
            (
                self.shadows_iter.peek().map(|s| s.order),
                PrimitiveKind::Shadow,
            ),
            (self.quads_iter.peek().map(|q| q.order), PrimitiveKind::Quad),
            (
                self.paths_iter.peek().map(|path| path.order),
                PrimitiveKind::Path,
            ),
            (
                self.underlines_iter.peek().map(|u| u.order),
                PrimitiveKind::Underline,
            ),
            (
                self.monochrome_sprites_iter.peek().map(|s| s.order),
                PrimitiveKind::MonochromeSprite,
            ),
            (
                self.subpixel_sprites_iter.peek().map(|s| s.order),
                PrimitiveKind::SubpixelSprite,
            ),
            (
                self.polychrome_sprites_iter.peek().map(|s| s.order),
                PrimitiveKind::PolychromeSprite,
            ),
            (
                self.surfaces_iter.peek().map(|s| s.order),
                PrimitiveKind::Surface,
            ),
            (
                self.native_views_iter
                    .peek()
                    .map(|native_view| native_view.order),
                PrimitiveKind::NativeView,
            ),
        ];
        orders_and_kinds.sort_by_key(|(order, kind)| (order.unwrap_or(u32::MAX), *kind));

        let first = orders_and_kinds[0];
        let second = orders_and_kinds[1];
        let (batch_kind, max_order_and_kind) = if first.0.is_some() {
            (first.1, (second.0.unwrap_or(u32::MAX), second.1))
        } else {
            return None;
        };

        match batch_kind {
            PrimitiveKind::Shadow => {
                let shadows_start = self.shadows_start;
                let mut shadows_end = shadows_start + 1;
                self.shadows_iter.next();
                while self
                    .shadows_iter
                    .next_if(|shadow| (shadow.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    shadows_end += 1;
                }
                self.shadows_start = shadows_end;
                Some(PrimitiveBatch::Shadows(shadows_start..shadows_end))
            }
            PrimitiveKind::Quad => {
                let quads_start = self.quads_start;
                let mut quads_end = quads_start + 1;
                self.quads_iter.next();
                while self
                    .quads_iter
                    .next_if(|quad| (quad.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    quads_end += 1;
                }
                self.quads_start = quads_end;
                Some(PrimitiveBatch::Quads(quads_start..quads_end))
            }
            PrimitiveKind::Path => {
                let paths_start = self.paths_start;
                let mut paths_end = paths_start + 1;
                self.paths_iter.next();
                while self
                    .paths_iter
                    .next_if(|path| (path.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    paths_end += 1;
                }
                self.paths_start = paths_end;
                Some(PrimitiveBatch::Paths(paths_start..paths_end))
            }
            PrimitiveKind::Underline => {
                let underlines_start = self.underlines_start;
                let mut underlines_end = underlines_start + 1;
                self.underlines_iter.next();
                while self
                    .underlines_iter
                    .next_if(|underline| (underline.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    underlines_end += 1;
                }
                self.underlines_start = underlines_end;
                Some(PrimitiveBatch::Underlines(underlines_start..underlines_end))
            }
            PrimitiveKind::MonochromeSprite => {
                let texture_id = self.monochrome_sprites_iter.peek().unwrap().tile.texture_id;
                let sprites_start = self.monochrome_sprites_start;
                let mut sprites_end = sprites_start + 1;
                self.monochrome_sprites_iter.next();
                while self
                    .monochrome_sprites_iter
                    .next_if(|sprite| {
                        (sprite.order, batch_kind) < max_order_and_kind
                            && sprite.tile.texture_id == texture_id
                    })
                    .is_some()
                {
                    sprites_end += 1;
                }
                self.monochrome_sprites_start = sprites_end;
                Some(PrimitiveBatch::MonochromeSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::SubpixelSprite => {
                let texture_id = self.subpixel_sprites_iter.peek().unwrap().tile.texture_id;
                let sprites_start = self.subpixel_sprites_start;
                let mut sprites_end = sprites_start + 1;
                self.subpixel_sprites_iter.next();
                while self
                    .subpixel_sprites_iter
                    .next_if(|sprite| {
                        (sprite.order, batch_kind) < max_order_and_kind
                            && sprite.tile.texture_id == texture_id
                    })
                    .is_some()
                {
                    sprites_end += 1;
                }
                self.subpixel_sprites_start = sprites_end;
                Some(PrimitiveBatch::SubpixelSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::PolychromeSprite => {
                let texture_id = self.polychrome_sprites_iter.peek().unwrap().tile.texture_id;
                let sprites_start = self.polychrome_sprites_start;
                let mut sprites_end = sprites_start + 1;
                self.polychrome_sprites_iter.next();
                while self
                    .polychrome_sprites_iter
                    .next_if(|sprite| {
                        (sprite.order, batch_kind) < max_order_and_kind
                            && sprite.tile.texture_id == texture_id
                    })
                    .is_some()
                {
                    sprites_end += 1;
                }
                self.polychrome_sprites_start = sprites_end;
                Some(PrimitiveBatch::PolychromeSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::Surface => {
                let surfaces_start = self.surfaces_start;
                let mut surfaces_end = surfaces_start + 1;
                self.surfaces_iter.next();
                while self
                    .surfaces_iter
                    .next_if(|surface| (surface.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    surfaces_end += 1;
                }
                self.surfaces_start = surfaces_end;
                Some(PrimitiveBatch::Surfaces(surfaces_start..surfaces_end))
            }
            PrimitiveKind::NativeView => {
                let native_views_start = self.native_views_start;
                let mut native_views_end = native_views_start + 1;
                self.native_views_iter.next();
                while self
                    .native_views_iter
                    .next_if(|native_view| (native_view.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    native_views_end += 1;
                }
                self.native_views_start = native_views_end;
                Some(PrimitiveBatch::NativeViews(
                    native_views_start..native_views_end,
                ))
            }
        }
    }
}

#[derive(Debug)]
#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
#[allow(missing_docs)]
pub enum PrimitiveBatch {
    Shadows(Range<usize>),
    Quads(Range<usize>),
    Paths(Range<usize>),
    Underlines(Range<usize>),
    MonochromeSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    SubpixelSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    PolychromeSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    Surfaces(Range<usize>),
    NativeViews(Range<usize>),
}

impl PrimitiveBatch {
    #[expect(missing_docs)]
    pub fn label(&self) -> String {
        match self {
            Self::Shadows(range) => format!("shadows ({})", range.len()),
            Self::Quads(range) => format!("quads ({})", range.len()),
            Self::Paths(range) => format!("paths ({})", range.len()),
            Self::Underlines(range) => format!("underlines ({})", range.len()),
            Self::MonochromeSprites { texture_id, range } => {
                format!(
                    "monochrome sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::SubpixelSprites { texture_id, range } => {
                format!(
                    "subpixel sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::PolychromeSprites { texture_id, range } => {
                format!(
                    "polychrome sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::Surfaces(range) => format!("surfaces ({})", range.len()),
            Self::NativeViews(range) => format!("native views ({})", range.len()),
        }
    }
}

#[derive(Default, Debug, Copy, Clone)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Quad {
    pub order: DrawOrder,
    pub border_style: BorderStyle,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub background: Background,
    pub border_color: Hsla,
    pub corner_radii: Corners<ScaledPixels>,
    pub border_widths: Edges<ScaledPixels>,
}

impl From<Quad> for Primitive {
    fn from(quad: Quad) -> Self {
        Primitive::Quad(quad)
    }
}

#[derive(Debug, Copy, Clone)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Underline {
    pub order: DrawOrder,
    pub pad: u32, // align to 8 bytes
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub thickness: ScaledPixels,
    pub wavy: PaddedBool32,
}

impl From<Underline> for Primitive {
    fn from(underline: Underline) -> Self {
        Primitive::Underline(underline)
    }
}

#[derive(Debug, Copy, Clone)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Shadow {
    pub order: DrawOrder,
    pub blur_radius: ScaledPixels,
    pub bounds: Bounds<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub shape_bounds: Bounds<ScaledPixels>,
    pub shape_corner_radii: Corners<ScaledPixels>,
    pub inset: PaddedBool32,
    pub pad: u32, // align to 8 bytes
}

impl From<Shadow> for Primitive {
    fn from(shadow: Shadow) -> Self {
        Primitive::Shadow(shadow)
    }
}

/// The style of a border.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[repr(C)]
pub enum BorderStyle {
    /// A solid border.
    #[default]
    Solid = 0,
    /// A dashed border.
    Dashed = 1,
}

/// A data type representing a 2 dimensional transformation that can be applied to an element.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct TransformationMatrix {
    /// 2x2 matrix containing rotation and scale,
    /// stored row-major
    pub rotation_scale: [[f32; 2]; 2],
    /// translation vector
    pub translation: [f32; 2],
}

impl Eq for TransformationMatrix {}

impl TransformationMatrix {
    /// The unit matrix, has no effect.
    pub fn unit() -> Self {
        Self {
            rotation_scale: [[1.0, 0.0], [0.0, 1.0]],
            translation: [0.0, 0.0],
        }
    }

    /// Move the origin by a given point
    pub fn translate(self, point: Point<ScaledPixels>) -> Self {
        self.compose(Self {
            rotation_scale: [[1.0, 0.0], [0.0, 1.0]],
            translation: [point.x.0, point.y.0],
        })
    }

    /// Clockwise rotation in radians around the origin
    pub fn rotate(self, angle: Radians) -> Self {
        self.compose(Self {
            rotation_scale: [
                [angle.0.cos(), -angle.0.sin()],
                [angle.0.sin(), angle.0.cos()],
            ],
            translation: [0.0, 0.0],
        })
    }

    /// Scale around the origin
    pub fn scale(self, size: Size<f32>) -> Self {
        self.compose(Self {
            rotation_scale: [[size.width, 0.0], [0.0, size.height]],
            translation: [0.0, 0.0],
        })
    }

    /// Perform matrix multiplication with another transformation
    /// to produce a new transformation that is the result of
    /// applying both transformations: first, `other`, then `self`.
    #[inline]
    pub fn compose(self, other: TransformationMatrix) -> TransformationMatrix {
        if other == Self::unit() {
            return self;
        }
        // Perform matrix multiplication
        TransformationMatrix {
            rotation_scale: [
                [
                    self.rotation_scale[0][0] * other.rotation_scale[0][0]
                        + self.rotation_scale[0][1] * other.rotation_scale[1][0],
                    self.rotation_scale[0][0] * other.rotation_scale[0][1]
                        + self.rotation_scale[0][1] * other.rotation_scale[1][1],
                ],
                [
                    self.rotation_scale[1][0] * other.rotation_scale[0][0]
                        + self.rotation_scale[1][1] * other.rotation_scale[1][0],
                    self.rotation_scale[1][0] * other.rotation_scale[0][1]
                        + self.rotation_scale[1][1] * other.rotation_scale[1][1],
                ],
            ],
            translation: [
                self.translation[0]
                    + self.rotation_scale[0][0] * other.translation[0]
                    + self.rotation_scale[0][1] * other.translation[1],
                self.translation[1]
                    + self.rotation_scale[1][0] * other.translation[0]
                    + self.rotation_scale[1][1] * other.translation[1],
            ],
        }
    }

    /// The smallest bounds that contain `bounds` once it is transformed.
    pub(crate) fn transform_bounds(&self, bounds: Bounds<ScaledPixels>) -> Bounds<ScaledPixels> {
        if *self == Self::unit() {
            return bounds;
        }
        let [[xx, xy], [yx, yy]] = self.rotation_scale;
        let [translate_x, translate_y] = self.translation;
        let corners = [
            bounds.origin,
            bounds.top_right(),
            bounds.bottom_left(),
            bounds.bottom_right(),
        ]
        .map(|corner| {
            Point::new(
                ScaledPixels(xx * corner.x.0 + xy * corner.y.0 + translate_x),
                ScaledPixels(yx * corner.x.0 + yy * corner.y.0 + translate_y),
            )
        });
        let [first, rest @ ..] = corners;
        let top_left = rest.iter().fold(first, |min, corner| min.min(corner));
        let bottom_right = rest.iter().fold(first, |max, corner| max.max(corner));
        Bounds::from_corners(top_left, bottom_right)
    }

    /// Apply transformation to a point, mainly useful for debugging
    pub fn apply(&self, point: Point<Pixels>) -> Point<Pixels> {
        let input = [point.x.0, point.y.0];
        let mut output = self.translation;
        for (i, output_cell) in output.iter_mut().enumerate() {
            for (k, input_cell) in input.iter().enumerate() {
                *output_cell += self.rotation_scale[i][k] * *input_cell;
            }
        }
        Point::new(output[0].into(), output[1].into())
    }
}

impl Default for TransformationMatrix {
    fn default() -> Self {
        Self::unit()
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct MonochromeSprite {
    pub order: DrawOrder,
    pub animation: SpriteAnimationId,
    pub tile: AtlasTile,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub transformation: TransformationMatrix,
}

/// Refers to an animation of the scene a sprite is inserted into.
///
/// A single `u32` so it fits the sprite's existing padding and leaves the
/// instance layout unchanged on every backend; renderers ignore it.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct SpriteAnimationId(u32);

impl SpriteAnimationId {
    /// No animation.
    pub const NONE: Self = Self(u32::MAX);
}

impl Default for SpriteAnimationId {
    fn default() -> Self {
        Self::NONE
    }
}

/// A [`TimedTransformation`] the window applies to a sprite right before
/// every present, so the scene can be presented again without being redrawn.
#[derive(Copy, Clone, Debug)]
pub(crate) struct SpriteAnimation {
    transformation: TimedTransformation,
    center: Point<Pixels>,
    scale_factor: f32,
    base_color: Hsla,
    sprite_index: usize,
}

impl SpriteAnimation {
    pub(crate) fn new(
        transformation: TimedTransformation,
        center: Point<Pixels>,
        scale_factor: f32,
    ) -> Self {
        Self {
            transformation,
            center,
            scale_factor,
            base_color: Hsla::default(),
            sprite_index: usize::MAX,
        }
    }
}

impl From<MonochromeSprite> for Primitive {
    fn from(sprite: MonochromeSprite) -> Self {
        Primitive::MonochromeSprite(sprite)
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct SubpixelSprite {
    pub order: DrawOrder,
    pub pad: u32, // align to 8 bytes
    pub tile: AtlasTile,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub transformation: TransformationMatrix,
}

impl From<SubpixelSprite> for Primitive {
    fn from(sprite: SubpixelSprite) -> Self {
        Primitive::SubpixelSprite(sprite)
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PolychromeSprite {
    pub order: DrawOrder,
    pub pad: u32,
    pub tile: AtlasTile,
    pub grayscale: PaddedBool32,
    pub opacity: f32,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
}

impl From<PolychromeSprite> for Primitive {
    fn from(sprite: PolychromeSprite) -> Self {
        Primitive::PolychromeSprite(sprite)
    }
}

#[derive(Clone, Debug)]
#[allow(missing_docs)]
pub struct PaintSurface {
    pub order: DrawOrder,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub image_buffer: objc2_core_foundation::CFRetained<objc2_core_video::CVPixelBuffer>,
}

impl From<PaintSurface> for Primitive {
    fn from(surface: PaintSurface) -> Self {
        Primitive::Surface(surface)
    }
}

/// Where a platform view shows through the scene.
///
/// The view sits beneath the window's rendered content, so the renderer
/// erases everything painted earlier within these bounds, and everything
/// painted later covers the view. The view is therefore treated as opaque.
#[derive(Clone, Copy, Debug)]
pub struct PaintNativeView {
    /// The view's position among the scene's other primitives.
    pub order: DrawOrder,
    /// The view these bounds belong to.
    pub id: NativeViewId,
    /// The hitbox that decides whether a mouse position reaches the view.
    pub hitbox_id: HitboxId,
    /// Where the view is laid out, before clipping.
    pub bounds: Bounds<ScaledPixels>,
    /// The clip applied to the view.
    pub content_mask: ContentMask<ScaledPixels>,
    /// The color to show where the view has not caught up with these bounds,
    /// or a transparent color for none.
    pub background: Hsla,
}

impl From<PaintNativeView> for Primitive {
    fn from(native_view: PaintNativeView) -> Self {
        Primitive::NativeView(native_view)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PathCurve {
    pub p0: Point<f32>,
    pub p1: Point<f32>,
    pub a: Point<f32>,
    pub b: Point<f32>,
    pub sign: f32,
    pub pad: u32, // align to 8 bytes
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PathPaint {
    /// The path's bounds, in device pixels.
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Background,
    pub even_odd: PaddedBool32,
    pub pad: u32, // align to 8 bytes
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PathTile {
    pub paint: u32,
    pub curve_start: u32,
    pub curve_count: u32,
    pub backdrop: i32,
    pub top_left: Point<f32>,
    pub bottom_right: Point<f32>,
    pub reference: Point<f32>,
    pub curves_top_left: Point<f32>,
    pub curves_bottom_right: Point<f32>,
}

#[derive(Clone, Debug)]
#[expect(missing_docs)]
pub struct PaintedPath {
    order: DrawOrder,
    bounds: Bounds<ScaledPixels>,
    tiles: Rc<PathTiles>,
    paint: PathPaint,
}

#[expect(missing_docs)]
impl PaintedPath {
    /// Bins `path` into tiles, to be filled with `color` within `content_mask`.
    pub fn new(
        path: Path,
        scale_factor: f32,
        content_mask: ContentMask<Pixels>,
        color: Background,
    ) -> Self {
        let content_mask = content_mask.scale(scale_factor);
        let mut tiles = path.bin(scale_factor);
        tiles.retain_visible(content_mask.bounds);
        let paint = PathPaint {
            bounds: tiles.bounds(),
            content_mask,
            color,
            even_odd: path.even_odd().into(),
            pad: 0,
        };
        Self {
            order: 0,
            bounds: tiles.painted_bounds(),
            tiles: Rc::new(tiles),
            paint,
        }
    }

    pub fn tile_count(&self) -> usize {
        self.tiles.tiles().len()
    }

    pub fn append_to(
        &self,
        paints: &mut Vec<PathPaint>,
        curves: &mut Vec<PathCurve>,
        tiles: &mut Vec<PathTile>,
    ) {
        let paint_index = paints.len() as u32;
        let curve_start = curves.len() as u32;
        paints.push(self.paint);
        curves.extend_from_slice(self.tiles.curves());
        tiles.extend(self.tiles.tiles().iter().map(|tile| PathTile {
            paint: paint_index,
            curve_start: curve_start + tile.curve_start,
            ..*tile
        }));
    }
}

impl From<PaintedPath> for Primitive {
    fn from(path: PaintedPath) -> Self {
        Primitive::Path(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{point, size};

    fn square(x: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(0.)),
            size: size(ScaledPixels(10.), ScaledPixels(10.)),
        }
    }

    fn quad(x: f32) -> Quad {
        Quad {
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            ..Default::default()
        }
    }

    fn underline(x: f32) -> Underline {
        Underline {
            order: 0,
            pad: 0,
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            color: Hsla::default(),
            thickness: ScaledPixels(1.),
            wavy: false.into(),
        }
    }

    fn batch_labels(scene: &mut Scene) -> Vec<String> {
        scene.finish();
        scene.batches().map(|batch| batch.label()).collect()
    }

    #[test]
    fn canvas_slices_keep_primitives_when_the_range_splits_a_layer() {
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(quad(0.));
        let split = scene.len();
        scene.insert_primitive(quad(20.));
        scene.pop_layer();
        scene.finish();

        assert_eq!(scene.build_subscene(0..split).quads[0].bounds, square(0.));
        assert_eq!(
            scene.build_subscene(split..scene.len()).quads[0].bounds,
            square(20.)
        );
    }

    #[test]
    fn replayed_canvas_capture_keeps_its_operation_range() {
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0.));
        let start = scene.begin_canvas_capture();
        let bounds = square(20.);
        let mask = ContentMask { bounds };
        let id = CanvasCaptureId(1);
        scene.insert_primitive(quad(20.));
        scene
            .end_canvas_capture(
                start,
                id,
                bounds,
                mask.clone(),
                1.,
                CanvasEffectPass {
                    id: CanvasEffectId(1),
                    capture_id: id,
                    bounds,
                    content_mask: mask,
                    shader_label: "cached capture".into(),
                    metal_source: None,
                    wgsl_source: None,
                    hlsl_source: None,
                    vertex_entry: "vs_main".into(),
                    fragment_entry: "fs_main".into(),
                    uniforms: Vec::new(),
                    transparent_overlay: false,
                },
            )
            .unwrap();
        scene.finish();

        let mut next = Scene::default();
        next.replay(start..scene.len(), &scene);
        assert_eq!(next.canvas_captures().len(), 1);
        assert_eq!(next.canvas_captures()[0].operation_range, 0..1);
        assert_eq!(next.canvas_captures()[0].id, id);
        let subscene = next.build_subscene(0..1);
        assert_eq!(subscene.quads[0].bounds, bounds);
        assert!(subscene.canvas_captures().is_empty());
    }

    #[test]
    fn canvas_buffer_is_budgeted_and_shared_when_paint_replays() {
        let bounds = square(0.);
        let id = CanvasCaptureId(1);
        let mask = ContentMask { bounds };
        let chain = CanvasEffectChain {
            sampling: CanvasCaptureSampling::Base,
            stages: Vec::new(),
            composite: CanvasEffectPass {
                id: CanvasEffectId(id.0),
                capture_id: id,
                bounds,
                content_mask: mask,
                shader_label: "data fixture".into(),
                metal_source: None,
                wgsl_source: None,
                hlsl_source: None,
                vertex_entry: "vs_main".into(),
                fragment_entry: "fs_main".into(),
                uniforms: Vec::new(),
                transparent_overlay: false,
            },
        };
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0.));
        let register = |scene: &mut Scene, bounds, data| {
            scene.end_canvas_capture_with_resources(
                0,
                id,
                bounds,
                ContentMask { bounds },
                1.,
                chain.clone(),
                None,
                Some(data),
            )
        };
        let data = CanvasShaderBuffer::new(vec![[1., 2., 3., 4.]; 512].into());
        assert_eq!(
            register(&mut scene, bounds, CanvasShaderBuffer::new(Arc::from([]))),
            Err("empty Canvas shader buffer"),
        );
        let max = Bounds::new(
            Point::default(),
            size(ScaledPixels(4096.), ScaledPixels(4096.)),
        );
        assert_eq!(
            register(&mut scene, max, data.clone()),
            Err("canvas capture allocation exceeds backend byte budget"),
        );
        register(&mut scene, bounds, data.clone()).unwrap();
        scene.finish();

        let mut replay = Scene::default();
        replay.replay(0..scene.len(), &scene);
        let capture = &replay.canvas_captures()[0];
        assert_eq!(capture.additional_gpu_bytes(), Some(8192));
        let recorded = capture.shader_buffer.as_ref().unwrap();
        assert!(Arc::ptr_eq(&recorded.0, &data.0));
    }

    #[test]
    fn canvas_mesh_validates_draw_extent_and_accounts_for_depth_memory() {
        let bounds = square(0.);
        let id = CanvasCaptureId(1);
        let mask = ContentMask { bounds };
        let mut chain = CanvasEffectChain {
            sampling: CanvasCaptureSampling::Base,
            stages: vec![CanvasEffectStage {
                size: size(3072, 3072),
                format: CanvasStageFormat::Rgba8Unorm,
                shader_label: "mesh stage".into(),
                metal_source: None,
                wgsl_source: None,
                hlsl_source: None,
                vertex_entry: "vs_main".into(),
                fragment_entry: "fs_mesh".into(),
                uniforms: Vec::new(),
            }],
            composite: CanvasEffectPass {
                id: CanvasEffectId(id.0),
                capture_id: id,
                bounds,
                content_mask: mask.clone(),
                shader_label: "mesh composite".into(),
                metal_source: None,
                wgsl_source: None,
                hlsl_source: None,
                vertex_entry: "vs_main".into(),
                fragment_entry: "fs_main".into(),
                uniforms: Vec::new(),
                transparent_overlay: false,
            },
        };
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0.));
        let register = |scene: &mut Scene, chain, mesh, additional_meshes| {
            scene.end_canvas_capture_with_resource_plan(
                0,
                id,
                bounds,
                mask.clone(),
                1.,
                chain,
                CanvasEffectResources {
                    mesh: Some(mesh),
                    additional_meshes,
                    ..Default::default()
                },
            )
        };
        let mesh = CanvasMeshDraw {
            stage: 0,
            vertices: 3,
            instances: 2,
            depth: true,
            blend: false,
        };
        assert_eq!(
            register(
                &mut scene,
                chain.clone(),
                CanvasMeshDraw { stage: 1, ..mesh },
                Vec::new(),
            ),
            Err("invalid Canvas mesh stage"),
        );
        assert_eq!(
            register(
                &mut scene,
                chain.clone(),
                CanvasMeshDraw {
                    vertices: 4,
                    ..mesh
                },
                Vec::new(),
            ),
            Err("invalid Canvas mesh draw extent"),
        );
        assert_eq!(
            register(
                &mut scene,
                chain.clone(),
                CanvasMeshDraw {
                    vertices: 6,
                    instances: 3_000_000,
                    ..mesh
                },
                Vec::new(),
            ),
            Err("invalid Canvas mesh draw extent"),
        );
        assert_eq!(
            register(&mut scene, chain.clone(), mesh, Vec::new()),
            Err("canvas capture allocation exceeds backend byte budget"),
        );
        chain.stages[0].size = size(8, 8);
        chain.stages.push(CanvasEffectStage {
            size: size(4, 2),
            ..chain.stages[0].clone()
        });
        assert_eq!(
            register(&mut scene, chain.clone(), mesh, vec![mesh]),
            Err("Canvas mesh stages must be unique"),
        );
        let second_mesh = CanvasMeshDraw { stage: 1, ..mesh };
        register(&mut scene, chain, mesh, vec![second_mesh]).unwrap();
        scene.finish();

        let mut replay = Scene::default();
        replay.replay(0..scene.len(), &scene);
        let capture = &replay.canvas_captures()[0];
        assert_eq!(capture.mesh_for_stage(0), Some(mesh));
        assert_eq!(capture.mesh_for_stage(1), Some(second_mesh));
        assert_eq!(capture.mesh_for_stage(2), None);
        assert_eq!(
            capture.additional_gpu_bytes(),
            Some((8 * 8 + 4 * 2) * (4 + 4))
        );
    }

    #[test]
    fn canvas_stage_mipmaps_count_in_the_budget_and_survive_replay() {
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0.));
        let bounds = square(0.);
        let mask = ContentMask { bounds };
        let id = CanvasCaptureId(46);
        let mut chain = CanvasEffectChain {
            sampling: CanvasCaptureSampling::Base,
            stages: Vec::new(),
            composite: CanvasEffectPass {
                id: CanvasEffectId(id.0),
                capture_id: id,
                bounds,
                content_mask: mask.clone(),
                shader_label: "mip composite".into(),
                metal_source: None,
                wgsl_source: None,
                hlsl_source: None,
                vertex_entry: "vertex".into(),
                fragment_entry: "fragment".into(),
                uniforms: Vec::new(),
                transparent_overlay: false,
            },
        };
        chain.stages.push(CanvasEffectStage {
            size: size(8, 4),
            format: CanvasStageFormat::Rgba8Unorm,
            shader_label: "mip scratch".into(),
            metal_source: None,
            wgsl_source: None,
            hlsl_source: None,
            vertex_entry: "vertex".into(),
            fragment_entry: "fragment".into(),
            uniforms: Vec::new(),
        });
        let mut register = |stage, history, auxiliary_stage| {
            scene.end_canvas_capture_with_resource_plan(
                0,
                id,
                bounds,
                mask.clone(),
                1.,
                chain.clone(),
                CanvasEffectResources {
                    mipmapped_stage: Some(stage),
                    history,
                    auxiliary_stage,
                    ..Default::default()
                },
            )
        };
        assert_eq!(
            register(1, None, None),
            Err("Canvas mipmaps require a scratch stage")
        );
        assert_eq!(
            register(
                0,
                Some(CanvasFrameHistory {
                    stage: 0,
                    generation: 1,
                    step: 0
                }),
                None
            ),
            Err("Canvas mipmaps require a scratch stage"),
        );
        assert_eq!(
            register(0, None, Some(1)),
            Err("invalid Canvas auxiliary stage"),
        );
        register(0, None, Some(0)).unwrap();
        scene.finish();
        let mut replay = Scene::default();
        replay.replay(0..scene.len(), &scene);
        let capture = &replay.canvas_captures()[0];
        assert_eq!(capture.stage_sampling(0), CanvasCaptureSampling::Mipmapped);
        assert_eq!(capture.auxiliary_stage, Some(0));
        assert_eq!(capture.additional_gpu_bytes(), Some((32 + 8 + 2 + 1) * 4));
    }

    #[test]
    fn canvas_history_validates_the_stage_and_two_target_budget_and_survives_replay() {
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0.));
        let bounds = square(0.);
        let mask = ContentMask { bounds };
        let id = CanvasCaptureId(44);
        let mut chain = CanvasEffectChain {
            sampling: CanvasCaptureSampling::Base,
            stages: vec![CanvasEffectStage {
                size: size(3000, 2000),
                format: CanvasStageFormat::Rgba16Float,
                shader_label: "history".into(),
                metal_source: None,
                wgsl_source: None,
                hlsl_source: None,
                vertex_entry: "vs_main".into(),
                fragment_entry: "fs_main".into(),
                uniforms: Vec::new(),
            }],
            composite: CanvasEffectPass {
                id: CanvasEffectId(id.0),
                capture_id: id,
                bounds,
                content_mask: mask.clone(),
                shader_label: "composite".into(),
                metal_source: None,
                wgsl_source: None,
                hlsl_source: None,
                vertex_entry: "vs_main".into(),
                fragment_entry: "fs_main".into(),
                uniforms: Vec::new(),
                transparent_overlay: true,
            },
        };
        let register = |scene: &mut Scene, chain, stage| {
            scene.end_canvas_capture_with_history(
                0,
                id,
                bounds,
                mask.clone(),
                1.,
                chain,
                Some(CanvasFrameHistory {
                    stage,
                    generation: 3,
                    step: 9,
                }),
            )
        };
        assert_eq!(
            register(&mut scene, chain.clone(), 1),
            Err("invalid Canvas history stage")
        );
        assert_eq!(
            register(&mut scene, chain.clone(), 0),
            Err("canvas capture allocation exceeds backend byte budget")
        );
        assert!(scene.canvas_captures().is_empty());
        chain.stages[0].size = size(8, 8);
        register(&mut scene, chain, 0).unwrap();
        scene.finish();

        let mut replay = Scene::default();
        replay.replay(0..scene.len(), &scene);
        assert_eq!(
            replay.canvas_captures()[0].history,
            Some(CanvasFrameHistory {
                stage: 0,
                generation: 3,
                step: 9
            })
        );
    }

    #[test]
    fn canvas_chains_reject_invalid_stages_and_keep_their_order_on_replay() {
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0.));
        let bounds = square(0.);
        let mask = ContentMask { bounds };
        let id = CanvasCaptureId(42);
        let stage = CanvasEffectStage {
            size: size(8, 8),
            format: CanvasStageFormat::Rgba16Float,
            shader_label: "stage".into(),
            metal_source: None,
            wgsl_source: None,
            hlsl_source: None,
            vertex_entry: "vs_main".into(),
            fragment_entry: "fs_main".into(),
            uniforms: vec![1; 16],
        };
        let mut chain = CanvasEffectChain {
            sampling: CanvasCaptureSampling::Mipmapped,
            stages: vec![stage.clone(); 17],
            composite: CanvasEffectPass {
                id: CanvasEffectId(1),
                capture_id: id,
                bounds,
                content_mask: mask.clone(),
                shader_label: "composite".into(),
                metal_source: None,
                wgsl_source: None,
                hlsl_source: None,
                vertex_entry: "vs_main".into(),
                fragment_entry: "fs_main".into(),
                uniforms: Vec::new(),
                transparent_overlay: false,
            },
        };
        assert_eq!(
            scene.end_canvas_capture_with_chain(0, id, bounds, mask.clone(), 1., chain.clone()),
            Err("Canvas effect chains support up to sixteen intermediate stages")
        );
        chain.stages.truncate(2);
        chain.stages[1].size = size(4096, 4096);
        assert_eq!(
            scene.end_canvas_capture_with_chain(0, id, bounds, mask.clone(), 1., chain.clone()),
            Err("canvas capture allocation exceeds backend byte budget")
        );
        assert!(scene.canvas_captures().is_empty());
        chain.stages[1].size = size(4, 4);
        let mut register = |pass_inputs| {
            scene.end_canvas_capture_with_resource_plan(
                0,
                id,
                bounds,
                mask.clone(),
                1.,
                chain.clone(),
                CanvasEffectResources {
                    pass_inputs,
                    ..Default::default()
                },
            )
        };
        assert_eq!(
            register(vec![[None; 2]; 2]),
            Err("Canvas pass inputs must reference completed stages"),
        );
        assert_eq!(
            register(vec![[None; 2], [None, Some(1)], [None; 2]]),
            Err("Canvas pass inputs must reference completed stages"),
        );
        let inputs = vec![[None; 2], [None, Some(0)], [Some(1), Some(0)]];
        register(inputs.clone()).unwrap();

        let mut next = Scene::default();
        next.replay(0..1, &scene);
        let capture = &next.canvas_captures()[0];
        assert_eq!(capture.sampling, CanvasCaptureSampling::Mipmapped);
        assert_eq!(capture.stages[0].size, size(8, 8));
        assert_eq!(capture.stages[1].size, size(4, 4));
        assert_eq!(capture.stages[1].uniforms, vec![1; 16]);
        assert_eq!(capture.pass_inputs, inputs);
    }

    #[test]
    fn a_native_view_in_a_layer_is_covered_by_what_the_layer_paints_after_it() {
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(quad(0.));
        scene.insert_primitive(PaintNativeView {
            order: 0,
            id: NativeViewId::for_test(1),
            hitbox_id: HitboxId::placeholder(),
            bounds: square(0.),
            content_mask: ContentMask { bounds: square(0.) },
            background: Hsla::default(),
        });
        scene.insert_primitive(quad(0.));
        // A quad beside the view shares nothing with it, so it isn't held back.
        scene.insert_primitive(quad(20.));
        scene.pop_layer();
        assert_eq!(
            batch_labels(&mut scene),
            ["quads (1)", "native views (1)", "quads (2)"]
        );
    }

    #[test]
    fn a_native_view_painted_twice_is_kept_where_it_was_painted_first() {
        let native_view = |hitbox_id: HitboxId, x: f32| PaintNativeView {
            order: 0,
            id: NativeViewId::for_test(1),
            hitbox_id,
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            background: Hsla::default(),
        };
        let first_hitbox = HitboxId::placeholder();
        let second_hitbox = first_hitbox.next();
        let mut scene = Scene::default();
        // The quad can't be drawn with the underline it covers, so the first
        // occurrence, painted over both, is drawn after the second, which
        // overlaps nothing.
        scene.insert_primitive(underline(0.));
        scene.insert_primitive(quad(0.));
        scene.insert_primitive(native_view(first_hitbox, 0.));
        scene.insert_primitive(native_view(second_hitbox, 20.));
        scene.finish();

        let shown = scene
            .native_views
            .iter()
            .map(|native_view| native_view.bounds)
            .collect::<Vec<_>>();
        assert_eq!(shown, [square(0.)]);
    }

    #[test]
    fn layers_are_drawn_in_paint_order() {
        // A quad painted after a layer goes above it.
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0.));
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.insert_primitive(underline(5.));
        scene.pop_layer();
        scene.insert_primitive(quad(5.));
        assert_eq!(
            batch_labels(&mut scene),
            ["quads (1)", "underlines (2)", "quads (1)"]
        );

        // A layer goes above the layer painted before it.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.pop_layer();
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["underlines (1)", "quads (1)"]);
    }

    #[test]
    fn nested_layers_are_drawn_above_their_parents() {
        // A layer has one draw order, so what it paints after a nested layer
        // still goes below that layer.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        scene.insert_primitive(underline(5.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["underlines (2)", "quads (1)"]);

        // The same holds when the nested layer shares its parent's order.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(quad(0.));
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        scene.insert_primitive(quad(8.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["quads (3)"]);
        assert_eq!(
            scene
                .quads
                .iter()
                .map(|quad| quad.bounds)
                .collect::<Vec<_>>(),
            [square(0.), square(8.), square(5.)]
        );

        // A layer goes above the layers nested in the layer before it.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.pop_layer();
        scene.pop_layer();
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["underlines (1)", "quads (1)"]);
    }
}
