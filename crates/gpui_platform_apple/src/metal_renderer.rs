use crate::metal_atlas::MetalAtlas;
use anyhow::{Context as _, Result};
use block2::RcBlock;
use gpui::{
    AtlasTextureId, Bounds, CanvasCapabilities, CanvasCaptureId, CanvasCaptureRange,
    CanvasCaptureSampling, CanvasEffectPass, CanvasEffectStage, CanvasFrameDiagnostics,
    CanvasHistoryPair, CanvasMeshDraw, CanvasStageFormat, CanvasStageReadback, ContentMask,
    DevicePixels, PaintSurface, PaintedPath, PrimitiveBatch, ScaledPixels, Scene, Size, quad_depth,
    quad_depth_scale, size,
};
#[cfg(feature = "bench-support")]
use gpui::{CanvasWindowFrameProfile, CanvasWindowProfileBatch};
#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
use image::RgbaImage;
use objc2::{Message, rc::Retained, runtime::ProtocolObject};
use objc2_core_foundation::{CFRetained, CGSize};
use objc2_core_graphics::{CGColorSpace, kCGColorSpaceDisplayP3};
use objc2_core_video::{
    CVMetalTexture, CVMetalTextureCache, CVMetalTextureGetTexture, CVPixelBufferGetHeight,
    CVPixelBufferGetHeightOfPlane, CVPixelBufferGetPixelFormatType, CVPixelBufferGetWidth,
    CVPixelBufferGetWidthOfPlane, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, kCVReturnSuccess,
};
use objc2_foundation::{NSRange, NSString};
use objc2_metal::MTLCommandBufferStatus;
#[cfg(target_os = "macos")]
use objc2_metal::MTLCopyAllDevices;
#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
use objc2_metal::MTLRegion;
use objc2_metal::{
    MTLBlendFactor, MTLBlendOperation, MTLBlitCommandEncoder, MTLBuffer, MTLClearColor,
    MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLCompareFunction,
    MTLCreateSystemDefaultDevice, MTLDepthStencilDescriptor, MTLDepthStencilState, MTLDevice,
    MTLDrawable, MTLGPUFamily, MTLLibrary, MTLLoadAction, MTLPixelFormat, MTLPrimitiveType,
    MTLRenderCommandEncoder, MTLRenderPassDescriptor, MTLRenderPipelineDescriptor,
    MTLRenderPipelineState, MTLResourceOptions, MTLSamplerAddressMode, MTLSamplerDescriptor,
    MTLSamplerMinMagFilter, MTLSamplerMipFilter, MTLSamplerState, MTLScissorRect, MTLStorageMode,
    MTLStoreAction, MTLTexture, MTLTextureDescriptor, MTLTextureUsage, MTLViewport, MTLWinding,
};
use objc2_metal::{MTLOrigin, MTLSize};
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};
use parking_lot::Mutex;

use std::{
    cell::Cell,
    collections::HashMap,
    hash::{Hash, Hasher},
    mem,
    mem::MaybeUninit,
    ops::Range,
    ptr, slice,
    sync::Arc,
    time::Instant,
};
#[cfg(feature = "bench-support")]
use std::{
    collections::VecDeque,
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

#[cfg(not(feature = "runtime_shaders"))]
const SHADERS_METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders.metallib"));
#[cfg(feature = "runtime_shaders")]
const SHADERS_SOURCE_FILE: &str = include_str!(concat!(env!("OUT_DIR"), "/stitched_shaders.metal"));
/// Metal requires the offset a buffer is bound at to be 256-byte aligned.
const INSTANCE_BUFFER_ALIGNMENT: usize = 256;
const MAX_INSTANCE_BUFFER_SIZE: usize = 256 * 1024 * 1024;

pub type Context = Arc<Mutex<InstanceBufferPool>>;
pub type Renderer = MetalRenderer;

pub fn new_renderer(
    context: self::Context,
    transparent: bool,
    use_display_p3: bool,
) -> Result<Renderer> {
    MetalRenderer::new(context, transparent, use_display_p3)
}

pub struct InstanceBufferPool {
    buffer_size: usize,
    buffers: Vec<InstanceBuffer>,
}

impl Default for InstanceBufferPool {
    fn default() -> Self {
        Self {
            buffer_size: 2 * 1024 * 1024,
            buffers: Vec::new(),
        }
    }
}

struct InstanceBuffer {
    metal_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    size: usize,
}

// SAFETY: Each buffer has one CPU writer and returns to the mutex-protected pool only after GPU completion.
unsafe impl Send for InstanceBuffer {}

impl InstanceBufferPool {
    pub(crate) fn reset(&mut self, buffer_size: usize) {
        self.buffer_size = buffer_size;
        self.buffers.clear();
    }

    fn acquire(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        unified_memory: bool,
    ) -> Result<InstanceBuffer> {
        if let Some(buffer) = self.buffers.pop() {
            return Ok(buffer);
        }
        let options = if unified_memory {
            MTLResourceOptions::StorageModeShared
                // Buffers are write only which can benefit from the combined cache
                // https://developer.apple.com/documentation/metal/mtlresourceoptions/cpucachemodewritecombined
                | MTLResourceOptions::CPUCacheModeWriteCombined
        } else {
            MTLResourceOptions::StorageModeManaged
        };
        let buffer = device
            .newBufferWithLength_options(self.buffer_size, options)
            .with_context(|| format!("allocating {}-byte instance buffer", self.buffer_size))?;
        Ok(InstanceBuffer {
            metal_buffer: buffer,
            size: self.buffer_size,
        })
    }

    fn release(&mut self, buffer: InstanceBuffer) {
        if buffer.size == self.buffer_size {
            self.buffers.push(buffer)
        }
    }
}

type CanvasMetalTexture = Retained<ProtocolObject<dyn MTLTexture>>;

struct CanvasMetalHistory {
    targets: CanvasHistoryPair<CanvasMetalTexture>,
    clear_previous: bool,
}

fn canvas_stage_format(stage: &CanvasEffectStage) -> MTLPixelFormat {
    match stage.format {
        CanvasStageFormat::Rgba8Unorm => MTLPixelFormat::RGBA8Unorm,
        CanvasStageFormat::Rgba16Float => MTLPixelFormat::RGBA16Float,
    }
}

fn canvas_stage_matches(
    target: &ProtocolObject<dyn MTLTexture>,
    stage: &CanvasEffectStage,
    sampling: CanvasCaptureSampling,
) -> bool {
    target.width() == stage.size.width as usize
        && target.height() == stage.size.height as usize
        && target.pixelFormat() == canvas_stage_format(stage)
        && target.mipmapLevelCount()
            == sampling.mip_levels(stage.size.width, stage.size.height) as usize
}

fn canvas_stage_texture(
    device: &ProtocolObject<dyn MTLDevice>,
    stage: &CanvasEffectStage,
    sampling: CanvasCaptureSampling,
) -> Result<Retained<ProtocolObject<dyn MTLTexture>>> {
    let desc = MTLTextureDescriptor::new();
    desc.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
    desc.setStorageMode(MTLStorageMode::Private);
    // SAFETY: Scene validation checked the complete stage extent.
    unsafe {
        desc.setWidth(stage.size.width as usize);
        desc.setHeight(stage.size.height as usize);
        desc.setMipmapLevelCount(sampling.mip_levels(stage.size.width, stage.size.height) as usize);
    }
    desc.setPixelFormat(canvas_stage_format(stage));
    device
        .newTextureWithDescriptor(&desc)
        .context("allocating a Canvas stage texture")
}

struct CanvasMetalState {
    pipelines: HashMap<u64, Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
    sampler: Retained<ProtocolObject<dyn MTLSamplerState>>,
    mesh_depth_state: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    capture_targets: Vec<Retained<ProtocolObject<dyn MTLTexture>>>,
    stage_targets: Vec<Retained<ProtocolObject<dyn MTLTexture>>>,
    histories: HashMap<CanvasCaptureId, CanvasMetalHistory>,
    diagnostics: CanvasFrameDiagnostics,
}

impl CanvasMetalState {
    fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self> {
        let sampler_desc = MTLSamplerDescriptor::new();
        sampler_desc.setMinFilter(MTLSamplerMinMagFilter::Linear);
        sampler_desc.setMagFilter(MTLSamplerMinMagFilter::Linear);
        sampler_desc.setMipFilter(MTLSamplerMipFilter::Linear);
        sampler_desc.setSAddressMode(MTLSamplerAddressMode::ClampToEdge);
        sampler_desc.setTAddressMode(MTLSamplerAddressMode::ClampToEdge);
        let sampler = device
            .newSamplerStateWithDescriptor(&sampler_desc)
            .context("creating Canvas linear sampler state")?;
        let depth = MTLDepthStencilDescriptor::new();
        depth.setDepthCompareFunction(MTLCompareFunction::LessEqual);
        depth.setDepthWriteEnabled(true);
        let mesh_depth_state = device
            .newDepthStencilStateWithDescriptor(&depth)
            .context("creating Canvas mesh depth state")?;
        Ok(Self {
            pipelines: HashMap::new(),
            sampler,
            mesh_depth_state,
            capture_targets: Vec::new(),
            stage_targets: Vec::new(),
            histories: HashMap::new(),
            diagnostics: CanvasFrameDiagnostics::default(),
        })
    }

    fn release_targets(&mut self) {
        self.capture_targets.clear();
        self.stage_targets.clear();
        self.histories.clear();
        self.diagnostics.active_captures = 0;
        self.diagnostics.live_targets = 0;
        self.diagnostics.capture_alloc_bytes = 0;
        self.diagnostics.last_gpu_encode_us = 0;
        self.diagnostics.readback_count = 0;
        self.diagnostics.errors.clear();
    }

    fn ensure_targets(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        sampling: &[CanvasCaptureSampling],
        width: usize,
        height: usize,
        stage_bytes: usize,
    ) -> Result<()> {
        let limits = CanvasCapabilities::metal_default();
        let count = sampling.len();
        let max_dimension = limits.max_capture_dimension as usize;
        anyhow::ensure!(
            count <= limits.max_active_captures
                && (1..=max_dimension).contains(&width)
                && (1..=max_dimension).contains(&height),
            "Canvas capture targets exceed the Metal extent or count limit ({count} × {width}×{height})"
        );
        // Each capture currently uses a full-drawable BGRA8 texture. Budget the
        // actual allocations before encoding, including simultaneous captures.
        let bytes = sampling
            .iter()
            .try_fold(stage_bytes, |total, sampling| {
                total.checked_add(sampling.texture_bytes(width as u32, height as u32, 4)?)
            })
            .context("calculating Canvas Metal texel payload")?;
        anyhow::ensure!(
            bytes <= limits.max_capture_bytes,
            "Canvas capture targets exceed the Metal byte budget ({bytes} bytes)"
        );
        let needs_rebuild = self.capture_targets.len() != count
            || self
                .capture_targets
                .iter()
                .zip(sampling)
                .any(|(t, sampling)| {
                    t.width() != width
                        || t.height() != height
                        || t.mipmapLevelCount()
                            != sampling.mip_levels(width as u32, height as u32) as usize
                });
        if needs_rebuild {
            self.capture_targets.clear();
            let desc = MTLTextureDescriptor::new();
            // SAFETY: width and height are positive viewport dimensions supported by Metal.
            unsafe {
                desc.setWidth(width);
                desc.setHeight(height);
            }
            desc.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
            desc.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
            desc.setStorageMode(MTLStorageMode::Private);
            self.capture_targets = sampling
                .iter()
                .map(|sampling| {
                    // SAFETY: The levels are bounded by the dimensions set above.
                    unsafe {
                        desc.setMipmapLevelCount(
                            sampling.mip_levels(width as u32, height as u32) as usize
                        );
                    }
                    device
                        .newTextureWithDescriptor(&desc)
                        .context("allocating private Canvas subtree capture texture")
                })
                .collect::<Result<Vec<_>>>()?;
        }
        self.diagnostics.live_targets = self.capture_targets.len();
        self.diagnostics.capture_alloc_bytes = bytes;
        Ok(())
    }

    fn ensure_stage_targets(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        stages: &[(&CanvasEffectStage, CanvasCaptureSampling)],
    ) -> Result<()> {
        if self.stage_targets.len() != stages.len()
            || self
                .stage_targets
                .iter()
                .zip(stages)
                .any(|(target, (stage, sampling))| !canvas_stage_matches(target, stage, *sampling))
        {
            self.stage_targets.clear();
            self.stage_targets = stages
                .iter()
                .map(|(stage, sampling)| canvas_stage_texture(device, stage, *sampling))
                .collect::<Result<Vec<_>>>()?;
        }
        self.diagnostics.live_targets += self.stage_targets.len();
        Ok(())
    }

    fn ensure_histories(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        captures: &[CanvasCaptureRange],
    ) -> Result<()> {
        self.histories.retain(|id, _| {
            captures
                .iter()
                .any(|capture| capture.id == *id && capture.history.is_some())
        });
        for capture in captures {
            let Some(history) = capture.history else {
                continue;
            };
            let stage = capture
                .stages
                .get(history.stage)
                .context("locating Canvas history stage")?;
            if let Some(entry) = self.histories.get_mut(&capture.id)
                && entry.targets.accepts(history)
                && canvas_stage_matches(&entry.targets.current, stage, CanvasCaptureSampling::Base)
            {
                entry.targets.select_step(history.step);
                continue;
            }
            self.histories.remove(&capture.id);
            self.histories.insert(
                capture.id,
                CanvasMetalHistory {
                    targets: CanvasHistoryPair::new(
                        history,
                        canvas_stage_texture(device, stage, CanvasCaptureSampling::Base)?,
                        canvas_stage_texture(device, stage, CanvasCaptureSampling::Base)?,
                    ),
                    clear_previous: true,
                },
            );
        }
        self.diagnostics.live_targets += self.histories.len() * 2;
        Ok(())
    }

    fn pipeline_for(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        shader: CanvasMetalShader<'_>,
        format: MTLPixelFormat,
        blend: bool,
        depth: bool,
    ) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
        let source = shader
            .source
            .context("Canvas pass missing Metal shader source")?;
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        shader.label.hash(&mut hasher);
        source.hash(&mut hasher);
        shader.vertex.hash(&mut hasher);
        shader.fragment.hash(&mut hasher);
        format.0.hash(&mut hasher);
        blend.hash(&mut hasher);
        depth.hash(&mut hasher);
        let key = hasher.finish();
        if let Some(existing) = self.pipelines.get(&key) {
            return Ok(existing.clone());
        }
        let library = device
            .newLibraryWithSource_options_error(&NSString::from_str(source), None)
            .with_context(|| format!("compiling Canvas Metal shader {}", shader.label))?;
        let vertex_fn = library
            .newFunctionWithName(&NSString::from_str(&shader.vertex))
            .with_context(|| {
                format!(
                    "locating Canvas vertex entry {} in {}",
                    shader.vertex, shader.label
                )
            })?;
        let fragment_fn = library
            .newFunctionWithName(&NSString::from_str(&shader.fragment))
            .with_context(|| {
                format!(
                    "locating Canvas fragment entry {} in {}",
                    shader.fragment, shader.label
                )
            })?;
        let desc = MTLRenderPipelineDescriptor::new();
        desc.setLabel(Some(&NSString::from_str(&shader.label)));
        desc.setVertexFunction(Some(vertex_fn.as_ref()));
        desc.setFragmentFunction(Some(fragment_fn.as_ref()));
        if depth {
            desc.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);
        }
        // SAFETY: Color attachment 0 always exists on a newly allocated descriptor.
        let att = unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) };
        att.setPixelFormat(format);
        att.setBlendingEnabled(blend);
        att.setRgbBlendOperation(MTLBlendOperation::Add);
        att.setAlphaBlendOperation(MTLBlendOperation::Add);
        att.setSourceRGBBlendFactor(MTLBlendFactor::One);
        att.setSourceAlphaBlendFactor(MTLBlendFactor::One);
        att.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
        att.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
        let pipeline = device
            .newRenderPipelineStateWithDescriptor_error(&desc)
            .with_context(|| format!("creating Canvas Metal pipeline {}", shader.label))?;
        self.pipelines.insert(key, pipeline.clone());
        Ok(pipeline)
    }
}

struct CanvasMetalShader<'a> {
    label: &'a str,
    source: Option<&'a str>,
    vertex: &'a str,
    fragment: &'a str,
}

impl<'a> From<&'a CanvasEffectPass> for CanvasMetalShader<'a> {
    fn from(pass: &'a CanvasEffectPass) -> Self {
        Self {
            label: &pass.shader_label,
            source: pass.metal_source.as_ref().map(|source| source.as_ref()),
            vertex: &pass.vertex_entry,
            fragment: &pass.fragment_entry,
        }
    }
}

impl<'a> From<&'a CanvasEffectStage> for CanvasMetalShader<'a> {
    fn from(stage: &'a CanvasEffectStage) -> Self {
        Self {
            label: &stage.shader_label,
            source: stage.metal_source.as_ref().map(|source| source.as_ref()),
            vertex: &stage.vertex_entry,
            fragment: &stage.fragment_entry,
        }
    }
}

fn clear_canvas_history(
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    target: &ProtocolObject<dyn MTLTexture>,
) -> Result<()> {
    let descriptor = MTLRenderPassDescriptor::new();
    // SAFETY: Color attachment zero exists on a new render pass descriptor.
    let attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
    attachment.setTexture(Some(target));
    attachment.setLoadAction(MTLLoadAction::Clear);
    attachment.setStoreAction(MTLStoreAction::Store);
    attachment.setClearColor(MTLClearColor {
        red: 0.,
        green: 0.,
        blue: 0.,
        alpha: 0.,
    });
    commands
        .renderCommandEncoderWithDescriptor(&descriptor)
        .context("clearing the previous Canvas history")?
        .endEncoding();
    Ok(())
}

fn encode_canvas_readback(
    device: &ProtocolObject<dyn MTLDevice>,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    source: &ProtocolObject<dyn MTLTexture>,
    size: Size<u32>,
    request: &CanvasStageReadback,
) -> Result<()> {
    let Some(submission) = request.begin() else {
        return Ok(());
    };
    let pitch =
        CanvasStageReadback::row_pitch(size).context("invalid Metal Canvas readback size")?;
    let len = pitch * size.height as usize;
    let buffer = device
        .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
        .context("allocating Metal Canvas readback")?;
    let blit = commands
        .blitCommandEncoder()
        .context("encoding Metal Canvas readback")?;
    // The validated scratch target contains mip zero at the requested extent.
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
            source, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 },
            MTLSize { width: size.width as usize, height: size.height as usize, depth: 1 },
            &buffer, 0, pitch, len,
        );
    }
    blit.endEncoding();

    let submission = Cell::new(Some(submission));
    let completion = RcBlock::new(
        move |commands: ptr::NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            let Some(submission) = submission.take() else {
                return;
            };
            // Metal owns the command buffer for the duration of this callback and
            // makes the completed copy visible in the retained shared buffer.
            let result =
                if unsafe { commands.as_ref() }.status() == MTLCommandBufferStatus::Completed {
                    let mapped = unsafe {
                        std::slice::from_raw_parts(buffer.contents().as_ptr().cast::<u8>(), len)
                    };
                    CanvasStageReadback::unpack(size, pitch, mapped)
                } else {
                    Err("Metal Canvas readback command failed".into())
                };
            submission.complete(result);
        },
    );
    // Metal retains this block and its staging buffer through the GPU fence.
    unsafe { commands.addCompletedHandler(RcBlock::as_ptr(&completion)) };
    Ok(())
}

struct CanvasMetalEncoder<'a> {
    commands: &'a ProtocolObject<dyn MTLCommandBuffer>,
    sampler: &'a ProtocolObject<dyn MTLSamplerState>,
    capture: &'a ProtocolObject<dyn MTLTexture>,
    history: Option<&'a ProtocolObject<dyn MTLTexture>>,
    inputs: [Option<&'a ProtocolObject<dyn MTLTexture>>; 2],
    shader_buffer: Option<&'a ProtocolObject<dyn MTLBuffer>>,
    mesh_depth_state: &'a ProtocolObject<dyn MTLDepthStencilState>,
}

fn canvas_mesh_depth(
    device: &ProtocolObject<dyn MTLDevice>,
    target: &ProtocolObject<dyn MTLTexture>,
) -> Result<Retained<ProtocolObject<dyn MTLTexture>>> {
    let descriptor = MTLTextureDescriptor::new();
    // SAFETY: The existing color target provides a valid extent for this device.
    unsafe {
        descriptor.setWidth(target.width());
        descriptor.setHeight(target.height());
    }
    descriptor.setPixelFormat(MTLPixelFormat::Depth32Float);
    descriptor.setUsage(MTLTextureUsage::RenderTarget);
    descriptor.setStorageMode(MTLStorageMode::Private);
    device
        .newTextureWithDescriptor(&descriptor)
        .context("allocating Canvas mesh depth")
}

impl CanvasMetalEncoder<'_> {
    #[allow(clippy::too_many_arguments)]
    fn draw(
        &self,
        target: &ProtocolObject<dyn MTLTexture>,
        input: &ProtocolObject<dyn MTLTexture>,
        pipeline: &ProtocolObject<dyn MTLRenderPipelineState>,
        uniforms: &[u8],
        scissor: Option<MTLScissorRect>,
        mesh: Option<CanvasMeshDraw>,
        depth: Option<&ProtocolObject<dyn MTLTexture>>,
    ) -> Result<()> {
        let descriptor = MTLRenderPassDescriptor::new();
        // SAFETY: Color attachment zero exists on a new render pass descriptor.
        let attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
        attachment.setTexture(Some(target));
        attachment.setStoreAction(MTLStoreAction::Store);
        if scissor.is_some() {
            attachment.setLoadAction(MTLLoadAction::Load);
        } else {
            attachment.setLoadAction(MTLLoadAction::Clear);
            attachment.setClearColor(MTLClearColor {
                red: 0.,
                green: 0.,
                blue: 0.,
                alpha: 0.,
            });
        }
        if let Some(depth) = depth {
            let attachment = descriptor.depthAttachment();
            attachment.setTexture(Some(depth));
            attachment.setLoadAction(MTLLoadAction::Clear);
            attachment.setStoreAction(MTLStoreAction::DontCare);
            attachment.setClearDepth(1.0);
        }
        let encoder = self
            .commands
            .renderCommandEncoderWithDescriptor(&descriptor)
            .context("creating Canvas effect render pass")?;
        encoder.setViewport(MTLViewport {
            originX: 0.,
            originY: 0.,
            width: target.width() as f64,
            height: target.height() as f64,
            znear: 0.,
            zfar: 1.,
        });
        if let Some(scissor) = scissor {
            encoder.setScissorRect(scissor);
        }
        encoder.setRenderPipelineState(pipeline);
        if mesh.is_some() {
            encoder.setFrontFacingWinding(MTLWinding::CounterClockwise);
        }
        if depth.is_some() {
            encoder.setDepthStencilState(Some(self.mesh_depth_state));
        }
        let uniforms = if uniforms.is_empty() {
            &[0u8; 64][..]
        } else {
            uniforms
        };
        // SAFETY: Metal copies uniform bytes and retains bound resources for this command buffer.
        unsafe {
            encoder.setFragmentTexture_atIndex(Some(input), 0);
            encoder.setFragmentTexture_atIndex(Some(self.capture), 1);
            encoder.setFragmentTexture_atIndex(Some(self.history.unwrap_or(self.capture)), 2);
            for (index, input) in self.inputs.into_iter().enumerate() {
                encoder.setFragmentTexture_atIndex(Some(input.unwrap_or(self.capture)), 3 + index);
            }
            encoder.setFragmentSamplerState_atIndex(Some(self.sampler), 0);
            let uniforms_ptr = ptr::NonNull::new_unchecked(uniforms.as_ptr() as *mut _);
            encoder.setFragmentBytes_length_atIndex(uniforms_ptr, uniforms.len(), 0);
            encoder.setVertexBytes_length_atIndex(uniforms_ptr, uniforms.len(), 0);
            if let Some(data) = self.shader_buffer {
                encoder.setVertexBuffer_offset_atIndex(Some(data), 0, 1);
                encoder.setFragmentBuffer_offset_atIndex(Some(data), 0, 1);
            }
            if let Some(mesh) = mesh {
                encoder.drawPrimitives_vertexStart_vertexCount_instanceCount(
                    MTLPrimitiveType::Triangle,
                    0,
                    mesh.vertices as usize,
                    mesh.instances as usize,
                );
            } else {
                encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
            }
        }
        encoder.endEncoding();
        Ok(())
    }
}

#[cfg(feature = "bench-support")]
const MAX_PENDING_CANVAS_WINDOW_FRAMES: usize = 16;

#[cfg(feature = "bench-support")]
const PENDING_PRESENTATION: u64 = u64::MAX;

#[cfg(feature = "bench-support")]
struct PendingCanvasWindowFrame {
    command_buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    presentation: Arc<AtomicU64>,
    profile: CanvasWindowFrameProfile,
}

#[cfg(feature = "bench-support")]
#[derive(Default)]
struct MetalCanvasWindowProfile {
    frames: VecDeque<PendingCanvasWindowFrame>,
    evicted: usize,
}

#[cfg(feature = "bench-support")]
impl MetalCanvasWindowProfile {
    fn submit(&mut self, frame: PendingCanvasWindowFrame) {
        if self.frames.len() == MAX_PENDING_CANVAS_WINDOW_FRAMES {
            self.frames.pop_front();
            self.evicted += 1;
        }
        self.frames.push_back(frame);
    }

    fn poll(&mut self) -> CanvasWindowProfileBatch {
        let mut frames = Vec::new();
        while let Some(frame) = self.frames.front() {
            let status = frame.command_buffer.status();
            let presentation = frame.presentation.load(Ordering::Relaxed);
            if status != MTLCommandBufferStatus::Error
                && (status != MTLCommandBufferStatus::Completed
                    || presentation == PENDING_PRESENTATION)
            {
                break;
            }
            let frame = self.frames.pop_front().unwrap();
            let mut profile = frame.profile;
            profile.command_failed = status == MTLCommandBufferStatus::Error;
            if !profile.command_failed {
                profile.gpu_execution = metal_execution_duration(&frame.command_buffer);
                let time = f64::from_bits(presentation);
                profile.presented_host_seconds = (time.is_finite() && time > 0.0).then_some(time);
            }
            frames.push(profile);
        }
        CanvasWindowProfileBatch {
            frames,
            evicted: mem::take(&mut self.evicted),
            pending: self.frames.len(),
        }
    }
}

#[cfg(feature = "bench-support")]
fn metal_execution_duration(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
) -> Option<Duration> {
    let start = command_buffer.GPUStartTime();
    let end = command_buffer.GPUEndTime();
    // Metal leaves GPUStartTime at 0.0 when GPU timing data is unavailable.
    if start <= 0.0 {
        return None;
    }
    Duration::try_from_secs_f64(end - start).ok()
}

pub struct MetalRenderer {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    layer: Option<Retained<CAMetalLayer>>,
    is_apple_gpu: bool,
    is_unified_memory: bool,
    presents_with_transaction: bool,
    /// For headless rendering, tracks whether output should be opaque
    opaque: bool,
    /// Whether the last scene drawn to the layer let native views show through it.
    shows_native_views: bool,
    command_queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    path_tiles_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    shadows_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    quads_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    opaque_quads_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    underlines_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    monochrome_sprites_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    polychrome_sprites_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    surfaces_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    native_views_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    depth_write_state: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    depth_test_state: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    depth_texture: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
    sprite_atlas: Arc<MetalAtlas>,
    core_video_texture_cache: CFRetained<CVMetalTextureCache>,
    canvas_state: CanvasMetalState,
    #[cfg(feature = "bench-support")]
    canvas_window_profile: Option<MetalCanvasWindowProfile>,
    /// Offscreen render target reused across `render_scene` calls when
    /// rendering headlessly without reading pixels back.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    headless_render_target: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
}

impl MetalRenderer {
    /// Creates a new MetalRenderer with a CAMetalLayer for window-based rendering.
    pub fn new(
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
        transparent: bool,
        use_display_p3: bool,
    ) -> Result<Self> {
        let device = Self::create_device()?;
        let layer = CAMetalLayer::new();
        Self::configure_layer(&layer, &device, transparent, use_display_p3);
        Self::new_internal(device, Some(layer), !transparent, instance_buffer_pool)
    }

    /// Creates a renderer for a CAMetalLayer owned by a platform view, such as
    /// the backing layer UIKit creates for a view whose `layerClass` is
    /// `CAMetalLayer`. The renderer retains the layer.
    pub fn from_layer(
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
        layer: &CAMetalLayer,
        transparent: bool,
    ) -> Result<Self> {
        let device = Self::create_device()?;
        let layer = layer.retain();
        Self::configure_layer(&layer, &device, transparent, false);
        Self::new_internal(device, Some(layer), !transparent, instance_buffer_pool)
    }

    fn configure_layer(
        layer: &CAMetalLayer,
        device: &ProtocolObject<dyn MTLDevice>,
        transparent: bool,
        use_display_p3: bool,
    ) {
        layer.setDevice(Some(device));
        layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        if use_display_p3 {
            // SAFETY: The constant is extern, from Core Graphics
            let display_p3_name = unsafe { kCGColorSpaceDisplayP3 };
            if let Some(display_p3_color_space) = CGColorSpace::with_name(Some(display_p3_name)) {
                layer.setColorspace(Some(&display_p3_color_space));
            } else {
                log::error!("unable to create the Display P3 color space");
            }
        }
        // Support direct-to-display rendering if the window is not transparent
        // https://developer.apple.com/documentation/metal/managing-your-game-window-for-metal-in-macos
        layer.setOpaque(!transparent);
        layer.setMaximumDrawableCount(3);
        layer.setNeedsDisplayOnBoundsChange(true);
        // UIKit sizes a view's backing layer itself; only AppKit-hosted
        // layers need to track their superlayer's bounds.
        #[cfg(target_os = "macos")]
        layer.setAutoresizingMask(
            objc2_quartz_core::CAAutoresizingMask::LayerWidthSizable
                | objc2_quartz_core::CAAutoresizingMask::LayerHeightSizable,
        );
    }

    /// Creates a new headless MetalRenderer for offscreen rendering without a window.
    ///
    /// This renderer can render scenes to images without requiring a CAMetalLayer,
    /// window, or AppKit. Use `render_scene_to_image()` to render scenes.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    pub fn new_headless(instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>) -> Result<Self> {
        let device = Self::create_device()?;
        Self::new_internal(device, None, true, instance_buffer_pool)
    }

    #[cfg(target_os = "macos")]
    fn create_device() -> Result<Retained<ProtocolObject<dyn MTLDevice>>> {
        // Prefer low‐power integrated GPUs on Intel Mac. On Apple
        // Silicon, there is only ever one GPU, so this is equivalent to
        // `metal::Device::system_default()`.
        if let Some(device) = MTLCopyAllDevices()
            .iter()
            .min_by_key(|device| (device.isRemovable(), !device.isLowPower()))
        {
            Ok(device)
        } else {
            // For some reason `all()` can return an empty list, see https://github.com/zed-industries/zed/issues/37689
            // In that case, we fall back to the system default device.
            log::error!(
                "Unable to enumerate Metal devices; attempting to use system default device"
            );
            Self::system_default_device()
        }
    }

    #[cfg(target_os = "ios")]
    fn create_device() -> Result<Retained<ProtocolObject<dyn MTLDevice>>> {
        Self::system_default_device()
    }

    fn system_default_device() -> Result<Retained<ProtocolObject<dyn MTLDevice>>> {
        MTLCreateSystemDefaultDevice().context("accessing a compatible Metal device")
    }

    fn new_internal(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        layer: Option<Retained<CAMetalLayer>>,
        opaque: bool,
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
    ) -> Result<Self> {
        #[cfg(feature = "runtime_shaders")]
        let library = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(SHADERS_SOURCE_FILE),
                Some(&objc2_metal::MTLCompileOptions::new()),
            )
            .context("building Metal library")?;
        #[cfg(not(feature = "runtime_shaders"))]
        let library = device
            .newLibraryWithData_error(&dispatch2::DispatchData::from_static_bytes(
                SHADERS_METALLIB,
            ))
            .context("loading Metal library")?;

        // Shared memory can be used only if CPU and GPU share the same memory space.
        // https://developer.apple.com/documentation/metal/setting-resource-storage-modes
        // iOS does not support managed resources. Its simulator may report a
        // non-unified host GPU even though resources must still use shared storage.
        let is_unified_memory = cfg!(target_os = "ios") || device.hasUnifiedMemory();
        // Only Apple GPUs can create shared-storage textures on macOS.
        // https://developer.apple.com/documentation/metal/mtlgpufamily
        let is_apple_gpu = device.supportsFamily(MTLGPUFamily::Apple1);

        let path_tiles_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "path_tiles",
            "path_tile_vertex",
            "path_tile_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        let shadows_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "shadows",
            "shadow_vertex",
            "shadow_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        let quads_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "quads",
            "quad_vertex",
            "quad_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        let opaque_quads_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "opaque_quads",
            "opaque_quad_vertex",
            "opaque_quad_fragment",
            MTLPixelFormat::BGRA8Unorm,
            false,
        )?;
        let underlines_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "underlines",
            "underline_vertex",
            "underline_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        let monochrome_sprites_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "monochrome_sprites",
            "monochrome_sprite_vertex",
            "monochrome_sprite_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        let polychrome_sprites_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "polychrome_sprites",
            "polychrome_sprite_vertex",
            "polychrome_sprite_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        let surfaces_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "surfaces",
            "surface_vertex",
            "surface_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        // Blending is off so that the transparent output replaces what was drawn beneath it.
        let native_views_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "native_views",
            "native_view_vertex",
            "native_view_fragment",
            MTLPixelFormat::BGRA8Unorm,
            false,
        )?;

        let depth_write_state = build_depth_stencil_state(&device, true)?;
        let depth_test_state = build_depth_stencil_state(&device, false)?;

        let command_queue = device.newCommandQueue().context("creating command queue")?;
        let supports_shared_storage = cfg!(target_os = "ios") || is_apple_gpu;
        #[expect(
            clippy::arc_with_non_send_sync,
            reason = "PlatformWindow::sprite_atlas requires Arc, not Send or Sync"
        )]
        let sprite_atlas = Arc::new(MetalAtlas::new(device.clone(), supports_shared_storage));
        let mut cache = ptr::null_mut();
        // SAFETY: The output pointer is writable and both optional attribute dictionaries are absent.
        let status = unsafe {
            CVMetalTextureCache::create(None, None, &device, None, ptr::NonNull::from(&mut cache))
        };
        anyhow::ensure!(
            status == kCVReturnSuccess,
            "creating CoreVideo Metal texture cache: status {status}"
        );
        let cache = ptr::NonNull::new(cache).context("retrieving CoreVideo Metal texture cache")?;
        // SAFETY: The successful create call transfers ownership of this non-null cache.
        let core_video_texture_cache = unsafe { CFRetained::from_raw(cache) };

        let canvas_state = CanvasMetalState::new(&device)?;

        Ok(Self {
            device,
            layer,
            presents_with_transaction: false,
            is_apple_gpu,
            is_unified_memory,
            opaque,
            shows_native_views: false,
            command_queue,
            path_tiles_pipeline_state,
            shadows_pipeline_state,
            quads_pipeline_state,
            opaque_quads_pipeline_state,
            underlines_pipeline_state,
            monochrome_sprites_pipeline_state,
            polychrome_sprites_pipeline_state,
            surfaces_pipeline_state,
            native_views_pipeline_state,
            depth_write_state,
            depth_test_state,
            depth_texture: None,
            instance_buffer_pool,
            sprite_atlas,
            core_video_texture_cache,
            canvas_state,
            #[cfg(feature = "bench-support")]
            canvas_window_profile: None,
            #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
            headless_render_target: None,
        })
    }

    pub fn layer(&self) -> Option<&CAMetalLayer> {
        self.layer.as_deref()
    }

    pub fn layer_ptr(&self) -> *mut CAMetalLayer {
        self.layer
            .as_ref()
            .map(|layer| Retained::as_ptr(layer).cast_mut())
            .unwrap_or(ptr::null_mut())
    }

    pub fn sprite_atlas(&self) -> &Arc<MetalAtlas> {
        &self.sprite_atlas
    }

    pub fn canvas_diagnostics(&self) -> &CanvasFrameDiagnostics {
        &self.canvas_state.diagnostics
    }

    #[cfg(feature = "bench-support")]
    pub fn set_canvas_window_profiling(&mut self, enabled: bool) {
        if enabled {
            self.canvas_window_profile
                .get_or_insert_with(Default::default);
        } else {
            self.canvas_window_profile = None;
        }
    }

    #[cfg(feature = "bench-support")]
    pub fn poll_canvas_window_profile(&mut self) -> Option<CanvasWindowProfileBatch> {
        self.canvas_window_profile
            .as_mut()
            .map(MetalCanvasWindowProfile::poll)
    }

    pub fn presents_with_transaction(&self) -> bool {
        self.presents_with_transaction
    }

    pub fn set_presents_with_transaction(&mut self, presents_with_transaction: bool) {
        self.presents_with_transaction = presents_with_transaction;
        if let Some(layer) = &self.layer {
            layer.setPresentsWithTransaction(presents_with_transaction);
        }
    }

    pub fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        if let Some(layer) = &self.layer {
            layer.setDrawableSize(CGSize::new(size.width.0 as f64, size.height.0 as f64));
        }
    }

    pub fn update_transparency(&mut self, transparent: bool) {
        self.opaque = !transparent;
        if let Some(layer) = &self.layer {
            layer.setOpaque(self.opaque && !self.shows_native_views);
        }
    }

    pub fn destroy(&self) {
        // nothing to do
    }

    pub fn draw(&mut self, scene: &Scene) {
        #[cfg(feature = "bench-support")]
        let draw_started_at = self.canvas_window_profile.as_ref().map(|_| Instant::now());
        let layer = match &self.layer {
            Some(l) => l.clone(),
            None => {
                log::error!(
                    "draw() called on headless renderer - use render_scene_to_image() instead"
                );
                return;
            }
        };
        // Native views sit beneath the layer, so it can only be opaque, and
        // eligible for direct-to-display presentation, while none are showing.
        let shows_native_views = !scene.native_views.is_empty();
        if shows_native_views != self.shows_native_views {
            self.shows_native_views = shows_native_views;
            layer.setOpaque(self.opaque && !shows_native_views);
        }
        let Some(drawable) = layer.nextDrawable() else {
            log::error!(
                "failed to retrieve next drawable, drawable size: {:?}",
                layer.drawableSize()
            );
            return;
        };
        // The drawable was sized when the layer handed it out, which can be
        // before a resize the layer has since taken.
        let texture = drawable.texture();
        let viewport_size: Size<DevicePixels> = size(
            (texture.width() as i32).into(),
            (texture.height() as i32).into(),
        );

        let command_buffer = match self.render_frame(scene, &drawable.texture(), viewport_size) {
            Ok(command_buffer) => command_buffer,
            Err(error) => {
                log::error!("failed to render: {error:#}");
                return;
            }
        };

        #[cfg(feature = "bench-support")]
        let presentation = draw_started_at.map(|_| {
            let presentation = Arc::new(AtomicU64::new(PENDING_PRESENTATION));
            let time = presentation.clone();
            let handler = RcBlock::new(
                move |presented: ptr::NonNull<ProtocolObject<dyn MTLDrawable>>| {
                    // SAFETY: Metal provides a live drawable for the duration of this callback.
                    let presented = unsafe { presented.as_ref() };
                    // SAFETY: The callback is a valid block and Metal reports the drawable's host time.
                    let seconds = unsafe { presented.presentedTime() };
                    time.store(seconds.to_bits(), Ordering::Relaxed);
                },
            );
            // SAFETY: Metal copies this live block and calls it with the presented drawable.
            unsafe { drawable.addPresentedHandler(RcBlock::as_ptr(&handler)) };
            presentation
        });

        if self.presents_with_transaction {
            command_buffer.commit();
            command_buffer.waitUntilScheduled();
            drawable.present();
        } else {
            command_buffer.presentDrawable(ProtocolObject::from_ref(&*drawable));
            command_buffer.commit();
        }

        #[cfg(feature = "bench-support")]
        if let (Some(trace), Some(draw_started_at), Some(presentation)) = (
            self.canvas_window_profile.as_mut(),
            draw_started_at,
            presentation,
        ) {
            trace.submit(PendingCanvasWindowFrame {
                command_buffer,
                presentation,
                profile: CanvasWindowFrameProfile {
                    draw_started_at,
                    renderer_draw: draw_started_at.elapsed(),
                    gpu_execution: None,
                    presented_host_seconds: None,
                    command_failed: false,
                    canvas: self.canvas_state.diagnostics.clone(),
                },
            });
        }
    }

    fn render_frame(
        &mut self,
        scene: &Scene,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        let canvas_error = if scene.canvas_captures().is_empty() {
            None
        } else {
            match self.render_frame_with_canvas_captures(scene, texture, viewport_size) {
                Ok(commands) => return Ok(commands),
                Err(error) => Some(error),
            }
        };
        self.canvas_state.release_targets();
        if let Some(error) = canvas_error {
            for capture in scene.canvas_captures() {
                if let Some(request) = &capture.readback {
                    request.fail_pending("Metal Canvas effect fell back to ordinary paint");
                }
            }
            self.canvas_state
                .diagnostics
                .errors
                .push(format!("{error:#}"));
        }
        let mut writer = InstanceBufferWriter::new(
            &self.device,
            &self.instance_buffer_pool,
            self.is_unified_memory,
        )?;
        let instance_bindings = write_instances(scene, &mut writer).with_context(|| {
            format!(
                "writing instance data: {} paths, {} shadows, {} quads, {} underlines, {} mono, {} poly, {} surfaces",
                scene.paths.len(),
                scene.shadows.len(),
                scene.quads.len(),
                scene.underlines.len(),
                scene.monochrome_sprites.len(),
                scene.polychrome_sprites.len(),
                scene.surfaces.len(),
            )
        })?;
        let mut surface_textures = Vec::new();
        let command_buffer = self.draw_primitives_to_texture(
            scene,
            &instance_bindings,
            texture,
            viewport_size,
            &mut surface_textures,
        )?;

        let instance_buffer_pool = self.instance_buffer_pool.clone();
        let atlas_frame = self.sprite_atlas.begin_frame();
        let frame_resources = Cell::new(Some((writer.finish(), surface_textures, atlas_frame)));
        let block = RcBlock::new(
            move |_: ptr::NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                if let Some((instance_buffer, _surface_textures, atlas_frame)) =
                    frame_resources.take()
                {
                    drop(atlas_frame);
                    instance_buffer_pool.lock().release(instance_buffer);
                }
            },
        );
        // SAFETY: Metal copies the live block and invokes it once after this frame completes.
        // Its captures own the frame resources and use the pool mutex when returning the buffer.
        unsafe {
            command_buffer.addCompletedHandler(RcBlock::as_ptr(&block));
        }

        Ok(command_buffer)
    }

    fn render_frame_with_canvas_captures(
        &mut self,
        scene: &Scene,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        let encode_start = Instant::now();
        let captures: Vec<CanvasCaptureRange> = scene.canvas_captures().to_vec();
        let tex_w = texture.width();
        let tex_h = texture.height();
        let device = self.device.clone();
        let mut sampling: Vec<_> = captures.iter().map(|capture| capture.sampling).collect();
        let preview_indices: Vec<_> = captures
            .iter()
            .map(|capture| {
                capture.preview.as_ref().map(|_| {
                    let index = sampling.len();
                    sampling.push(capture.sampling);
                    index
                })
            })
            .collect();
        let stages: Vec<_> = captures
            .iter()
            .flat_map(CanvasCaptureRange::scratch_stages_with_sampling)
            .collect();
        let additional_bytes = captures
            .iter()
            .try_fold(0_usize, |total, capture| {
                total.checked_add(capture.additional_gpu_bytes()?)
            })
            .context("calculating Canvas GPU payload")?;
        self.canvas_state
            .ensure_targets(&device, &sampling, tex_w, tex_h, additional_bytes)?;
        self.canvas_state.ensure_stage_targets(&device, &stages)?;
        self.canvas_state.ensure_histories(&device, &captures)?;
        self.canvas_state.diagnostics.active_captures = captures.len();
        self.canvas_state.diagnostics.readback_count = 0;
        self.canvas_state.diagnostics.errors.clear();

        let mut writer = InstanceBufferWriter::new(
            &self.device,
            &self.instance_buffer_pool,
            self.is_unified_memory,
        )?;
        let command_queue = self.command_queue.clone();
        let command_buffer = command_queue
            .commandBuffer()
            .context("creating Canvas command buffer")?;
        let depth_texture = self.depth_texture_matching(texture)?;
        let mut surface_textures = Vec::new();

        let mut render_capture = |subscene: &Scene, index: usize| -> Result<()> {
            let bindings = write_instances(subscene, &mut writer)?;
            let capture_tex = self.canvas_state.capture_targets[index].clone();
            let encoder = new_command_encoder_with_load_action(
                &command_buffer,
                &capture_tex,
                &depth_texture,
                viewport_size,
                MTLLoadAction::Clear,
                MTLClearColor {
                    red: 0.,
                    green: 0.,
                    blue: 0.,
                    alpha: 0.,
                },
            )?;
            self.encode_scene_batches(
                subscene,
                &bindings,
                viewport_size,
                &encoder,
                &mut surface_textures,
            )?;
            encoder.endEncoding();
            if capture_tex.mipmapLevelCount() > 1 {
                let blit = command_buffer
                    .blitCommandEncoder()
                    .context("encoding Canvas mipmaps")?;
                blit.generateMipmapsForTexture(&capture_tex);
                blit.endEncoding();
            }
            Ok(())
        };
        for (index, capture) in captures.iter().enumerate() {
            render_capture(
                &scene.build_subscene(capture.operation_range.clone()),
                index,
            )?;
            if let (Some(preview), Some(preview_index)) = (&capture.preview, preview_indices[index])
            {
                render_capture(preview.scene(), preview_index)?;
            }
        }

        // 2. Replay non-captured slices and custom effect passes in exact paint order.
        let total_ops = scene.paint_operation_count();
        let alpha = if self.opaque { 1. } else { 0. };
        let mut cursor = 0usize;
        let mut cleared_main = false;

        let render_slice = |this: &mut Self,
                            range: Range<usize>,
                            cleared: &mut bool,
                            writer: &mut InstanceBufferWriter,
                            surface_textures: &mut Vec<CFRetained<CVMetalTexture>>|
         -> Result<()> {
            let subscene = scene.build_subscene(range);
            let load_action = if *cleared {
                MTLLoadAction::Load
            } else {
                *cleared = true;
                MTLLoadAction::Clear
            };
            let encoder = new_command_encoder_with_load_action(
                &command_buffer,
                texture,
                &depth_texture,
                viewport_size,
                load_action,
                MTLClearColor {
                    red: 0.,
                    green: 0.,
                    blue: 0.,
                    alpha,
                },
            )?;
            if !subscene.quads.is_empty()
                || !subscene.shadows.is_empty()
                || !subscene.paths.is_empty()
                || !subscene.underlines.is_empty()
                || !subscene.monochrome_sprites.is_empty()
                || !subscene.polychrome_sprites.is_empty()
                || !subscene.surfaces.is_empty()
                || !subscene.native_views.is_empty()
            {
                let bindings = write_instances(&subscene, writer)?;
                this.encode_scene_batches(
                    &subscene,
                    &bindings,
                    viewport_size,
                    &encoder,
                    surface_textures,
                )?;
            }
            encoder.endEncoding();
            Ok(())
        };

        let mut stages_used = 0;
        for (idx, capture) in captures.iter().enumerate() {
            if cursor < capture.operation_range.start || !cleared_main {
                render_slice(
                    self,
                    cursor..capture.operation_range.start,
                    &mut cleared_main,
                    &mut writer,
                    &mut surface_textures,
                )?;
            }

            let stage_end =
                stages_used + capture.stages.len() - usize::from(capture.history.is_some());
            let pipelines = (|| -> Result<_> {
                let composite = self.canvas_state.pipeline_for(
                    &device,
                    (&capture.effect_pass).into(),
                    texture.pixelFormat(),
                    true,
                    false,
                )?;
                let mut intermediates = Vec::with_capacity(capture.stages.len());
                for (index, stage) in capture.stages.iter().enumerate() {
                    let format = canvas_stage_format(stage);
                    let mesh = capture.mesh_for_stage(index);
                    intermediates.push(self.canvas_state.pipeline_for(
                        &device,
                        stage.into(),
                        format,
                        mesh.is_some_and(|mesh| mesh.blend),
                        mesh.is_some_and(|mesh| mesh.depth),
                    )?);
                }
                Ok((composite, intermediates))
            })();
            if capture.effect_pass.transparent_overlay || pipelines.is_err() {
                render_slice(
                    self,
                    capture.operation_range.clone(),
                    &mut cleared_main,
                    &mut writer,
                    &mut surface_textures,
                )?;
            }
            match pipelines {
                Ok((composite, intermediates)) => {
                    let clipped = capture.bounds.intersect(&capture.content_mask.bounds);
                    let sx = clipped.origin.x.0.floor().max(0.0) as usize;
                    let sy = clipped.origin.y.0.floor().max(0.0) as usize;
                    let ex = (clipped.origin.x.0 + clipped.size.width.0)
                        .ceil()
                        .clamp(0.0, tex_w as f32) as usize;
                    let ey = (clipped.origin.y.0 + clipped.size.height.0)
                        .ceil()
                        .clamp(0.0, tex_h as f32) as usize;
                    if ex > sx && ey > sy {
                        let shader_buffer = capture
                            .shader_buffer
                            .as_ref()
                            .map(|data| {
                                let bytes = data.bytes();
                                // SAFETY: The slice is nonempty after scene validation.
                                // Metal copies these initialized bytes before returning.
                                unsafe {
                                    device.newBufferWithBytes_length_options(
                                        ptr::NonNull::new_unchecked(bytes.as_ptr() as *mut _),
                                        bytes.len(),
                                        MTLResourceOptions::StorageModeShared,
                                    )
                                }
                                .context("creating Canvas shader data")
                            })
                            .transpose()?;
                        let history = self.canvas_state.histories.get_mut(&capture.id);
                        if let Some(entry) = history.as_ref()
                            && entry.clear_previous
                        {
                            clear_canvas_history(&command_buffer, &entry.targets.previous)?;
                        }
                        let original = &*self.canvas_state.capture_targets[idx];
                        let preview = preview_indices[idx]
                            .map(|index| &*self.canvas_state.capture_targets[index]);
                        let mut encoder = CanvasMetalEncoder {
                            commands: &command_buffer,
                            sampler: &self.canvas_state.sampler,
                            capture: original,
                            history: history.as_ref().map(|entry| &*entry.targets.previous),
                            inputs: [None; 2],
                            shader_buffer: shader_buffer.as_deref(),
                            mesh_depth_state: &self.canvas_state.mesh_depth_state,
                        };
                        let mut source = original;
                        let mut outputs = Vec::with_capacity(capture.stages.len());
                        let mut scratch =
                            self.canvas_state.stage_targets[stages_used..stage_end].iter();
                        for (index, (stage, pipeline)) in
                            capture.stages.iter().zip(&intermediates).enumerate()
                        {
                            let target = if capture.is_history_stage(index) {
                                &history
                                    .as_ref()
                                    .context("missing Metal Canvas history target")?
                                    .targets
                                    .current
                            } else {
                                scratch
                                    .next()
                                    .context("missing Metal Canvas stage target")?
                            };
                            let mesh = capture.mesh_for_stage(index);
                            let depth = mesh
                                .filter(|mesh| mesh.depth)
                                .map(|_| canvas_mesh_depth(&device, target))
                                .transpose()?;
                            encoder.inputs = capture
                                .inputs_for_pass(index)
                                .map(|stage| stage.and_then(|index| outputs.get(index).copied()));
                            encoder.inputs[1] = encoder.inputs[1].or(preview);
                            encoder.draw(
                                target,
                                source,
                                pipeline,
                                &stage.uniforms,
                                None,
                                mesh,
                                depth.as_deref(),
                            )?;
                            if target.mipmapLevelCount() > 1 {
                                let blit = command_buffer
                                    .blitCommandEncoder()
                                    .context("creating a Canvas stage mipmap encoder")?;
                                blit.generateMipmapsForTexture(target);
                                blit.endEncoding();
                            }
                            if let Some(request) =
                                capture.readback.as_ref().filter(|r| r.stage() == index)
                            {
                                encode_canvas_readback(
                                    &device,
                                    &command_buffer,
                                    target,
                                    stage.size,
                                    request,
                                )?;
                            }
                            source = target;
                            outputs.push(source);
                        }
                        encoder.inputs = capture
                            .inputs_for_pass(capture.stages.len())
                            .map(|stage| stage.and_then(|index| outputs.get(index).copied()));
                        encoder.inputs[1] = encoder.inputs[1].or(preview);
                        encoder.draw(
                            texture,
                            source,
                            &composite,
                            &capture.effect_pass.uniforms,
                            Some(MTLScissorRect {
                                x: sx,
                                y: sy,
                                width: ex - sx,
                                height: ey - sy,
                            }),
                            None,
                            None,
                        )?;
                        if let Some(entry) = history {
                            entry.clear_previous = false;
                            entry.targets.mark_rendered();
                        }
                    } else if let Some(request) = &capture.readback {
                        request.fail_pending("Canvas readback capture is clipped out");
                    }
                }
                Err(error) => {
                    if let Some(request) = &capture.readback {
                        request.fail_pending(format!("{error:#}"));
                    }
                    self.canvas_state
                        .diagnostics
                        .errors
                        .push(format!("{error:#}"));
                }
            }
            stages_used = stage_end;

            cursor = capture.operation_range.end;
        }

        if cursor < total_ops {
            render_slice(
                self,
                cursor..total_ops,
                &mut cleared_main,
                &mut writer,
                &mut surface_textures,
            )?;
        }

        self.canvas_state.diagnostics.last_gpu_encode_us =
            encode_start.elapsed().as_micros() as u64;

        let instance_buffer_pool = self.instance_buffer_pool.clone();
        let atlas_frame = self.sprite_atlas.begin_frame();
        let frame_resources = Cell::new(Some((writer.finish(), surface_textures, atlas_frame)));
        let block = RcBlock::new(
            move |_: ptr::NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                if let Some((instance_buffer, _surface_textures, atlas_frame)) =
                    frame_resources.take()
                {
                    drop(atlas_frame);
                    instance_buffer_pool.lock().release(instance_buffer);
                }
            },
        );
        // SAFETY: Metal copies the live block and invokes it once after this frame completes.
        unsafe {
            command_buffer.addCompletedHandler(RcBlock::as_ptr(&block));
        }

        Ok(command_buffer)
    }

    fn encode_scene_batches(
        &mut self,
        scene: &Scene,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        surface_textures: &mut Vec<CFRetained<CVMetalTexture>>,
    ) -> Result<()> {
        let depth_scale = quad_depth_scale(scene.quads.len());
        // SAFETY: Metal copies both values, matching GlobalInputIndex slots.
        unsafe {
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&viewport_size).cast(),
                mem::size_of_val(&viewport_size),
                GlobalInputIndex::ViewportSize as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&depth_scale).cast(),
                mem::size_of_val(&depth_scale),
                GlobalInputIndex::DepthScale as usize,
            );
        }

        self.draw_opaque_quads(scene.quads.len(), instance_bindings, command_encoder);
        command_encoder.setDepthStencilState(Some(&self.depth_test_state));

        let mut quad_cursor: u32 = 0;
        let mut path_tile_cursor = 0;
        for batch in scene.batches() {
            let (znear, zfar) = if matches!(&batch, PrimitiveBatch::Quads(_)) {
                (0.0, 1.0)
            } else {
                let depth = quad_depth(quad_cursor, depth_scale) as f64;
                (depth, depth)
            };
            command_encoder.setViewport(MTLViewport {
                originX: 0.0,
                originY: 0.0,
                width: i32::from(viewport_size.width) as f64,
                height: i32::from(viewport_size.height) as f64,
                znear,
                zfar,
            });

            match batch {
                PrimitiveBatch::Shadows(range) => {
                    self.draw_shadows(range, instance_bindings, command_encoder)
                }
                PrimitiveBatch::Quads(range) => {
                    quad_cursor += range.len() as u32;
                    self.draw_quads(range, instance_bindings, command_encoder)
                }
                PrimitiveBatch::Paths(range) => {
                    let tiles_start = path_tile_cursor;
                    path_tile_cursor += scene.paths[range]
                        .iter()
                        .map(PaintedPath::tile_count)
                        .sum::<usize>();
                    self.draw_path_tiles(
                        tiles_start..path_tile_cursor,
                        instance_bindings,
                        command_encoder,
                    )
                }
                PrimitiveBatch::Underlines(range) => {
                    self.draw_underlines(range, instance_bindings, command_encoder)
                }
                PrimitiveBatch::MonochromeSprites { texture_id, range } => self
                    .draw_monochrome_sprites(texture_id, range, instance_bindings, command_encoder),
                PrimitiveBatch::PolychromeSprites { texture_id, range } => self
                    .draw_polychrome_sprites(texture_id, range, instance_bindings, command_encoder),
                PrimitiveBatch::Surfaces(range) => {
                    self.draw_surfaces(
                        &scene.surfaces[range.clone()],
                        range.start,
                        instance_bindings,
                        command_encoder,
                        surface_textures,
                    )?;
                }
                PrimitiveBatch::NativeViews(range) => {
                    self.draw_native_views(range, instance_bindings, command_encoder)
                }
                PrimitiveBatch::SubpixelSprites { .. } => unreachable!(),
            }
        }
        Ok(())
    }

    /// Renders the scene to a texture and returns the pixel data as an RGBA image.
    /// This does not present the frame to screen - useful for visual testing
    /// where we want to capture what would be rendered without displaying it.
    ///
    /// Note: This requires a layer-backed renderer. For headless rendering,
    /// use `render_scene_to_image()` instead.
    #[cfg(any(test, feature = "test-support"))]
    pub fn render_to_image(&mut self, scene: &Scene) -> Result<RgbaImage> {
        let layer = self
            .layer
            .clone()
            .ok_or_else(|| anyhow::anyhow!("render_to_image requires a layer-backed renderer"))?;
        let viewport_size = layer.drawableSize();
        let viewport_size: Size<DevicePixels> = size(
            (viewport_size.width.ceil() as i32).into(),
            (viewport_size.height.ceil() as i32).into(),
        );
        // Taking a drawable would cost the window one of its few drawables,
        // so render into a texture we own.
        self.render_offscreen(scene, viewport_size)
    }

    /// Renders a scene to an image without requiring a window or CAMetalLayer.
    ///
    /// This is the primary method for headless rendering. It creates an offscreen
    /// texture, renders the scene to it, and returns the pixel data as an RGBA image.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    pub fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<RgbaImage> {
        if size.width.0 <= 0 || size.height.0 <= 0 {
            anyhow::bail!("Invalid size for render_scene_to_image: {:?}", size);
        }

        // Headless callers do not have a Cocoa event-loop pool to release
        // autoreleased command buffers and render-pass descriptors.
        objc2::rc::autoreleasepool(|_| self.render_offscreen(scene, size))
    }

    /// Renders a scene into a new offscreen texture of `size` and reads it
    /// back, without presenting anything.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    fn render_offscreen(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<RgbaImage> {
        if size.width.0 <= 0 || size.height.0 <= 0 {
            anyhow::bail!("Invalid size for render_offscreen: {:?}", size);
        }

        let texture_descriptor = MTLTextureDescriptor::new();
        // SAFETY: The dimensions are positive and this descriptor creates a 2D texture.
        unsafe {
            texture_descriptor.setWidth(size.width.0 as usize);
            texture_descriptor.setHeight(size.height.0 as usize);
        }
        texture_descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        texture_descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        // Like the atlas, only Apple GPUs can create shared textures on macOS;
        // Intel Macs cannot, even with unified memory. iOS has no managed storage.
        let uses_shared_storage = cfg!(target_os = "ios") || self.is_apple_gpu;
        texture_descriptor.setStorageMode(if uses_shared_storage {
            MTLStorageMode::Shared
        } else {
            MTLStorageMode::Managed
        });
        let target_texture = self
            .device
            .newTextureWithDescriptor(&texture_descriptor)
            .context("allocating offscreen render target")?;

        let command_buffer = self.render_frame(scene, &target_texture, size)?;

        // Managed textures require an explicit blit synchronize before the CPU
        // can read back the rendered data. Without this, get_bytes returns
        // stale zeros.
        if !uses_shared_storage {
            let blit = command_buffer
                .blitCommandEncoder()
                .context("creating blit command encoder")?;
            blit.synchronizeResource(ProtocolObject::from_ref(&*target_texture));
            blit.endEncoding();
        }

        command_buffer.commit();
        command_buffer.waitUntilCompleted();

        read_texture_to_image(&target_texture)
    }

    /// Renders a scene to a reused offscreen texture without reading pixels
    /// back or blocking on GPU completion.
    ///
    /// This mirrors the CPU cost of presenting a frame to a window (scene
    /// encoding, instance buffer writes, command submission) and is used by
    /// headless benchmark rendering, where the produced pixels are never
    /// inspected.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    pub fn render_scene(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        if size.width.0 <= 0 || size.height.0 <= 0 {
            anyhow::bail!("Invalid size for render_scene: {:?}", size);
        }

        objc2::rc::autoreleasepool(|_| {
            let needs_new_target = self.headless_render_target.as_ref().is_none_or(|texture| {
                texture.width() != size.width.0 as usize
                    || texture.height() != size.height.0 as usize
            });
            if needs_new_target {
                let texture_descriptor = MTLTextureDescriptor::new();
                unsafe {
                    texture_descriptor.setWidth(size.width.0 as usize);
                    texture_descriptor.setHeight(size.height.0 as usize);
                }
                texture_descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
                texture_descriptor
                    .setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
                texture_descriptor.setStorageMode(MTLStorageMode::Private);
                self.headless_render_target = Some(
                    self.device
                        .newTextureWithDescriptor(&texture_descriptor)
                        .context("allocating headless render target")?,
                );
            }
            let target_texture = self
                .headless_render_target
                .clone()
                .context("retrieving headless render target")?;

            let command_buffer = self.render_frame(scene, &target_texture, size)?;

            // Commit without waiting, mirroring presentation to a real window where
            // the CPU doesn't block on the GPU.
            command_buffer.commit();
            Ok(command_buffer)
        })
    }

    fn draw_primitives_to_texture(
        &mut self,
        scene: &Scene,
        instance_bindings: &InstanceBindings,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
        surface_textures: &mut Vec<CFRetained<CVMetalTexture>>,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        let command_queue = self.command_queue.clone();
        let command_buffer = command_queue
            .commandBuffer()
            .context("creating command buffer")?;
        let alpha = if self.opaque { 1. } else { 0. };
        let depth_texture = self.depth_texture_matching(texture)?;

        let command_encoder = new_command_encoder_for_texture(
            &command_buffer,
            texture,
            &depth_texture,
            viewport_size,
            MTLClearColor {
                red: 0.,
                green: 0.,
                blue: 0.,
                alpha,
            },
        )?;
        let depth_scale = quad_depth_scale(scene.quads.len());
        // SAFETY: Metal copies both values, which match every vertex shader's
        // `GlobalInputIndex_ViewportSize` and `GlobalInputIndex_DepthScale` arguments.
        unsafe {
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&viewport_size).cast(),
                mem::size_of_val(&viewport_size),
                GlobalInputIndex::ViewportSize as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&depth_scale).cast(),
                mem::size_of_val(&depth_scale),
                GlobalInputIndex::DepthScale as usize,
            );
        }

        self.draw_opaque_quads(scene.quads.len(), instance_bindings, &command_encoder);
        command_encoder.setDepthStencilState(Some(&self.depth_test_state));

        let mut quad_cursor: u32 = 0;
        let mut path_tile_cursor = 0;
        for batch in scene.batches() {
            // Quad shaders assign each quad its own depth.
            // In every other batch type, the depth is fixed to the position of the quad cursor.
            let (znear, zfar) = if matches!(&batch, PrimitiveBatch::Quads(_)) {
                (0.0, 1.0)
            } else {
                let depth = quad_depth(quad_cursor, depth_scale) as f64;
                (depth, depth)
            };
            command_encoder.setViewport(MTLViewport {
                originX: 0.0,
                originY: 0.0,
                width: i32::from(viewport_size.width) as f64,
                height: i32::from(viewport_size.height) as f64,
                znear,
                zfar,
            });

            match batch {
                PrimitiveBatch::Shadows(range) => {
                    self.draw_shadows(range, instance_bindings, &command_encoder)
                }
                PrimitiveBatch::Quads(range) => {
                    quad_cursor += range.len() as u32;
                    self.draw_quads(range, instance_bindings, &command_encoder)
                }
                PrimitiveBatch::Paths(range) => {
                    let tiles_start = path_tile_cursor;
                    path_tile_cursor += scene.paths[range]
                        .iter()
                        .map(PaintedPath::tile_count)
                        .sum::<usize>();
                    self.draw_path_tiles(
                        tiles_start..path_tile_cursor,
                        instance_bindings,
                        &command_encoder,
                    )
                }
                PrimitiveBatch::Underlines(range) => {
                    self.draw_underlines(range, instance_bindings, &command_encoder)
                }
                PrimitiveBatch::MonochromeSprites { texture_id, range } => self
                    .draw_monochrome_sprites(
                        texture_id,
                        range,
                        instance_bindings,
                        &command_encoder,
                    ),
                PrimitiveBatch::PolychromeSprites { texture_id, range } => self
                    .draw_polychrome_sprites(
                        texture_id,
                        range,
                        instance_bindings,
                        &command_encoder,
                    ),
                PrimitiveBatch::Surfaces(range) => {
                    if let Err(error) = self.draw_surfaces(
                        &scene.surfaces[range.clone()],
                        range.start,
                        instance_bindings,
                        &command_encoder,
                        surface_textures,
                    ) {
                        command_encoder.endEncoding();
                        return Err(error);
                    }
                }
                PrimitiveBatch::NativeViews(range) => {
                    self.draw_native_views(range, instance_bindings, &command_encoder)
                }
                PrimitiveBatch::SubpixelSprites { .. } => unreachable!(),
            }
        }

        command_encoder.endEncoding();

        Ok(command_buffer)
    }
    fn depth_texture_matching(
        &mut self,
        target: &ProtocolObject<dyn MTLTexture>,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>> {
        if let Some(depth_texture) = &self.depth_texture
            && depth_texture.width() == target.width()
            && depth_texture.height() == target.height()
        {
            return Ok(depth_texture.clone());
        }
        let descriptor = MTLTextureDescriptor::new();
        // SAFETY: The size is the size of an existing render target, which the device supports.
        unsafe {
            descriptor.setWidth(target.width());
            descriptor.setHeight(target.height());
        }
        descriptor.setPixelFormat(MTLPixelFormat::Depth32Float);
        descriptor.setUsage(MTLTextureUsage::RenderTarget);
        // The depth buffer never leaves its render pass, so Apple GPUs can keep
        // it in tile memory without allocating any backing store.
        descriptor.setStorageMode(if self.is_apple_gpu {
            MTLStorageMode::Memoryless
        } else {
            MTLStorageMode::Private
        });
        let depth_texture = self
            .device
            .newTextureWithDescriptor(&descriptor)
            .context("allocating depth texture")?;
        self.depth_texture = Some(depth_texture.clone());
        Ok(depth_texture)
    }

    fn draw_opaque_quads(
        &self,
        quad_count: usize,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if quad_count == 0 {
            return;
        }
        let quad_count_value = quad_count as u32;

        command_encoder.setRenderPipelineState(&self.opaque_quads_pipeline_state);
        command_encoder.setDepthStencilState(Some(&self.depth_write_state));
        // SAFETY: The scene's quads and the copied count match the shader layouts and slots.
        // Metal retains the buffer, and writer.finish publishes its writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.quads.buffer),
                instance_bindings.quads.offset,
                QuadInputIndex::Quads as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&quad_count_value).cast(),
                mem::size_of_val(&quad_count_value),
                QuadInputIndex::QuadCount as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                quad_count,
                0,
            );
        }
    }

    fn draw_native_views(
        &self,
        native_views: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if native_views.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.native_views_pipeline_state);
        // SAFETY: The SurfaceBounds instances match the shader layout and slot.
        // Metal retains the buffer, and writer.finish publishes its writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.native_views.buffer),
                instance_bindings.native_views.offset,
                SurfaceInputIndex::Surfaces as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                native_views.len(),
                native_views.start,
            );
        }
    }

    fn draw_path_tiles(
        &self,
        tiles: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if tiles.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.path_tiles_pipeline_state);
        // SAFETY: The scene's tile range and its curves and paints match the uploaded shader layouts and slots.
        // Metal retains the buffers, and writer.finish publishes their writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.path_tiles.buffer),
                instance_bindings.path_tiles.offset,
                PathTileInputIndex::Tiles as usize,
            );
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.path_paints.buffer),
                instance_bindings.path_paints.offset,
                PathTileInputIndex::Paints as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.path_tiles.buffer),
                instance_bindings.path_tiles.offset,
                PathTileInputIndex::Tiles as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.path_curves.buffer),
                instance_bindings.path_curves.offset,
                PathTileInputIndex::Curves as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.path_paints.buffer),
                instance_bindings.path_paints.offset,
                PathTileInputIndex::Paints as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                tiles.len(),
                tiles.start,
            );
        }
    }

    fn draw_shadows(
        &self,
        shadows: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if shadows.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.shadows_pipeline_state);
        // SAFETY: The scene's shadow range matches the uploaded shader layouts and slots.
        // Metal retains the buffers, and writer.finish publishes their writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.shadows.buffer),
                instance_bindings.shadows.offset,
                ShadowInputIndex::Shadows as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.shadows.buffer),
                instance_bindings.shadows.offset,
                ShadowInputIndex::Shadows as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                shadows.len(),
                shadows.start,
            );
        }
    }

    fn draw_quads(
        &self,
        quads: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if quads.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.quads_pipeline_state);
        // SAFETY: The scene's quad range matches the uploaded shader layouts and slots.
        // Metal retains the buffers, and writer.finish publishes their writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.quads.buffer),
                instance_bindings.quads.offset,
                QuadInputIndex::Quads as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.quads.buffer),
                instance_bindings.quads.offset,
                QuadInputIndex::Quads as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                quads.len(),
                quads.start,
            );
        }
    }

    fn draw_underlines(
        &self,
        underlines: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if underlines.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.underlines_pipeline_state);
        // SAFETY: The scene's underline range matches the uploaded shader layouts and slots.
        // Metal retains the buffers, and writer.finish publishes their writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.underlines.buffer),
                instance_bindings.underlines.offset,
                UnderlineInputIndex::Underlines as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.underlines.buffer),
                instance_bindings.underlines.offset,
                UnderlineInputIndex::Underlines as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                underlines.len(),
                underlines.start,
            );
        }
    }

    fn draw_monochrome_sprites(
        &self,
        texture_id: AtlasTextureId,
        sprites: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if sprites.is_empty() {
            return;
        }

        let Some(texture) = self.sprite_atlas.metal_texture(texture_id) else {
            return;
        };
        let texture_size = size(
            DevicePixels(texture.width() as i32),
            DevicePixels(texture.height() as i32),
        );
        command_encoder.setRenderPipelineState(&self.monochrome_sprites_pipeline_state);
        // SAFETY: The scene's sprite range and copied sizes match the shader layouts and slots.
        // Metal retains the buffers and texture, and writer.finish publishes the instance writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.monochrome_sprites.buffer),
                instance_bindings.monochrome_sprites.offset,
                SpriteInputIndex::Sprites as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&texture_size).cast(),
                mem::size_of_val(&texture_size),
                SpriteInputIndex::AtlasTextureSize as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.monochrome_sprites.buffer),
                instance_bindings.monochrome_sprites.offset,
                SpriteInputIndex::Sprites as usize,
            );
            command_encoder.setFragmentTexture_atIndex(
                Some(&texture),
                SpriteInputIndex::AtlasTexture as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                sprites.len(),
                sprites.start,
            );
        }
    }

    fn draw_polychrome_sprites(
        &self,
        texture_id: AtlasTextureId,
        sprites: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if sprites.is_empty() {
            return;
        }

        let Some(texture) = self.sprite_atlas.metal_texture(texture_id) else {
            return;
        };
        let texture_size = size(
            DevicePixels(texture.width() as i32),
            DevicePixels(texture.height() as i32),
        );
        command_encoder.setRenderPipelineState(&self.polychrome_sprites_pipeline_state);
        // SAFETY: The scene's sprite range and copied sizes match the shader layouts and slots.
        // Metal retains the buffers and texture, and writer.finish publishes the instance writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.polychrome_sprites.buffer),
                instance_bindings.polychrome_sprites.offset,
                SpriteInputIndex::Sprites as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&texture_size).cast(),
                mem::size_of_val(&texture_size),
                SpriteInputIndex::AtlasTextureSize as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.polychrome_sprites.buffer),
                instance_bindings.polychrome_sprites.offset,
                SpriteInputIndex::Sprites as usize,
            );
            command_encoder.setFragmentTexture_atIndex(
                Some(&texture),
                SpriteInputIndex::AtlasTexture as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                sprites.len(),
                sprites.start,
            );
        }
    }

    fn draw_surfaces(
        &mut self,
        surfaces: &[PaintSurface],
        first_surface: usize,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        surface_textures: &mut Vec<CFRetained<CVMetalTexture>>,
    ) -> Result<()> {
        if surfaces.is_empty() {
            return Ok(());
        }

        command_encoder.setRenderPipelineState(&self.surfaces_pipeline_state);
        // SAFETY: The SurfaceBounds instances match the shader layout and slot.
        // Metal retains the buffers, and writer.finish publishes CPU writes before submission.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.surfaces.buffer),
                instance_bindings.surfaces.offset,
                SurfaceInputIndex::Surfaces as usize,
            );
        }

        for (index, surface) in surfaces.iter().enumerate() {
            let image_buffer = &surface.image_buffer;
            let texture_size = size(
                DevicePixels::from(CVPixelBufferGetWidth(image_buffer) as i32),
                DevicePixels::from(CVPixelBufferGetHeight(image_buffer) as i32),
            );

            let pixel_format = CVPixelBufferGetPixelFormatType(image_buffer);
            anyhow::ensure!(
                pixel_format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                "unsupported surface pixel format: {pixel_format:#x}"
            );

            let plane_texture = |plane, format| -> Result<CFRetained<CVMetalTexture>> {
                let width = CVPixelBufferGetWidthOfPlane(image_buffer, plane);
                let height = CVPixelBufferGetHeightOfPlane(image_buffer, plane);
                let mut texture = ptr::null_mut();
                // SAFETY: The buffer has two planes matching these formats and dimensions, and the output pointer is writable.
                let status = unsafe {
                    CVMetalTextureCache::create_texture_from_image(
                        None,
                        &self.core_video_texture_cache,
                        image_buffer,
                        None,
                        format,
                        width,
                        height,
                        plane,
                        ptr::NonNull::from(&mut texture),
                    )
                };
                anyhow::ensure!(
                    status == kCVReturnSuccess,
                    "creating CoreVideo Metal texture for plane {plane}: status {status}"
                );
                let texture =
                    ptr::NonNull::new(texture).context("retrieving CoreVideo Metal texture")?;
                // SAFETY: The successful create call transfers ownership of this non-null texture.
                Ok(unsafe { CFRetained::from_raw(texture) })
            };
            let y_texture = plane_texture(0, MTLPixelFormat::R8Unorm)?;
            let cb_cr_texture = plane_texture(1, MTLPixelFormat::RG8Unorm)?;
            let y_metal_texture =
                CVMetalTextureGetTexture(&y_texture).context("retrieving luma Metal texture")?;
            let cb_cr_metal_texture = CVMetalTextureGetTexture(&cb_cr_texture)
                .context("retrieving chroma Metal texture")?;

            // SAFETY: The size is copied from a live value, and both planes match their shader texture slots.
            // The frame completion handler retains the CoreVideo wrappers until GPU reads finish.
            unsafe {
                command_encoder.setVertexBytes_length_atIndex(
                    ptr::NonNull::from(&texture_size).cast(),
                    mem::size_of_val(&texture_size),
                    SurfaceInputIndex::TextureSize as usize,
                );
                command_encoder.setFragmentTexture_atIndex(
                    Some(&y_metal_texture),
                    SurfaceInputIndex::YTexture as usize,
                );
                command_encoder.setFragmentTexture_atIndex(
                    Some(&cb_cr_metal_texture),
                    SurfaceInputIndex::CbCrTexture as usize,
                );
            }
            surface_textures.extend([y_texture, cb_cr_texture]);

            // SAFETY: This draws one instance within the uploaded scene's surface range.
            unsafe {
                command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                    MTLPrimitiveType::TriangleStrip,
                    0,
                    4,
                    1,
                    first_surface + index,
                );
            }
        }
        Ok(())
    }
}

fn new_command_encoder_for_texture(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    texture: &ProtocolObject<dyn MTLTexture>,
    depth_texture: &ProtocolObject<dyn MTLTexture>,
    viewport_size: Size<DevicePixels>,
    clear_color: MTLClearColor,
) -> Result<Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>> {
    new_command_encoder_with_load_action(
        command_buffer,
        texture,
        depth_texture,
        viewport_size,
        MTLLoadAction::Clear,
        clear_color,
    )
}

fn new_command_encoder_with_load_action(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    texture: &ProtocolObject<dyn MTLTexture>,
    depth_texture: &ProtocolObject<dyn MTLTexture>,
    viewport_size: Size<DevicePixels>,
    load_action: MTLLoadAction,
    clear_color: MTLClearColor,
) -> Result<Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>> {
    let render_pass_descriptor = MTLRenderPassDescriptor::new();
    // SAFETY: Index zero is within the render pass's color attachment array.
    let color_attachment = unsafe {
        render_pass_descriptor
            .colorAttachments()
            .objectAtIndexedSubscript(0)
    };
    color_attachment.setTexture(Some(texture));
    color_attachment.setStoreAction(MTLStoreAction::Store);
    color_attachment.setLoadAction(load_action);
    color_attachment.setClearColor(clear_color);

    let depth_attachment = render_pass_descriptor.depthAttachment();
    depth_attachment.setTexture(Some(depth_texture));
    depth_attachment.setLoadAction(MTLLoadAction::Clear);
    depth_attachment.setClearDepth(0.0);
    // The depth buffer is only needed within this pass.
    depth_attachment.setStoreAction(MTLStoreAction::DontCare);

    let command_encoder = command_buffer
        .renderCommandEncoderWithDescriptor(&render_pass_descriptor)
        .context("creating render command encoder")?;
    command_encoder.setViewport(MTLViewport {
        originX: 0.0,
        originY: 0.0,
        width: i32::from(viewport_size.width) as f64,
        height: i32::from(viewport_size.height) as f64,
        znear: 0.0,
        zfar: 1.0,
    });
    Ok(command_encoder)
}

#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
fn read_texture_to_image(texture: &ProtocolObject<dyn MTLTexture>) -> Result<RgbaImage> {
    let width = texture.width() as u32;
    let height = texture.height() as u32;
    let bytes_per_row = width as usize * 4;
    let mut pixels = vec![0u8; height as usize * bytes_per_row];

    let region = MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize {
            width: width as usize,
            height: height as usize,
            depth: 1,
        },
    };
    unsafe {
        texture.getBytes_bytesPerRow_fromRegion_mipmapLevel(
            ptr::NonNull::from(pixels.as_mut_slice()).cast(),
            bytes_per_row,
            region,
            0,
        );
    }

    // Convert BGRA to RGBA (swap B and R channels)
    for chunk in pixels.chunks_exact_mut(4) {
        chunk.swap(0, 2);
    }

    RgbaImage::from_raw(width, height, pixels).context("creating RGBA image from pixel data")
}

fn build_pipeline_state(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: MTLPixelFormat,
    blending: bool,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    let vertex_fn = library
        .newFunctionWithName(&NSString::from_str(vertex_fn_name))
        .with_context(|| format!("locating vertex function {vertex_fn_name}"))?;
    let fragment_fn = library
        .newFunctionWithName(&NSString::from_str(fragment_fn_name))
        .with_context(|| format!("locating fragment function {fragment_fn_name}"))?;

    let descriptor = MTLRenderPipelineDescriptor::new();
    descriptor.setLabel(Some(&NSString::from_str(label)));
    descriptor.setVertexFunction(Some(vertex_fn.as_ref()));
    descriptor.setFragmentFunction(Some(fragment_fn.as_ref()));
    // SAFETY: Index zero is within the pipeline's color attachment array.
    let color_attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
    color_attachment.setPixelFormat(pixel_format);
    color_attachment.setBlendingEnabled(blending);
    color_attachment.setRgbBlendOperation(MTLBlendOperation::Add);
    color_attachment.setAlphaBlendOperation(MTLBlendOperation::Add);
    color_attachment.setSourceRGBBlendFactor(MTLBlendFactor::SourceAlpha);
    color_attachment.setSourceAlphaBlendFactor(MTLBlendFactor::One);
    color_attachment.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
    color_attachment.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
    descriptor.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);

    device
        .newRenderPipelineStateWithDescriptor_error(&descriptor)
        .with_context(|| format!("creating {label} render pipeline"))
}

fn build_depth_stencil_state(
    device: &ProtocolObject<dyn MTLDevice>,
    write_depth: bool,
) -> Result<Retained<ProtocolObject<dyn MTLDepthStencilState>>> {
    let descriptor = MTLDepthStencilDescriptor::new();
    descriptor.setDepthCompareFunction(MTLCompareFunction::Greater);
    descriptor.setDepthWriteEnabled(write_depth);
    device
        .newDepthStencilStateWithDescriptor(&descriptor)
        .context("creating depth stencil state")
}

#[derive(Clone)]
struct InstanceBinding {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    offset: usize,
}

struct InstanceBindings {
    quads: InstanceBinding,
    path_tiles: InstanceBinding,
    path_curves: InstanceBinding,
    path_paints: InstanceBinding,
    shadows: InstanceBinding,
    underlines: InstanceBinding,
    monochrome_sprites: InstanceBinding,
    polychrome_sprites: InstanceBinding,
    surfaces: InstanceBinding,
    native_views: InstanceBinding,
}

fn write_instances(scene: &Scene, writer: &mut InstanceBufferWriter) -> Result<InstanceBindings> {
    let mut path_paints = Vec::with_capacity(scene.paths.len());
    let mut path_curves = Vec::new();
    let mut path_tiles = Vec::new();
    for path in &scene.paths {
        path.append_to(&mut path_paints, &mut path_curves, &mut path_tiles);
    }
    Ok(InstanceBindings {
        quads: writer.write(&scene.quads)?,
        path_tiles: writer.write(&path_tiles)?,
        path_curves: writer.write(&path_curves)?,
        path_paints: writer.write(&path_paints)?,
        shadows: writer.write(&scene.shadows)?,
        underlines: writer.write(&scene.underlines)?,
        monochrome_sprites: writer.write(&scene.monochrome_sprites)?,
        polychrome_sprites: writer.write(&scene.polychrome_sprites)?,
        surfaces: writer.write_iter(scene.surfaces.iter().map(|surface| SurfaceBounds {
            bounds: surface.bounds,
            content_mask: surface.content_mask,
        }))?,
        native_views: writer.write_iter(scene.native_views.iter().map(|native_view| {
            SurfaceBounds {
                bounds: native_view.bounds,
                content_mask: native_view.content_mask,
            }
        }))?,
    })
}

struct InstanceBufferWriter {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    pool: Arc<Mutex<InstanceBufferPool>>,
    unified_memory: bool,
    filled: Vec<(InstanceBuffer, usize)>,
    current: InstanceBuffer,
    offset: usize,
}

impl InstanceBufferWriter {
    fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        pool: &Arc<Mutex<InstanceBufferPool>>,
        unified_memory: bool,
    ) -> Result<Self> {
        let current = pool.lock().acquire(device, unified_memory)?;
        Ok(Self {
            device: device.retain(),
            pool: pool.clone(),
            unified_memory,
            filled: Vec::new(),
            current,
            offset: 0,
        })
    }

    fn allocate<T>(&mut self, count: usize) -> Result<(InstanceBinding, &mut [MaybeUninit<T>])> {
        let size = mem::size_of::<T>() * count;
        let mut offset = self.offset.next_multiple_of(INSTANCE_BUFFER_ALIGNMENT);
        if offset + size > self.current.size {
            self.grow(size)?;
            offset = 0;
        }
        self.offset = offset + size;

        let binding = InstanceBinding {
            buffer: self.current.metal_buffer.clone(),
            offset,
        };
        // SAFETY: The aligned reservation lies within this frame's exclusively owned buffer and does not overlap prior writes.
        let values = unsafe {
            let start = self
                .current
                .metal_buffer
                .contents()
                .as_ptr()
                .cast::<u8>()
                .add(offset);
            slice::from_raw_parts_mut(start.cast::<MaybeUninit<T>>(), count)
        };
        Ok((binding, values))
    }

    fn write<T>(&mut self, values: &[T]) -> Result<InstanceBinding> {
        let (binding, destination) = self.allocate::<T>(values.len())?;
        // SAFETY: The disjoint source and destination hold the same number of T values, and the destination stays MaybeUninit.
        unsafe {
            ptr::copy_nonoverlapping(
                values.as_ptr(),
                destination.as_mut_ptr().cast::<T>(),
                values.len(),
            );
        }
        Ok(binding)
    }

    fn write_iter<T>(
        &mut self,
        values: impl ExactSizeIterator<Item = T>,
    ) -> Result<InstanceBinding> {
        let (binding, destination) = self.allocate::<T>(values.len())?;
        for (slot, value) in destination.iter_mut().zip(values) {
            slot.write(value);
        }
        Ok(binding)
    }

    fn grow(&mut self, required: usize) -> Result<()> {
        let mut pool = self.pool.lock();
        let buffer_size = (pool.buffer_size * 2)
            .max(required.next_power_of_two())
            .min(MAX_INSTANCE_BUFFER_SIZE);
        anyhow::ensure!(
            buffer_size >= required,
            "instance buffer needs {required} bytes, above the maximum of {MAX_INSTANCE_BUFFER_SIZE}"
        );
        anyhow::ensure!(
            buffer_size > self.current.size,
            "frame instance data exceeds the {MAX_INSTANCE_BUFFER_SIZE}-byte maximum"
        );
        if buffer_size != pool.buffer_size {
            log::info!("increased instance buffer size to {buffer_size}");
            pool.reset(buffer_size);
        }
        let buffer = pool.acquire(&self.device, self.unified_memory)?;
        drop(pool);

        let filled = mem::replace(&mut self.current, buffer);
        self.filled.push((filled, self.offset));
        self.offset = 0;
        Ok(())
    }

    fn finish(self) -> InstanceBuffer {
        let Self {
            unified_memory,
            filled,
            current,
            offset,
            ..
        } = self;

        if !unified_memory {
            for (buffer, written) in &filled {
                if *written == 0 {
                    continue;
                }
                buffer.metal_buffer.didModifyRange(NSRange {
                    location: 0,
                    length: *written,
                });
            }
            if offset > 0 {
                current.metal_buffer.didModifyRange(NSRange {
                    location: 0,
                    length: offset,
                });
            }
        }

        // Metal retains encoded resources until the command buffer completes.
        // Only the final, largest buffer is worth keeping in the pool.
        drop(filled);
        current
    }
}

/// Vertex buffer slots bound once per render pass and shared by every
/// pipeline. Each primitive's own slots start after these.
#[repr(C)]
enum GlobalInputIndex {
    ViewportSize = 0,
    DepthScale = 1,
}

#[repr(C)]
enum ShadowInputIndex {
    Shadows = 2,
}

#[repr(C)]
enum QuadInputIndex {
    Quads = 2,
    QuadCount = 3,
}

#[repr(C)]
enum UnderlineInputIndex {
    Underlines = 2,
}

#[repr(C)]
enum SpriteInputIndex {
    Sprites = 2,
    AtlasTextureSize = 3,
    AtlasTexture = 4,
}

#[repr(C)]
enum SurfaceInputIndex {
    Surfaces = 2,
    TextureSize = 3,
    YTexture = 4,
    CbCrTexture = 5,
}

#[repr(C)]
enum PathTileInputIndex {
    Tiles = 2,
    Curves = 3,
    Paints = 4,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct SurfaceBounds {
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
}

#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
pub struct MetalHeadlessRenderer {
    renderer: MetalRenderer,
    /// Frames submitted by `render_scene` whose GPU time hasn't been read yet,
    /// in submission order.
    #[cfg(feature = "bench-support")]
    pending_frames: VecDeque<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    #[cfg(feature = "bench-support")]
    gpu_frame_times: Vec<std::time::Duration>,
}

#[cfg(feature = "bench-support")]
impl MetalHeadlessRenderer {
    /// Reads the GPU time of each pending frame that has finished, so the
    /// pending queue doesn't keep growing across a long measurement.
    fn collect_completed_frames(&mut self) -> Result<()> {
        while let Some(command_buffer) = self.pending_frames.front() {
            match command_buffer.status() {
                MTLCommandBufferStatus::Completed => {
                    if let Some(duration) = metal_execution_duration(command_buffer) {
                        self.gpu_frame_times.push(duration);
                    }
                }
                MTLCommandBufferStatus::Error => {
                    let error = command_buffer
                        .error()
                        .map(|error| error.to_string())
                        .unwrap_or_default();
                    self.pending_frames.pop_front();
                    anyhow::bail!("Metal command buffer failed: {error}");
                }
                _ => break,
            }
            self.pending_frames.pop_front();
        }
        Ok(())
    }
}

#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
impl MetalHeadlessRenderer {
    pub fn new() -> Result<Self> {
        let instance_buffer_pool = Arc::new(Mutex::new(InstanceBufferPool::default()));
        let renderer = MetalRenderer::new_headless(instance_buffer_pool)?;
        Ok(Self {
            renderer,
            #[cfg(feature = "bench-support")]
            pending_frames: VecDeque::new(),
            #[cfg(feature = "bench-support")]
            gpu_frame_times: Vec::new(),
        })
    }

    pub fn canvas_diagnostics(&self) -> &CanvasFrameDiagnostics {
        self.renderer.canvas_diagnostics()
    }
}

#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
impl gpui::PlatformHeadlessRenderer for MetalHeadlessRenderer {
    fn canvas_capabilities(&self) -> gpui::CanvasCapabilities {
        gpui::CanvasCapabilities::metal_default()
    }

    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> anyhow::Result<image::RgbaImage> {
        self.renderer.render_scene_to_image(scene, size)
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> anyhow::Result<()> {
        let command_buffer = self.renderer.render_scene(scene, size)?;
        #[cfg(feature = "bench-support")]
        {
            self.pending_frames.push_back(command_buffer);
            self.collect_completed_frames()?;
        }
        #[cfg(not(feature = "bench-support"))]
        drop(command_buffer);
        Ok(())
    }

    fn sprite_atlas(&self) -> Arc<dyn gpui::PlatformAtlas> {
        self.renderer.sprite_atlas().clone()
    }

    #[cfg(feature = "bench-support")]
    fn take_gpu_stats(&mut self) -> Result<gpui::GpuStats> {
        for command_buffer in &self.pending_frames {
            command_buffer.waitUntilCompleted();
        }
        self.collect_completed_frames()?;
        Ok(gpui::GpuStats {
            frame_times: mem::take(&mut self.gpu_frame_times),
            ..Default::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::Point;
    use objc2_core_foundation::{CFDictionary, CFType};
    use objc2_core_video::{
        CVPixelBufferCreate, CVPixelBufferGetBaseAddressOfPlane,
        CVPixelBufferGetBytesPerRowOfPlane, CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags,
        CVPixelBufferUnlockBaseAddress, kCVPixelBufferIOSurfacePropertiesKey,
    };

    #[cfg(feature = "bench-support")]
    #[test]
    fn headless_renderer_times_each_rendered_frame_on_the_gpu() -> Result<()> {
        use gpui::PlatformHeadlessRenderer as _;

        let bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(32.0), ScaledPixels(32.0)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(gpui::Quad {
            bounds,
            content_mask: ContentMask { bounds },
            background: gpui::red().into(),
            ..Default::default()
        });
        scene.finish();

        let mut renderer = MetalHeadlessRenderer::new()?;
        for _ in 0..3 {
            renderer.render_scene(&scene, size(DevicePixels(32), DevicePixels(32)))?;
        }
        renderer.render_scene_to_image(&scene, size(DevicePixels(32), DevicePixels(32)))?;

        assert_eq!(renderer.take_gpu_stats()?.frame_times.len(), 3);
        assert!(renderer.take_gpu_stats()?.frame_times.is_empty());
        Ok(())
    }

    #[test]
    fn render_to_image_rejects_zero_sized_layer() -> Result<()> {
        let mut renderer = MetalRenderer::new(Default::default(), false, false)?;
        for (width, height) in [(0, 0), (0, 64), (64, 0)] {
            renderer.update_drawable_size(size(DevicePixels(width), DevicePixels(height)));
            assert!(renderer.render_to_image(&Scene::default()).is_err());
        }
        Ok(())
    }

    #[test]
    fn render_core_video_surface() {
        let surface_properties_key = unsafe { kCVPixelBufferIOSurfacePropertiesKey };
        let attributes = CFDictionary::from_slices(
            &[surface_properties_key],
            &[&*CFDictionary::<CFType, CFType>::empty()],
        );
        let mut image_buffer = ptr::null_mut();
        assert_eq!(
            unsafe {
                CVPixelBufferCreate(
                    None,
                    16,
                    16,
                    kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                    Some(attributes.as_opaque()),
                    ptr::NonNull::from(&mut image_buffer),
                )
            },
            kCVReturnSuccess
        );
        let image_buffer = ptr::NonNull::new(image_buffer).unwrap();
        let image_buffer = unsafe { CFRetained::from_raw(image_buffer) };
        unsafe {
            assert_eq!(
                CVPixelBufferLockBaseAddress(&image_buffer, CVPixelBufferLockFlags::empty()),
                kCVReturnSuccess
            );
            for plane in 0..2 {
                let bytes = CVPixelBufferGetBaseAddressOfPlane(&image_buffer, plane).cast::<u8>();
                let length = CVPixelBufferGetBytesPerRowOfPlane(&image_buffer, plane)
                    * CVPixelBufferGetHeightOfPlane(&image_buffer, plane);
                slice::from_raw_parts_mut(bytes, length).fill(128);
            }
            assert_eq!(
                CVPixelBufferUnlockBaseAddress(&image_buffer, CVPixelBufferLockFlags::empty()),
                kCVReturnSuccess
            );
        }

        let bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(16.0), ScaledPixels(16.0)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(PaintSurface {
            order: 0,
            bounds,
            content_mask: ContentMask { bounds },
            image_buffer: image_buffer.clone(),
        });
        drop(image_buffer);
        scene.finish();

        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))
                .unwrap();
        let image = renderer
            .render_scene_to_image(&scene, size(DevicePixels(16), DevicePixels(16)))
            .unwrap();
        for image::Rgba([red, green, blue, alpha]) in image.pixels() {
            assert!(red.abs_diff(128) <= 2);
            assert!(green.abs_diff(128) <= 2);
            assert!(blue.abs_diff(128) <= 2);
            assert_eq!(*alpha, 255);
        }

        let descriptor = MTLTextureDescriptor::new();
        unsafe {
            descriptor.setWidth(16);
            descriptor.setHeight(16);
        }
        descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        descriptor.setUsage(MTLTextureUsage::RenderTarget);
        let uses_shared_storage = cfg!(target_os = "ios") || renderer.is_apple_gpu;
        descriptor.setStorageMode(if uses_shared_storage {
            MTLStorageMode::Shared
        } else {
            MTLStorageMode::Managed
        });
        let target_texture = renderer
            .device
            .newTextureWithDescriptor(&descriptor)
            .unwrap();
        let command_buffer = renderer
            .render_frame(
                &scene,
                &target_texture,
                size(DevicePixels(16), DevicePixels(16)),
            )
            .unwrap();
        if !uses_shared_storage {
            let blit = command_buffer.blitCommandEncoder().unwrap();
            blit.synchronizeResource(ProtocolObject::from_ref(&*target_texture));
            blit.endEncoding();
        }
        drop(scene);
        drop(renderer);
        command_buffer.commit();
        command_buffer.waitUntilCompleted();
        assert_eq!(command_buffer.status(), MTLCommandBufferStatus::Completed);
        assert_eq!(read_texture_to_image(&target_texture).unwrap(), image);
    }

    #[test]
    fn canvas_metal_draws_instanced_mesh_with_depth_and_blending() -> Result<()> {
        use gpui::{
            CanvasCaptureId, CanvasCaptureSampling, CanvasEffectChain, CanvasEffectId,
            CanvasEffectPass, CanvasEffectResources, CanvasEffectStage, CanvasMeshDraw,
            CanvasStageFormat,
        };

        let shader = r#"
            #include <metal_stdlib>
            using namespace metal;
            struct Vertex {
                float4 position [[position]];
                float4 color;
            };
            vertex Vertex vs_main(uint id [[vertex_id]], uint instance [[instance_id]]) {
                const float2 positions[3] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};
                float4 color = instance == 0 ? float4(.5f, 0, 0, .5f) : float4(0, 0, .5f, .5f);
                return {float4(positions[id], instance == 0 ? .25f : .75f, 1), color};
            }
            fragment float4 fs_mesh(Vertex input [[stage_in]]) { return input.color; }
            fragment float4 fs_main(float4 position [[position]],
                texture2d<float, access::read> stage [[texture(0)]]) {
                return stage.read(uint2(position.xy));
            }
        "#;
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        let bounds = gpui::Bounds::new(
            gpui::Point::default(),
            gpui::size(gpui::ScaledPixels(8.), gpui::ScaledPixels(8.)),
        );
        let id = CanvasCaptureId(1);
        for (depth, blend, mesh_count, expected) in [
            (true, false, 1, [128, 0, 0, 255]),
            (false, false, 1, [0, 0, 128, 255]),
            (false, true, 1, [64, 0, 128, 255]),
            (false, false, 2, [0, 0, 128, 255]),
            (false, true, 2, [64, 0, 128, 255]),
        ] {
            let mut scene = Scene::default();
            let start = scene.begin_canvas_capture();
            scene.insert_primitive(gpui::Quad {
                bounds,
                content_mask: ContentMask { bounds },
                background: gpui::green().into(),
                ..Default::default()
            });
            scene
                .end_canvas_capture_with_resource_plan(
                    start,
                    id,
                    bounds,
                    ContentMask { bounds },
                    1.,
                    CanvasEffectChain {
                        sampling: CanvasCaptureSampling::Base,
                        stages: vec![
                            CanvasEffectStage {
                                size: gpui::size(8, 8),
                                format: CanvasStageFormat::Rgba16Float,
                                shader_label: "Canvas instanced mesh".into(),
                                metal_source: Some(shader.into()),
                                wgsl_source: None,
                                hlsl_source: None,
                                vertex_entry: "vs_main".into(),
                                fragment_entry: "fs_mesh".into(),
                                uniforms: Vec::new(),
                            };
                            mesh_count
                        ],
                        composite: CanvasEffectPass {
                            id: CanvasEffectId(id.0),
                            capture_id: id,
                            bounds,
                            content_mask: ContentMask { bounds },
                            shader_label: "Canvas mesh composite".into(),
                            metal_source: Some(shader.into()),
                            wgsl_source: None,
                            hlsl_source: None,
                            vertex_entry: "vs_main".into(),
                            fragment_entry: "fs_main".into(),
                            uniforms: Vec::new(),
                            transparent_overlay: false,
                        },
                    },
                    CanvasEffectResources {
                        mesh: Some(CanvasMeshDraw {
                            stage: 0,
                            vertices: 3,
                            instances: 2,
                            depth: depth || mesh_count > 1,
                            blend,
                        }),
                        additional_meshes: if mesh_count == 2 {
                            vec![CanvasMeshDraw {
                                stage: 1,
                                vertices: 3,
                                instances: 2,
                                depth,
                                blend,
                            }]
                        } else {
                            Vec::new()
                        },
                        ..Default::default()
                    },
                )
                .map_err(anyhow::Error::msg)?;
            scene.finish();
            let image = renderer.render_scene_to_image(
                &scene,
                gpui::size(gpui::DevicePixels(16), gpui::DevicePixels(8)),
            )?;
            assert!(
                renderer.canvas_diagnostics().errors.is_empty(),
                "{:?}",
                renderer.canvas_diagnostics().errors,
            );
            assert_eq!(
                image.get_pixel(4, 4).0,
                expected,
                "depth {depth} blend {blend}"
            );
            assert_eq!(image.get_pixel(10, 4).0, [0, 0, 0, 255]);
        }
        Ok(())
    }

    #[test]
    fn canvas_metal_samples_shader_data_larger_than_uniform_capacity() -> Result<()> {
        use gpui::{CanvasEffectChain, CanvasShaderBuffer};

        let shader = r#"
            #include <metal_stdlib>
            using namespace metal;
            vertex float4 vs_main(uint id [[vertex_id]], device const float4* data [[buffer(1)]]) {
                const float2 positions[3] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};
                return float4(positions[id] * data[0].w, 0, 1);
            }
            fragment float4 fs_main(float4 position [[position]],
                texture2d<float, access::read> child [[texture(0)]],
                device const float4* data [[buffer(1)]]) {
                return data[511] * child.read(uint2(position.xy)).r;
            }
        "#;
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        let viewport = size(DevicePixels(16), DevicePixels(8));
        let bounds = Bounds::new(Point::default(), size(ScaledPixels(8.), ScaledPixels(8.)));
        let id = CanvasCaptureId(1);
        let mut records = vec![[0.; 4]; 512];
        records[0][3] = 1.;
        for (color, pixel) in [
            ([0.25, 0.5, 1., 1.], [64, 128, 255, 255]),
            ([0., 1., 0.5, 1.], [0, 255, 128, 255]),
        ] {
            records[511] = color;
            let mut scene = Scene::default();
            let start = scene.begin_canvas_capture();
            scene.insert_primitive(gpui::Quad {
                bounds,
                content_mask: ContentMask { bounds },
                background: gpui::red().into(),
                ..Default::default()
            });
            scene
                .end_canvas_capture_with_resources(
                    start,
                    id,
                    bounds,
                    ContentMask { bounds },
                    1.,
                    CanvasEffectChain {
                        sampling: CanvasCaptureSampling::Base,
                        stages: Vec::new(),
                        composite: CanvasEffectPass {
                            id: gpui::CanvasEffectId(id.0),
                            capture_id: id,
                            bounds,
                            content_mask: ContentMask { bounds },
                            shader_label: "Canvas shader data fixture".into(),
                            metal_source: Some(shader.into()),
                            wgsl_source: None,
                            hlsl_source: None,
                            vertex_entry: "vs_main".into(),
                            fragment_entry: "fs_main".into(),
                            uniforms: Vec::new(),
                            transparent_overlay: false,
                        },
                    },
                    None,
                    Some(CanvasShaderBuffer::new(records.clone().into())),
                )
                .map_err(anyhow::Error::msg)?;
            scene.finish();
            assert_eq!(
                renderer
                    .render_scene_to_image(&scene, viewport)?
                    .get_pixel(4, 4)
                    .0,
                pixel
            );
        }
        Ok(())
    }

    #[test]
    fn canvas_subtree_capture_runs_custom_metal_effect_and_releases_targets() -> Result<()> {
        let instance_buffer_pool = Arc::new(Mutex::new(InstanceBufferPool::default()));
        let mut renderer = MetalRenderer::new_headless(instance_buffer_pool)?;
        let viewport = size(DevicePixels(128), DevicePixels(64));
        let full_bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(128.0), ScaledPixels(64.0)),
        };
        let capture_bounds = Bounds {
            origin: Point {
                x: ScaledPixels(16.0),
                y: ScaledPixels(16.0),
            },
            size: size(ScaledPixels(32.0), ScaledPixels(32.0)),
        };
        let sibling_bounds = Bounds {
            origin: Point {
                x: ScaledPixels(80.0),
                y: ScaledPixels(16.0),
            },
            size: size(ScaledPixels(32.0), ScaledPixels(32.0)),
        };

        let swap_rb_msl = r#"
            #include <metal_stdlib>
            using namespace metal;
            struct VSOut {
                float4 position [[position]];
                float2 uv;
            };
            vertex VSOut vs_main(uint vid [[vertex_id]]) {
                float2 pos[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
                float2 p = pos[vid];
                VSOut out;
                out.position = float4(p, 0.0, 1.0);
                out.uv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
                return out;
            }
            fragment float4 fs_main(
                VSOut in [[stage_in]],
                texture2d<float> content [[texture(0)]],
                sampler s [[sampler(0)]]
            ) {
                float4 c = content.sample(s, in.uv);
                return float4(c.b, c.g, c.r, c.a);
            }
        "#;

        let mut scene = Scene::default();
        // Background dark quad
        scene.insert_primitive(gpui::Quad {
            bounds: full_bounds,
            content_mask: ContentMask {
                bounds: full_bounds,
            },
            background: gpui::black().into(),
            ..Default::default()
        });

        // Captured red subtree inside [16..48, 16..48]
        let start_op = scene.begin_canvas_capture();
        scene.insert_primitive(gpui::Quad {
            bounds: capture_bounds,
            content_mask: ContentMask {
                bounds: full_bounds,
            },
            background: gpui::red().into(),
            ..Default::default()
        });
        scene
            .end_canvas_capture(
                start_op,
                gpui::CanvasCaptureId(1),
                capture_bounds,
                ContentMask {
                    bounds: full_bounds,
                },
                1.0,
                CanvasEffectPass {
                    id: gpui::CanvasEffectId(1),
                    capture_id: gpui::CanvasCaptureId(1),
                    bounds: capture_bounds,
                    content_mask: ContentMask {
                        bounds: full_bounds,
                    },
                    shader_label: "test-swap-rb".into(),
                    metal_source: Some(swap_rb_msl.into()),
                    wgsl_source: None,
                    hlsl_source: None,
                    vertex_entry: "vs_main".into(),
                    fragment_entry: "fs_main".into(),
                    uniforms: vec![0u8; 64],
                    transparent_overlay: false,
                },
            )
            .expect("register capture range");

        // Uncaptured green sibling outside [80..112, 16..48]
        scene.insert_primitive(gpui::Quad {
            bounds: sibling_bounds,
            content_mask: ContentMask {
                bounds: full_bounds,
            },
            background: gpui::green().into(),
            ..Default::default()
        });
        scene.finish();

        let image = renderer.render_scene_to_image(&scene, viewport)?;
        let diag = renderer.canvas_diagnostics().clone();
        assert_eq!(diag.active_captures, 1);
        assert_eq!(diag.live_targets, 1);
        assert_eq!(diag.readback_count, 0);
        assert!(
            diag.errors.is_empty(),
            "Unexpected Metal errors: {:?}",
            diag.errors
        );

        // Inside capture bounds: red quad was swapped to blue by the custom Metal shader!
        let inside = image.get_pixel(32, 32).0;
        assert!(
            inside[2] > 180 && inside[0] < 60,
            "Expected blue-swapped captured pixel inside capture bounds, got {:?}",
            inside
        );
        // Outside capture bounds: sibling green (#008000 = [0, 128, 0, 255]) quad is completely untouched!
        let outside = image.get_pixel(96, 32).0;
        assert_eq!(
            outside,
            [0, 128, 0, 255],
            "Expected untouched gpui::green() sibling pixel outside capture bounds, got {:?}",
            outside
        );

        // Render uncaptured scene -> private capture targets must release immediately!
        let mut plain = Scene::default();
        plain.insert_primitive(gpui::Quad {
            bounds: full_bounds,
            content_mask: ContentMask {
                bounds: full_bounds,
            },
            background: gpui::black().into(),
            ..Default::default()
        });
        plain.finish();
        let _ = renderer.render_scene_to_image(&plain, viewport)?;
        let after = renderer.canvas_diagnostics();
        assert_eq!(after.active_captures, 0);
        assert_eq!(after.live_targets, 0);
        assert_eq!(after.capture_alloc_bytes, 0);

        // The actual offscreen texture covers the drawable, even for a small child.
        let wide_viewport = size(DevicePixels(4097), DevicePixels(64));
        let wide = renderer.render_scene_to_image(&scene, wide_viewport)?;
        assert_eq!(wide.get_pixel(32, 32).0, [255, 0, 0, 255]);
        let diagnostics = renderer.canvas_diagnostics();
        assert_eq!(diagnostics.live_targets, 0);
        assert_eq!(diagnostics.capture_alloc_bytes, 0);
        assert_eq!(diagnostics.errors.len(), 1);

        let error = renderer
            .canvas_state
            .ensure_targets(
                &renderer.device,
                &[CanvasCaptureSampling::Base; 5],
                2048,
                2048,
                0,
            )
            .expect_err("five individually valid targets exceed the aggregate byte budget");
        assert!(error.to_string().contains("Metal byte budget"));
        assert!(renderer.canvas_state.capture_targets.is_empty());
        Ok(())
    }

    #[test]
    fn canvas_stages_sample_the_previous_output_and_keep_the_original_capture() -> Result<()> {
        let shader = r#"
            #include <metal_stdlib>
            using namespace metal;
            vertex float4 vs_main(uint id [[vertex_id]]) {
                const float2 positions[3] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};
                return float4(positions[id], 0, 1);
            }
            fragment float4 first(texture2d<float> child [[texture(0)]]) {
                float4 base = child.read(uint2(0));
                return float4(base.r * 1.5, 0.0, 0.0, base.a * 0.5);
            }
            fragment float4 second(texture2d<float> previous [[texture(0)]],
                                   texture2d<float> child [[texture(1)]]) {
                return float4(0.0, previous.read(uint2(0)).r * 0.5, child.read(uint2(0)).r, 0.5);
            }
            fragment float4 composite(texture2d<float> previous [[texture(0)]]) {
                float4 filtered = previous.read(uint2(0));
                return float4(filtered.g, 0.0, filtered.b, 1.0);
            }
        "#;
        let stage = |dimension, format, entry: &'static str| CanvasEffectStage {
            size: size(dimension, dimension),
            format,
            shader_label: entry.into(),
            metal_source: Some(shader.into()),
            wgsl_source: None,
            hlsl_source: None,
            vertex_entry: "vs_main".into(),
            fragment_entry: entry.into(),
            uniforms: Vec::new(),
        };
        let bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(8.), ScaledPixels(8.)),
        };
        let viewport = size(DevicePixels(16), DevicePixels(8));
        let id = gpui::CanvasCaptureId(1);
        let scene = |entry| {
            let mut scene = Scene::default();
            let start = scene.begin_canvas_capture();
            scene.insert_primitive(gpui::Quad {
                bounds,
                content_mask: ContentMask { bounds },
                background: gpui::red().into(),
                ..Default::default()
            });
            scene
                .end_canvas_capture_with_chain(
                    start,
                    id,
                    bounds,
                    ContentMask { bounds },
                    1.,
                    gpui::CanvasEffectChain {
                        sampling: CanvasCaptureSampling::Base,
                        stages: vec![
                            stage(4, CanvasStageFormat::Rgba16Float, "first"),
                            stage(2, CanvasStageFormat::Rgba8Unorm, entry),
                        ],
                        composite: CanvasEffectPass {
                            id: gpui::CanvasEffectId(id.0),
                            capture_id: id,
                            bounds,
                            content_mask: ContentMask { bounds },
                            shader_label: "composite".into(),
                            metal_source: Some(shader.into()),
                            wgsl_source: None,
                            hlsl_source: None,
                            vertex_entry: "vs_main".into(),
                            fragment_entry: "composite".into(),
                            uniforms: Vec::new(),
                            transparent_overlay: false,
                        },
                    },
                )
                .unwrap();
            scene.finish();
            scene
        };

        let pool = Arc::new(Mutex::new(InstanceBufferPool::default()));
        let mut renderer = MetalRenderer::new_headless(pool)?;
        let image = renderer.render_scene_to_image(&scene("second"), viewport)?;
        assert_eq!(image.get_pixel(4, 4).0, [191, 0, 255, 255]);
        assert_eq!(image.get_pixel(10, 4).0, [0, 0, 0, 255]);
        let diagnostics = renderer.canvas_diagnostics();
        assert_eq!(diagnostics.live_targets, 3);
        assert_eq!(
            diagnostics.capture_alloc_bytes,
            16 * 8 * 4 + 4 * 4 * 8 + 2 * 2 * 4
        );
        assert!(diagnostics.errors.is_empty());

        let fallback = renderer.render_scene_to_image(&scene("missing"), viewport)?;
        assert_eq!(fallback.get_pixel(4, 4).0, [255, 0, 0, 255]);
        assert_eq!(renderer.canvas_diagnostics().errors.len(), 1);
        renderer.render_scene_to_image(&Scene::default(), viewport)?;
        assert_eq!(renderer.canvas_diagnostics().live_targets, 0);
        Ok(())
    }

    #[test]
    fn canvas_metal_history_advances_once_per_step_and_releases_on_absence() -> Result<()> {
        let shader = r#"
            #include <metal_stdlib>
            using namespace metal;
            vertex float4 vs_main(uint id [[vertex_id]]) {
                const float2 positions[3] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};
                return float4(positions[id], 0, 1);
            }
            fragment float4 accumulate(texture2d<float> history [[texture(2)]]) {
                return float4(history.read(uint2(0)).r + 0.25, 0.0, 0.0, 1.0);
            }
            fragment float4 composite(texture2d<float> filtered [[texture(0)]]) {
                return filtered.read(uint2(0));
            }
        "#;
        let bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(8.), ScaledPixels(8.)),
        };
        let viewport = size(DevicePixels(16), DevicePixels(8));
        let id = CanvasCaptureId(9);
        let scene = |generation, step, stage_size, entry| {
            let mut scene = Scene::default();
            let start = scene.begin_canvas_capture();
            scene.insert_primitive(gpui::Quad {
                bounds,
                content_mask: ContentMask { bounds },
                background: gpui::green().into(),
                ..Default::default()
            });
            scene
                .end_canvas_capture_with_history(
                    start,
                    id,
                    bounds,
                    ContentMask { bounds },
                    1.,
                    gpui::CanvasEffectChain {
                        sampling: CanvasCaptureSampling::Base,
                        stages: vec![CanvasEffectStage {
                            size: size(stage_size, stage_size),
                            format: CanvasStageFormat::Rgba16Float,
                            shader_label: "accumulate".into(),
                            metal_source: Some(shader.into()),
                            wgsl_source: None,
                            hlsl_source: None,
                            vertex_entry: "vs_main".into(),
                            fragment_entry: entry,
                            uniforms: Vec::new(),
                        }],
                        composite: CanvasEffectPass {
                            id: gpui::CanvasEffectId(id.0),
                            capture_id: id,
                            bounds,
                            content_mask: ContentMask { bounds },
                            shader_label: "history composite".into(),
                            metal_source: Some(shader.into()),
                            wgsl_source: None,
                            hlsl_source: None,
                            vertex_entry: "vs_main".into(),
                            fragment_entry: "composite".into(),
                            uniforms: Vec::new(),
                            transparent_overlay: false,
                        },
                    },
                    Some(gpui::CanvasFrameHistory {
                        stage: 0,
                        generation,
                        step,
                    }),
                )
                .unwrap();
            scene.finish();
            scene
        };

        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        for (generation, step, stage_size, red) in [
            (1, 0, 4, 64),
            (1, 0, 4, 64),
            (1, 1, 4, 128),
            (1, 2, 4, 191),
            (2, 2, 4, 64),
            (2, 3, 4, 128),
            (2, 3, 2, 64),
            (2, 0, 2, 64),
        ] {
            let image = renderer.render_scene_to_image(
                &scene(generation, step, stage_size, "accumulate".into()),
                viewport,
            )?;
            assert_eq!(
                image.get_pixel(4, 4).0,
                [red, 0, 0, 255],
                "generation {generation} step {step}"
            );
            assert_eq!(image.get_pixel(10, 4).0, [0, 0, 0, 255]);
            let diagnostics = renderer.canvas_diagnostics();
            assert!(diagnostics.errors.is_empty());
            assert_eq!(diagnostics.live_targets, 3);
            assert_eq!(
                diagnostics.capture_alloc_bytes,
                16 * 8 * 4 + (stage_size as usize).pow(2) * 8 * 2
            );
        }
        let fallback =
            renderer.render_scene_to_image(&scene(2, 1, 2, "missing".into()), viewport)?;
        assert_eq!(fallback.get_pixel(4, 4).0, [0, 128, 0, 255]);
        let after_failure =
            renderer.render_scene_to_image(&scene(2, 2, 2, "accumulate".into()), viewport)?;
        assert_eq!(after_failure.get_pixel(4, 4).0, [128, 0, 0, 255]);

        renderer.render_scene_to_image(&Scene::default(), viewport)?;
        assert_eq!(renderer.canvas_diagnostics().live_targets, 0);
        let remount =
            renderer.render_scene_to_image(&scene(2, 2, 2, "accumulate".into()), viewport)?;
        assert_eq!(remount.get_pixel(4, 4).0, [64, 0, 0, 255]);
        Ok(())
    }

    #[test]
    fn canvas_mipmaps_are_generated_on_gpu_and_counted_in_the_capture_budget() -> Result<()> {
        let source = r#"
            #include <metal_stdlib>
            using namespace metal;
            vertex float4 vs_main(uint id [[vertex_id]]) {
                const float2 positions[3] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};
                return float4(positions[id], 0, 1);
            }
            fragment float4 fs_main(texture2d<float> child [[texture(0)]], sampler linearSampler [[sampler(0)]]) {
                return child.sample(linearSampler, float2(0.25), level(1.0));
            }
        "#;
        let instance_buffer_pool = Arc::new(Mutex::new(InstanceBufferPool::default()));
        let mut renderer = MetalRenderer::new_headless(instance_buffer_pool)?;
        let viewport = size(DevicePixels(4), DevicePixels(4));
        let bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(4.), ScaledPixels(4.)),
        };
        let mut scene = Scene::default();
        let start = scene.begin_canvas_capture();
        for (x, color) in [(0., gpui::rgb(0xfe0000)), (1., gpui::rgb(0x0000fe))] {
            scene.insert_primitive(gpui::Quad {
                bounds: Bounds {
                    origin: Point {
                        x: ScaledPixels(x),
                        y: ScaledPixels(0.),
                    },
                    size: size(ScaledPixels(1.), ScaledPixels(4.)),
                },
                content_mask: ContentMask { bounds },
                background: color.into(),
                ..Default::default()
            });
        }
        scene
            .end_canvas_capture_with_sampling(
                start,
                gpui::CanvasCaptureId(1),
                bounds,
                ContentMask { bounds },
                1.,
                CanvasEffectPass {
                    id: gpui::CanvasEffectId(1),
                    capture_id: gpui::CanvasCaptureId(1),
                    bounds,
                    content_mask: ContentMask { bounds },
                    shader_label: "Canvas Metal mipmap test".into(),
                    metal_source: Some(source.into()),
                    wgsl_source: None,
                    hlsl_source: None,
                    vertex_entry: "vs_main".into(),
                    fragment_entry: "fs_main".into(),
                    uniforms: Vec::new(),
                    transparent_overlay: false,
                },
                CanvasCaptureSampling::Mipmapped,
            )
            .unwrap();
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, viewport)?;
        assert_eq!(image.get_pixel(0, 0).0, [127, 0, 127, 255]);
        let diagnostics = renderer.canvas_diagnostics();
        assert_eq!(diagnostics.capture_alloc_bytes, 84);
        assert_eq!(diagnostics.readback_count, 0);
        Ok(())
    }

    #[test]
    fn canvas_metal_reads_intermediate_rgba_once_in_top_origin_order() -> Result<()> {
        use gpui::{
            CanvasCaptureId, CanvasCaptureSampling, CanvasEffectChain, CanvasEffectId,
            CanvasEffectPass, CanvasEffectResources, CanvasEffectStage, CanvasStageFormat,
        };
        let shader = r#"
            #include <metal_stdlib>
            using namespace metal;
            vertex float4 vs_main(uint index [[vertex_id]]) {
                const float2 positions[] = {float2(-1,-1), float2(3,-1), float2(-1,3)};
                return float4(positions[index], 0, 1);
            }
            fragment float4 fixture(float4 pos [[position]]) {
                return pos.y < 1.0 ? float4(1, 0, 0, 1) : float4(0, 0.5, 1, 0.5);
            }
        "#;
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        let viewport = size(DevicePixels(4), DevicePixels(4));
        let bounds = Bounds::new(Point::default(), size(ScaledPixels(4.), ScaledPixels(4.)));
        let id = CanvasCaptureId(92);
        let mut scene = Scene::default();
        let readback = gpui::CanvasStageReadback::new(0);
        scene
            .end_canvas_capture_with_resource_plan(
                0,
                id,
                bounds,
                ContentMask { bounds },
                1.,
                CanvasEffectChain {
                    sampling: CanvasCaptureSampling::Base,
                    stages: vec![CanvasEffectStage {
                        size: gpui::size(3, 2),
                        format: CanvasStageFormat::Rgba8Unorm,
                        shader_label: "Canvas readback stage".into(),
                        metal_source: Some(shader.into()),
                        wgsl_source: None,
                        hlsl_source: None,
                        vertex_entry: "vs_main".into(),
                        fragment_entry: "fixture".into(),
                        uniforms: Vec::new(),
                    }],
                    composite: CanvasEffectPass {
                        id: CanvasEffectId(id.0),
                        capture_id: id,
                        bounds,
                        content_mask: ContentMask { bounds },
                        shader_label: "Canvas readback composite".into(),
                        metal_source: Some(shader.into()),
                        wgsl_source: None,
                        hlsl_source: None,
                        vertex_entry: "vs_main".into(),
                        fragment_entry: "fixture".into(),
                        uniforms: Vec::new(),
                        transparent_overlay: false,
                    },
                },
                CanvasEffectResources {
                    readback: Some(readback.clone()),
                    ..Default::default()
                },
            )
            .map_err(anyhow::Error::msg)?;
        scene.finish();
        renderer.render_scene_to_image(&scene, viewport)?;
        renderer.render_scene_to_image(&scene, viewport)?;
        assert!(readback.begin().is_none());
        let image = gpui::block_on(readback.wait()).map_err(anyhow::Error::msg)?;
        assert_eq!(image.size, gpui::size(3, 2));
        assert_eq!(
            image.rgba,
            [[255, 0, 0, 255]; 3]
                .into_iter()
                .chain([[0, 128, 255, 128]; 3])
                .flatten()
                .collect::<Vec<_>>()
        );
        assert!(gpui::block_on(readback.wait()).is_err());
        Ok(())
    }

    #[test]
    fn canvas_metal_routes_earlier_outputs_to_later_passes() -> Result<()> {
        use gpui::{
            CanvasCaptureId, CanvasCaptureSampling, CanvasEffectChain, CanvasEffectId,
            CanvasEffectPass, CanvasEffectResources, CanvasEffectStage, CanvasStageFormat,
        };
        let shader = r#"
            #include <metal_stdlib>
            using namespace metal;
            vertex float4 vs_main(uint index [[vertex_id]]) {
                const float2 positions[] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};
                return float4(positions[index], 0, 1);
            }
            fragment float4 first(texture2d<float> auxiliary [[texture(3)]]) {
                return float4(auxiliary.read(uint2(0)).g, 0, 0, 1);
            }
            fragment float4 second() { return float4(0, 0, 1, 1); }
            fragment float4 composite(
                texture2d<float> previous [[texture(0)]],
                texture2d<float> original [[texture(1)]],
                texture2d<float> auxiliary [[texture(3)]]
            ) {
                return float4(auxiliary.read(uint2(0)).r, original.read(uint2(0)).g, previous.read(uint2(0)).b, 1);
            }
            fragment float4 third(
                texture2d<float> firstRead [[texture(3)]],
                texture2d<float> secondRead [[texture(4)]]
            ) {
                return float4(0, firstRead.read(uint2(0)).r * secondRead.read(uint2(0)).b, 0, 1);
            }
            fragment float4 composite_graph(
                texture2d<float> previous [[texture(0)]],
                texture2d<float> original [[texture(1)]],
                texture2d<float> firstRead [[texture(3)]],
                texture2d<float> secondRead [[texture(4)]]
            ) {
                return float4(secondRead.read(uint2(0)).r * original.read(uint2(0)).g,
                              previous.read(uint2(0)).g, firstRead.read(uint2(0)).b, 1);
            }
        "#;
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        let viewport = size(DevicePixels(8), DevicePixels(4));
        let bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(4.), ScaledPixels(4.)),
        };
        let child = gpui::Quad {
            bounds,
            content_mask: ContentMask { bounds },
            background: gpui::rgb(0x00ff00).into(),
            ..Default::default()
        };
        let id = CanvasCaptureId(84);
        let pass_inputs = vec![
            [None; 2],
            [None; 2],
            [None; 2],
            [None; 2],
            [Some(0), Some(1)],
            [Some(1), Some(0)],
        ];
        for (entries, composite_entry, pass_inputs) in [
            (&["first", "second"][..], "composite", Vec::new()),
            (
                &["first", "second", "second", "second", "third"][..],
                "composite_graph",
                pass_inputs,
            ),
        ] {
            let mut scene = Scene::default();
            let start = scene.begin_canvas_capture();
            scene.insert_primitive(child.clone());
            let stages = entries
                .iter()
                .copied()
                .map(|entry| CanvasEffectStage {
                    size: gpui::size(4, 4),
                    format: CanvasStageFormat::Rgba8Unorm,
                    shader_label: entry.into(),
                    metal_source: Some(shader.into()),
                    wgsl_source: None,
                    hlsl_source: None,
                    vertex_entry: "vs_main".into(),
                    fragment_entry: entry.into(),
                    uniforms: Vec::new(),
                })
                .collect();
            scene
                .end_canvas_capture_with_resource_plan(
                    start,
                    id,
                    bounds,
                    ContentMask { bounds },
                    1.,
                    CanvasEffectChain {
                        sampling: CanvasCaptureSampling::Base,
                        stages,
                        composite: CanvasEffectPass {
                            id: CanvasEffectId(id.0),
                            capture_id: id,
                            bounds,
                            content_mask: ContentMask { bounds },
                            shader_label: "Canvas auxiliary composite".into(),
                            metal_source: Some(shader.into()),
                            wgsl_source: None,
                            hlsl_source: None,
                            vertex_entry: "vs_main".into(),
                            fragment_entry: composite_entry.into(),
                            uniforms: Vec::new(),
                            transparent_overlay: false,
                        },
                    },
                    CanvasEffectResources {
                        auxiliary_stage: (composite_entry == "composite").then_some(0),
                        pass_inputs,
                        ..Default::default()
                    },
                )
                .map_err(anyhow::Error::msg)?;
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, viewport)?;
            assert_eq!(image.get_pixel(1, 1).0, [255, 255, 255, 255]);
            assert_eq!(image.get_pixel(6, 1).0, [0, 0, 0, 255]);
        }
        Ok(())
    }

    #[test]
    fn canvas_metal_samples_an_independent_preview_without_replaying_it() -> Result<()> {
        use gpui::{
            CanvasCaptureId, CanvasCaptureSampling, CanvasEffectChain, CanvasEffectId,
            CanvasEffectPass, CanvasEffectResources, CanvasPreviewScene, Quad,
        };
        let source = r#"
            #include <metal_stdlib>
            using namespace metal;
            vertex float4 vs_main(uint i [[vertex_id]]) {
                const float2 points[] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};
                return float4(points[i], 0, 1);
            }
            fragment float4 combine(float4 pos [[position]], texture2d<float> primary [[texture(0)]],
                                    texture2d<float> preview [[texture(4)]], sampler linear [[sampler(0)]]) {
                float2 uv = pos.xy / 8.0;
                return float4(primary.sample(linear, uv, level(0)).r,
                              preview.sample(linear, uv, level(1)).g, 0, 1);
            }
            "#;
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        let viewport = size(DevicePixels(8), DevicePixels(8));
        let bounds = Bounds::new(Point::default(), size(ScaledPixels(4.), ScaledPixels(4.)));
        let panel = |rgb| Quad {
            bounds,
            content_mask: ContentMask { bounds },
            background: gpui::rgb(rgb).into(),
            ..Default::default()
        };
        let mut secondary = Scene::default();
        let preview = panel(0x00ff00);
        secondary.insert_primitive(preview);
        secondary.insert_primitive(Quad {
            bounds: Bounds::new(
                gpui::point(ScaledPixels(4.), ScaledPixels(0.)),
                size(ScaledPixels(4.), ScaledPixels(8.)),
            ),
            content_mask: ContentMask {
                bounds: Bounds::new(Point::default(), size(ScaledPixels(8.), ScaledPixels(8.))),
            },
            ..preview
        });
        let mut scene = Scene::default();
        let start = scene.begin_canvas_capture();
        scene.insert_primitive(panel(0xff0000));
        let id = CanvasCaptureId(94);
        scene
            .end_canvas_capture_with_resource_plan(
                start,
                id,
                bounds,
                ContentMask { bounds },
                1.,
                CanvasEffectChain {
                    sampling: CanvasCaptureSampling::Mipmapped,
                    stages: vec![],
                    composite: CanvasEffectPass {
                        id: CanvasEffectId(id.0),
                        capture_id: id,
                        bounds,
                        content_mask: ContentMask { bounds },
                        shader_label: "Canvas preview sample".into(),
                        metal_source: Some(source.into()),
                        wgsl_source: None,
                        hlsl_source: None,
                        vertex_entry: "vs_main".into(),
                        fragment_entry: "combine".into(),
                        uniforms: Vec::new(),
                        transparent_overlay: false,
                    },
                },
                CanvasEffectResources {
                    preview: Some(
                        CanvasPreviewScene::from_scene(secondary).map_err(anyhow::Error::msg)?,
                    ),
                    ..Default::default()
                },
            )
            .map_err(anyhow::Error::msg)?;
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, viewport)?;
        assert_eq!(image.get_pixel(1, 1).0, [255, 255, 0, 255]);
        assert_eq!(image.get_pixel(6, 1).0, [0, 0, 0, 255]);
        Ok(())
    }

    #[test]
    fn canvas_metal_generates_scratch_stage_mipmaps() -> Result<()> {
        use gpui::{
            CanvasCaptureId, CanvasCaptureSampling, CanvasEffectChain, CanvasEffectId,
            CanvasEffectPass, CanvasEffectResources, CanvasEffectStage, CanvasStageFormat,
        };
        let shader = r#"
            #include <metal_stdlib>
            using namespace metal;
            vertex float4 vs_main(uint index [[vertex_id]]) {
                const float2 positions[] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};
                return float4(positions[index], 0, 1);
            }
            fragment float4 stripes(float4 position [[position]]) {
                return uint(position.x) % 2u == 0u ? float4(254.0 / 255.0, 0, 0, 1) : float4(0, 0, 254.0 / 255.0, 1);
            }
            fragment float4 sample_stage(texture2d<float> stage [[texture(0)]], sampler linearSampler [[sampler(0)]]) {
                return stage.sample(linearSampler, float2(0.125), level(1.0));
            }
        "#;
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        let viewport = size(DevicePixels(8), DevicePixels(4));
        let bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(4.), ScaledPixels(4.)),
        };
        let child = gpui::Quad {
            bounds,
            content_mask: ContentMask { bounds },
            background: gpui::rgb(0x00ff00).into(),
            ..Default::default()
        };
        let id = CanvasCaptureId(83);
        for format in [
            CanvasStageFormat::Rgba8Unorm,
            CanvasStageFormat::Rgba16Float,
        ] {
            let mut scene = Scene::default();
            let start = scene.begin_canvas_capture();
            scene.insert_primitive(child);
            scene
                .end_canvas_capture_with_resource_plan(
                    start,
                    id,
                    bounds,
                    ContentMask { bounds },
                    1.,
                    CanvasEffectChain {
                        sampling: CanvasCaptureSampling::Mipmapped,
                        stages: vec![CanvasEffectStage {
                            size: gpui::size(4, 4),
                            format,
                            shader_label: "Canvas stage mip stripes".into(),
                            metal_source: Some(shader.into()),
                            wgsl_source: None,
                            hlsl_source: None,
                            vertex_entry: "vs_main".into(),
                            fragment_entry: "stripes".into(),
                            uniforms: Vec::new(),
                        }],
                        composite: CanvasEffectPass {
                            id: CanvasEffectId(id.0),
                            capture_id: id,
                            bounds,
                            content_mask: ContentMask { bounds },
                            shader_label: "Canvas stage mip sample".into(),
                            metal_source: Some(shader.into()),
                            wgsl_source: None,
                            hlsl_source: None,
                            vertex_entry: "vs_main".into(),
                            fragment_entry: "sample_stage".into(),
                            uniforms: Vec::new(),
                            transparent_overlay: false,
                        },
                    },
                    CanvasEffectResources {
                        mipmapped_stage: Some(0),
                        ..Default::default()
                    },
                )
                .map_err(anyhow::Error::msg)?;
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, viewport)?;
            assert_eq!(image.get_pixel(1, 1).0, [127, 0, 127, 255], "{format:?}");
            assert_eq!(image.get_pixel(6, 1).0, [0, 0, 0, 255]);
            let bytes = format.bytes_per_pixel();
            assert_eq!(
                renderer.canvas_diagnostics().capture_alloc_bytes,
                172 + (16 + 4 + 1) * bytes
            );
            assert_eq!(renderer.canvas_diagnostics().readback_count, 0);
        }
        Ok(())
    }

    #[test]
    fn canvas_preserves_translucent_content_through_composition_and_shader_failure() -> Result<()> {
        const COPY_MSL: &str = r#"
            #include <metal_stdlib>
            using namespace metal;
            vertex float4 vs_main(uint id [[vertex_id]]) {
                const float2 positions[3] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};
                return float4(positions[id], 0, 1);
            }
            fragment float4 fs_main(float4 position [[position]], texture2d<float> child [[texture(0)]]) {
                return child.read(uint2(position.xy));
            }
        "#;
        let instance_buffer_pool = Arc::new(Mutex::new(InstanceBufferPool::default()));
        let mut renderer = MetalRenderer::new_headless(instance_buffer_pool)?;
        renderer.update_transparency(true);
        let viewport = size(DevicePixels(64), DevicePixels(64));
        let bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(64.0), ScaledPixels(64.0)),
        };
        let translucent_quad = gpui::Quad {
            bounds,
            content_mask: ContentMask { bounds },
            background: gpui::red().opacity(0.5).into(),
            ..Default::default()
        };
        let mut baseline = Scene::default();
        baseline.insert_primitive(translucent_quad);
        baseline.finish();
        let expected = *renderer
            .render_scene_to_image(&baseline, viewport)?
            .get_pixel(32, 32);

        assert_eq!(expected.0, [128, 0, 0, 128]);
        for (source, transparent_overlay, errors) in [
            (COPY_MSL, false, 0),
            ("not valid metal syntax {{{", false, 1),
            ("not valid metal syntax {{{", true, 1),
        ] {
            let mut scene = Scene::default();
            let start_op = scene.begin_canvas_capture();
            scene.insert_primitive(translucent_quad);
            scene
                .end_canvas_capture(
                    start_op,
                    gpui::CanvasCaptureId(2),
                    bounds,
                    ContentMask { bounds },
                    1.0,
                    CanvasEffectPass {
                        id: gpui::CanvasEffectId(2),
                        capture_id: gpui::CanvasCaptureId(2),
                        bounds,
                        content_mask: ContentMask { bounds },
                        shader_label: "test-copy-translucent-subtree".into(),
                        metal_source: Some(source.into()),
                        wgsl_source: None,
                        hlsl_source: None,
                        vertex_entry: "vs_main".into(),
                        fragment_entry: "fs_main".into(),
                        uniforms: vec![0u8; 64],
                        transparent_overlay,
                    },
                )
                .expect("register capture");
            scene.finish();

            let image = renderer.render_scene_to_image(&scene, viewport)?;
            assert_eq!(renderer.canvas_diagnostics().errors.len(), errors);
            assert_eq!(
                *image.get_pixel(32, 32),
                expected,
                "overlay={transparent_overlay}"
            );
        }
        Ok(())
    }
}
