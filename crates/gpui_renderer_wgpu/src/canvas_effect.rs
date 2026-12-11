use super::WgpuRendererCore;
use anyhow::Result;
use gpui::{
    CanvasCapabilities, CanvasCaptureId, CanvasCaptureRange, CanvasCaptureSampling,
    CanvasEffectStage, CanvasHistoryPair, CanvasMeshDraw, CanvasReadbackSubmission,
    CanvasStageFormat, CanvasStageReadback, DevicePixels, Scene, SharedString, Size,
};
use gpui_util::collections::FxHashMap;
use std::sync::Arc;
use wgpu::util::DeviceExt as _;

const MAX_PIPELINES: usize = 64;

type PipelineKey = (
    SharedString,
    SharedString,
    SharedString,
    wgpu::TextureFormat,
    bool,
    bool,
    bool,
);

struct CanvasShader<'a> {
    label: &'a SharedString,
    source: &'a SharedString,
    vertex: &'a SharedString,
    fragment: &'a SharedString,
}

fn stage_format(stage: &CanvasEffectStage) -> wgpu::TextureFormat {
    match stage.format {
        CanvasStageFormat::Rgba8Unorm => wgpu::TextureFormat::Rgba8Unorm,
        CanvasStageFormat::Rgba16Float => wgpu::TextureFormat::Rgba16Float,
    }
}

fn stage_target_matches(
    target: &CaptureTexture,
    stage: &CanvasEffectStage,
    sampling: CanvasCaptureSampling,
) -> bool {
    target.texture.width() == stage.size.width
        && target.texture.height() == stage.size.height
        && target.texture.format() == stage_format(stage)
        && target.texture.mip_level_count()
            == sampling.mip_levels(stage.size.width, stage.size.height)
}

fn make_stage_target(
    device: &wgpu::Device,
    stage: &CanvasEffectStage,
    sampling: CanvasCaptureSampling,
) -> CaptureTexture {
    CaptureTexture::new(
        device,
        "Canvas stage output",
        stage.size.width,
        stage.size.height,
        stage_format(stage),
        sampling.mip_levels(stage.size.width, stage.size.height),
    )
}

pub(super) struct CanvasEffects {
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    layout_with_buffer: Option<wgpu::BindGroupLayout>,
    pipelines: FxHashMap<PipelineKey, Option<wgpu::RenderPipeline>>,
    target: Option<CaptureTexture>,
    preview: Option<CaptureTexture>,
    stages: Vec<CaptureTexture>,
    histories: FxHashMap<CanvasCaptureId, CanvasHistoryPair<CaptureTexture>>,
    mip_pipelines: FxHashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
}

#[derive(Clone)]
struct CaptureTexture {
    texture: wgpu::Texture,
    levels: Vec<wgpu::TextureView>,
    sample_view: wgpu::TextureView,
}

impl CaptureTexture {
    fn new(
        device: &wgpu::Device,
        label: &str,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        mip_levels: u32,
    ) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        Self {
            levels: (0..mip_levels)
                .map(|level| {
                    texture.create_view(&wgpu::TextureViewDescriptor {
                        base_mip_level: level,
                        mip_level_count: Some(1),
                        ..Default::default()
                    })
                })
                .collect(),
            sample_view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
            texture,
        }
    }
}

fn canvas_bind_group_layout(device: &wgpu::Device, with_buffer: bool) -> wgpu::BindGroupLayout {
    let visibility = wgpu::ShaderStages::VERTEX_FRAGMENT;
    let entries = [
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 3,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 4,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 6,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 7,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 5,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
    ];
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Canvas effect inputs"),
        entries: &entries[..if with_buffer {
            entries.len()
        } else {
            entries.len() - 1
        }],
    })
}

impl CanvasEffects {
    fn new(device: &wgpu::Device) -> Self {
        let layout = canvas_bind_group_layout(device, false);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Canvas linear sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        Self {
            layout,
            sampler,
            layout_with_buffer: None,
            pipelines: FxHashMap::default(),
            target: None,
            preview: None,
            stages: Vec::new(),
            histories: FxHashMap::default(),
            mip_pipelines: FxHashMap::default(),
        }
    }

    pub(super) fn release_target(&mut self) {
        self.release_scratch();
        self.histories.clear();
    }

    fn release_scratch(&mut self) {
        self.target = None;
        self.preview = None;
        self.stages.clear();
    }

    fn pipeline(
        &mut self,
        device: &wgpu::Device,
        shader: CanvasShader<'_>,
        format: wgpu::TextureFormat,
        blend: bool,
        with_buffer: bool,
        depth: bool,
    ) -> Option<wgpu::RenderPipeline> {
        let key = (
            shader.source.clone(),
            shader.vertex.clone(),
            shader.fragment.clone(),
            format,
            blend,
            with_buffer,
            depth,
        );
        if let Some(pipeline) = self.pipelines.get(&key) {
            return pipeline.clone();
        }
        if self.pipelines.len() >= MAX_PIPELINES {
            self.pipelines.clear();
        }
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(shader.label),
            source: wgpu::ShaderSource::Wgsl(key.0.as_ref().into()),
        });
        let inputs = if with_buffer {
            self.layout_with_buffer
                .get_or_insert_with(|| canvas_bind_group_layout(device, true))
        } else {
            &self.layout
        };
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Canvas effect pipeline layout"),
            bind_group_layouts: &[Some(inputs)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(shader.label),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some(shader.vertex),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(shader.fragment),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: blend.then_some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: depth.then_some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let pipeline = match gpui::block_on(validation.pop()) {
            Some(error) => {
                log::warn!("Canvas WGSL pipeline {} failed: {error}", shader.label);
                None
            }
            None => Some(pipeline),
        };
        self.pipelines.insert(key, pipeline.clone());
        pipeline
    }

    fn stage_targets(
        &mut self,
        device: &wgpu::Device,
        stages: &[(&CanvasEffectStage, CanvasCaptureSampling)],
    ) -> Vec<CaptureTexture> {
        if self.stages.len() != stages.len()
            || self
                .stages
                .iter()
                .zip(stages)
                .any(|(target, (stage, sampling))| !stage_target_matches(target, stage, *sampling))
        {
            self.stages.clear();
            self.stages = stages
                .iter()
                .map(|(stage, sampling)| make_stage_target(device, stage, *sampling))
                .collect();
        }
        self.stages.clone()
    }

    fn prepare_histories(
        &mut self,
        device: &wgpu::Device,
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
                .ok_or_else(|| anyhow::anyhow!("missing WGPU Canvas history stage"))?;
            if let Some(pair) = self.histories.get_mut(&capture.id)
                && pair.accepts(history)
                && stage_target_matches(&pair.current, stage, CanvasCaptureSampling::Base)
            {
                pair.select_step(history.step);
                continue;
            }
            self.histories.remove(&capture.id);
            // WGPU initializes newly bound textures to zero before their first shader read.
            self.histories.insert(
                capture.id,
                CanvasHistoryPair::new(
                    history,
                    make_stage_target(device, stage, CanvasCaptureSampling::Base),
                    make_stage_target(device, stage, CanvasCaptureSampling::Base),
                ),
            );
        }
        Ok(())
    }

    fn capture_texture(
        target: &mut Option<CaptureTexture>,
        device: &wgpu::Device,
        label: &str,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        mip_levels: u32,
    ) -> CaptureTexture {
        if let Some(capture) = target.as_ref()
            && capture.texture.width() == width
            && capture.texture.height() == height
            && capture.texture.format() == format
            && capture.texture.mip_level_count() == mip_levels
        {
            return capture.clone();
        }
        let capture = CaptureTexture::new(device, label, width, height, format, mip_levels);
        *target = Some(capture.clone());
        capture
    }

    fn mip_pipeline(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> wgpu::RenderPipeline {
        self.mip_pipelines
            .entry(format)
            .or_insert_with(|| {
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("Canvas mipmap shader"),
                    source: wgpu::ShaderSource::Wgsl(MIP_SHADER.into()),
                });
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("Canvas mipmap pipeline"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs_main"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    multiview_mask: None,
                    cache: None,
                })
            })
            .clone()
    }
}

const MIP_SHADER: &str = r#"
    @group(0) @binding(0) var previous: texture_2d<f32>;
    @group(0) @binding(1) var linear_sampler: sampler;
    struct VertexOut {
        @builtin(position) position: vec4f,
        @location(0) uv: vec2f,
    }
    @vertex fn vs_main(@builtin(vertex_index) index: u32) -> VertexOut {
        let positions = array(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
        let p = positions[index];
        return VertexOut(vec4f(p, 0, 1), vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5));
    }
    @fragment fn fs_main(in: VertexOut) -> @location(0) vec4f {
        return textureSampleLevel(previous, linear_sampler, in.uv, 0.0);
    }
"#;

fn encode_mipmaps(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::RenderPipeline,
    sampler: &wgpu::Sampler,
    capture: &CaptureTexture,
) {
    let layout = pipeline.get_bind_group_layout(0);
    for levels in capture.levels.windows(2) {
        let binding = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Canvas mipmap inputs"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&levels[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        let mut render = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Canvas mipmap level"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &levels[1],
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        render.set_pipeline(pipeline);
        render.set_bind_group(0, &binding, &[]);
        render.draw(0..3, 0..1);
    }
}

struct CanvasWgpuReadback {
    request: CanvasReadbackSubmission,
    buffer: wgpu::Buffer,
    size: gpui::Size<u32>,
    pitch: usize,
}

struct CanvasWgpuPoll {
    readback: CanvasWgpuReadback,
    device: std::sync::Arc<wgpu::Device>,
    submission: wgpu::SubmissionIndex,
}

impl CanvasWgpuReadback {
    fn encode(
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        source: &CaptureTexture,
        size: gpui::Size<u32>,
        request: &CanvasStageReadback,
    ) -> Option<Self> {
        let request = request.begin()?;
        let pitch = CanvasStageReadback::row_pitch(size)?;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Canvas stage readback"),
            size: (pitch * size.height as usize) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &source.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(pitch as u32),
                    rows_per_image: Some(size.height),
                },
            },
            wgpu::Extent3d {
                width: size.width,
                height: size.height,
                depth_or_array_layers: 1,
            },
        );
        Some(Self {
            request,
            buffer,
            size,
            pitch,
        })
    }

    fn submit(self, device: std::sync::Arc<wgpu::Device>, submission: wgpu::SubmissionIndex) {
        use std::sync::{OnceLock, mpsc};
        static POLLER: OnceLock<Option<mpsc::SyncSender<CanvasWgpuPoll>>> = OnceLock::new();
        let sender = POLLER.get_or_init(|| {
            let (sender, receiver) = mpsc::sync_channel::<CanvasWgpuPoll>(16);
            std::thread::Builder::new()
                .name("gpui-canvas-readback".into())
                .spawn(move || {
                    for poll in receiver {
                        poll.finish();
                    }
                })
                .ok()?;
            Some(sender)
        });
        if let Some(sender) = sender {
            let _ = sender.try_send(CanvasWgpuPoll {
                readback: self,
                device,
                submission,
            });
        }
    }
}

impl CanvasWgpuPoll {
    fn finish(self) {
        use std::{sync::mpsc, time::Duration};
        let CanvasWgpuReadback {
            request,
            buffer,
            size,
            pitch,
        } = self.readback;
        let (sender, receiver) = mpsc::channel();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        let completed = self.device.poll(wgpu::PollType::Wait {
            submission_index: Some(self.submission),
            timeout: Some(Duration::from_secs(5)),
        });
        let result = match (completed, receiver.recv_timeout(Duration::from_millis(100))) {
            (Ok(_), Ok(Ok(()))) => match buffer.slice(..).get_mapped_range() {
                Ok(mapped) => CanvasStageReadback::unpack(size, pitch, &mapped),
                Err(error) => Err(error.to_string()),
            },
            (Err(error), _) => Err(error.to_string()),
            (_, Ok(Err(error))) => Err(error.to_string()),
            _ => Err("WGPU Canvas readback mapping timed out".into()),
        };
        request.complete(result);
    }
}

struct CanvasEncoder<'a> {
    device: &'a wgpu::Device,
    layout: &'a wgpu::BindGroupLayout,
    sampler: &'a wgpu::Sampler,
    capture: &'a wgpu::TextureView,
    history: Option<&'a wgpu::TextureView>,
    inputs: [Option<&'a wgpu::TextureView>; 2],
    shader_buffer: Option<&'a wgpu::Buffer>,
}

impl CanvasEncoder<'_> {
    #[allow(clippy::too_many_arguments)]
    fn draw(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        input: &wgpu::TextureView,
        pipeline: &wgpu::RenderPipeline,
        uniforms: &[u8],
        scissor: Option<[u32; 4]>,
        mesh: Option<CanvasMeshDraw>,
        depth: Option<&wgpu::TextureView>,
    ) {
        let mut packed = uniforms.to_vec();
        packed.resize(packed.len().max(64).next_multiple_of(16), 0);
        let buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Canvas effect uniforms"),
                contents: &packed,
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let entries = [
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(input),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(self.sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(self.capture),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(self.history.unwrap_or(self.capture)),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(
                    self.inputs[0].unwrap_or(self.capture),
                ),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(
                    self.inputs[1].unwrap_or(self.capture),
                ),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: self.shader_buffer.unwrap_or(&buffer).as_entire_binding(),
            },
        ];
        let bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Canvas effect inputs"),
            layout: self.layout,
            entries: &entries[..if self.shader_buffer.is_some() {
                entries.len()
            } else {
                entries.len() - 1
            }],
        });

        let mut render = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Canvas effect pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: if scissor.is_some() {
                        wgpu::LoadOp::Load
                    } else {
                        wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                    },
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: depth.map(|view| wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        render.set_pipeline(pipeline);
        render.set_bind_group(0, &bindings, &[]);
        if let Some([x, y, width, height]) = scissor {
            render.set_scissor_rect(x, y, width, height);
        }
        let (vertices, instances) = mesh.map_or((3, 1), |mesh| (mesh.vertices, mesh.instances));
        render.draw(0..vertices, 0..instances);
    }
}

impl WgpuRendererCore {
    pub(super) fn record_canvas_frame(
        &mut self,
        scene: &Scene,
        frame_view: &wgpu::TextureView,
        size: Size<DevicePixels>,
        clear_color: wgpu::Color,
    ) -> Result<bool> {
        let (width, height) = (size.width.0 as u32, size.height.0 as u32);
        let limits = CanvasCapabilities::wgpu_default();
        let format = self.target_format;
        let sampling = if scene
            .canvas_captures()
            .iter()
            .any(|capture| capture.sampling == CanvasCaptureSampling::Mipmapped)
        {
            CanvasCaptureSampling::Mipmapped
        } else {
            CanvasCaptureSampling::Base
        };
        let mip_levels = sampling.mip_levels(width, height);
        let target_bytes = format
            .block_copy_size(None)
            .and_then(|bytes_per_pixel| sampling.texture_bytes(width, height, bytes_per_pixel));
        let ranges = scene.canvas_captures();
        let stages: Vec<_> = ranges
            .iter()
            .flat_map(CanvasCaptureRange::scratch_stages_with_sampling)
            .collect();
        let has_preview = ranges.iter().any(|capture| capture.preview.is_some());
        let total_bytes = target_bytes.and_then(|target_bytes| {
            let target_bytes = target_bytes.checked_mul(if has_preview { 2 } else { 1 })?;
            ranges.iter().try_fold(target_bytes, |total, capture| {
                total.checked_add(capture.additional_gpu_bytes()?)
            })
        });
        if width > limits.max_capture_dimension
            || height > limits.max_capture_dimension
            || !total_bytes.is_some_and(|bytes| bytes <= limits.max_capture_bytes)
        {
            if let Some(effects) = &mut self.canvas_effects {
                effects.release_target();
            }
            return Ok(false);
        }
        let device = Arc::clone(&self.resources.device);
        let queue = Arc::clone(&self.resources.queue);
        let effects = self
            .canvas_effects
            .get_or_insert_with(|| CanvasEffects::new(&device));
        let data_limit = device.limits().max_storage_buffer_binding_size as usize;
        let pipelines: Vec<_> = scene
            .canvas_captures()
            .iter()
            .map(|capture| {
                let with_buffer = capture.shader_buffer.is_some();
                if capture
                    .shader_buffer
                    .as_ref()
                    .is_some_and(|data| data.bytes().len() > data_limit)
                {
                    return None;
                }
                let pass = &capture.effect_pass;
                let composite = effects.pipeline(
                    &device,
                    CanvasShader {
                        label: &pass.shader_label,
                        source: pass.wgsl_source.as_ref()?,
                        vertex: &pass.vertex_entry,
                        fragment: &pass.fragment_entry,
                    },
                    format,
                    true,
                    with_buffer,
                    false,
                )?;
                let intermediate = capture
                    .stages
                    .iter()
                    .enumerate()
                    .map(|(index, stage)| {
                        let mesh = capture.mesh_for_stage(index);
                        effects.pipeline(
                            &device,
                            CanvasShader {
                                label: &stage.shader_label,
                                source: stage.wgsl_source.as_ref()?,
                                vertex: &stage.vertex_entry,
                                fragment: &stage.fragment_entry,
                            },
                            stage_format(stage),
                            mesh.is_some_and(|mesh| mesh.blend),
                            with_buffer,
                            mesh.is_some_and(|mesh| mesh.depth),
                        )
                    })
                    .collect::<Option<Vec<_>>>()?;
                Some((composite, intermediate))
            })
            .collect();
        effects.prepare_histories(&device, ranges)?;
        if pipelines.iter().all(Option::is_none) {
            effects.release_scratch();
            return Ok(false);
        }
        let stage_targets = effects.stage_targets(&device, &stages);
        let mut stage_mip_pipelines = FxHashMap::default();
        for target in &stage_targets {
            if target.levels.len() > 1 {
                let format = target.texture.format();
                stage_mip_pipelines
                    .entry(format)
                    .or_insert_with(|| effects.mip_pipeline(&device, format));
            }
        }
        let captures = CanvasEffects::capture_texture(
            &mut effects.target,
            &device,
            "Canvas subtree target",
            width,
            height,
            format,
            mip_levels,
        );
        let preview_target = if has_preview {
            Some(CanvasEffects::capture_texture(
                &mut effects.preview,
                &device,
                "Canvas preview target",
                width,
                height,
                format,
                mip_levels,
            ))
        } else {
            effects.preview = None;
            None
        };
        let base_view = &captures.levels[0];
        let mip_pipeline = (mip_levels > 1).then(|| effects.mip_pipeline(&device, format));
        let layout = effects.layout.clone();
        let sampler = effects.sampler.clone();
        let layout_with_buffer = effects.layout_with_buffer.clone();
        let mut cursor = 0;
        let mut load = wgpu::LoadOp::Clear(clear_color);

        // Submit in paint order on the renderer's queue. Each subscene's uploads
        // precede its submission, so the shared instance buffers can be reused.
        let mut stage_offset = 0;
        for (capture, pipelines) in scene.canvas_captures().iter().zip(pipelines) {
            let scratch_count = capture.stages.len() - usize::from(capture.history.is_some());
            let mut targets = stage_targets[stage_offset..stage_offset + scratch_count].iter();
            stage_offset += scratch_count;
            let Some((composite, intermediate)) = pipelines else {
                if let Some(request) = &capture.readback {
                    request.fail_pending("WGPU Canvas stage pipeline failed");
                }
                continue;
            };
            let clip = capture.bounds.intersect(&capture.content_mask.bounds);
            let x = clip.origin.x.0.floor().clamp(0., width as f32) as u32;
            let y = clip.origin.y.0.floor().clamp(0., height as f32) as u32;
            let right = (clip.origin.x.0 + clip.size.width.0)
                .ceil()
                .clamp(0., width as f32) as u32;
            let bottom = (clip.origin.y.0 + clip.size.height.0)
                .ceil()
                .clamp(0., height as f32) as u32;
            if right <= x || bottom <= y {
                if let Some(request) = &capture.readback {
                    request.fail_pending("Canvas readback capture is clipped out");
                }
                continue;
            }

            let start = capture.operation_range.start;
            let end = capture.operation_range.end;
            let base_end = if capture.effect_pass.transparent_overlay {
                end
            } else {
                start
            };
            self.record_frame(
                &scene.build_subscene(cursor..base_end),
                frame_view,
                size,
                load,
                None,
            )?;
            self.record_frame(
                &scene.build_subscene(start..end),
                base_view,
                size,
                wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                None,
            )?;

            let preview = if let (Some(scene), Some(target)) = (&capture.preview, &preview_target) {
                self.record_frame(
                    scene.scene(),
                    &target.levels[0],
                    size,
                    wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    None,
                )?;
                Some(target)
            } else {
                None
            };

            let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Canvas effect encoder"),
            });
            let sampled = if capture.sampling == CanvasCaptureSampling::Mipmapped
                && let Some(mip_pipeline) = &mip_pipeline
            {
                encode_mipmaps(&device, &mut encoder, mip_pipeline, &sampler, &captures);
                &captures.sample_view
            } else {
                base_view
            };
            let preview_view = preview.map(|preview| {
                if capture.sampling == CanvasCaptureSampling::Mipmapped
                    && let Some(pipeline) = &mip_pipeline
                {
                    encode_mipmaps(&device, &mut encoder, pipeline, &sampler, preview);
                    &preview.sample_view
                } else {
                    &preview.levels[0]
                }
            });
            let history = self
                .canvas_effects
                .as_ref()
                .and_then(|effects| effects.histories.get(&capture.id));
            let shader_buffer = capture.shader_buffer.as_ref().map(|data| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Canvas shader data"),
                    contents: data.bytes(),
                    usage: wgpu::BufferUsages::STORAGE,
                })
            });
            let mut draw = CanvasEncoder {
                device: &device,
                layout: if shader_buffer.is_some() {
                    layout_with_buffer
                        .as_ref()
                        .expect("Canvas storage pipeline has an input layout")
                } else {
                    &layout
                },
                sampler: &sampler,
                capture: sampled,
                history: history.map(|pair| &pair.previous.levels[0]),
                inputs: [None; 2],
                shader_buffer: shader_buffer.as_ref(),
            };
            let mut readback = None;
            let mut source = sampled;
            let mut outputs = Vec::with_capacity(capture.stages.len());
            for (index, (stage, pipeline)) in capture.stages.iter().zip(&intermediate).enumerate() {
                let target = if capture.is_history_stage(index) {
                    history
                        .map(|pair| &pair.current)
                        .ok_or_else(|| anyhow::anyhow!("missing WGPU Canvas history output"))?
                } else {
                    targets
                        .next()
                        .ok_or_else(|| anyhow::anyhow!("missing WGPU Canvas scratch output"))?
                };
                let mesh = capture.mesh_for_stage(index);
                let depth = mesh.filter(|mesh| mesh.depth).map(|_| {
                    let texture = device.create_texture(&wgpu::TextureDescriptor {
                        label: Some("Canvas mesh depth"),
                        size: wgpu::Extent3d {
                            width: stage.size.width,
                            height: stage.size.height,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Depth32Float,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                        view_formats: &[],
                        texture_binding_view_dimension: None,
                    });
                    texture.create_view(&wgpu::TextureViewDescriptor::default())
                });
                draw.inputs = capture
                    .inputs_for_pass(index)
                    .map(|stage| stage.and_then(|index| outputs.get(index).copied()));
                draw.inputs[1] = draw.inputs[1].or(preview_view);
                draw.draw(
                    &mut encoder,
                    &target.levels[0],
                    source,
                    pipeline,
                    &stage.uniforms,
                    None,
                    mesh,
                    depth.as_ref(),
                );
                if target.levels.len() > 1 {
                    let mip_pipeline = &stage_mip_pipelines[&target.texture.format()];
                    encode_mipmaps(&device, &mut encoder, mip_pipeline, &sampler, target);
                }
                if let Some(request) = capture.readback.as_ref().filter(|r| r.stage() == index) {
                    readback = CanvasWgpuReadback::encode(
                        &device,
                        &mut encoder,
                        target,
                        stage.size,
                        request,
                    );
                }
                source = &target.sample_view;
                outputs.push(source);
            }
            draw.inputs = capture
                .inputs_for_pass(capture.stages.len())
                .map(|stage| stage.and_then(|index| outputs.get(index).copied()));
            draw.inputs[1] = draw.inputs[1].or(preview_view);
            draw.draw(
                &mut encoder,
                frame_view,
                source,
                &composite,
                &capture.effect_pass.uniforms,
                Some([x, y, right - x, bottom - y]),
                None,
                None,
            );
            let commands = encoder.finish();
            if let Some(error) = gpui::block_on(validation.pop()) {
                anyhow::bail!(
                    "Canvas effect {}: {error}",
                    capture.effect_pass.shader_label
                );
            }
            let submission = queue.submit([commands]);
            if let (Some(readback), Some(submission)) = (readback, submission) {
                readback.submit(device.clone(), submission);
            }
            if let Some(pair) = self
                .canvas_effects
                .as_mut()
                .and_then(|effects| effects.histories.get_mut(&capture.id))
            {
                pair.mark_rendered();
            }
            cursor = end;
            load = wgpu::LoadOp::Load;
        }
        self.record_frame(
            &scene.build_subscene(cursor..scene.paint_operation_count()),
            frame_view,
            size,
            load,
            None,
        )?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::super::WgpuHeadlessRenderer;
    use super::*;
    use gpui::{
        Bounds, CanvasCaptureId, CanvasEffectChain, CanvasEffectId, CanvasEffectPass, ContentMask,
        PlatformHeadlessRenderer as _, Quad, ScaledPixels, point, red, rgb, size,
    };

    const SWAP_RED_BLUE: &str = r#"
        @group(0) @binding(1) var content: texture_2d<f32>;
        @group(0) @binding(2) var linear_sampler: sampler;
        struct VertexOut {
            @builtin(position) position: vec4<f32>,
            @location(0) uv: vec2<f32>,
        }
        @vertex fn vs_main(@builtin(vertex_index) index: u32) -> VertexOut {
            let positions = array(vec2<f32>(-1, -1), vec2<f32>(3, -1), vec2<f32>(-1, 3));
            let p = positions[index];
            return VertexOut(vec4<f32>(p, 0, 1), vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5));
        }
        @fragment fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
            return textureSample(content, linear_sampler, in.uv).bgra;
        }
    "#;

    #[test]
    fn canvas_wgpu_draws_instanced_mesh_with_depth_and_blending() -> Result<()> {
        use gpui::{
            CanvasCaptureId, CanvasCaptureSampling, CanvasEffectChain, CanvasEffectId,
            CanvasEffectPass, CanvasEffectResources, CanvasEffectStage, CanvasMeshDraw,
            CanvasStageFormat,
        };

        let shader = r#"
            @group(0) @binding(1) var stage: texture_2d<f32>;
            struct Vertex {
                @builtin(position) position: vec4f,
                @location(0) color: vec4f,
            }
            @vertex fn vs_main(@builtin(vertex_index) id: u32, @builtin(instance_index) inst: u32) -> Vertex {
                let points = array(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
                let position = vec4f(points[id], select(0.75, 0.25, inst == 0u), 1);
                let color = select(vec4f(0, 0, 0.5, 0.5), vec4f(0.5, 0, 0, 0.5), inst == 0u);
                return Vertex(position, color);
            }
            @fragment fn fs_mesh(v: Vertex) -> @location(0) vec4f { return v.color; }
            @fragment fn fs_main(@builtin(position) position: vec4f) -> @location(0) vec4f {
                return textureLoad(stage, vec2i(position.xy), 0);
            }
        "#;
        let mut renderer = WgpuHeadlessRenderer::new()?;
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
                                metal_source: None,
                                wgsl_source: Some(shader.into()),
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
                            metal_source: None,
                            wgsl_source: Some(shader.into()),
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
    fn canvas_wgpu_samples_shader_data_larger_than_uniform_capacity() -> Result<()> {
        use gpui::CanvasShaderBuffer;

        let shader = r#"
            @group(0) @binding(1) var child: texture_2d<f32>;
            @group(0) @binding(5) var<storage, read> data: array<vec4f>;
            @vertex fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
                let vertices = array(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
                return vec4f(vertices[index] * data[0].w, 0, 1);
            }
            @fragment fn fs_main(@builtin(position) position: vec4f) -> @location(0) vec4f {
                return data[511] * textureLoad(child, vec2i(position.xy), 0).r;
            }
        "#;
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let viewport = size(DevicePixels(16), DevicePixels(8));
        let bounds = Bounds::new(
            point(ScaledPixels(0.), ScaledPixels(0.)),
            size(ScaledPixels(8.), ScaledPixels(8.)),
        );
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
            scene.insert_primitive(Quad {
                bounds,
                content_mask: ContentMask { bounds },
                background: red().into(),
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
                            id: CanvasEffectId(id.0),
                            capture_id: id,
                            bounds,
                            content_mask: ContentMask { bounds },
                            shader_label: "Canvas shader data fixture".into(),
                            metal_source: None,
                            wgsl_source: Some(shader.into()),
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
    fn canvas_wgpu_reads_intermediate_rgba_once_in_top_origin_order() -> Result<()> {
        use gpui::{
            CanvasCaptureId, CanvasCaptureSampling, CanvasEffectChain, CanvasEffectId,
            CanvasEffectPass, CanvasEffectResources, CanvasEffectStage, CanvasStageFormat,
        };
        let shader = r#"
            @vertex fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
                let positions = array(vec2f(-1,-1), vec2f(3,-1), vec2f(-1,3));
                return vec4f(positions[index], 0, 1);
            }
            @fragment fn fixture(@builtin(position) pos: vec4f) -> @location(0) vec4f {
                return select(vec4f(0, 0.5, 1, 0.5), vec4f(1, 0, 0, 1), pos.y < 1.0);
            }
        "#;
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let viewport = size(DevicePixels(4), DevicePixels(4));
        let bounds = Bounds::new(
            point(ScaledPixels(0.), ScaledPixels(0.)),
            size(ScaledPixels(4.), ScaledPixels(4.)),
        );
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
                        metal_source: None,
                        wgsl_source: Some(shader.into()),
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
                        metal_source: None,
                        wgsl_source: Some(shader.into()),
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
    fn canvas_wgpu_routes_earlier_outputs_to_later_passes() -> Result<()> {
        use gpui::{
            CanvasCaptureId, CanvasCaptureSampling, CanvasEffectChain, CanvasEffectId,
            CanvasEffectPass, CanvasEffectResources, CanvasEffectStage, CanvasStageFormat,
        };
        let shader = r#"
            @group(0) @binding(1) var previous: texture_2d<f32>;
            @group(0) @binding(3) var original: texture_2d<f32>;
            @group(0) @binding(6) var auxiliary: texture_2d<f32>;
            @group(0) @binding(7) var detail: texture_2d<f32>;
            @vertex fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
                let positions = array(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
                return vec4f(positions[index], 0, 1);
            }
            @fragment fn first() -> @location(0) vec4f {
                return vec4f(textureLoad(auxiliary, vec2i(0), 0).g, 0, 0, 1);
            }
            @fragment fn second() -> @location(0) vec4f { return vec4f(0, 0, 1, 1); }
            @fragment fn composite() -> @location(0) vec4f {
                return vec4f(textureLoad(auxiliary, vec2i(0), 0).r,
                             textureLoad(original, vec2i(0), 0).g,
                             textureLoad(previous, vec2i(0), 0).b, 1);
            }
            @fragment fn third() -> @location(0) vec4f {
                return vec4f(0, textureLoad(auxiliary, vec2i(0), 0).r *
                                textureLoad(detail, vec2i(0), 0).b, 0, 1);
            }
            @fragment fn composite_graph() -> @location(0) vec4f {
                return vec4f(textureLoad(detail, vec2i(0), 0).r * textureLoad(original, vec2i(0), 0).g,
                             textureLoad(previous, vec2i(0), 0).g,
                             textureLoad(auxiliary, vec2i(0), 0).b, 1);
            }
        "#;
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let viewport = size(DevicePixels(8), DevicePixels(4));
        let bounds = Bounds::new(
            point(ScaledPixels(0.), ScaledPixels(0.)),
            size(ScaledPixels(4.), ScaledPixels(4.)),
        );
        let child = Quad {
            bounds,
            content_mask: ContentMask { bounds },
            background: rgb(0x00ff00).into(),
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
                    metal_source: None,
                    wgsl_source: Some(shader.into()),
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
                            metal_source: None,
                            wgsl_source: Some(shader.into()),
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
    fn canvas_wgpu_samples_an_independent_preview_without_replaying_it() -> Result<()> {
        use gpui::{
            CanvasCaptureId, CanvasCaptureSampling, CanvasEffectChain, CanvasEffectId,
            CanvasEffectPass, CanvasEffectResources, CanvasPreviewScene, Quad,
        };
        let source = r#"
            @group(0) @binding(1) var primary: texture_2d<f32>;
            @group(0) @binding(2) var linear: sampler;
            @group(0) @binding(7) var preview: texture_2d<f32>;
            @vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                let points = array(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
                return vec4f(points[i], 0.0, 1.0);
            }
            @fragment fn combine(@builtin(position) pos: vec4f) -> @location(0) vec4f {
                let uv = pos.xy / 8.0;
                return vec4f(textureSampleLevel(primary, linear, uv, 0.0).r,
                             textureSampleLevel(preview, linear, uv, 1.0).g, 0.0, 1.0);
            }
            "#;
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let viewport = size(DevicePixels(8), DevicePixels(8));
        let bounds = Bounds::new(
            gpui::Point::default(),
            size(ScaledPixels(4.), ScaledPixels(4.)),
        );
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
                bounds: Bounds::new(
                    gpui::Point::default(),
                    size(ScaledPixels(8.), ScaledPixels(8.)),
                ),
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
                        metal_source: None,
                        wgsl_source: Some(source.into()),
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
    fn canvas_wgpu_generates_scratch_stage_mipmaps() -> Result<()> {
        use gpui::{
            CanvasCaptureId, CanvasCaptureSampling, CanvasEffectChain, CanvasEffectId,
            CanvasEffectPass, CanvasEffectResources, CanvasEffectStage, CanvasStageFormat,
        };
        let shader = r#"
            @group(0) @binding(1) var stage: texture_2d<f32>;
            @group(0) @binding(2) var linearSampler: sampler;
            @vertex fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
                let positions = array(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
                return vec4f(positions[index], 0, 1);
            }
            @fragment fn stripes(@builtin(position) position: vec4f) -> @location(0) vec4f {
                return select(vec4f(0, 0, 254.0 / 255.0, 1), vec4f(254.0 / 255.0, 0, 0, 1), u32(position.x) % 2u == 0u);
            }
            @fragment fn sample_stage() -> @location(0) vec4f {
                return textureSampleLevel(stage, linearSampler, vec2f(0.125), 1.0);
            }
        "#;
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let viewport = size(DevicePixels(8), DevicePixels(4));
        let bounds = Bounds::new(
            point(ScaledPixels(0.), ScaledPixels(0.)),
            size(ScaledPixels(4.), ScaledPixels(4.)),
        );
        let child = Quad {
            bounds,
            content_mask: ContentMask { bounds },
            background: rgb(0x00ff00).into(),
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
                            metal_source: None,
                            wgsl_source: Some(shader.into()),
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
                            metal_source: None,
                            wgsl_source: Some(shader.into()),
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
        }
        Ok(())
    }

    #[test]
    fn canvas_wgpu_samples_an_ordered_filter_chain_and_original_capture() -> Result<()> {
        let shader = r#"
            @group(0) @binding(1) var source: texture_2d<f32>;
            @group(0) @binding(3) var child: texture_2d<f32>;
            @vertex fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
                let triangle = array(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
                return vec4f(triangle[index], 0, 1);
            }
            @fragment fn first() -> @location(0) vec4f {
                let base = textureLoad(source, vec2i(0), 0);
                return vec4f(base.r * 1.5, 0, 0, base.a * 0.5);
            }
            @fragment fn second() -> @location(0) vec4f {
                let filtered = textureLoad(source, vec2i(0), 0);
                let original = textureLoad(child, vec2i(0), 0);
                return vec4f(0, filtered.r * 0.5, original.r, 0.5);
            }
            @fragment fn composite() -> @location(0) vec4f {
                let filtered = textureLoad(source, vec2i(0), 0);
                return vec4f(filtered.g, 0, filtered.b, 1);
            }
        "#;
        let filter = |dimension, format, entry: &'static str| CanvasEffectStage {
            size: size(dimension, dimension),
            format,
            shader_label: entry.into(),
            metal_source: None,
            wgsl_source: Some(shader.into()),
            hlsl_source: None,
            vertex_entry: "vs_main".into(),
            fragment_entry: entry.into(),
            uniforms: Vec::new(),
        };
        let bounds = Bounds::new(
            point(ScaledPixels(0.), ScaledPixels(0.)),
            size(ScaledPixels(8.), ScaledPixels(8.)),
        );
        let viewport = size(DevicePixels(16), DevicePixels(8));
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let id = CanvasCaptureId(1);
        for (second, expected) in [
            ("second", [191, 0, 255, 255]),
            ("missing", [255, 0, 0, 255]),
        ] {
            let mut scene = Scene::default();
            let start = scene.begin_canvas_capture();
            scene.insert_primitive(Quad {
                bounds,
                content_mask: ContentMask { bounds },
                background: red().into(),
                ..Default::default()
            });
            scene
                .end_canvas_capture_with_chain(
                    start,
                    id,
                    bounds,
                    ContentMask { bounds },
                    1.,
                    CanvasEffectChain {
                        sampling: CanvasCaptureSampling::Base,
                        stages: vec![
                            filter(4, CanvasStageFormat::Rgba16Float, "first"),
                            filter(2, CanvasStageFormat::Rgba8Unorm, second),
                        ],
                        composite: CanvasEffectPass {
                            id: CanvasEffectId(id.0),
                            capture_id: id,
                            bounds,
                            content_mask: ContentMask { bounds },
                            shader_label: "Canvas WGPU chain".into(),
                            metal_source: None,
                            wgsl_source: Some(shader.into()),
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
            let image = renderer.render_scene_to_image(&scene, viewport)?;
            assert_eq!(image.get_pixel(4, 4).0, expected);
            assert_eq!(image.get_pixel(10, 4).0, [0, 0, 0, 255]);
        }
        Ok(())
    }

    #[test]
    fn canvas_wgpu_history_advances_once_per_step_and_resets_on_absence() -> Result<()> {
        let shader = r#"
            @group(0) @binding(1) var filtered: texture_2d<f32>;
            @group(0) @binding(4) var history: texture_2d<f32>;
            @vertex fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
                let triangle = array(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
                return vec4f(triangle[index], 0, 1);
            }
            @fragment fn accumulate() -> @location(0) vec4f {
                return vec4f(textureLoad(history, vec2i(0), 0).r + 0.25, 0, 0, 1);
            }
            @fragment fn composite() -> @location(0) vec4f {
                return textureLoad(filtered, vec2i(0), 0);
            }
        "#;
        let bounds = Bounds {
            origin: point(ScaledPixels(0.), ScaledPixels(0.)),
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
                            metal_source: None,
                            wgsl_source: Some(shader.into()),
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
                            metal_source: None,
                            wgsl_source: Some(shader.into()),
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

        let mut renderer = WgpuHeadlessRenderer::new()?;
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
        }
        let fallback =
            renderer.render_scene_to_image(&scene(2, 1, 2, "missing".into()), viewport)?;
        assert_eq!(fallback.get_pixel(4, 4).0, [0, 128, 0, 255]);
        let after_failure =
            renderer.render_scene_to_image(&scene(2, 2, 2, "accumulate".into()), viewport)?;
        assert_eq!(after_failure.get_pixel(4, 4).0, [128, 0, 0, 255]);

        renderer.render_scene_to_image(&Scene::default(), viewport)?;
        let remount =
            renderer.render_scene_to_image(&scene(2, 2, 2, "accumulate".into()), viewport)?;
        assert_eq!(remount.get_pixel(4, 4).0, [64, 0, 0, 255]);
        Ok(())
    }

    #[test]
    fn canvas_wgpu_samples_a_generated_capture_level() -> Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let viewport = size(DevicePixels(4), DevicePixels(4));
        let bounds = Bounds::new(
            point(ScaledPixels(0.), ScaledPixels(0.)),
            size(ScaledPixels(4.), ScaledPixels(4.)),
        );
        let mut scene = Scene::default();
        let start = scene.begin_canvas_capture();
        for (x, color) in [(0., rgb(0xfe0000)), (1., rgb(0x0000fe))] {
            scene.insert_primitive(Quad {
                bounds: Bounds::new(
                    point(ScaledPixels(x), ScaledPixels(0.)),
                    size(ScaledPixels(1.), ScaledPixels(4.)),
                ),
                content_mask: ContentMask { bounds },
                background: color.into(),
                ..Default::default()
            });
        }
        let source = SWAP_RED_BLUE.replace(
            "textureSample(content, linear_sampler, in.uv).bgra",
            "textureSampleLevel(content, linear_sampler, vec2f(0.25), 1.0)",
        );
        scene
            .end_canvas_capture_with_sampling(
                start,
                CanvasCaptureId(1),
                bounds,
                ContentMask { bounds },
                1.,
                CanvasEffectPass {
                    id: CanvasEffectId(1),
                    capture_id: CanvasCaptureId(1),
                    bounds,
                    content_mask: ContentMask { bounds },
                    shader_label: "Canvas WGPU mipmap test".into(),
                    metal_source: None,
                    wgsl_source: Some(source.into()),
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
        Ok(())
    }

    #[test]
    fn canvas_wgpu_composes_a_live_subtree_and_keeps_shader_failure_readable() -> Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let viewport = size(DevicePixels(64), DevicePixels(32));
        let child = Bounds::new(
            point(ScaledPixels(0.), ScaledPixels(0.)),
            size(ScaledPixels(32.), ScaledPixels(32.)),
        );
        let sibling = Bounds::new(point(ScaledPixels(32.), ScaledPixels(0.)), child.size);
        let clip = Bounds::new(child.origin, size(ScaledPixels(24.), child.size.height));
        for (source, opacity, overlay, expected, outside_clip) in [
            (SWAP_RED_BLUE, 1., true, [0, 0, 255, 255], [255, 0, 0, 255]),
            ("invalid WGSL", 1., true, [255, 0, 0, 255], [255, 0, 0, 255]),
            (SWAP_RED_BLUE, 0.5, false, [0, 0, 128, 255], [0, 0, 0, 255]),
        ] {
            let mut scene = Scene::default();
            let start = scene.begin_canvas_capture();
            scene.insert_primitive(Quad {
                bounds: child,
                content_mask: ContentMask { bounds: child },
                background: red().opacity(opacity).into(),
                ..Default::default()
            });
            scene
                .end_canvas_capture(
                    start,
                    CanvasCaptureId(1),
                    child,
                    ContentMask { bounds: clip },
                    1.,
                    CanvasEffectPass {
                        id: CanvasEffectId(1),
                        capture_id: CanvasCaptureId(1),
                        bounds: child,
                        content_mask: ContentMask { bounds: clip },
                        shader_label: "Canvas WGPU test".into(),
                        metal_source: None,
                        wgsl_source: Some(source.into()),
                        hlsl_source: None,
                        vertex_entry: "vs_main".into(),
                        fragment_entry: "fs_main".into(),
                        uniforms: Vec::new(),
                        transparent_overlay: overlay,
                    },
                )
                .unwrap();
            scene.insert_primitive(Quad {
                bounds: sibling,
                content_mask: ContentMask { bounds: sibling },
                background: rgb(0x00ff00).into(),
                ..Default::default()
            });
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, viewport)?;
            assert_eq!(image.get_pixel(16, 16).0, expected);
            assert_eq!(image.get_pixel(28, 16).0, outside_clip);
            assert_eq!(image.get_pixel(48, 16).0, [0, 255, 0, 255]);
        }
        Ok(())
    }
}
