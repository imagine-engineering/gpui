use super::WgpuRendererCore;
use anyhow::Result;
use gpui::{CanvasCapabilities, CanvasEffectPass, DevicePixels, Scene, SharedString, Size};
use gpui_util::collections::FxHashMap;
use std::sync::Arc;
use wgpu::util::DeviceExt as _;

const MAX_PIPELINES: usize = 64;

pub(super) struct CanvasEffects {
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    pipelines: FxHashMap<(SharedString, SharedString, SharedString), Option<wgpu::RenderPipeline>>,
    target: Option<(wgpu::Texture, wgpu::TextureView)>,
}

impl CanvasEffects {
    fn new(device: &wgpu::Device) -> Self {
        let visibility = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Canvas effect inputs"),
            entries: &[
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
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Canvas linear sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            layout,
            sampler,
            pipelines: FxHashMap::default(),
            target: None,
        }
    }

    pub(super) fn release_target(&mut self) {
        self.target = None;
    }

    fn pipeline(
        &mut self,
        device: &wgpu::Device,
        pass: &CanvasEffectPass,
        format: wgpu::TextureFormat,
    ) -> Option<wgpu::RenderPipeline> {
        let key = (
            pass.wgsl_source.clone()?,
            pass.vertex_entry.clone(),
            pass.fragment_entry.clone(),
        );
        if let Some(pipeline) = self.pipelines.get(&key) {
            return pipeline.clone();
        }
        if self.pipelines.len() >= MAX_PIPELINES {
            self.pipelines.clear();
        }
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&pass.shader_label),
            source: wgpu::ShaderSource::Wgsl(key.0.as_ref().into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Canvas effect pipeline layout"),
            bind_group_layouts: &[Some(&self.layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(&pass.shader_label),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some(&pass.vertex_entry),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(&pass.fragment_entry),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let pipeline = match gpui::block_on(validation.pop()) {
            Some(error) => {
                log::warn!("Canvas WGSL pipeline {} failed: {error}", pass.shader_label);
                None
            }
            None => Some(pipeline),
        };
        self.pipelines.insert(key, pipeline.clone());
        pipeline
    }

    fn capture_view(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> wgpu::TextureView {
        if let Some((texture, view)) = &self.target
            && texture.width() == width
            && texture.height() == height
        {
            return view.clone();
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Canvas subtree target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.target = Some((texture, view.clone()));
        view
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
        let target_bytes = format
            .block_copy_size(None)
            .map(|bytes_per_pixel| width as usize * height as usize * bytes_per_pixel as usize);
        if width > limits.max_capture_dimension
            || height > limits.max_capture_dimension
            || !target_bytes.is_some_and(|bytes| bytes <= limits.max_capture_bytes)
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
        let pipelines: Vec<_> = scene
            .canvas_captures()
            .iter()
            .map(|capture| effects.pipeline(&device, &capture.effect_pass, format))
            .collect();
        if pipelines.iter().all(Option::is_none) {
            effects.release_target();
            return Ok(false);
        }
        let capture_view = effects.capture_view(&device, width, height, format);
        let layout = effects.layout.clone();
        let sampler = effects.sampler.clone();
        let mut cursor = 0;
        let mut load = wgpu::LoadOp::Clear(clear_color);

        // Submit in paint order on the renderer's queue. Each subscene's uploads
        // precede its submission, so the shared instance buffers can be reused.
        for (capture, pipeline) in scene.canvas_captures().iter().zip(pipelines) {
            let Some(pipeline) = pipeline else { continue };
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
                &capture_view,
                size,
                wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                None,
            )?;

            let mut uniforms = capture.effect_pass.uniforms.clone();
            uniforms.resize(uniforms.len().max(64).next_multiple_of(16), 0);
            let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Canvas effect uniforms"),
                contents: &uniforms,
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let inputs = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Canvas effect inputs"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&capture_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                ],
            });
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Canvas effect encoder"),
            });
            {
                let mut render = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Canvas effect composite"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: frame_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                });
                render.set_pipeline(&pipeline);
                render.set_bind_group(0, &inputs, &[]);
                render.set_scissor_rect(x, y, right - x, bottom - y);
                render.draw(0..3, 0..1);
            }
            let commands = encoder.finish();
            if let Some(error) = gpui::block_on(validation.pop()) {
                anyhow::bail!(
                    "Canvas effect {}: {error}",
                    capture.effect_pass.shader_label
                );
            }
            queue.submit([commands]);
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
        Bounds, CanvasCaptureId, CanvasEffectId, ContentMask, PlatformHeadlessRenderer as _, Quad,
        ScaledPixels, point, red, rgb, size,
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
