use super::{
    DirectXRendererDevices, RENDER_TARGET_FORMAT, create_depth_stencil_state_with_compare,
    create_depth_stencil_texture_and_view, update_buffer,
};
use anyhow::{Context as _, Result, ensure};
use gpui::{
    CanvasCapabilities, CanvasCaptureId, CanvasCaptureRange, CanvasCaptureSampling,
    CanvasEffectPass, CanvasEffectStage, CanvasHistoryPair, CanvasMeshDraw,
    CanvasReadbackSubmission, CanvasStageFormat, CanvasStageReadback, SharedString,
};
use std::{collections::HashMap, ffi::CString, slice};
use windows::{
    Win32::{
        Foundation::RECT,
        Graphics::{
            Direct3D::{
                D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D_SRV_DIMENSION_BUFFER,
                D3D_SRV_DIMENSION_TEXTURE2D, Fxc::D3DCompile, ID3DBlob,
            },
            Direct3D11::{
                D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE,
                D3D11_BLEND_DESC, D3D11_BLEND_INV_SRC_ALPHA, D3D11_BLEND_ONE, D3D11_BLEND_OP_ADD,
                D3D11_BUFFER_DESC, D3D11_BUFFER_SRV, D3D11_BUFFER_SRV_0, D3D11_BUFFER_SRV_1,
                D3D11_CLEAR_DEPTH, D3D11_COLOR_WRITE_ENABLE_ALL, D3D11_COMPARISON_LESS_EQUAL,
                D3D11_CPU_ACCESS_READ, D3D11_CPU_ACCESS_WRITE, D3D11_CULL_NONE,
                D3D11_DEPTH_WRITE_MASK_ALL, D3D11_FILL_SOLID, D3D11_FORMAT_SUPPORT_MIP_AUTOGEN,
                D3D11_MAP_FLAG_DO_NOT_WAIT, D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE,
                D3D11_RASTERIZER_DESC, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED,
                D3D11_RESOURCE_MISC_GENERATE_MIPS, D3D11_SHADER_RESOURCE_VIEW_DESC,
                D3D11_SHADER_RESOURCE_VIEW_DESC_0, D3D11_SUBRESOURCE_DATA, D3D11_TEX2D_SRV,
                D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, D3D11_USAGE_DYNAMIC,
                D3D11_USAGE_IMMUTABLE, D3D11_USAGE_STAGING, D3D11_VIEWPORT, ID3D11BlendState,
                ID3D11Buffer, ID3D11DepthStencilState, ID3D11Device, ID3D11PixelShader,
                ID3D11RasterizerState, ID3D11RenderTargetView, ID3D11SamplerState,
                ID3D11ShaderResourceView, ID3D11Texture2D, ID3D11VertexShader,
            },
            Dxgi::{
                Common::{
                    DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT,
                    DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
                },
                DXGI_ERROR_WAS_STILL_DRAWING,
            },
        },
    },
    core::{Interface as _, PCSTR, s},
};

#[derive(Clone)]
pub(super) struct CanvasTarget {
    format: DXGI_FORMAT,
    dimensions: (u32, u32),
    pub(super) render: ID3D11RenderTargetView,
    sample: ID3D11ShaderResourceView,
    mip_sample: Option<ID3D11ShaderResourceView>,
}

#[derive(Clone)]
struct CanvasPipeline {
    vertex: ID3D11VertexShader,
    fragment: ID3D11PixelShader,
}

struct CanvasDirectXHistory {
    targets: CanvasHistoryPair<CanvasTarget>,
    clear_previous: bool,
}

struct CanvasDirectXReadback {
    submission: CanvasReadbackSubmission,
    staging: ID3D11Texture2D,
    size: gpui::Size<u32>,
}

impl CanvasDirectXReadback {
    fn encode(
        devices: &DirectXRendererDevices,
        target: &CanvasTarget,
        size: gpui::Size<u32>,
        request: &CanvasStageReadback,
    ) -> Result<Option<Self>> {
        let Some(submission) = request.begin() else {
            return Ok(None);
        };
        let desc = D3D11_TEXTURE2D_DESC {
            Width: size.width,
            Height: size.height,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            MiscFlags: 0,
        };
        let mut staging = None;
        unsafe {
            devices
                .device
                .CreateTexture2D(&desc, None, Some(&mut staging))?
        };
        let staging = staging.context("allocating Direct3D Canvas readback")?;
        let source = unsafe { target.render.GetResource()? }.cast::<ID3D11Texture2D>()?;
        let context = &devices.device_context;
        // The render target is no longer needed for writing. Copy mip zero
        // even when the source also has sampled lower mip levels.
        unsafe {
            context.OMSetRenderTargets(None, None);
            context.CopySubresourceRegion(&staging, 0, 0, 0, 0, &source, 0, None);
        }
        Ok(Some(Self {
            submission,
            staging,
            size,
        }))
    }

    fn poll(self, devices: &DirectXRendererDevices) -> Option<Self> {
        let context = &devices.device_context;
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        let map = unsafe {
            context.Map(
                &self.staging,
                0,
                D3D11_MAP_READ,
                D3D11_MAP_FLAG_DO_NOT_WAIT.0 as u32,
                Some(&mut mapped),
            )
        };
        match map {
            Err(error) if error.code() == DXGI_ERROR_WAS_STILL_DRAWING => return Some(self),
            Err(error) => self.submission.complete(Err(error.to_string())),
            Ok(()) => {
                let pitch = mapped.RowPitch as usize;
                let len = pitch * self.size.height as usize;
                // A successful map owns all rows until this subresource is unmapped.
                let bytes = unsafe { slice::from_raw_parts(mapped.pData.cast::<u8>(), len) };
                let result = CanvasStageReadback::unpack(self.size, pitch, bytes);
                unsafe { context.Unmap(&self.staging, 0) };
                self.submission.complete(result);
            }
        }
        None
    }
}

#[derive(Default)]
pub(super) struct CanvasDirectXState {
    target: Option<CanvasTarget>,
    preview: Option<CanvasTarget>,
    stages: Vec<CanvasTarget>,
    histories: HashMap<CanvasCaptureId, CanvasDirectXHistory>,
    pipelines: HashMap<(SharedString, SharedString, SharedString), Result<CanvasPipeline, String>>,
    composite: Option<(ID3D11BlendState, ID3D11RasterizerState)>,
    uniform_buffer: Option<(ID3D11Buffer, Vec<u8>)>,
    mesh_depth_state: Option<ID3D11DepthStencilState>,
    readbacks: Vec<CanvasDirectXReadback>,
}

impl CanvasDirectXState {
    pub(super) fn poll_readbacks(&mut self, devices: &DirectXRendererDevices) {
        self.readbacks = self
            .readbacks
            .drain(..)
            .filter_map(|readback| readback.poll(devices))
            .collect();
    }

    pub(super) fn release_target(&mut self) {
        self.target = None;
        self.preview = None;
        self.stages.clear();
        self.histories.clear();
    }

    pub(super) fn prepare_targets(
        &mut self,
        device: &ID3D11Device,
        width: u32,
        height: u32,
        sampling: CanvasCaptureSampling,
        captures: &[CanvasCaptureRange],
    ) -> Result<ID3D11RenderTargetView> {
        let limits = CanvasCapabilities::directx_default();
        let has_preview = captures.iter().any(|capture| capture.preview.is_some());
        let total_bytes = sampling
            .texture_bytes(width, height, 4)
            .and_then(|capture_bytes| {
                let capture_bytes = capture_bytes.checked_mul(if has_preview { 2 } else { 1 })?;
                captures.iter().try_fold(capture_bytes, |total, capture| {
                    total.checked_add(capture.additional_gpu_bytes()?)
                })
            });
        ensure!(
            width > 0
                && height > 0
                && width <= limits.max_capture_dimension
                && height <= limits.max_capture_dimension
                && total_bytes.is_some_and(|bytes| bytes <= limits.max_capture_bytes),
            "Canvas target plan exceeds DirectX capture limits"
        );
        let mip_levels = sampling.mip_levels(width, height);
        if self.target.as_ref().is_none_or(|target| {
            target.dimensions != (width, height) || target.mip_sample.is_some() != (mip_levels > 1)
        }) {
            if mip_levels > 1 {
                let support = unsafe { device.CheckFormatSupport(RENDER_TARGET_FORMAT)? };
                ensure!(
                    support & D3D11_FORMAT_SUPPORT_MIP_AUTOGEN.0 as u32 != 0,
                    "Canvas capture format does not support Direct3D mipmaps"
                );
            }
            self.target = Some(create_target(
                device,
                width,
                height,
                mip_levels,
                RENDER_TARGET_FORMAT,
            )?);
        }
        if has_preview {
            if self.preview.as_ref().is_none_or(|target| {
                target.dimensions != (width, height)
                    || target.mip_sample.is_some() != (mip_levels > 1)
            }) {
                self.preview = Some(create_target(
                    device,
                    width,
                    height,
                    mip_levels,
                    RENDER_TARGET_FORMAT,
                )?);
            }
        } else {
            self.preview = None;
        }
        let stages: Vec<_> = captures
            .iter()
            .flat_map(CanvasCaptureRange::scratch_stages_with_sampling)
            .collect();
        if self.stages.len() != stages.len()
            || self
                .stages
                .iter()
                .zip(&stages)
                .any(|(target, (stage, sampling))| !stage_target_matches(target, stage, *sampling))
        {
            self.stages.clear();
            self.stages = stages
                .iter()
                .map(|(stage, sampling)| create_stage_target(device, stage, *sampling))
                .collect::<Result<_>>()?;
        }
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
                .context("missing Direct3D Canvas history stage")?;
            if let Some(entry) = self.histories.get_mut(&capture.id)
                && entry.targets.accepts(history)
                && stage_target_matches(&entry.targets.current, stage, CanvasCaptureSampling::Base)
            {
                entry.targets.select_step(history.step);
                continue;
            }
            self.histories.remove(&capture.id);
            self.histories.insert(
                capture.id,
                CanvasDirectXHistory {
                    targets: CanvasHistoryPair::new(
                        history,
                        create_stage_target(device, stage, CanvasCaptureSampling::Base)?,
                        create_stage_target(device, stage, CanvasCaptureSampling::Base)?,
                    ),
                    clear_previous: true,
                },
            );
        }
        Ok(self
            .target
            .as_ref()
            .context("missing Canvas capture target")?
            .render
            .clone())
    }

    pub(super) fn preview_target(&self) -> Result<&ID3D11RenderTargetView> {
        Ok(&self
            .preview
            .as_ref()
            .context("missing Canvas preview target")?
            .render)
    }

    fn pipeline(
        &mut self,
        device: &ID3D11Device,
        source: Option<&SharedString>,
        vertex: &SharedString,
        fragment: &SharedString,
    ) -> Result<CanvasPipeline> {
        let key = (
            source
                .cloned()
                .context("missing Canvas HLSL shader source")?,
            vertex.clone(),
            fragment.clone(),
        );
        let shader = self
            .pipelines
            .entry(key)
            .or_insert_with_key(|(source, vertex, fragment)| {
                create_pipeline(device, source, vertex, fragment)
                    .map_err(|error| format!("{error:#}"))
            });
        shader.clone().map_err(anyhow::Error::msg)
    }

    pub(super) fn composite(
        &mut self,
        devices: &DirectXRendererDevices,
        render_target: &ID3D11RenderTargetView,
        sampler: Option<&ID3D11SamplerState>,
        capture: &CanvasCaptureRange,
        stage_offset: usize,
    ) -> Result<()> {
        let pass = &capture.effect_pass;
        let target = self
            .target
            .as_ref()
            .context("missing Canvas capture target")?;
        let dimensions = target.dimensions;
        let Some(clip) = scissor(pass, dimensions) else {
            if let Some(request) = &capture.readback {
                request.fail_pending("Canvas readback capture is clipped out");
            }
            return Ok(());
        };
        let original = if capture.sampling == CanvasCaptureSampling::Mipmapped
            && let Some(mip_sample) = &target.mip_sample
        {
            let context = &devices.device_context;
            unsafe {
                // Unbind the original render target before generating lower levels.
                context.OMSetRenderTargets(None, None);
                context.GenerateMips(mip_sample);
            }
            mip_sample.clone()
        } else {
            target.sample.clone()
        };

        let preview = if capture.preview.is_some() {
            let preview = self
                .preview
                .as_ref()
                .context("missing Canvas preview target")?;
            if capture.sampling == CanvasCaptureSampling::Mipmapped
                && let Some(sample) = &preview.mip_sample
            {
                // SAFETY: The preview was drawn by the same device and is unbound before mip generation.
                unsafe {
                    devices.device_context.OMSetRenderTargets(None, None);
                    devices.device_context.GenerateMips(sample);
                }
                sample.clone()
            } else {
                preview.sample.clone()
            }
        } else {
            original.clone()
        };
        let read_inputs =
            |pass, outputs: &Vec<ID3D11ShaderResourceView>| -> [ID3D11ShaderResourceView; 2] {
                let [first, second] = capture.inputs_for_pass(pass);
                [
                    first
                        .and_then(|index| outputs.get(index))
                        .unwrap_or(&original)
                        .clone(),
                    second
                        .and_then(|index| outputs.get(index))
                        .unwrap_or(&preview)
                        .clone(),
                ]
            };

        let device = &devices.device;
        let shader_buffer = capture
            .shader_buffer
            .as_ref()
            .map(|data| create_shader_buffer(device, data.bytes()))
            .transpose()?;
        let composite = self.pipeline(
            device,
            pass.hlsl_source.as_ref(),
            &pass.vertex_entry,
            &pass.fragment_entry,
        )?;
        let intermediate = capture
            .stages
            .iter()
            .map(|stage| {
                self.pipeline(
                    device,
                    stage.hlsl_source.as_ref(),
                    &stage.vertex_entry,
                    &stage.fragment_entry,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let scratch_count = capture.stages.len() - usize::from(capture.history.is_some());
        let targets = self.stages[stage_offset..stage_offset + scratch_count].to_vec();
        let mut scratch = targets.iter();
        let history = self.histories.get(&capture.id).map(|entry| {
            if entry.clear_previous {
                // SAFETY: The target belongs to this device and no stage has bound it for sampling.
                unsafe {
                    devices
                        .device_context
                        .ClearRenderTargetView(&entry.targets.previous.render, &[0.; 4]);
                }
            }
            (
                entry.targets.previous.sample.clone(),
                entry.targets.current.clone(),
            )
        });
        let history_input = history.as_ref().map_or(&original, |(sample, _)| sample);
        let mut source = original.clone();
        let mut outputs = Vec::with_capacity(capture.stages.len());
        for (index, (stage, pipeline)) in capture.stages.iter().zip(&intermediate).enumerate() {
            let target = if capture.is_history_stage(index) {
                &history
                    .as_ref()
                    .context("missing Direct3D Canvas history output")?
                    .1
            } else {
                scratch
                    .next()
                    .context("missing Direct3D Canvas scratch output")?
            };
            let inputs = read_inputs(index, &outputs);
            self.draw(
                devices,
                CanvasDraw {
                    target: &target.render,
                    dimensions: target.dimensions,
                    clip: None,
                    pipeline,
                    uniforms: &stage.uniforms,
                    textures: [&source, &original, history_input],
                    inputs: [&inputs[0], &inputs[1]],
                    sampler,
                    shader_buffer: shader_buffer.as_ref(),
                    mesh: capture.mesh_for_stage(index),
                },
            )?;
            source = if let Some(sample) = &target.mip_sample {
                // SAFETY: The scratch target is no longer bound for writing when
                // the runtime generates its mip levels.
                unsafe {
                    devices.device_context.OMSetRenderTargets(None, None);
                    devices.device_context.GenerateMips(sample);
                }
                sample.clone()
            } else {
                target.sample.clone()
            };
            if let Some(request) = capture.readback.as_ref().filter(|r| r.stage() == index) {
                if self.readbacks.len() >= 16 {
                    request.fail_pending("Direct3D Canvas readback queue is full");
                } else if let Some(readback) =
                    CanvasDirectXReadback::encode(devices, target, stage.size, request)?
                {
                    self.readbacks.push(readback);
                }
            }
            outputs.push(source.clone());
        }
        let inputs = read_inputs(capture.stages.len(), &outputs);
        self.draw(
            devices,
            CanvasDraw {
                target: render_target,
                dimensions,
                clip: Some(clip),
                pipeline: &composite,
                uniforms: &pass.uniforms,
                textures: [&source, &original, history_input],
                inputs: [&inputs[0], &inputs[1]],
                sampler,
                shader_buffer: shader_buffer.as_ref(),
                mesh: None,
            },
        )?;
        if let Some(entry) = self.histories.get_mut(&capture.id) {
            entry.clear_previous = false;
            entry.targets.mark_rendered();
        }
        Ok(())
    }

    fn draw(&mut self, devices: &DirectXRendererDevices, draw: CanvasDraw<'_>) -> Result<()> {
        let device = &devices.device;
        let context = &devices.device_context;
        if self.composite.is_none() {
            self.composite = Some(create_composite_states(device)?);
        }
        let depth = if draw.mesh.is_some_and(|mesh| mesh.depth) {
            if self.mesh_depth_state.is_none() {
                self.mesh_depth_state = Some(create_depth_stencil_state_with_compare(
                    device,
                    D3D11_DEPTH_WRITE_MASK_ALL,
                    D3D11_COMPARISON_LESS_EQUAL,
                )?);
            }
            let (width, height) = draw.dimensions;
            let (_, view) = create_depth_stencil_texture_and_view(device, width, height)?;
            Some(view.context("creating Canvas mesh depth view")?)
        } else {
            None
        };
        let (blend, rasterizer) = self
            .composite
            .as_ref()
            .context("missing Canvas render state")?;
        let uniform_size = draw.uniforms.len().max(16).next_multiple_of(16);
        ensure!(
            uniform_size <= 65_536,
            "Canvas uniform buffer exceeds Direct3D limit"
        );
        if self
            .uniform_buffer
            .as_ref()
            .is_none_or(|(_, bytes)| bytes.len() < uniform_size)
        {
            let desc = D3D11_BUFFER_DESC {
                ByteWidth: uniform_size as u32,
                Usage: D3D11_USAGE_DYNAMIC,
                BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
                CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
                ..Default::default()
            };
            let mut buffer = None;
            unsafe { device.CreateBuffer(&desc, None, Some(&mut buffer))? };
            self.uniform_buffer = Some((
                buffer.context("creating Canvas uniforms")?,
                vec![0; uniform_size],
            ));
        }
        let (uniforms, bytes) = self
            .uniform_buffer
            .as_mut()
            .context("missing Canvas uniforms")?;
        bytes.fill(0);
        bytes[..draw.uniforms.len()].copy_from_slice(draw.uniforms);
        update_buffer(context, uniforms, bytes)?;

        let (width, height) = draw.dimensions;
        let clip = draw.clip.unwrap_or(RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        });
        unsafe {
            let rasterizer_state = context.RSGetState().ok();
            context.OMSetRenderTargets(Some(&[Some(draw.target.clone())]), depth.as_ref());
            if draw.clip.is_none() {
                context.ClearRenderTargetView(draw.target, &[0.; 4]);
            }
            if let Some(depth) = &depth {
                context.ClearDepthStencilView(depth, D3D11_CLEAR_DEPTH.0 as u32, 1., 0);
            }
            context.RSSetViewports(Some(&[D3D11_VIEWPORT {
                Width: width as f32,
                Height: height as f32,
                MaxDepth: 1.0,
                ..Default::default()
            }]));
            context.RSSetState(rasterizer);
            context.RSSetScissorRects(Some(&[clip]));
            context.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            context.VSSetShader(&draw.pipeline.vertex, None);
            context.PSSetShader(&draw.pipeline.fragment, None);
            let blend =
                (draw.clip.is_some() || draw.mesh.is_some_and(|mesh| mesh.blend)).then_some(blend);
            context.OMSetBlendState(blend, None, u32::MAX);
            context.OMSetDepthStencilState(depth.as_ref().and(self.mesh_depth_state.as_ref()), 0);
            context.VSSetConstantBuffers(0, Some(&[Some(uniforms.clone())]));
            context.PSSetConstantBuffers(0, Some(&[Some(uniforms.clone())]));
            context.PSSetSamplers(0, Some(&[draw.sampler.cloned()]));
            context
                .PSSetShaderResources(0, Some(&draw.textures.map(|texture| Some(texture.clone()))));
            let shader_buffer = [draw.shader_buffer.cloned()];
            context.VSSetShaderResources(3, Some(&shader_buffer));
            context.PSSetShaderResources(3, Some(&shader_buffer));
            context.PSSetShaderResources(4, Some(&draw.inputs.map(|input| Some(input.clone()))));
            if let Some(mesh) = draw.mesh {
                context.DrawInstanced(mesh.vertices, mesh.instances, 0, 0);
            } else {
                context.Draw(3, 0);
            }
            // A stage output can be bound as an input by the next draw.
            context.VSSetShaderResources(3, Some(&[None]));
            context.PSSetShaderResources(0, Some(&[const { None }; 6]));
            context.RSSetState(rasterizer_state.as_ref());
        }
        Ok(())
    }
}

struct CanvasDraw<'a> {
    target: &'a ID3D11RenderTargetView,
    dimensions: (u32, u32),
    clip: Option<RECT>,
    pipeline: &'a CanvasPipeline,
    uniforms: &'a [u8],
    textures: [&'a ID3D11ShaderResourceView; 3],
    inputs: [&'a ID3D11ShaderResourceView; 2],
    sampler: Option<&'a ID3D11SamplerState>,
    shader_buffer: Option<&'a ID3D11ShaderResourceView>,
    mesh: Option<CanvasMeshDraw>,
}

fn create_shader_buffer(device: &ID3D11Device, bytes: &[u8]) -> Result<ID3D11ShaderResourceView> {
    const STRIDE: u32 = 16;
    let byte_width = u32::try_from(bytes.len()).context("Canvas shader data is too large")?;
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: byte_width,
        Usage: D3D11_USAGE_IMMUTABLE,
        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
        MiscFlags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
        StructureByteStride: STRIDE,
        ..Default::default()
    };
    let initial = D3D11_SUBRESOURCE_DATA {
        pSysMem: bytes.as_ptr().cast(),
        ..Default::default()
    };
    let mut buffer = None;
    // SAFETY: The validated records supply all ByteWidth bytes before CreateBuffer returns.
    unsafe { device.CreateBuffer(&desc, Some(&initial), Some(&mut buffer))? };
    let buffer = buffer.context("creating Direct3D Canvas shader data")?;
    let view_desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D_SRV_DIMENSION_BUFFER,
        Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D11_BUFFER_SRV {
                Anonymous1: D3D11_BUFFER_SRV_0 { FirstElement: 0 },
                Anonymous2: D3D11_BUFFER_SRV_1 {
                    NumElements: byte_width / STRIDE,
                },
            },
        },
    };
    let mut view = None;
    // SAFETY: This view covers exactly the initialized records of the structured buffer.
    unsafe { device.CreateShaderResourceView(&buffer, Some(&view_desc), Some(&mut view))? };
    view.context("creating Direct3D Canvas shader data view")
}

fn stage_format(stage: &CanvasEffectStage) -> DXGI_FORMAT {
    match stage.format {
        CanvasStageFormat::Rgba8Unorm => DXGI_FORMAT_R8G8B8A8_UNORM,
        CanvasStageFormat::Rgba16Float => DXGI_FORMAT_R16G16B16A16_FLOAT,
    }
}

fn stage_target_matches(
    target: &CanvasTarget,
    stage: &CanvasEffectStage,
    sampling: CanvasCaptureSampling,
) -> bool {
    target.dimensions == (stage.size.width, stage.size.height)
        && target.format == stage_format(stage)
        && target.mip_sample.is_some()
            == (sampling.mip_levels(stage.size.width, stage.size.height) > 1)
}

fn create_stage_target(
    device: &ID3D11Device,
    stage: &CanvasEffectStage,
    sampling: CanvasCaptureSampling,
) -> Result<CanvasTarget> {
    let format = stage_format(stage);
    let mips = sampling.mip_levels(stage.size.width, stage.size.height);
    if mips > 1 {
        // SAFETY: The selected target format is a valid Direct3D format.
        let support = unsafe { device.CheckFormatSupport(format)? };
        ensure!(
            support & D3D11_FORMAT_SUPPORT_MIP_AUTOGEN.0 as u32 != 0,
            "Canvas stage format does not support Direct3D mipmaps"
        );
    }
    create_target(device, stage.size.width, stage.size.height, mips, format)
}

fn create_target(
    device: &ID3D11Device,
    width: u32,
    height: u32,
    mip_levels: u32,
    format: DXGI_FORMAT,
) -> Result<CanvasTarget> {
    let desc = D3D11_TEXTURE2D_DESC {
        Width: width,
        Height: height,
        MipLevels: mip_levels,
        ArraySize: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: (D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE).0 as u32,
        MiscFlags: if mip_levels > 1 {
            D3D11_RESOURCE_MISC_GENERATE_MIPS.0 as u32
        } else {
            0
        },
        ..Default::default()
    };
    let mut texture = None;
    let mut render = None;
    unsafe {
        device.CreateTexture2D(&desc, None, Some(&mut texture))?;
    }
    let texture = texture.context("creating Canvas capture texture")?;
    unsafe {
        device.CreateRenderTargetView(&texture, None, Some(&mut render))?;
    }
    Ok(CanvasTarget {
        format,
        dimensions: (width, height),
        render: render.context("creating Canvas render target view")?,
        sample: create_sample_view(device, &texture, 1, format)?,
        mip_sample: (mip_levels > 1)
            .then(|| create_sample_view(device, &texture, mip_levels, format))
            .transpose()?,
    })
}

fn create_sample_view(
    device: &ID3D11Device,
    texture: &ID3D11Texture2D,
    mip_levels: u32,
    format: DXGI_FORMAT,
) -> Result<ID3D11ShaderResourceView> {
    let desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D_SRV_DIMENSION_TEXTURE2D,
        Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D11_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: mip_levels,
            },
        },
    };
    let mut view = None;
    unsafe {
        device.CreateShaderResourceView(texture, Some(&desc), Some(&mut view))?;
    }
    view.context("creating Canvas shader resource view")
}

fn scissor(pass: &CanvasEffectPass, (width, height): (u32, u32)) -> Option<RECT> {
    let bounds = pass.bounds.intersect(&pass.content_mask.bounds);
    let left = bounds.origin.x.0.floor().clamp(0.0, width as f32) as i32;
    let top = bounds.origin.y.0.floor().clamp(0.0, height as f32) as i32;
    let right = (bounds.origin.x.0 + bounds.size.width.0)
        .ceil()
        .clamp(0.0, width as f32) as i32;
    let bottom = (bounds.origin.y.0 + bounds.size.height.0)
        .ceil()
        .clamp(0.0, height as f32) as i32;
    (left < right && top < bottom).then_some(RECT {
        left,
        top,
        right,
        bottom,
    })
}

fn create_composite_states(
    device: &ID3D11Device,
) -> Result<(ID3D11BlendState, ID3D11RasterizerState)> {
    let raster_desc = D3D11_RASTERIZER_DESC {
        FillMode: D3D11_FILL_SOLID,
        CullMode: D3D11_CULL_NONE,
        FrontCounterClockwise: true.into(),
        DepthClipEnable: true.into(),
        ScissorEnable: true.into(),
        ..Default::default()
    };
    let mut blend_desc = D3D11_BLEND_DESC::default();
    let color = &mut blend_desc.RenderTarget[0];
    color.BlendEnable = true.into();
    color.BlendOp = D3D11_BLEND_OP_ADD;
    color.BlendOpAlpha = D3D11_BLEND_OP_ADD;
    color.SrcBlend = D3D11_BLEND_ONE;
    color.SrcBlendAlpha = D3D11_BLEND_ONE;
    color.DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
    color.DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA;
    color.RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8;
    let mut blend = None;
    let mut rasterizer = None;
    unsafe {
        device.CreateBlendState(&blend_desc, Some(&mut blend))?;
        device.CreateRasterizerState(&raster_desc, Some(&mut rasterizer))?;
    }
    Ok((
        blend.context("creating Canvas blend state")?,
        rasterizer.context("creating Canvas rasterizer state")?,
    ))
}

fn create_pipeline(
    device: &ID3D11Device,
    source: &str,
    vertex: &str,
    fragment: &str,
) -> Result<CanvasPipeline> {
    let vertex_blob = compile(source, vertex, s!("vs_5_0"))?;
    let fragment_blob = compile(source, fragment, s!("ps_5_0"))?;
    let mut vertex = None;
    let mut fragment = None;
    unsafe {
        device.CreateVertexShader(shader_bytes(&vertex_blob), None, Some(&mut vertex))?;
        device.CreatePixelShader(shader_bytes(&fragment_blob), None, Some(&mut fragment))?;
    }
    Ok(CanvasPipeline {
        vertex: vertex.context("creating Canvas vertex shader")?,
        fragment: fragment.context("creating Canvas pixel shader")?,
    })
}

fn compile(source: &str, entry: &str, target: PCSTR) -> Result<ID3DBlob> {
    let entry = CString::new(entry)?;
    let mut code = None;
    let mut errors = None;
    unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("Canvas"),
            None,
            None,
            PCSTR(entry.as_ptr().cast()),
            target,
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    }
    .with_context(|| match errors {
        Some(errors) => unsafe { String::from_utf8_lossy(shader_bytes(&errors)).into_owned() },
        None => "compiling Canvas HLSL shader".into(),
    })?;
    code.context("compiling Canvas HLSL shader emitted no bytecode")
}

unsafe fn shader_bytes(blob: &ID3DBlob) -> &[u8] {
    unsafe { slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize()) }
}
