use super::{DirectXRendererDevices, RENDER_TARGET_FORMAT, update_buffer};
use anyhow::{Context as _, Result, ensure};
use gpui::{CanvasCapabilities, CanvasCaptureSampling, CanvasEffectPass, SharedString};
use std::{collections::HashMap, ffi::CString, slice};
use windows::{
    Win32::{
        Foundation::RECT,
        Graphics::{
            Direct3D::{
                D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D_SRV_DIMENSION_TEXTURE2D, Fxc::D3DCompile,
                ID3DBlob,
            },
            Direct3D11::{
                D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE,
                D3D11_BLEND_DESC, D3D11_BLEND_INV_SRC_ALPHA, D3D11_BLEND_ONE, D3D11_BLEND_OP_ADD,
                D3D11_BUFFER_DESC, D3D11_COLOR_WRITE_ENABLE_ALL, D3D11_CPU_ACCESS_WRITE,
                D3D11_CULL_NONE, D3D11_FILL_SOLID, D3D11_FORMAT_SUPPORT_MIP_AUTOGEN,
                D3D11_RASTERIZER_DESC, D3D11_RESOURCE_MISC_GENERATE_MIPS,
                D3D11_SHADER_RESOURCE_VIEW_DESC, D3D11_SHADER_RESOURCE_VIEW_DESC_0,
                D3D11_TEX2D_SRV, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, D3D11_USAGE_DYNAMIC,
                D3D11_VIEWPORT, ID3D11BlendState, ID3D11Buffer, ID3D11Device, ID3D11PixelShader,
                ID3D11RasterizerState, ID3D11RenderTargetView, ID3D11SamplerState,
                ID3D11ShaderResourceView, ID3D11Texture2D, ID3D11VertexShader,
            },
            Dxgi::Common::DXGI_SAMPLE_DESC,
        },
    },
    core::{PCSTR, s},
};

pub(super) struct CanvasTarget {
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

#[derive(Default)]
pub(super) struct CanvasDirectXState {
    target: Option<CanvasTarget>,
    pipelines: HashMap<(SharedString, SharedString, SharedString), Result<CanvasPipeline, String>>,
    composite: Option<(ID3D11BlendState, ID3D11RasterizerState)>,
    uniform_buffer: Option<(ID3D11Buffer, Vec<u8>)>,
}

impl CanvasDirectXState {
    pub(super) fn release_target(&mut self) {
        self.target = None;
    }

    pub(super) fn target(
        &mut self,
        device: &ID3D11Device,
        width: u32,
        height: u32,
        sampling: CanvasCaptureSampling,
    ) -> Result<&CanvasTarget> {
        let mip_levels = sampling.mip_levels(width, height);
        if self.target.as_ref().is_none_or(|target| {
            target.dimensions != (width, height) || target.mip_sample.is_some() != (mip_levels > 1)
        }) {
            let limits = CanvasCapabilities::directx_default();
            ensure!(width > 0 && height > 0, "empty Canvas target");
            ensure!(
                width <= limits.max_capture_dimension
                    && height <= limits.max_capture_dimension
                    && sampling
                        .texture_bytes(width, height, 4)
                        .is_some_and(|bytes| bytes <= limits.max_capture_bytes),
                "Canvas target exceeds DirectX capture limits"
            );
            if mip_levels > 1 {
                let support = unsafe { device.CheckFormatSupport(RENDER_TARGET_FORMAT)? };
                ensure!(
                    support & D3D11_FORMAT_SUPPORT_MIP_AUTOGEN.0 as u32 != 0,
                    "Canvas capture format does not support Direct3D mipmaps"
                );
            }
            self.target = Some(create_target(device, width, height, mip_levels)?);
        }
        self.target
            .as_ref()
            .context("missing Canvas capture target")
    }

    fn pipeline(
        &mut self,
        device: &ID3D11Device,
        pass: &CanvasEffectPass,
    ) -> Result<CanvasPipeline> {
        let source = pass
            .hlsl_source
            .clone()
            .context("missing Canvas HLSL shader source")?;
        let key = (
            source,
            pass.vertex_entry.clone(),
            pass.fragment_entry.clone(),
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
        pass: &CanvasEffectPass,
        sampling: CanvasCaptureSampling,
    ) -> Result<()> {
        let pipeline = self.pipeline(&devices.device, pass)?;
        let target = self
            .target
            .as_ref()
            .context("missing Canvas capture target")?;
        let Some(scissor) = scissor(pass, target.dimensions) else {
            return Ok(());
        };
        let device = &devices.device;
        let context = &devices.device_context;
        if self.composite.is_none() {
            self.composite = Some(create_composite_states(device)?);
        }
        let (blend, rasterizer) = self
            .composite
            .as_ref()
            .context("missing Canvas render state")?;
        let uniform_size = pass.uniforms.len().max(16).next_multiple_of(16);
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
        bytes[..pass.uniforms.len()].copy_from_slice(&pass.uniforms);
        update_buffer(context, uniforms, bytes)?;

        unsafe {
            // Unbind the capture as a render target before sampling it. D3D11
            // orders both uses on the immediate context without explicit barriers.
            let rasterizer_state = context.RSGetState().ok();
            context.OMSetRenderTargets(Some(&[Some(render_target.clone())]), None);
            let sample = if sampling == CanvasCaptureSampling::Mipmapped
                && let Some(mip_sample) = &target.mip_sample
            {
                context.GenerateMips(mip_sample);
                mip_sample
            } else {
                &target.sample
            };
            context.RSSetViewports(Some(&[D3D11_VIEWPORT {
                Width: target.dimensions.0 as f32,
                Height: target.dimensions.1 as f32,
                MaxDepth: 1.0,
                ..Default::default()
            }]));
            context.RSSetState(rasterizer);
            context.RSSetScissorRects(Some(&[scissor]));
            context.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            context.VSSetShader(&pipeline.vertex, None);
            context.PSSetShader(&pipeline.fragment, None);
            context.OMSetBlendState(blend, None, u32::MAX);
            context.OMSetDepthStencilState(None, 0);
            context.VSSetConstantBuffers(0, Some(&[Some(uniforms.clone())]));
            context.PSSetConstantBuffers(0, Some(&[Some(uniforms.clone())]));
            context.PSSetSamplers(0, Some(&[sampler.cloned()]));
            context.PSSetShaderResources(0, Some(&[Some(sample.clone())]));
            context.Draw(3, 0);
            context.PSSetShaderResources(0, Some(&[None]));
            context.RSSetState(rasterizer_state.as_ref());
        }
        Ok(())
    }
}

fn create_target(
    device: &ID3D11Device,
    width: u32,
    height: u32,
    mip_levels: u32,
) -> Result<CanvasTarget> {
    let desc = D3D11_TEXTURE2D_DESC {
        Width: width,
        Height: height,
        MipLevels: mip_levels,
        ArraySize: 1,
        Format: RENDER_TARGET_FORMAT,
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
        dimensions: (width, height),
        render: render.context("creating Canvas render target view")?,
        sample: create_sample_view(device, &texture, 1)?,
        mip_sample: (mip_levels > 1)
            .then(|| create_sample_view(device, &texture, mip_levels))
            .transpose()?,
    })
}

fn create_sample_view(
    device: &ID3D11Device,
    texture: &ID3D11Texture2D,
    mip_levels: u32,
) -> Result<ID3D11ShaderResourceView> {
    let desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
        Format: RENDER_TARGET_FORMAT,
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
