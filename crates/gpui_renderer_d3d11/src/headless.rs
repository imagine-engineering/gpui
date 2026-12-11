use std::sync::Arc;

use anyhow::{Context, Result};
use gpui::{DevicePixels, PlatformAtlas, Scene, Size};
use windows::Win32::Graphics::Direct3D11::D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION;

use crate::FontRenderingParams;
use crate::directx_devices::DirectXDevices;
use crate::directx_renderer::D3D11Renderer;

/// Headless frames start from opaque black, like the Metal and wgpu headless renderers.
const CLEAR_COLOR: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

/// Renders scenes into an offscreen Direct3D 11 texture, with the same pipelines
/// that draw GPUI windows on Windows.
pub struct D3D11HeadlessRenderer {
    renderer: D3D11Renderer,
    #[cfg(feature = "bench-support")]
    gpu_frame_profiler: profiler::GpuFrameProfiler,
}

impl D3D11HeadlessRenderer {
    /// Creates a renderer on the first adapter that supports GPUI's feature level.
    /// Machines without a GPU get the WARP software adapter.
    pub fn new() -> Result<Self> {
        let devices = DirectXDevices::new().context("Creating DirectX devices")?;
        let renderer = D3D11Renderer::new_offscreen(&devices, headless_font_rendering_params())
            .context("Creating headless DirectX renderer")?;
        Ok(Self {
            #[cfg(feature = "bench-support")]
            gpu_frame_profiler: profiler::GpuFrameProfiler::new(renderer.device_context().clone()),
            renderer,
        })
    }

    fn render(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<()> {
        anyhow::ensure!(
            size.width.0 > 0
                && size.height.0 > 0
                && size.width.0 as u32 <= D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION
                && size.height.0 as u32 <= D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION,
            "invalid headless render target size: {size:?}"
        );
        self.renderer.try_resize(size)?;
        self.renderer.render(scene, CLEAR_COLOR)?;
        self.renderer.check_device()
    }

    #[cfg(test)]
    fn render_target(&self) -> Option<windows::Win32::Graphics::Direct3D11::ID3D11Texture2D> {
        self.renderer.render_target()
    }
}

/// Fixed text rendering parameters, so output doesn't depend on the machine's
/// ClearType settings. These match the wgpu renderer's defaults.
fn headless_font_rendering_params() -> FontRenderingParams {
    FontRenderingParams {
        gamma_ratios: gpui::get_gamma_correction_ratios(1.8),
        grayscale_enhanced_contrast: 1.0,
        subpixel_enhanced_contrast: 0.5,
        is_bgr: false,
    }
}

impl gpui::PlatformHeadlessRenderer for D3D11HeadlessRenderer {
    fn canvas_capabilities(&self) -> gpui::CanvasCapabilities {
        gpui::CanvasCapabilities::directx_default()
    }

    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<image::RgbaImage> {
        self.render(scene, size)?;
        self.renderer.read_render_target()
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<()> {
        #[cfg(feature = "bench-support")]
        let frame = self.gpu_frame_profiler.begin_frame()?;
        self.render(scene, size)?;
        #[cfg(feature = "bench-support")]
        self.gpu_frame_profiler.end_frame(frame)?;
        // Submit the frame without waiting for it, like presenting a window would.
        self.renderer.flush();
        Ok(())
    }

    fn sprite_atlas(&self) -> Arc<dyn PlatformAtlas> {
        self.renderer.sprite_atlas()
    }

    #[cfg(feature = "bench-support")]
    fn take_gpu_stats(&mut self) -> Result<gpui::GpuStats> {
        let stats = self.gpu_frame_profiler.take_stats()?;
        self.renderer.check_device()?;
        Ok(stats)
    }
}

#[cfg(feature = "bench-support")]
mod profiler {
    use std::collections::VecDeque;
    use std::time::{Duration, Instant};

    use anyhow::{Context, Result};
    use windows::Win32::Foundation::S_OK;
    use windows::Win32::Graphics::Direct3D11::{
        D3D11_ASYNC_GETDATA_DONOTFLUSH, D3D11_QUERY_DATA_PIPELINE_STATISTICS,
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT, D3D11_QUERY_DESC, D3D11_QUERY_PIPELINE_STATISTICS,
        D3D11_QUERY_TIMESTAMP, D3D11_QUERY_TIMESTAMP_DISJOINT, ID3D11Asynchronous,
        ID3D11DeviceContext, ID3D11Query,
    };
    use windows::core::Interface;

    /// How long `take_stats` waits for the GPU to finish the pending frames.
    const READ_TIMEOUT: Duration = Duration::from_secs(30);

    /// The queries recorded around one frame.
    pub(super) struct FrameQueries {
        /// Makes the timestamps comparable and reports their frequency.
        disjoint: ID3D11Query,
        start: ID3D11Query,
        end: ID3D11Query,
        statistics: ID3D11Query,
    }

    /// One frame's results.
    struct FrameStats {
        frame_time: Option<Duration>,
        vertex_shader_invocations: u64,
        fragment_shader_invocations: u64,
    }

    /// Measures frames submitted by `render_scene` with GPU queries: a start and
    /// end timestamp and the pipeline statistics of each frame.
    ///
    /// Rendering never waits on the GPU. Finished frames are read as later frames
    /// are submitted, and the rest are waited for when stats are taken.
    pub(super) struct GpuFrameProfiler {
        device_context: ID3D11DeviceContext,
        /// Frames whose queries haven't been read yet, in submission order.
        pending: VecDeque<FrameQueries>,
        /// Read queries, reused by later frames.
        free: Vec<FrameQueries>,
        stats: gpui::GpuStats,
    }

    impl GpuFrameProfiler {
        pub(super) fn new(device_context: ID3D11DeviceContext) -> Self {
            Self {
                device_context,
                pending: VecDeque::new(),
                free: Vec::new(),
                stats: gpui::GpuStats::default(),
            }
        }

        pub(super) fn begin_frame(&mut self) -> Result<FrameQueries> {
            let frame = match self.free.pop() {
                Some(frame) => frame,
                None => self.create_frame_queries()?,
            };
            // SAFETY: the queries were created on this context's device, and every
            // `Begin` is paired with an `End` in `end_frame`.
            unsafe {
                self.device_context.Begin(&frame.disjoint);
                self.device_context.End(&frame.start);
                self.device_context.Begin(&frame.statistics);
            }
            Ok(frame)
        }

        pub(super) fn end_frame(&mut self, frame: FrameQueries) -> Result<()> {
            // SAFETY: `begin_frame` began these queries on this context.
            unsafe {
                self.device_context.End(&frame.statistics);
                self.device_context.End(&frame.end);
                self.device_context.End(&frame.disjoint);
            }
            self.pending.push_back(frame);
            // Read what has finished so a long measurement doesn't keep every
            // frame's queries alive.
            while let Some(frame) = self.pending.front() {
                let Some(stats) = self.read_frame(frame, false)? else {
                    break;
                };
                self.record(stats);
            }
            Ok(())
        }

        pub(super) fn take_stats(&mut self) -> Result<gpui::GpuStats> {
            let deadline = Instant::now() + READ_TIMEOUT;
            while let Some(frame) = self.pending.front() {
                // The first wait flushes the context, so the GPU has every frame.
                let stats = loop {
                    if let Some(stats) = self.read_frame(frame, true)? {
                        break stats;
                    }
                    anyhow::ensure!(
                        Instant::now() < deadline,
                        "timed out waiting for GPU frame queries"
                    );
                    std::thread::yield_now();
                };
                self.record(stats);
            }
            Ok(std::mem::take(&mut self.stats))
        }

        fn create_frame_queries(&self) -> Result<FrameQueries> {
            // SAFETY: every device context belongs to a device.
            let device = unsafe { self.device_context.GetDevice() }?;
            let create = |query| -> Result<ID3D11Query> {
                let desc = D3D11_QUERY_DESC {
                    Query: query,
                    MiscFlags: 0,
                };
                let mut query = None;
                // SAFETY: `desc` is a valid query description, and `CreateQuery`
                // writes the new query to `query`.
                unsafe { device.CreateQuery(&desc, Some(&mut query))? };
                query.context("creating GPU frame query")
            };
            Ok(FrameQueries {
                disjoint: create(D3D11_QUERY_TIMESTAMP_DISJOINT)?,
                start: create(D3D11_QUERY_TIMESTAMP)?,
                end: create(D3D11_QUERY_TIMESTAMP)?,
                statistics: create(D3D11_QUERY_PIPELINE_STATISTICS)?,
            })
        }

        /// Adds the oldest pending frame's stats and recycles its queries.
        fn record(&mut self, stats: FrameStats) {
            if let Some(frame_time) = stats.frame_time {
                self.stats.frame_times.push(frame_time);
            }
            self.stats
                .vertex_shader_invocations
                .push(stats.vertex_shader_invocations);
            self.stats
                .fragment_shader_invocations
                .push(stats.fragment_shader_invocations);
            let frame = self.pending.pop_front().unwrap();
            self.free.push(frame);
        }

        /// Returns a frame's stats, or `None` if the GPU hasn't finished the frame
        /// yet. `flush` submits pending work to the GPU so that a frame being
        /// waited on can finish.
        fn read_frame(&self, frame: &FrameQueries, flush: bool) -> Result<Option<FrameStats>> {
            // The disjoint query ends last, so once it's ready the others are too.
            let Some(disjoint) =
                self.query_data::<D3D11_QUERY_DATA_TIMESTAMP_DISJOINT>(&frame.disjoint, flush)?
            else {
                return Ok(None);
            };
            let start = self.query_data::<u64>(&frame.start, flush)?;
            let end = self.query_data::<u64>(&frame.end, flush)?;
            let statistics =
                self.query_data::<D3D11_QUERY_DATA_PIPELINE_STATISTICS>(&frame.statistics, flush)?;
            let (Some(start), Some(end), Some(statistics)) = (start, end, statistics) else {
                return Ok(None);
            };

            // A disjoint frame's timestamps aren't comparable, for example because
            // the GPU clock changed, so only its invocation counts are kept.
            let frame_time = (!disjoint.Disjoint.as_bool()
                && disjoint.Frequency > 0
                && end >= start)
                .then(|| Duration::from_secs_f64((end - start) as f64 / disjoint.Frequency as f64));
            Ok(Some(FrameStats {
                frame_time,
                vertex_shader_invocations: statistics.VSInvocations,
                fragment_shader_invocations: statistics.PSInvocations,
            }))
        }

        /// Returns a query's result, or `None` while the GPU is still working on it.
        fn query_data<T: Default>(&self, query: &ID3D11Query, flush: bool) -> Result<Option<T>> {
            let mut data = T::default();
            let flags = if flush {
                0
            } else {
                D3D11_ASYNC_GETDATA_DONOTFLUSH.0 as u32
            };
            let query: ID3D11Asynchronous = query.cast()?;
            // SAFETY: `data` is a `T`, the result type of this query, and lives
            // for the whole call. The wrapper in `windows` maps `S_FALSE` (not
            // ready yet) to `Ok`, so this calls through the vtable to see it.
            let result = unsafe {
                (Interface::vtable(&self.device_context).GetData)(
                    Interface::as_raw(&self.device_context),
                    query.as_raw(),
                    (&raw mut data).cast(),
                    std::mem::size_of::<T>() as u32,
                    flags,
                )
            };
            result.ok().context("reading GPU frame query")?;
            Ok((result == S_OK).then_some(data))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{
        BorderStyle, Bounds, ContentMask, Corners, Edges, Hsla, PlatformHeadlessRenderer, Point,
        Quad,
    };

    fn device_size(width: i32, height: i32) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(width),
            height: DevicePixels(height),
        }
    }

    fn solid_quad(x: f32, y: f32, width: f32, height: f32, color: Hsla) -> Quad {
        let bounds = Bounds {
            origin: Point {
                x: x.into(),
                y: y.into(),
            },
            size: Size {
                width: width.into(),
                height: height.into(),
            },
        };
        Quad {
            order: 0,
            border_style: BorderStyle::Solid,
            bounds,
            content_mask: ContentMask { bounds },
            background: color.into(),
            border_color: color,
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        }
    }

    /// Channels are compared with a small tolerance so the assertions hold across
    /// drivers without pinning exact rasterizer output.
    fn assert_pixel(image: &image::RgbaImage, x: u32, y: u32, expected: [u8; 4]) {
        let actual = image.get_pixel(x, y).0;
        assert!(
            actual
                .iter()
                .zip(expected)
                .all(|(actual, expected)| actual.abs_diff(expected) <= 3),
            "pixel ({x}, {y}) was {actual:?}, expected {expected:?}"
        );
    }

    const RED: [u8; 4] = [255, 0, 0, 255];
    const BLUE: [u8; 4] = [0, 0, 255, 255];
    const BLACK: [u8; 4] = [0, 0, 0, 255];

    #[test]
    fn canvas_composites_translucent_subtree_with_clip_and_shader_failure() -> Result<()> {
        use gpui::{CanvasCaptureId, CanvasEffectId, CanvasEffectPass};

        const SWAP_HLSL: &str = r#"
            Texture2D<float4> child : register(t0);
            cbuffer Params : register(b0) { float4 channels; }
            float4 vs_main(uint id : SV_VertexID) : SV_Position {
                const float2 points[3] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};
                return float4(points[id], 0, 1);
            }
            float4 fs_main(float4 position : SV_Position) : SV_Target {
                return child.Load(int3(position.xy, 0)).bgra * channels;
            }
        "#;
        let mut renderer = D3D11HeadlessRenderer::new()?;
        let child = solid_quad(0., 0., 32., 32., gpui::red().opacity(0.5));
        let clip = solid_quad(0., 0., 24., 32., gpui::red()).content_mask;
        let sibling = solid_quad(32., 0., 32., 32., gpui::blue());
        for (source, expected_child, expected_unclipped) in [
            (SWAP_HLSL, [0, 0, 128, 255], BLACK),
            ("invalid HLSL", [128, 0, 0, 255], [128, 0, 0, 255]),
        ] {
            let mut scene = Scene::default();
            let start = scene.begin_canvas_capture();
            scene.insert_primitive(child);
            let capture_id = CanvasCaptureId(1);
            scene
                .end_canvas_capture(
                    start,
                    capture_id,
                    child.bounds,
                    clip.clone(),
                    1.,
                    CanvasEffectPass {
                        id: CanvasEffectId(1),
                        capture_id,
                        bounds: child.bounds,
                        content_mask: clip.clone(),
                        shader_label: "Direct3D Canvas test".into(),
                        metal_source: None,
                        wgsl_source: None,
                        hlsl_source: Some(source.into()),
                        vertex_entry: "vs_main".into(),
                        fragment_entry: "fs_main".into(),
                        uniforms: [1.0f32; 4].into_iter().flat_map(f32::to_ne_bytes).collect(),
                        transparent_overlay: false,
                    },
                )
                .map_err(anyhow::Error::msg)?;
            scene.insert_primitive(sibling);
            scene.finish();

            let image = renderer.render_scene_to_image(&scene, device_size(64, 32))?;
            assert_pixel(&image, 16, 16, expected_child);
            assert_pixel(&image, 28, 16, expected_unclipped);
            assert_pixel(&image, 48, 16, BLUE);
        }
        Ok(())
    }

    #[test]
    fn canvas_samples_an_ordered_filter_chain_and_original_subtree() -> Result<()> {
        use gpui::{
            CanvasCaptureId, CanvasCaptureSampling, CanvasEffectChain, CanvasEffectId,
            CanvasEffectPass, CanvasEffectStage, CanvasStageFormat,
        };
        const CHAIN_HLSL: &str = r#"
            Texture2D<float4> source : register(t0);
            Texture2D<float4> child : register(t1);
            float4 vs_main(uint id : SV_VertexID) : SV_Position {
                const float2 points[3] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};
                return float4(points[id], 0, 1);
            }
            float4 first() : SV_Target {
                float4 base = source.Load(int3(0, 0, 0));
                return float4(base.r * 1.5, 0, 0, base.a * 0.5);
            }
            float4 second() : SV_Target {
                float4 filtered = source.Load(int3(0, 0, 0));
                float4 original = child.Load(int3(0, 0, 0));
                return float4(0, filtered.r * 0.5, original.r, 0.5);
            }
            float4 composite() : SV_Target {
                float4 filtered = source.Load(int3(0, 0, 0));
                return float4(filtered.g, 0, filtered.b, 1);
            }
        "#;
        let stage = |dimension, format, entry: &'static str| CanvasEffectStage {
            size: gpui::size(dimension, dimension),
            format,
            shader_label: entry.into(),
            metal_source: None,
            wgsl_source: None,
            hlsl_source: Some(CHAIN_HLSL.into()),
            vertex_entry: "vs_main".into(),
            fragment_entry: entry.into(),
            uniforms: Vec::new(),
        };
        let child = solid_quad(0., 0., 8., 8., gpui::red());
        let bounds = child.bounds;
        let id = CanvasCaptureId(1);
        let mut renderer = D3D11HeadlessRenderer::new()?;
        for (second, expected) in [("second", [191, 0, 255, 255]), ("missing", RED)] {
            let mut scene = Scene::default();
            let start = scene.begin_canvas_capture();
            scene.insert_primitive(child);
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
                            stage(4, CanvasStageFormat::Rgba16Float, "first"),
                            stage(2, CanvasStageFormat::Rgba8Unorm, second),
                        ],
                        composite: CanvasEffectPass {
                            id: CanvasEffectId(id.0),
                            capture_id: id,
                            bounds,
                            content_mask: ContentMask { bounds },
                            shader_label: "Direct3D Canvas chain".into(),
                            metal_source: None,
                            wgsl_source: None,
                            hlsl_source: Some(CHAIN_HLSL.into()),
                            vertex_entry: "vs_main".into(),
                            fragment_entry: "composite".into(),
                            uniforms: Vec::new(),
                            transparent_overlay: false,
                        },
                    },
                )
                .map_err(anyhow::Error::msg)?;
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, device_size(16, 8))?;
            assert_eq!(image.get_pixel(4, 4).0, expected);
            assert_eq!(image.get_pixel(10, 4).0, BLACK);
        }
        Ok(())
    }

    #[test]
    fn canvas_d3d11_draws_instanced_mesh_with_depth_and_blending() -> Result<()> {
        use gpui::{
            CanvasCaptureId, CanvasCaptureSampling, CanvasEffectChain, CanvasEffectId,
            CanvasEffectPass, CanvasEffectResources, CanvasEffectStage, CanvasMeshDraw,
            CanvasStageFormat,
        };

        let shader = r#"
            Texture2D<float4> stage : register(t0);
            struct Vertex {
                float4 position : SV_Position;
                float4 color : COLOR0;
            };
            Vertex vs_main(uint id : SV_VertexID, uint instance : SV_InstanceID) {
                const float2 positions[3] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};
                Vertex output;
                output.position = float4(positions[id], instance == 0 ? .25f : .75f, 1);
                output.color = instance == 0 ? float4(.5f, 0, 0, .5f) : float4(0, 0, .5f, .5f);
                return output;
            }
            float4 fs_mesh(Vertex vertex) : SV_Target0 { return vertex.color; }
            float4 fs_main(float4 position : SV_Position) : SV_Target0 {
                return stage.Load(int3(position.xy, 0));
            }
        "#;
        let mut renderer = D3D11HeadlessRenderer::new()?;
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
                                wgsl_source: None,
                                hlsl_source: Some(shader.into()),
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
                            wgsl_source: None,
                            hlsl_source: Some(shader.into()),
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
            let image = renderer.render_scene_to_image(&scene, device_size(16, 8))?;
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
    fn canvas_d3d11_samples_shader_data_larger_than_uniform_capacity() -> Result<()> {
        use gpui::{
            CanvasCaptureId, CanvasCaptureSampling, CanvasEffectChain, CanvasEffectId,
            CanvasEffectPass, CanvasShaderBuffer,
        };

        let shader = r#"
            Texture2D<float4> child : register(t0);
            StructuredBuffer<float4> data : register(t3);
            float4 vs_main(uint id : SV_VertexID) : SV_Position {
                const float2 positions[3] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};
                return float4(positions[id] * data[0].w, 0, 1);
            }
            float4 fs_main(float4 position : SV_Position) : SV_Target0 {
                return data[511] * child.Load(int3(position.xy, 0)).r;
            }
        "#;
        let mut renderer = D3D11HeadlessRenderer::new()?;
        let child = solid_quad(0., 0., 8., 8., gpui::red());
        let bounds = child.bounds;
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
            scene.insert_primitive(child);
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
                            wgsl_source: None,
                            hlsl_source: Some(shader.into()),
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
            let image = renderer.render_scene_to_image(&scene, device_size(16, 8))?;
            assert_eq!(image.get_pixel(4, 4).0, pixel);
        }
        Ok(())
    }

    #[test]
    fn canvas_d3d11_reads_intermediate_rgba_once_in_top_origin_order() -> Result<()> {
        use gpui::{
            CanvasCaptureId, CanvasCaptureSampling, CanvasEffectChain, CanvasEffectId,
            CanvasEffectPass, CanvasEffectResources, CanvasEffectStage, CanvasStageFormat,
        };
        let shader = r#"
            float4 vs_main(uint index : SV_VertexID) : SV_Position {
                const float2 positions[] = {float2(-1,-1), float2(3,-1), float2(-1,3)};
                return float4(positions[index], 0, 1);
            }
            float4 fixture(float4 pos : SV_Position) : SV_Target0 {
                return pos.y < 1.0 ? float4(1, 0, 0, 1) : float4(0, 0.5, 1, 0.5);
            }
        "#;
        let mut renderer = D3D11HeadlessRenderer::new()?;
        let viewport = device_size(4, 4);
        let bounds = solid_quad(0., 0., 4., 4., gpui::rgb(0).into()).bounds;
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
                        wgsl_source: None,
                        hlsl_source: Some(shader.into()),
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
                        wgsl_source: None,
                        hlsl_source: Some(shader.into()),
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
    fn canvas_d3d11_routes_earlier_outputs_to_later_passes() -> Result<()> {
        use gpui::{
            CanvasCaptureId, CanvasCaptureSampling, CanvasEffectChain, CanvasEffectId,
            CanvasEffectPass, CanvasEffectResources, CanvasEffectStage, CanvasStageFormat,
        };
        let shader = r#"
            Texture2D<float4> previous : register(t0);
            Texture2D<float4> original : register(t1);
            Texture2D<float4> auxiliary : register(t4);
            Texture2D<float4> detail : register(t5);
            float4 vs_main(uint index : SV_VertexID) : SV_Position {
                const float2 positions[] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};
                return float4(positions[index], 0, 1);
            }
            float4 first() : SV_Target0 {
                return float4(auxiliary.Load(int3(0, 0, 0)).g, 0, 0, 1);
            }
            float4 second() : SV_Target0 { return float4(0, 0, 1, 1); }
            float4 composite() : SV_Target0 {
                return float4(auxiliary.Load(int3(0, 0, 0)).r,
                              original.Load(int3(0, 0, 0)).g,
                              previous.Load(int3(0, 0, 0)).b, 1);
            }
            float4 third() : SV_Target0 {
                return float4(0, auxiliary.Load(int3(0, 0, 0)).r *
                                 detail.Load(int3(0, 0, 0)).b, 0, 1);
            }
            float4 composite_graph() : SV_Target0 {
                return float4(detail.Load(int3(0, 0, 0)).r * original.Load(int3(0, 0, 0)).g,
                              previous.Load(int3(0, 0, 0)).g,
                              auxiliary.Load(int3(0, 0, 0)).b, 1);
            }
        "#;
        let mut renderer = D3D11HeadlessRenderer::new()?;
        let viewport = device_size(8, 4);
        let child = solid_quad(0., 0., 4., 4., gpui::rgb(0x00ff00).into());
        let bounds = child.bounds;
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
                    wgsl_source: None,
                    hlsl_source: Some(shader.into()),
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
                            wgsl_source: None,
                            hlsl_source: Some(shader.into()),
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
    fn canvas_d3d11_generates_scratch_stage_mipmaps() -> Result<()> {
        use gpui::{
            CanvasCaptureId, CanvasCaptureSampling, CanvasEffectChain, CanvasEffectId,
            CanvasEffectPass, CanvasEffectResources, CanvasEffectStage, CanvasStageFormat,
        };
        let shader = r#"
            Texture2D<float4> stage : register(t0);
            SamplerState linearSampler : register(s0);
            float4 vs_main(uint index : SV_VertexID) : SV_Position {
                const float2 positions[] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};
                return float4(positions[index], 0, 1);
            }
            float4 stripes(float4 position : SV_Position) : SV_Target0 {
                return uint(position.x) % 2u == 0u ? float4(254.0 / 255.0, 0, 0, 1) : float4(0, 0, 254.0 / 255.0, 1);
            }
            float4 sample_stage() : SV_Target0 {
                return stage.SampleLevel(linearSampler, float2(0.125, 0.125), 1.0);
            }
        "#;
        let mut renderer = D3D11HeadlessRenderer::new()?;
        let viewport = device_size(8, 4);
        let child = solid_quad(0., 0., 4., 4., gpui::rgb(0x00ff00).into());
        let bounds = child.bounds;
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
                            wgsl_source: None,
                            hlsl_source: Some(shader.into()),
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
                            wgsl_source: None,
                            hlsl_source: Some(shader.into()),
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
    fn canvas_d3d11_history_advances_once_per_step_and_resets_on_absence() -> Result<()> {
        use gpui::{
            CanvasCaptureId, CanvasCaptureSampling, CanvasEffectId, CanvasEffectPass,
            CanvasEffectStage, CanvasStageFormat,
        };

        let shader = r#"
            Texture2D<float4> filtered : register(t0);
            Texture2D<float4> history : register(t2);
            float4 vs_main(uint id : SV_VertexID) : SV_Position {
                const float2 points[3] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};
                return float4(points[id], 0, 1);
            }
            float4 accumulate() : SV_Target {
                return float4(history.Load(int3(0, 0, 0)).r + 0.25, 0, 0, 1);
            }
            float4 composite() : SV_Target {
                return filtered.Load(int3(0, 0, 0));
            }
        "#;
        let child = solid_quad(0., 0., 8., 8., gpui::green());
        let bounds = child.bounds;
        let viewport = device_size(16, 8);
        let id = CanvasCaptureId(9);
        let scene = |generation, step, stage_size, entry| {
            let mut scene = Scene::default();
            let start = scene.begin_canvas_capture();
            scene.insert_primitive(child);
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
                            size: gpui::size(stage_size, stage_size),
                            format: CanvasStageFormat::Rgba16Float,
                            shader_label: "accumulate".into(),
                            metal_source: None,
                            wgsl_source: None,
                            hlsl_source: Some(shader.into()),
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
                            wgsl_source: None,
                            hlsl_source: Some(shader.into()),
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

        let mut renderer = D3D11HeadlessRenderer::new()?;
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
    fn canvas_samples_a_generated_capture_level() -> Result<()> {
        use gpui::{CanvasCaptureId, CanvasCaptureSampling, CanvasEffectId, CanvasEffectPass};

        const MIP_HLSL: &str = r#"
            Texture2D<float4> child : register(t0);
            float4 vs_main(uint id : SV_VertexID) : SV_Position {
                const float2 points[3] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};
                return float4(points[id], 0, 1);
            }
            float4 fs_main() : SV_Target {
                return child.Load(int3(0, 0, 1));
            }
        "#;
        let mut renderer = D3D11HeadlessRenderer::new()?;
        let bounds = solid_quad(0., 0., 4., 4., gpui::black()).bounds;
        let mut scene = Scene::default();
        let start = scene.begin_canvas_capture();
        scene.insert_primitive(solid_quad(0., 0., 1., 4., gpui::rgb(0xfe0000).into()));
        scene.insert_primitive(solid_quad(1., 0., 1., 4., gpui::rgb(0x0000fe).into()));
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
                    shader_label: "Direct3D Canvas mipmap test".into(),
                    metal_source: None,
                    wgsl_source: None,
                    hlsl_source: Some(MIP_HLSL.into()),
                    vertex_entry: "vs_main".into(),
                    fragment_entry: "fs_main".into(),
                    uniforms: Vec::new(),
                    transparent_overlay: false,
                },
                CanvasCaptureSampling::Mipmapped,
            )
            .map_err(anyhow::Error::msg)?;
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, device_size(4, 4))?;
        assert_pixel(&image, 0, 0, [127, 0, 127, 255]);
        Ok(())
    }

    #[test]
    fn headless_renderer_draws_quads_with_distinct_colors() -> Result<()> {
        let mut renderer = D3D11HeadlessRenderer::new()?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::red()));
        scene.insert_primitive(solid_quad(32.0, 0.0, 32.0, 32.0, gpui::blue()));
        scene.finish();

        let image = renderer.render_scene_to_image(&scene, device_size(64, 32))?;
        assert_eq!(image.dimensions(), (64, 32));
        assert_pixel(&image, 8, 16, RED);
        assert_pixel(&image, 24, 16, RED);
        assert_pixel(&image, 40, 16, BLUE);
        assert_pixel(&image, 56, 16, BLUE);
        Ok(())
    }

    #[test]
    fn headless_renderer_captures_each_requested_size() -> Result<()> {
        let mut renderer = D3D11HeadlessRenderer::new()?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(2.0, 2.0, 4.0, 3.0, gpui::red()));
        scene.finish();

        // 13 px rows are 52 bytes, so readback must strip the staging row padding.
        let image = renderer.render_scene_to_image(&scene, device_size(13, 7))?;
        assert_eq!(image.dimensions(), (13, 7));
        assert_pixel(&image, 0, 0, BLACK);
        assert_pixel(&image, 3, 3, RED);
        assert_pixel(&image, 12, 6, BLACK);

        let image = renderer.render_scene_to_image(&scene, device_size(17, 9))?;
        assert_eq!(image.dimensions(), (17, 9));
        assert_pixel(&image, 3, 3, RED);
        assert_pixel(&image, 16, 8, BLACK);

        let image = renderer.render_scene_to_image(&Scene::default(), device_size(13, 7))?;
        assert_eq!(image.dimensions(), (13, 7));
        assert!(image.pixels().all(|pixel| pixel.0 == BLACK));
        Ok(())
    }

    #[test]
    fn headless_renderer_reuses_target_for_same_size() -> Result<()> {
        let mut renderer = D3D11HeadlessRenderer::new()?;

        renderer.render_scene(&Scene::default(), device_size(16, 16))?;
        let first = renderer.render_target();
        assert!(first.is_some());

        renderer.render_scene(&Scene::default(), device_size(16, 16))?;
        assert_eq!(renderer.render_target(), first);

        renderer.render_scene(&Scene::default(), device_size(16, 17))?;
        assert_ne!(renderer.render_target(), first);
        Ok(())
    }

    #[test]
    fn headless_renderer_rejects_invalid_sizes() -> Result<()> {
        let mut renderer = D3D11HeadlessRenderer::new()?;
        let too_large = D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION as i32 + 1;

        for size in [
            device_size(0, 8),
            device_size(8, 0),
            device_size(-1, 8),
            device_size(too_large, 8),
        ] {
            assert!(
                renderer.render_scene(&Scene::default(), size).is_err(),
                "{size:?} should be rejected"
            );
            assert!(
                renderer
                    .render_scene_to_image(&Scene::default(), size)
                    .is_err(),
                "{size:?} should be rejected"
            );
        }

        // Rejection must leave the renderer usable.
        let image = renderer.render_scene_to_image(&Scene::default(), device_size(4, 4))?;
        assert_eq!(image.dimensions(), (4, 4));
        Ok(())
    }

    #[cfg(feature = "bench-support")]
    #[test]
    fn headless_renderer_measures_each_rendered_frame_on_the_gpu() -> Result<()> {
        let mut renderer = D3D11HeadlessRenderer::new()?;

        let mut quad_scene = Scene::default();
        quad_scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::red()));
        quad_scene.finish();

        let mut two_quad_scene = Scene::default();
        two_quad_scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::red()));
        two_quad_scene.insert_primitive(solid_quad(0.0, 0.0, 16.0, 16.0, gpui::blue()));
        two_quad_scene.finish();

        let frame_count = 9;
        for frame in 0..frame_count {
            let scene = if frame % 2 == 0 {
                &quad_scene
            } else {
                &two_quad_scene
            };
            renderer.render_scene(scene, device_size(32, 32))?;
        }
        // Readback frames aren't measured.
        renderer.render_scene_to_image(&quad_scene, device_size(32, 32))?;

        let stats = renderer.take_gpu_stats()?;
        // Frames whose timestamps were disjoint have no time.
        assert!(stats.frame_times.len() <= frame_count);
        assert_eq!(stats.vertex_shader_invocations.len(), frame_count);
        assert_eq!(stats.fragment_shader_invocations.len(), frame_count);
        // Invocations are deterministic, and drawing another quad runs more shaders.
        for (frame, invocations) in stats.vertex_shader_invocations.iter().enumerate() {
            assert_eq!(invocations, &stats.vertex_shader_invocations[frame % 2]);
        }
        if let [quad_frame, two_quad_frame, ..] = stats.vertex_shader_invocations.as_slice() {
            assert!(two_quad_frame > quad_frame && *quad_frame > 0);
        }

        let stats = renderer.take_gpu_stats()?;
        assert!(stats.frame_times.is_empty());
        assert!(stats.vertex_shader_invocations.is_empty());
        Ok(())
    }
}
