//! wgpu renderer.
//!
//! Targets wgpu 0.20.x (pinned `=0.20.1` in `Cargo.toml`). Everything the GPU
//! needs is created **once** at start-up:
//!
//! * five render pipelines (passthrough, scrim, surface, content, text) plus a
//!   line pipeline for debug overlays;
//! * one fixed-capacity instance buffer per draw kind, written with
//!   `Queue::write_buffer` and never re-allocated;
//! * one dynamic-offset uniform buffer holding every panel basis for the frame.
//!
//! Per frame the renderer therefore performs no allocation and no pipeline
//! creation: it uploads at most one camera texture, copies the instance data and
//! issues ~5 + 2·panels draw calls. Present mode is vsync (or immediate when the
//! config asks for it), so the shell runs at the monitor's refresh rate.

use std::sync::Arc;

use winit::window::Window;

use eon_core::font::SdfAtlas;

use crate::scene::{ContentInstance, DrawList, LineVertex, SurfaceInstance, TextInstance};

pub const SURFACE_CAP: usize = 1024;
pub const CONTENT_CAP: usize = 6144;
pub const TEXT_CAP: usize = 12288;
pub const LINE_CAP: usize = 8192;
pub const MAX_BATCHES: usize = 48;
/// Uniform slot stride for the per-panel dynamic offsets. wgpu requires dynamic
/// offsets to be a multiple of `min_uniform_buffer_offset_alignment` (256).
const PANEL_STRIDE: usize = 256;

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Depth state for pipelines that paint *over* the scene and must ignore it
/// (camera passthrough, adaptive scrim, debug lines).
///
/// Every pipeline used in the shared `eon-frame` pass has to declare a
/// depth-stencil state matching the pass attachment. Leaving one out makes wgpu
/// reject the whole pass at draw time ("Render pipeline targets are incompatible
/// with render pass"), which silently produced an empty window — hence the
/// explicit helper and the `pipelines_declare_a_depth_state` test.
fn overlay_depth_state() -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        format: DEPTH_FORMAT,
        depth_write_enabled: false,
        depth_compare: wgpu::CompareFunction::Always,
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameU {
    pub view_proj: [[f32; 4]; 4],
    /// x,y = target px, z = time seconds, w = mirror flag (0/1)
    pub resolution: [f32; 4],
    /// x,y = passthrough NDC scale, z,w reserved
    pub letterbox: [f32; 4],
    /// x = camera aspect, y = dpi scale, z = debug overlays, w reserved
    pub misc: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PanelU {
    pub center: [f32; 4],
    pub right: [f32; 4],
    pub up: [f32; 4],
    pub size: [f32; 4],
}

/// Adapter information surfaced in the inspector.
#[derive(Clone, Debug)]
pub struct GpuInfo {
    pub adapter: String,
    pub backend: String,
    pub format: String,
    pub max_texture: u32,
}

pub struct Gpu {
    surface: wgpu::Surface<'static>,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    size: (u32, u32),
    depth_view: wgpu::TextureView,
    pub info: GpuInfo,

    pass_pipe: wgpu::RenderPipeline,
    scrim_pipe: wgpu::RenderPipeline,
    surface_pipe: wgpu::RenderPipeline,
    content_pipe: wgpu::RenderPipeline,
    text_pipe: wgpu::RenderPipeline,
    line_pipe: wgpu::RenderPipeline,

    frame_bg: wgpu::BindGroup,
    layout0: wgpu::BindGroupLayout,
    panel_bg: wgpu::BindGroup,
    frame_ubo: wgpu::Buffer,
    panel_ubo: wgpu::Buffer,

    camera_tex: wgpu::Texture,
    camera_view: wgpu::TextureView,
    camera_size: (u32, u32),
    camera_sampler: wgpu::Sampler,

    atlas_view: wgpu::TextureView,
    atlas_sampler: wgpu::Sampler,

    surface_buf: wgpu::Buffer,
    content_buf: wgpu::Buffer,
    text_buf: wgpu::Buffer,
    line_buf: wgpu::Buffer,

    pub frames: u64,
}

impl Gpu {
    pub async fn new(window: Arc<Window>, size: (u32, u32), atlas: &SdfAtlas, vsync: bool) -> Result<Gpu, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY, // DX12 + Vulkan (+ Metal on macOS)
            ..Default::default()
        });
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| format!("create_surface: {e}"))?;

        // Log every adapter the machine offers: this is the single most useful
        // line when the renderer refuses to start on someone else's laptop.
        for a in instance.enumerate_adapters(wgpu::Backends::all()) {
            let i = a.get_info();
            logln!(
                "gpu: adapter {:?} [{:?}] {} ({})",
                i.backend,
                i.device_type,
                i.name,
                i.driver
            );
        }

        // Try discrete/performance first, then integrated, then the software
        // rasteriser (WARP) — a laptop without DX12 drivers can still run.
        let attempts = [
            (wgpu::PowerPreference::HighPerformance, false),
            (wgpu::PowerPreference::LowPower, false),
            (wgpu::PowerPreference::LowPower, true),
        ];
        let mut adapter = None;
        for (power, fallback) in attempts {
            adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: power,
                    compatible_surface: Some(&surface),
                    force_fallback_adapter: fallback,
                })
                .await;
            if adapter.is_some() {
                logln!("gpu: selected {power:?} fallback={fallback}");
                break;
            }
        }
        // wgpu 0.20 returns Option<Adapter> here, not Result.
        let adapter = adapter.ok_or_else(|| {
            "no compatible adapter (tried high-performance, low-power and the \
             software rasteriser; the surface may be unrenderable)"
                .to_string()
        })?;

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("eon-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::downlevel_defaults()
                        .using_resolution(adapter.limits()),
                },
                None,
            )
            .await
            .map_err(|e| format!("request_device: {e}"))?;

        // A validation error would otherwise abort the process through wgpu's
        // default handler. Report the first one (log + dialog) and keep going:
        // a wrong picture beats a vanished window.
        {
            let reported = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            device.on_uncaptured_error(Box::new(move |err| {
                let first = !reported.swap(true, std::sync::atomic::Ordering::SeqCst);
                logln!("wgpu: uncaptured error: {err}");
                if first {
                    crate::logging::fatal_dialog(&format!(
                        "GPU validation error.\n\nThe shell keeps running, but the \
                         picture may be wrong or incomplete.\n\n{err}"
                    ));
                }
            }));
        }

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let present_mode = if vsync {
            wgpu::PresentMode::AutoVsync
        } else {
            wgpu::PresentMode::AutoNoVsync
        };
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.0.max(1),
            height: size.1.max(1),
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        // --- shaders ---------------------------------------------------------
        let scene_src = include_str!("../shaders/scene.wgsl");
        let pass_src = include_str!("../shaders/passthrough.wgsl");
        let scene_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("eon-scene.wgsl"),
            source: wgpu::ShaderSource::Wgsl(scene_src.into()),
        });
        let pass_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("eon-passthrough.wgsl"),
            source: wgpu::ShaderSource::Wgsl(pass_src.into()),
        });

        // --- bind group layouts ---------------------------------------------
        let layout0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("eon-frame-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layout1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("eon-panel-layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<PanelU>() as u64),
                },
                count: None,
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("eon-pipeline-layout"),
            bind_group_layouts: &[&layout0, &layout1],
            push_constant_ranges: &[],
        });

        // --- buffers ---------------------------------------------------------
        let frame_ubo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eon-frame-ubo"),
            size: std::mem::size_of::<FrameU>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let panel_ubo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eon-panel-ubo"),
            // One 256-byte slot per panel, not a packed array: the dynamic
            // offsets address slots, so the buffer has to span them.
            size: (PANEL_STRIDE * MAX_BATCHES) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // --- camera texture (1x1 placeholder until the first frame) ----------
        let (camera_tex, camera_view) = make_texture(
            &device,
            2,
            2,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            "eon-camera",
        );
        let black = [0u8, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255];
        upload_texture(&queue, &camera_tex, 2, 2, &black, 8);

        let camera_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("eon-camera-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        // --- glyph atlas -----------------------------------------------------
        let (atlas_tex, atlas_view) = make_texture(
            &device,
            atlas.width.max(1),
            atlas.height.max(1),
            wgpu::TextureFormat::R8Unorm,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            "eon-atlas",
        );
        upload_texture(&queue, &atlas_tex, atlas.width.max(1), atlas.height.max(1), &atlas.data, 1);
        let atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("eon-atlas-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let frame_bg = make_frame_bind_group(
            &device,
            &layout0,
            &frame_ubo,
            &camera_view,
            &camera_sampler,
            &atlas_view,
            &atlas_sampler,
        );
        let panel_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("eon-panel-bg"),
            layout: &layout1,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &panel_ubo,
                    offset: 0,
                    size: wgpu::BufferSize::new(std::mem::size_of::<PanelU>() as u64),
                }),
            }],
        });

        // --- pipelines -------------------------------------------------------
        let pass_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("eon-passthrough"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &pass_mod,
                entry_point: "vs_main",
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(overlay_depth_state()),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &pass_mod,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            multiview: None,
        });

        let surface_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<SurfaceInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &SURFACE_ATTRS,
        };
        let scrim_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("eon-scrim"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &scene_mod,
                entry_point: "vs_surface",
                buffers: std::slice::from_ref(&surface_layout),
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(overlay_depth_state()),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &scene_mod,
                entry_point: "fs_surface",
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            multiview: None,
        });
        let surface_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("eon-surface"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &scene_mod,
                entry_point: "vs_surface",
                buffers: std::slice::from_ref(&surface_layout),
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &scene_mod,
                entry_point: "fs_surface",
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            multiview: None,
        });

        let content_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<ContentInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &CONTENT_ATTRS,
        };
        let content_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("eon-content"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &scene_mod,
                entry_point: "vs_content",
                buffers: std::slice::from_ref(&content_layout),
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &scene_mod,
                entry_point: "fs_content",
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            multiview: None,
        });

        let text_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<TextInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &TEXT_ATTRS,
        };
        let text_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("eon-text"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &scene_mod,
                entry_point: "vs_text",
                buffers: std::slice::from_ref(&text_layout),
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &scene_mod,
                entry_point: "fs_text",
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            multiview: None,
        });

        let line_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<LineVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &LINE_ATTRS,
        };
        let line_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("eon-line"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &scene_mod,
                entry_point: "vs_line",
                buffers: std::slice::from_ref(&line_layout),
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: Some(overlay_depth_state()),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &scene_mod,
                entry_point: "fs_line",
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            multiview: None,
        });

        // --- fixed-capacity instance buffers ---------------------------------
        let surface_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eon-surface-instances"),
            size: (std::mem::size_of::<SurfaceInstance>() * SURFACE_CAP) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let content_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eon-content-instances"),
            size: (std::mem::size_of::<ContentInstance>() * CONTENT_CAP) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let text_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eon-text-instances"),
            size: (std::mem::size_of::<TextInstance>() * TEXT_CAP) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let line_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eon-line-vertices"),
            size: (std::mem::size_of::<LineVertex>() * LINE_CAP) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let depth_view = make_depth(&device, config.width, config.height);

        let adapter_info = adapter.get_info();
        let info = GpuInfo {
            adapter: adapter_info.name.clone(),
            backend: format!("{:?}", adapter_info.backend),
            format: format!("{format:?}"),
            max_texture: adapter.limits().max_texture_dimension_2d,
        };
        drop(adapter);

        Ok(Gpu {
            surface,
            device,
            queue,
            config,
            size,
            depth_view,
            info,
            pass_pipe,
            scrim_pipe,
            surface_pipe,
            content_pipe,
            text_pipe,
            line_pipe,
            frame_bg,
            layout0,
            panel_bg,
            frame_ubo,
            panel_ubo,
            camera_tex,
            camera_view,
            camera_size: (2, 2),
            camera_sampler,
            atlas_view,
            atlas_sampler,
            surface_buf,
            content_buf,
            text_buf,
            line_buf,
            frames: 0,
        })
    }

    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    pub fn resize(&mut self, size: (u32, u32)) {
        let w = size.0.max(1);
        let h = size.1.max(1);
        if (w, h) == (self.config.width, self.config.height) {
            return;
        }
        self.config.width = w;
        self.config.height = h;
        self.size = (w, h);
        self.surface.configure(&self.device, &self.config);
        self.depth_view = make_depth(&self.device, w, h);
    }

    /// Recreate the swap chain (used after a lost/outdated surface).
    pub fn reconfigure(&mut self) {
        self.surface.configure(&self.device, &self.config);
    }

    /// Upload a canonical RGBA8 frame; recreates the texture only when the
    /// capture resolution actually changes.
    pub fn upload_camera(&mut self, width: u32, height: u32, rgba: &[u8]) {
        if width == 0 || height == 0 {
            return;
        }
        if (width, height) != self.camera_size {
            let (tex, view) = make_texture(
                &self.device,
                width,
                height,
                wgpu::TextureFormat::Rgba8UnormSrgb,
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                "eon-camera",
            );
            // Keep the half-written state invisible: swap texture and bind group
            // together, before any draw that could sample it.
            self.camera_tex = tex;
            self.camera_view = view;
            self.camera_size = (width, height);
            self.frame_bg = make_frame_bind_group(
                &self.device,
                &self.layout0,
                &self.frame_ubo,
                &self.camera_view,
                &self.camera_sampler,
                &self.atlas_view,
                &self.atlas_sampler,
            );
        }
        upload_texture(&self.queue, &self.camera_tex, width, height, rgba, 4);
    }

    /// Draw one frame.
    pub fn render(&mut self, frame: FrameU, draw: &DrawList) -> Result<(), wgpu::SurfaceError> {
        self.queue.write_buffer(&self.frame_ubo, 0, crate::bytes::one(&frame));

        // Panel uniforms (dynamic offsets, 256-byte stride).
        let batches = draw.batches.len().min(MAX_BATCHES);
        for (i, b) in draw.batches.iter().take(batches).enumerate() {
            let panel = PanelU {
                center: [b.center.x, b.center.y, b.center.z, b.scale],
                right: [b.right.x, b.right.y, b.right.z, 0.0],
                up: [b.up.x, b.up.y, b.up.z, 0.0],
                size: [b.half.x, b.half.y, b.opacity, 0.0],
            };
            // One uniform slot per panel, PANEL_STRIDE bytes apart: the bind
            // group is bound with `i * PANEL_STRIDE` as the dynamic offset, so
            // writing the structs densely from offset 0 would feed every panel
            // after the first somebody else's transform.
            self.queue.write_buffer(
                &self.panel_ubo,
                (i as u64) * PANEL_STRIDE as u64,
                crate::bytes::one(&panel),
            );
        }

        let n_surface = draw.surfaces.len().min(SURFACE_CAP);
        let n_content = draw.content.len().min(CONTENT_CAP);
        let n_text = draw.text.len().min(TEXT_CAP);
        let n_line = (draw.lines.len().min(LINE_CAP)) & !1;
        let n_scrim = (draw.scrim_count as usize).min(n_surface);

        if n_surface > 0 {
            self.queue.write_buffer(&self.surface_buf, 0, crate::bytes::as_bytes(&draw.surfaces[..n_surface]));
        }
        if n_content > 0 {
            self.queue.write_buffer(&self.content_buf, 0, crate::bytes::as_bytes(&draw.content[..n_content]));
        }
        if n_text > 0 {
            self.queue.write_buffer(&self.text_buf, 0, crate::bytes::as_bytes(&draw.text[..n_text]));
        }
        if n_line > 1 {
            self.queue.write_buffer(&self.line_buf, 0, crate::bytes::as_bytes(&draw.lines[..n_line]));
        }

        let out = self.surface.get_current_texture()?;
        let view = out.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("eon-frame"),
        });
        {
            let clear = wgpu::Color { r: 0.012, g: 0.013, b: 0.017, a: 1.0 };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("eon-main"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            // 1. camera passthrough
            pass.set_pipeline(&self.pass_pipe);
            pass.set_bind_group(0, &self.frame_bg, &[]);
            pass.draw(0..3, 0..1);

            // 2. adaptive scrims (no depth, drawn before any panel)
            if n_scrim > 0 {
                pass.set_pipeline(&self.scrim_pipe);
                pass.set_bind_group(0, &self.frame_bg, &[]);
                pass.set_vertex_buffer(0, self.surface_buf.slice(..));
                pass.draw(0..6, 0..(n_scrim as u32));
            }

            // 3. panel surfaces, back to front
            if n_surface > n_scrim {
                pass.set_pipeline(&self.surface_pipe);
                pass.set_bind_group(0, &self.frame_bg, &[]);
                pass.set_vertex_buffer(0, self.surface_buf.slice(..));
                let first = n_scrim as u32;
                let count = (n_surface - n_scrim) as u32;
                pass.draw(0..6, first..(first + count));
            }

            // 4. per-panel content + text (one dynamic uniform offset each)
            pass.set_bind_group(0, &self.frame_bg, &[]);
            pass.set_vertex_buffer(0, self.content_buf.slice(..));
            for (i, b) in draw.batches.iter().take(batches).enumerate() {
                let offset = (i * PANEL_STRIDE) as u32;
                pass.set_bind_group(1, &self.panel_bg, &[offset]);
                if b.content.1 > 0 {
                    pass.set_pipeline(&self.content_pipe);
                    pass.draw(0..6, b.content.0..(b.content.0 + b.content.1));
                }
                if b.text.1 > 0 {
                    pass.set_pipeline(&self.text_pipe);
                    pass.set_vertex_buffer(0, self.text_buf.slice(..));
                    pass.draw(0..6, b.text.0..(b.text.0 + b.text.1));
                    pass.set_vertex_buffer(0, self.content_buf.slice(..));
                }
            }

            // 5. debug / stroke lines, on top of everything
            if n_line > 1 {
                pass.set_pipeline(&self.line_pipe);
                pass.set_bind_group(0, &self.frame_bg, &[]);
                pass.set_vertex_buffer(0, self.line_buf.slice(..));
                pass.draw(0..(n_line as u32), 0..1);
            }
        }
        self.queue.submit(Some(encoder.finish()));
        out.present();
        self.frames = self.frames.wrapping_add(1);
        Ok(())
    }
}

fn make_frame_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    frame_ubo: &wgpu::Buffer,
    camera: &wgpu::TextureView,
    camera_sampler: &wgpu::Sampler,
    atlas: &wgpu::TextureView,
    atlas_sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("eon-frame-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: frame_ubo.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(camera) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(camera_sampler) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(atlas) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(atlas_sampler) },
        ],
    })
}

fn make_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
    label: &str,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: width.max(1), height: height.max(1), depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn make_depth(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
    let (_, view) = make_texture(
        device,
        width,
        height,
        DEPTH_FORMAT,
        wgpu::TextureUsages::RENDER_ATTACHMENT,
        "eon-depth",
    );
    view
}

fn upload_texture(
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    width: u32,
    height: u32,
    data: &[u8],
    bytes_per_pixel: u32,
) {
    let bpp = bytes_per_pixel.max(1);
    let tight = width * bpp;
    // wgpu requires 256-byte row alignment for `write_texture`.
    let padded = tight.div_ceil(256) * 256;
    if padded == tight {
        queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(tight),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        return;
    }
    // Pad into a scratch buffer only for widths that need it.
    let mut scratch = vec![0u8; padded as usize * height as usize];
    for y in 0..height as usize {
        let src = y * tight as usize;
        let dst = y * padded as usize;
        let n = tight as usize;
        if src + n <= data.len() {
            scratch[dst..dst + n].copy_from_slice(&data[src..src + n]);
        }
    }
    queue.write_texture(
        wgpu::ImageCopyTexture {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &scratch,
        wgpu::ImageDataLayout {
            offset: 0,
            bytes_per_row: Some(padded),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );
}

const SURFACE_ATTRS: [wgpu::VertexAttribute; 8] = wgpu::vertex_attr_array![
    0 => Float32x3,
    1 => Float32x3,
    2 => Float32x3,
    3 => Float32x2,
    4 => Float32,
    5 => Float32x4,
    6 => Float32x4,
    7 => Float32x4
];

const CONTENT_ATTRS: [wgpu::VertexAttribute; 8] = wgpu::vertex_attr_array![
    0 => Float32x2,
    1 => Float32x2,
    2 => Float32,
    3 => Float32,
    4 => Float32x4,
    5 => Float32x4,
    6 => Float32x4,
    7 => Float32x2
];

const TEXT_ATTRS: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
    0 => Float32x2,
    1 => Float32x2,
    2 => Float32x4,
    3 => Float32x4,
    4 => Float32x2
];

const LINE_ATTRS: [wgpu::VertexAttribute; 2] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x4];

/// Build the perspective matrix used for every world-space draw.
///
/// `aspect` must be the **display** aspect: the ray used for gestures is built
/// from the *camera* aspect, and the passthrough quad is letterboxed to the
/// camera aspect, so the two agree exactly (see `CameraModel::normalized_to_ray`
/// and `PassthroughLayout::contain`).
/// Column-major, right-handed, looking down `-z`, depth in `0..1`.
pub fn perspective(fov_y_deg: f32, aspect: f32, near: f32, far: f32) -> [[f32; 4]; 4] {
    let f = 1.0 / (fov_y_deg.to_radians() * 0.5).tan();
    let a = aspect.max(1e-4);
    let nf = 1.0 / (near - far);
    [
        [f / a, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, far * nf, -1.0],
        [0.0, 0.0, near * far * nf, 0.0],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use eon_core::geom::{CameraModel, MirrorPolicy, Point, Vec3};

    #[test]
    fn uniform_layouts_match_the_shader() {
        assert_eq!(core::mem::size_of::<FrameU>(), 112);
        assert_eq!(core::mem::size_of::<PanelU>(), 64);
        // Dynamic uniform offsets must be 256-byte aligned, and every panel
        // slot has to fit inside its stride.
        assert!(PANEL_STRIDE % core::mem::align_of::<PanelU>() == 0);
        assert!(core::mem::size_of::<PanelU>() <= PANEL_STRIDE);
    }

    /// Column-major clip-space transform used by the tests below.
    fn project(m: [[f32; 4]; 4], p: Vec3) -> (f32, f32, f32) {
        let x = m[0][0] * p.x + m[1][0] * p.y + m[2][0] * p.z + m[3][0];
        let y = m[0][1] * p.x + m[1][1] * p.y + m[2][1] * p.z + m[3][1];
        let w = m[0][3] * p.x + m[1][3] * p.y + m[2][3] * p.z + m[3][3];
        (x / w, y / w, w)
    }

    /// The gesture ray and the projection must agree: a hand at the right edge
    /// of the frame has to render at the right edge of the video rect.
    #[test]
    fn ray_and_projection_agree_on_fov_and_aspect() {
        let cam = CameraModel::new(1280, 720, MirrorPolicy::Off).with_fov(55.0);
        let aspect = cam.aspect();
        let m = perspective(cam.fov_y_deg, aspect, 0.04, 4.0);
        // Right edge, vertical centre.
        let ray = cam.normalized_to_ray(Point::new(1.0, 0.5));
        let p = ray.at(1.0 / -ray.dir.z);
        let (x, y, w) = project(m, Vec3::new(p.v.x, p.v.y, -1.0));
        assert!(w > 0.0, "point must be in front of the camera");
        assert!((x - 1.0).abs() < 1e-4, "ndc.x = {x}");
        assert!(y.abs() < 1e-4, "ndc.y = {y}");

        // Top edge, horizontal centre.
        let ray = cam.normalized_to_ray(Point::new(0.5, 0.0));
        let p = ray.at(1.0 / -ray.dir.z);
        let (x, y, _) = project(m, Vec3::new(p.v.x, p.v.y, -1.0));
        assert!(x.abs() < 1e-4);
        assert!((y - 1.0).abs() < 1e-4, "ndc.y = {y}");
    }

    #[test]
    fn depth_is_in_the_unit_range_for_visible_panels() {
        let cam = CameraModel::new(1280, 720, MirrorPolicy::Off);
        let m = perspective(cam.fov_y_deg, cam.aspect(), 0.04, 4.0);
        for z in [-0.45f32, -0.8, -1.6] {
            let (_, _, w) = project(m, Vec3::new(0.0, 0.0, z));
            // Reconstruct ndc depth: clip.z / clip.w
            let clip_z = m[2][2] * z + m[3][2];
            let ndc_z = clip_z / w;
            assert!(ndc_z > 0.0 && ndc_z < 1.0, "z={z} ndc_z={ndc_z}");
        }
    }

    /// `naga` is wgpu's own shader compiler, so this validates the WGSL with
    /// exactly the front end the driver will use. Without this test a broken
    /// shader is only discovered by the user, whose window simply vanishes.
    fn naga_validate(name: &str, src: &str) {
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(m) => m,
            Err(e) => panic!("{name}: WGSL parse error:\n{}", e.emit_to_string(src)),
        };
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        if let Err(e) = validator.validate(&module) {
            panic!("{name}: WGSL validation error:\n{}", e.emit_to_string(src));
        }
    }

    #[test]
    fn shaders_parse_and_validate() {
        naga_validate("scene.wgsl", include_str!("../shaders/scene.wgsl"));
        naga_validate("passthrough.wgsl", include_str!("../shaders/passthrough.wgsl"));
    }

    /// The `eon-frame` pass always carries a `Depth32Float` attachment, and wgpu
    /// rejects any pipeline in it that omits the depth-stencil state (the error
    /// surfaced at draw time and blanked the whole frame). A pipeline
    /// constructor here has no way to test this without a GPU, so check the
    /// source: no pipeline descriptor may leave the depth state unwired.
    #[test]
    fn pipelines_declare_a_depth_state() {
        let src = include_str!("gpu.rs");
        // Assembled at run time so this assertion does not match itself.
        let needle = ["depth_stencil", ": None"].concat();
        assert!(
            !src.contains(&needle),
            "every pipeline used in the eon-frame pass must declare the depth \
             attachment (use overlay_depth_state() for pass-through painters)"
        );
        assert_eq!(overlay_depth_state().format, DEPTH_FORMAT);
        assert!(!overlay_depth_state().depth_write_enabled);
    }
}
