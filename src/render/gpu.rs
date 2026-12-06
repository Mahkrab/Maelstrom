//! Graphics resources are presentation-owned. The same scene pass accepts a surface
//! view or a caller-owned texture view; window creation stays outside rendering.

use super::{
    BoundaryLines, Camera, ParticleRenderer, RenderError,
    camera::{dot, position, sub},
    particle::{adaptive_level, projected_radius, sphere_mesh},
};
use crate::scene::Particle;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;
use wgpu::util::DeviceExt;

/// CPU wall intervals within one draw. Submission can include driver backpressure;
/// these intervals do not measure GPU execution or display scan-out.
#[derive(Clone, Copy, Debug, Default)]
pub struct DrawTimings {
    /// Camera conversion, validation, colours and particle packing.
    pub prepare_s: f64,
    /// Graphics buffer creation and upload calls.
    pub upload_s: f64,
    /// Command encoding, queue submission and asynchronous error polling.
    pub submit_s: f64,
}

// Mesa's D3D12 driver registers thread-local cleanup callbacks. Keep its loader
// alive until process exit so a rendering thread cannot unload those callbacks
// before its own thread-local destructors run. Devices remain independently owned.
static GRAPHICS_LOADER: OnceLock<wgpu::Instance> = OnceLock::new();

/// Explicit selection among graphics adapters of the requested device class.
#[derive(Clone, Copy, Debug, Default)]
pub struct GraphicsSelection {
    /// Zero-based index within hardware or software adapters, enumerated at launch.
    pub index: usize,
    /// Require a software/CPU adapter. Hardware selection never falls back to it.
    pub software: bool,
}

/// A scene to draw from immutable accepted data.
pub struct DrawScene<'a> {
    /// Accepted particles, in ascending identity order.
    pub particles: &'a [Particle],
    /// Frozen initial plane outlines.
    pub boundaries: &'a BoundaryLines,
    /// Display particle radius in metres.
    pub radius_m: f64,
    /// Presentation camera.
    pub camera: &'a Camera,
    /// Fixed colour or energy interval selected for this presentation.
    pub colours: &'a crate::presentation::ParticleColours,
    /// Physical particle mass in kilograms, used only for energy colouring.
    pub particle_mass_kg: f32,
    /// Actual non-zero drawable width.
    pub width: u32,
    /// Actual non-zero drawable height.
    pub height: u32,
}

#[derive(Default)]
struct VertexUpload {
    buffer: Option<wgpu::Buffer>,
    bytes: Vec<u8>,
}

impl VertexUpload {
    fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        values: &[f32],
    ) -> Result<&wgpu::Buffer, RenderError> {
        let values = if values.is_empty() {
            &[0.0; 3][..]
        } else {
            values
        };
        let size = values
            .len()
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| RenderError("graphics buffer overflow".into()))?;
        let limit = device.limits().max_buffer_size;
        if size as u64 > limit {
            return Err(RenderError("geometry exceeds graphics buffer limit".into()));
        }
        // Keep the most recently uploaded bytes to skip writes on identical redraws.
        let changed = self.bytes.len() != size
            || self
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .zip(values)
                .any(|(bytes, value)| *bytes != value.to_ne_bytes());
        if changed {
            self.bytes
                .try_reserve(size.saturating_sub(self.bytes.len()))
                .map_err(|e| RenderError(format!("graphics upload allocation: {e}")))?;
            self.bytes.clear();
            for value in values {
                self.bytes.extend_from_slice(&value.to_ne_bytes());
            }
        }
        let grow = self
            .buffer
            .as_ref()
            .is_none_or(|buffer| buffer.size() < size as u64);
        if grow {
            let capacity = (size as u64)
                .checked_next_power_of_two()
                .unwrap_or(limit)
                .min(limit);
            self.buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: capacity,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let buffer = self.buffer.as_ref().expect("vertex buffer was allocated");
        if changed || grow {
            queue.write_buffer(buffer, 0, &self.bytes);
        }
        Ok(buffer)
    }
}

#[derive(Default)]
struct FrameUploads {
    uniform: Vec<u8>,
    centres: VertexUpload,
    lines: VertexUpload,
    overlay: VertexUpload,
}

/// Optional graphics resources, with no solver or CUDA context ownership.
pub struct Graphics {
    /// Logical graphics device for caller-owned surface/offscreen resources.
    pub device: wgpu::Device,
    /// Graphics submission queue, separate from simulation execution.
    pub queue: wgpu::Queue,
    /// Selected graphics adapter and driver context.
    pub adapter_info: wgpu::AdapterInfo,
    /// Selected adapter, retained for surface capability queries.
    pub adapter: wgpu::Adapter,
    uniform: wgpu::Buffer,
    bind: wgpu::BindGroup,
    sphere: wgpu::RenderPipeline,
    impostor: wgpu::RenderPipeline,
    particle_renderer: ParticleRenderer,
    lines: wgpu::RenderPipeline,
    overlay: wgpu::RenderPipeline,
    meshes: [ParticleMesh; 3],
    quad: ParticleMesh,
    uploads: Mutex<FrameUploads>,
    failure: Arc<Mutex<Option<String>>>,
}
impl Graphics {
    /// Enables Vulkan and OpenGL ES, including WSLg's accelerated D3D12 driver.
    pub fn instance() -> wgpu::Instance {
        Self::instance_with_descriptor(wgpu::InstanceDescriptor::new_without_display_handle())
    }
    pub(crate) fn instance_with_descriptor(descriptor: wgpu::InstanceDescriptor) -> wgpu::Instance {
        let create = |descriptor| {
            wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
                ..descriptor
            })
        };
        GRAPHICS_LOADER
            .get_or_init(|| create(wgpu::InstanceDescriptor::new_without_display_handle()));
        // Each caller needs its own EGL context; sharing the retained loader's
        // context between rendering threads can fail with EGL_BAD_ACCESS.
        create(descriptor)
    }
    /// Acquires exactly the selected adapter and compiles shared scene pipelines.
    /// Software rendering is never an implicit fallback from hardware selection.
    pub async fn new(
        instance: &wgpu::Instance,
        selection: GraphicsSelection,
        surface: Option<&wgpu::Surface<'_>>,
        format: wgpu::TextureFormat,
    ) -> Result<Self, RenderError> {
        let adapter = Self::select_adapter(instance, selection, surface).await?;
        Self::from_adapter(adapter, surface, format).await
    }
    pub(crate) async fn select_adapter(
        instance: &wgpu::Instance,
        selection: GraphicsSelection,
        surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<wgpu::Adapter, RenderError> {
        let mut adapters = instance
            .enumerate_adapters(wgpu::Backends::VULKAN | wgpu::Backends::GL)
            .await;
        // Prefer native Vulkan when both APIs expose hardware. A usable WSLg
        // OpenGL adapter still takes precedence over CPU Vulkan rendering.
        adapters.sort_by_key(|a| a.get_info().backend != wgpu::Backend::Vulkan);
        let adapter = adapters.into_iter()
            .filter(|a| (a.get_info().device_type == wgpu::DeviceType::Cpu) == selection.software)
            .filter(|a| surface.is_none_or(|s| a.is_surface_supported(s)))
            .nth(selection.index)
            .ok_or_else(|| {
                RenderError(format!(
                "Vulkan/OpenGL {} adapter {} unavailable; software rendering requires --software explicitly",
                if selection.software { "software" } else { "hardware" }, selection.index
                ))
            })?;
        Ok(adapter)
    }
    pub(crate) async fn from_adapter(
        adapter: wgpu::Adapter,
        surface: Option<&wgpu::Surface<'_>>,
        format: wgpu::TextureFormat,
    ) -> Result<Self, RenderError> {
        if !format.is_srgb() {
            return Err(RenderError("drawing requires an sRGB colour target".into()));
        }
        if let Some(surface) = surface
            && !adapter.is_surface_supported(surface)
        {
            return Err(RenderError(
                "selected graphics adapter does not support this window surface".into(),
            ));
        }
        let adapter_info = adapter.get_info();
        let limits = wgpu::Limits {
            max_texture_dimension_2d: 8192.min(adapter.limits().max_texture_dimension_2d),
            max_buffer_size: adapter.limits().max_buffer_size,
            // Drawing needs no compute resources. Requiring their default
            // limits would reject otherwise usable OpenGL ES 3.0 adapters.
            ..wgpu::Limits::downlevel_webgl2_defaults()
        };
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("particle viewer"),
                required_limits: limits,
                ..Default::default()
            })
            .await
            .map_err(|e| RenderError(format!("graphics device: {e}")))?;
        let failure = Arc::new(Mutex::new(None));
        let errors = failure.clone();
        device.on_uncaptured_error(Arc::new(move |e| {
            *errors.lock().unwrap_or_else(|e| e.into_inner()) =
                Some(format!("graphics device error: {e}"));
        }));
        let lost = failure.clone();
        device.set_device_lost_callback(move |reason, message| {
            *lost.lock().unwrap_or_else(|e| e.into_inner()) = Some(format!(
                "graphics device unavailable: {reason:?}: {message}"
            ));
        });
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera"),
            size: 112,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("accepted particles"),
            source: wgpu::ShaderSource::Wgsl(include_str!("particles.wgsl").into()),
        });
        let targets = [Some(wgpu::ColorTargetState {
            format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let vertex = wgpu::VertexBufferLayout {
            array_stride: 12,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0=>Float32x3],
        };
        let instance_layout = wgpu::VertexBufferLayout {
            array_stride: 16,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![1=>Float32x3,2=>Float32],
        };
        let make_pipeline =
            |entry, fragment, topology, buffers: &[Option<wgpu::VertexBufferLayout<'_>>]| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some(entry),
                        compilation_options: Default::default(),
                        buffers,
                    },
                    primitive: wgpu::PrimitiveState {
                        topology,
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::LessEqual),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(fragment),
                        compilation_options: Default::default(),
                        targets: &targets,
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            };
        let sphere = make_pipeline(
            "sphere",
            "particle_colour",
            wgpu::PrimitiveTopology::TriangleList,
            &[Some(vertex.clone()), Some(instance_layout.clone())],
        );
        let impostor = make_pipeline(
            "impostor",
            "impostor_colour",
            wgpu::PrimitiveTopology::TriangleList,
            &[Some(vertex.clone()), Some(instance_layout)],
        );
        let lines = make_pipeline(
            "line",
            "line_colour",
            wgpu::PrimitiveTopology::LineList,
            &[Some(vertex)],
        );
        let overlay_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("diagnostic overlay"),
            source: wgpu::ShaderSource::Wgsl(include_str!("overlay.wgsl").into()),
        });
        let overlay = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("overlay"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &overlay_shader,
                entry_point: Some("overlay"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 20,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0=>Float32x2,1=>Float32x3],
                })],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &overlay_shader,
                entry_point: Some("colour"),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            multiview_mask: None,
            cache: None,
        });
        let meshes = [(16, 12), (12, 8), (8, 6)].map(|(lon, lat)| {
            let (vertices, indices) = sphere_mesh(lon, lat);
            ParticleMesh::new(&device, &vertices, &indices)
        });
        let quad = ParticleMesh::new(
            &device,
            &[
                -1.0, -1.0, 0.0, 1.0, -1.0, 0.0, -1.0, 1.0, 0.0, 1.0, 1.0, 0.0,
            ],
            &[0, 1, 2, 2, 1, 3],
        );
        if let Some(error) = scope.pop().await {
            return Err(RenderError(format!("graphics pipeline: {error}")));
        }
        Ok(Self {
            device,
            queue,
            adapter_info,
            adapter,
            uniform,
            bind,
            sphere,
            impostor,
            particle_renderer: ParticleRenderer::Indexed,
            lines,
            overlay,
            meshes,
            quad,
            uploads: Mutex::new(FrameUploads::default()),
            failure,
        })
    }
    /// Selects opaque particle geometry without changing accepted data or camera.
    /// Graphics created for offscreen output retain indexed rendering unless selected.
    pub fn set_particle_renderer(&mut self, renderer: ParticleRenderer) {
        self.particle_renderer = renderer;
    }
    /// Current requested representation; near-plane intersections use the indexed fallback.
    pub fn particle_renderer(&self) -> ParticleRenderer {
        self.particle_renderer
    }
    /// Returns a retained asynchronous graphics failure, if one was reported.
    pub fn check(&self) -> Result<(), RenderError> {
        self.device
            .poll(wgpu::PollType::Poll)
            .map_err(|e| RenderError(format!("graphics device polling: {e}")))?;
        if let Some(error) = self
            .failure
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        {
            Err(RenderError(error))
        } else {
            Ok(())
        }
    }
    /// Creates a matching single-sample depth target after checking device limits.
    pub fn depth(&self, width: u32, height: u32) -> Result<wgpu::Texture, RenderError> {
        let limit = self.device.limits().max_texture_dimension_2d;
        if width == 0 || height == 0 || width > limit || height > limit {
            return Err(RenderError(format!(
                "drawable dimensions exceed graphics limit {limit}"
            )));
        }
        Ok(self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("scene depth"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        }))
    }
    /// Draws opaque spheres and clipped plane outlines into a supplied sRGB view.
    /// Overlay vertices are clip-space XY followed by linear RGB, five floats each.
    pub fn draw(
        &self,
        target: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        scene: &DrawScene<'_>,
        overlay: &[f32],
    ) -> Result<(), RenderError> {
        self.draw_timed(target, depth, scene, overlay).map(|_| ())
    }
    /// Submits the same scene while reporting host elapsed time for preparation,
    /// vertex uploads and submission. Device execution can continue after return.
    pub fn draw_timed(
        &self,
        target: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        scene: &DrawScene<'_>,
        overlay: &[f32],
    ) -> Result<DrawTimings, RenderError> {
        let start = Instant::now();
        self.check()?;
        scene
            .camera
            .validate(f64::from(scene.width) / f64::from(scene.height))?;
        if !overlay.len().is_multiple_of(15) {
            return Err(RenderError(
                "overlay must contain complete triangles".into(),
            ));
        }
        let (right, up, forward, distance) = scene.camera.basis()?;
        // Subtract the eye in f64 before scaling into the shader's coordinate
        // system. Radius and clip planes use the same eye-to-target scale.
        let convert = |p| -> Result<[f32; 3], RenderError> {
            let d = sub(p, scene.camera.eye_m);
            let result = [
                dot(d, right) / distance,
                dot(d, up) / distance,
                dot(d, forward) / distance,
            ]
            .map(|x| x as f32);
            if !result.into_iter().all(f32::is_finite) {
                return Err(RenderError("view-relative geometry is not finite".into()));
            }
            Ok(result)
        };
        if !scene.radius_m.is_finite() || scene.radius_m <= 0.0 {
            return Err(RenderError("invalid display radius".into()));
        }
        let radius = (scene.radius_m / distance) as f32;
        if !radius.is_finite() || radius == 0.0 {
            return Err(RenderError("display radius cannot be represented".into()));
        }
        let fy = 1.0 / (scene.camera.vertical_fov_deg.to_radians() / 2.0).tan();
        let near = scene.camera.near_m / distance;
        let far = scene.camera.far_m / distance;
        let mut uniform = vec![
            (fy * f64::from(scene.height) / f64::from(scene.width)) as f32,
            fy as f32,
            (far / (far - near)) as f32,
            (-near * far / (far - near)) as f32,
        ];
        for v in [right, up, forward] {
            uniform.extend(v.map(|x| x as f32));
            uniform.push(0.0);
        }
        uniform.extend([0.0, 0.0, 0.0, radius]);
        let colours = scene.colours.prepare(f64::from(scene.particle_mass_kg))?;
        let (low, high) = colours.endpoints();
        for endpoint in [low, high] {
            uniform.extend(endpoint);
            uniform.push(0.0);
        }
        // Keep writes and their consuming submission ordered even if callers
        // share this Graphics instance. The queue orders reuse across draws.
        let mut uploads = self.uploads.lock().unwrap_or_else(|e| e.into_inner());
        let uniform = bytes(&uniform);
        if uploads.uniform != uniform {
            self.queue.write_buffer(&self.uniform, 0, &uniform);
            uploads.uniform = uniform;
        }
        if scene
            .particles
            .windows(2)
            .any(|p| p[0].identity >= p[1].identity)
        {
            return Err(RenderError(
                "drawing requires ascending particle identities".into(),
            ));
        }
        let count = u32::try_from(scene.particles.len())
            .map_err(|_| RenderError("particle draw count exceeds u32".into()))?;
        let centre_count = scene
            .particles
            .len()
            .checked_mul(4)
            .ok_or_else(|| RenderError("particle draw capacity overflow".into()))?;
        let centre_bytes = centre_count
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| RenderError("particle draw byte size overflow".into()))?;
        if centre_bytes as u64 > self.device.limits().max_buffer_size {
            return Err(RenderError(format!(
                "particle geometry needs {centre_bytes} bytes; graphics buffer limit is {}",
                self.device.limits().max_buffer_size
            )));
        }
        let mut centres = Vec::new();
        centres
            .try_reserve_exact(centre_count)
            .map_err(|e| RenderError(format!("particle draw allocation: {e}")))?;
        let mut indexed_fallback = false;
        let mut maximum_radius_px = 0.0_f64;
        for particle in scene.particles {
            let centre = convert(position(particle))?;
            if self.particle_renderer != ParticleRenderer::Indexed {
                indexed_fallback |= f64::from(centre[2] - radius) <= near;
                if self.particle_renderer == ParticleRenderer::Impostor {
                    let extent = centre.into_iter().map(f32::abs).fold(0.0, f32::max);
                    indexed_fallback |= extent > 1e10 || radius <= extent * 1e-7;
                }
                if self.particle_renderer == ParticleRenderer::Adaptive {
                    maximum_radius_px =
                        maximum_radius_px.max(projected_radius(centre, radius, fy, scene.height));
                }
            }
            centres.extend(centre);
            centres.push(colours.fraction(particle)?);
        }
        let mesh_level = if indexed_fallback {
            0
        } else {
            match self.particle_renderer {
                ParticleRenderer::Indexed | ParticleRenderer::Impostor => 0,
                ParticleRenderer::Low => 2,
                ParticleRenderer::Adaptive => adaptive_level(maximum_radius_px),
            }
        };
        let use_impostor =
            self.particle_renderer == ParticleRenderer::Impostor && !indexed_fallback;
        let particle_mesh = if use_impostor {
            &self.quad
        } else {
            &self.meshes[mesh_level]
        };
        let lines = scene
            .boundaries
            .vertices_m
            .iter()
            .map(|p| convert(*p))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        let prepare_s = start.elapsed().as_secs_f64();
        let upload_start = Instant::now();
        let FrameUploads {
            centres: centre_upload,
            lines: line_upload,
            overlay: overlay_upload,
            ..
        } = &mut *uploads;
        let centres_buffer =
            centre_upload.update(&self.device, &self.queue, "accepted centres", &centres)?;
        let line_buffer =
            line_upload.update(&self.device, &self.queue, "plane outlines", &lines)?;
        let overlay_buffer =
            overlay_upload.update(&self.device, &self.queue, "overlay", overlay)?;
        let upload_s = upload_start.elapsed().as_secs_f64();
        let submit_start = Instant::now();
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.0051815,
                            g: 0.0091341,
                            b: 0.0144438,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(if use_impostor {
                &self.impostor
            } else {
                &self.sphere
            });
            pass.set_vertex_buffer(0, particle_mesh.vertices.slice(..));
            pass.set_vertex_buffer(1, centres_buffer.slice(..));
            pass.set_index_buffer(particle_mesh.indices.slice(..), wgpu::IndexFormat::Uint16);
            pass.draw_indexed(0..particle_mesh.count, 0, 0..count);
            pass.set_pipeline(&self.lines);
            pass.set_vertex_buffer(0, line_buffer.slice(..));
            pass.draw(
                0..u32::try_from(lines.len() / 3)
                    .map_err(|_| RenderError("line draw count exceeds u32".into()))?,
                0..1,
            );
        }
        if !overlay.is_empty() {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("diagnostics"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.overlay);
            pass.set_vertex_buffer(0, overlay_buffer.slice(..));
            pass.draw(
                0..u32::try_from(overlay.len() / 5)
                    .map_err(|_| RenderError("overlay draw count exceeds u32".into()))?,
                0..1,
            );
        }
        self.queue.submit([encoder.finish()]);
        self.check()?;
        Ok(DrawTimings {
            prepare_s,
            upload_s,
            submit_s: submit_start.elapsed().as_secs_f64(),
        })
    }
}
fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|x| x.to_ne_bytes()).collect()
}
struct ParticleMesh {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    count: u32,
}
impl ParticleMesh {
    fn new(device: &wgpu::Device, vertices: &[f32], indices: &[u16]) -> Self {
        Self {
            vertices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("particle mesh vertices"),
                contents: &bytes(vertices),
                usage: wgpu::BufferUsages::VERTEX,
            }),
            indices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("particle mesh indices"),
                contents: &indices
                    .iter()
                    .flat_map(|x| x.to_ne_bytes())
                    .collect::<Vec<_>>(),
                usage: wgpu::BufferUsages::INDEX,
            }),
            count: indices.len() as u32,
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn indexed_sphere_preserves_every_triangle_coordinate_bit() {
        let (vertices, indices) = super::sphere_mesh(16, 12);
        assert_eq!(vertices.len(), 221 * 3);
        assert_eq!(indices.len(), 1152);
        let mut old = Vec::new();
        for lat in 0..12 {
            for lon in 0..16 {
                for (a, b) in [
                    (lat, lon),
                    (lat + 1, lon),
                    (lat + 1, lon + 1),
                    (lat, lon),
                    (lat + 1, lon + 1),
                    (lat, lon + 1),
                ] {
                    let t = std::f32::consts::PI * a as f32 / 12.0;
                    let p = std::f32::consts::TAU * b as f32 / 16.0;
                    old.extend([t.sin() * p.cos(), t.cos(), t.sin() * p.sin()]);
                }
            }
        }
        let expanded = indices
            .into_iter()
            .flat_map(|i| {
                vertices[usize::from(i) * 3..usize::from(i) * 3 + 3]
                    .iter()
                    .map(|x| x.to_bits())
            })
            .collect::<Vec<_>>();
        assert_eq!(
            expanded,
            old.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }
}
