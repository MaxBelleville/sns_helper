use bevy_render::render_resource::{
    BlendState, ColorTargetState, ColorWrites, CompareFunction, DepthBiasState, DepthStencilState,
    Face, PrimitiveState, PrimitiveTopology, StencilState, TextureFormat,
};

/// Creates a triangle-list primitive state, optionally culling back faces.
pub fn triangles(cull_back_faces: bool) -> PrimitiveState {
    PrimitiveState {
        topology: PrimitiveTopology::TriangleList,
        cull_mode: cull_back_faces.then_some(Face::Back),
        ..Default::default()
    }
}

/// Creates a depth/stencil state with explicit format and comparison behavior.
pub fn depth_stencil(format: TextureFormat, compare: CompareFunction) -> DepthStencilState {
    DepthStencilState {
        format,
        depth_write_enabled: Some(true),
        depth_compare: Some(compare),
        stencil: StencilState::default(),
        bias: DepthBiasState {
            constant: 2,
            slope_scale: 1.0,
            clamp: 0.0,
        },
    }
}

/// Creates a color target that writes all channels with the supplied blend state.
pub fn color_target(format: TextureFormat, blend: Option<BlendState>) -> ColorTargetState {
    ColorTargetState {
        format,
        blend,
        write_mask: ColorWrites::ALL,
    }
}
