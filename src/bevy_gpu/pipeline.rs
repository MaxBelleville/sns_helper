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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triangles_use_triangle_list_and_optional_back_face_culling() {
        assert_eq!(triangles(false).topology, PrimitiveTopology::TriangleList);
        assert_eq!(triangles(false).cull_mode, None);
        assert_eq!(triangles(true).cull_mode, Some(Face::Back));
    }

    #[test]
    fn depth_stencil_uses_explicit_format_and_compare_with_shared_defaults() {
        let state = depth_stencil(TextureFormat::Depth32Float, CompareFunction::GreaterEqual);

        assert_eq!(state.format, TextureFormat::Depth32Float);
        assert_eq!(state.depth_write_enabled, Some(true));
        assert_eq!(state.depth_compare, Some(CompareFunction::GreaterEqual));
        assert_eq!(state.stencil, StencilState::default());
        assert_eq!(state.bias.constant, 2);
        assert_eq!(state.bias.slope_scale, 1.0);
        assert_eq!(state.bias.clamp, 0.0);
    }

    #[test]
    fn color_target_uses_explicit_format_blend_and_all_write_channels() {
        let target = color_target(TextureFormat::Rgba8Unorm, None);

        assert_eq!(target.format, TextureFormat::Rgba8Unorm);
        assert_eq!(target.blend, None);
        assert_eq!(target.write_mask, ColorWrites::ALL);
    }
}
