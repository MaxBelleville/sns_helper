use bevy_color::LinearRgba;
use bevy_render::render_resource::{
    LoadOp, Operations, RenderPassColorAttachment, RenderPassDepthStencilAttachment, StoreOp,
    TextureView,
};

/// Creates a color attachment that clears to `clear_value` and stores its result.
pub fn clear_color<'a>(
    view: &'a TextureView,
    resolve_target: Option<&'a TextureView>,
    clear_value: LinearRgba,
) -> RenderPassColorAttachment<'a> {
    RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: resolve_target.map(|target| &**target),
        ops: Operations {
            load: LoadOp::Clear(clear_value.into()),
            store: StoreOp::Store,
        },
    }
}

/// Creates a color attachment that loads its existing contents and stores its result.
pub fn load_color<'a>(
    view: &'a TextureView,
    resolve_target: Option<&'a TextureView>,
) -> RenderPassColorAttachment<'a> {
    RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: resolve_target.map(|target| &**target),
        ops: Operations {
            load: LoadOp::Load,
            store: StoreOp::Store,
        },
    }
}

/// Creates a depth-only attachment that clears to `clear_value` and stores its result.
pub fn clear_depth(view: &TextureView, clear_value: f32) -> RenderPassDepthStencilAttachment<'_> {
    RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(Operations {
            load: LoadOp::Clear(clear_value),
            store: StoreOp::Store,
        }),
        stencil_ops: None,
    }
}

/// Creates a depth-only attachment that loads its existing contents and stores its result.
pub fn load_depth(view: &TextureView) -> RenderPassDepthStencilAttachment<'_> {
    RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(Operations {
            load: LoadOp::Load,
            store: StoreOp::Store,
        }),
        stencil_ops: None,
    }
}
