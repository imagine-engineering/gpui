use crate::{Bounds, FontId, GlyphId, Hsla, Pixels, Point, Window};
use smallvec::SmallVec;

const MAX_CAPTURE_DEPTH: usize = 4;
/// Maximum painted glyphs returned by one scoped Canvas text capture.
pub const MAX_CANVAS_TEXT_GLYPHS: usize = 8_192;

/// A painted glyph in capture-local logical pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct CanvasTextGlyph {
    /// Visual line in this paint scope. Wrapped continuations have a separate line.
    pub line: usize,
    /// Font run in the original shaped line.
    pub run: usize,
    /// Byte index in the original shaped line.
    pub byte_index: usize,
    /// Font selected by shaping, including font fallback.
    pub font_id: FontId,
    /// Glyph selected by shaping.
    pub glyph_id: GlyphId,
    /// Whether GPUI paints this glyph through its color glyph path.
    pub is_emoji: bool,
    /// Font size in logical pixels.
    pub font_size: Pixels,
    /// Line height in logical pixels.
    pub line_height: Pixels,
    /// Baseline position including the shaper's glyph offset.
    pub origin: Point<Pixels>,
    /// Conservative layout bounds used by GPUI to cull the glyph.
    pub layout_bounds: Bounds<Pixels>,
    /// Intersection of the text and capture content masks.
    pub clip: Bounds<Pixels>,
    /// Text color after inherited element opacity.
    pub color: Hsla,
}

/// Shaping information from live child paint, without a raster readback.
#[derive(Clone, Debug, PartialEq)]
pub struct CanvasTextCapture {
    /// Capture bounds in window logical pixels.
    pub bounds: Bounds<Pixels>,
    /// Window DPR used for the recorded paint.
    pub scale_factor: f32,
    /// Font configuration used for the recorded glyph IDs and metrics.
    pub font_generation: usize,
    /// Glyphs in paint order, with positions relative to the capture's origin.
    pub glyphs: Vec<CanvasTextGlyph>,
    /// The glyph or nesting budget was exceeded.
    pub truncated: bool,
}

struct CanvasTextCollector {
    capture: CanvasTextCapture,
    max_glyphs: usize,
}

#[derive(Default)]
pub(crate) struct CanvasTextState {
    pub(crate) prepainting: bool,
    collectors: SmallVec<[CanvasTextCollector; 1]>,
    next_line: usize,
}

impl Window {
    /// Prepaints a subtree for [`Self::paint_canvas_text`].
    ///
    /// Descendant views must perform their ordinary prepaint to allow text paint
    /// to run even when their drawing would otherwise be replayed from cache.
    /// This scope does not change layout, event registration, or paint order.
    pub fn prepaint_canvas_text<R>(&mut self, prepaint: impl FnOnce(&mut Self) -> R) -> R {
        self.invalidator.debug_assert_prepaint();
        let was_prepainting = std::mem::replace(&mut self.canvas_text.prepainting, true);
        let result = prepaint(self);
        self.canvas_text.prepainting = was_prepainting;
        result
    }

    /// Paints a subtree once and returns its scoped glyph metadata.
    ///
    /// Pair this with [`Self::prepaint_canvas_text`] for the same subtree. Deferred
    /// draws and non-GPUI surfaces paint outside this scope. Exceeding the
    /// metadata budget leaves the normal child paint intact.
    pub fn paint_canvas_text<R>(
        &mut self,
        bounds: Bounds<Pixels>,
        max_glyphs: usize,
        paint: impl FnOnce(&mut Self) -> R,
    ) -> (R, CanvasTextCapture) {
        self.invalidator.debug_assert_paint();
        let capture = CanvasTextCapture {
            bounds,
            scale_factor: self.scale_factor(),
            font_generation: self.text_system().font_generation(),
            glyphs: Vec::new(),
            truncated: false,
        };
        if self.canvas_text.collectors.len() == MAX_CAPTURE_DEPTH {
            return (
                paint(self),
                CanvasTextCapture {
                    truncated: true,
                    ..capture
                },
            );
        }
        if self.canvas_text.collectors.is_empty() {
            self.canvas_text.next_line = 0;
        }

        self.canvas_text.collectors.push(CanvasTextCollector {
            capture,
            max_glyphs: max_glyphs.min(MAX_CANVAS_TEXT_GLYPHS),
        });
        let result = paint(self);
        (result, self.canvas_text.collectors.pop().unwrap().capture)
    }

    pub(crate) fn begin_canvas_text_line(&mut self) -> Option<usize> {
        if self.canvas_text.collectors.is_empty() {
            return None;
        }
        let line = self.canvas_text.next_line;
        self.canvas_text.next_line += 1;
        Some(line)
    }

    pub(crate) fn record_canvas_text_glyph(&mut self, glyph: CanvasTextGlyph) {
        for collector in &mut self.canvas_text.collectors {
            let clip = glyph.clip.intersect(&collector.capture.bounds);
            if clip.is_empty() || !glyph.layout_bounds.intersects(&clip) {
                continue;
            }
            if collector.capture.glyphs.len() == collector.max_glyphs {
                collector.capture.truncated = true;
                continue;
            }
            let origin = collector.capture.bounds.origin;
            collector.capture.glyphs.push(CanvasTextGlyph {
                origin: glyph.origin - origin,
                layout_bounds: Bounds::new(
                    glyph.layout_bounds.origin - origin,
                    glyph.layout_bounds.size,
                ),
                clip: Bounds::new(clip.origin - origin, clip.size),
                ..glyph
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AnyElement, App, AppContext as _, CanvasCaptureId, CanvasEffectChain, CanvasEffectId,
        CanvasEffectPass, Context, Element, ElementId, Entity, GlobalElementId, InspectorElementId,
        IntoElement, LayoutId, ParentElement as _, Render, Styled as _, TestAppContext, div, px,
        size, white,
    };
    use std::{
        cell::{Cell, RefCell},
        rc::Rc,
    };

    struct TextChild(Rc<Cell<usize>>);

    impl Render for TextChild {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.0.set(self.0.get() + 1);
            div().size_full().bg(white()).child("Scoped text")
        }
    }

    struct Scope {
        child: AnyElement,
        capturing: bool,
        captures: Rc<RefCell<Vec<CanvasTextCapture>>>,
    }

    impl Element for Scope {
        type RequestLayoutState = ();
        type PrepaintState = ();

        fn id(&self) -> Option<ElementId> {
            None
        }

        fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
            None
        }

        fn request_layout(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            window: &mut Window,
            cx: &mut App,
        ) -> (LayoutId, ()) {
            (self.child.request_layout(window, cx), ())
        }

        fn prepaint(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            _: Bounds<Pixels>,
            _: &mut (),
            window: &mut Window,
            cx: &mut App,
        ) {
            if self.capturing {
                window.prepaint_canvas_text(|window| self.child.prepaint(window, cx));
            } else {
                self.child.prepaint(window, cx);
            }
        }

        fn paint(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            bounds: Bounds<Pixels>,
            _: &mut (),
            _: &mut (),
            window: &mut Window,
            cx: &mut App,
        ) {
            if self.capturing {
                let id = CanvasCaptureId(31);
                let capture = window
                    .paint_canvas_effect_chain_after(id, bounds, |window| {
                        let (_, capture) = window
                            .paint_canvas_text(bounds, 30, |window| self.child.paint(window, cx));
                        assert!(window.next_frame.scene.canvas_captures().is_empty());
                        let chain = CanvasEffectChain {
                            sampling: Default::default(),
                            stages: Vec::new(),
                            composite: CanvasEffectPass {
                                id: CanvasEffectId(id.0),
                                capture_id: id,
                                bounds: Default::default(),
                                content_mask: Default::default(),
                                shader_label: "derived from live text".into(),
                                metal_source: None,
                                wgsl_source: None,
                                hlsl_source: None,
                                vertex_entry: "vs_main".into(),
                                fragment_entry: "fs_main".into(),
                                uniforms: (capture.glyphs.len() as u32).to_ne_bytes().to_vec(),
                                transparent_overlay: true,
                            },
                        };
                        (capture, Some(chain))
                    })
                    .unwrap();
                let captured = &window.next_frame.scene.canvas_captures()[0];
                assert_eq!(captured.id, id);
                assert_eq!(
                    captured.effect_pass.uniforms,
                    (capture.glyphs.len() as u32).to_ne_bytes()
                );
                self.captures.borrow_mut().push(capture);
            } else {
                self.child.paint(window, cx);
            }
        }
    }

    struct ScopeView {
        child: Entity<TextChild>,
        enabled: Rc<Cell<bool>>,
        captures: Rc<RefCell<Vec<CanvasTextCapture>>>,
    }

    impl Render for ScopeView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let mut child_style = div().w(px(120.)).h(px(24.));
            div().size_full().child("Outside scope").child(Scope {
                child: self
                    .child
                    .clone()
                    .cached(child_style.style().clone())
                    .into_any_element(),
                capturing: self.enabled.get(),
                captures: self.captures.clone(),
            })
        }
    }

    #[gpui::test]
    fn canvas_text_collects_a_previously_cached_child_without_including_sibling_text(
        cx: &mut TestAppContext,
    ) {
        let enabled = Rc::new(Cell::new(false));
        let captures = Rc::new(RefCell::new(Vec::new()));
        let renders = Rc::new(Cell::new(0));
        let window = cx.add_window(|_, cx| ScopeView {
            child: cx.new(|_| TextChild(renders.clone())),
            enabled: enabled.clone(),
            captures: captures.clone(),
        });
        let draw = |cx: &mut TestAppContext| {
            cx.update_window(window.into(), |_, window, cx| window.draw(cx).clear(cx))
                .unwrap();
        };

        draw(cx);
        let cached_renders = renders.get();
        draw(cx);
        assert_eq!(renders.get(), cached_renders);

        enabled.set(true);
        draw(cx);
        assert_eq!(renders.get(), cached_renders + 1);
        let captures = captures.borrow();
        let capture = captures.last().unwrap();
        assert_eq!(capture.bounds.size, size(px(120.), px(24.)));
        assert_eq!(
            capture
                .glyphs
                .iter()
                .map(|glyph| glyph.byte_index)
                .collect::<Vec<_>>(),
            (0.."Scoped text".len()).collect::<Vec<_>>()
        );
        assert_eq!(capture.glyphs[0].origin.x, px(0.));
        assert!(!capture.truncated);
    }
}
