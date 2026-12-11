# Release Notes

This file records changes that affect applications using GPUI's published
crates. Each release's notes are copied from here into the
[GitHub release](https://github.com/zed-industries/gpui/releases).

## Adding an entry

Add an entry under **Unreleased** in the same pull request as any change that
an application using GPUI could notice:

- Public API additions, removals, and signature changes.
- Behavior changes, including on a single platform or display backend.
- Bug fixes that applications could observe.
- New platform support, or changes to system requirements or dependencies.

Changes to CI, tests, examples, internal refactoring, and documentation don't
need an entry.

Write one line per change, prefixed with the main crate, in the section that
fits:

- **Breaking changes**: anything that can stop existing code from compiling or
  change its behavior. Say how to migrate.
- **Added**: new APIs and features.
- **Changed**: other changes to existing behavior.
- **Fixed**: bug fixes.

```markdown
- gpui_platform_windows: Apply mouse wheel setting changes without restarting the app. ([#123](https://github.com/zed-industries/gpui/pull/123))
```

Link the pull request once it's open. When a release is cut, the maintainer
renames **Unreleased** to the version and date, and starts a new empty
**Unreleased** section above it.

## Unreleased

### Breaking changes

- gpui_platform: Rename the platform backend and renderer crates: `gpui_macos`, `gpui_windows`, `gpui_linux`, `gpui_ios`, `gpui_web` and `gpui_apple` are now `gpui_platform_macos`, `gpui_platform_windows`, `gpui_platform_linux`, `gpui_platform_ios`, `gpui_platform_web` and `gpui_platform_apple`; `gpui_wgpu` and `gpui_d3d11` are now `gpui_renderer_wgpu` and `gpui_renderer_d3d11`; and `scheduler` is now `gpui_scheduler`. Update dependencies and `use` paths that name these crates directly. ([#284](https://github.com/zed-industries/gpui/pull/284))
- gpui: Update the re-exported `accesskit` crate from 0.24 to 0.25. Applications that build `accesskit` values directly should follow the [accesskit 0.25 changelog](https://github.com/AccessKit/accesskit/blob/main/common/CHANGELOG.md); `accesskit::Tree` is now a deprecated alias for `accesskit::TreeInfo`. ([#336](https://github.com/zed-industries/gpui/pull/336))
- gpui: `#[gpui::test]` and `#[gpui::property_test]` install `env_logger` before running the test, unless the process already has a logger, so a failing test's output includes what it logged. `RUST_LOG` sets the filter; without it only errors are logged. A test body that installs its own logger with a call that panics when one is already set, such as `env_logger::init()`, now panics: use `try_init()` or drop the call and set `RUST_LOG`. ([#340](https://github.com/zed-industries/gpui/pull/340))
- gpui: Remove `guess_compositor` and `GraphicalEnvironment::guess_compositor` on Linux and FreeBSD. Use `App::compositor_name` for the compositor the platform connected to, or read the `GraphicalEnvironment` fields to see which display variables are set. ([#345](https://github.com/zed-industries/gpui/pull/345))

### Added

- gpui: Add Canvas subtree capture and custom shader passes on Metal. The live child subtree still handles input and accessibility, and ordinary drawing is used if a shader fails to compile.
- gpui: With `bench-support`, macOS windows can report Metal renderer CPU time, command-buffer execution, drawable presentation timestamps, and retained Canvas capture targets.
- gpui_renderer_wgpu: Add native Canvas subtree capture and clipped fullscreen WGSL composition. The browser build continues to draw the ordinary subtree.
- gpui: Add `StatefulInteractiveElement::aria_disabled` to mark elements disabled in the accessibility tree. ([#321](https://github.com/zed-industries/gpui/pull/321))
- gpui_platform: `current_headless_renderer` returns a Direct3D 11 renderer on Windows, so headless screenshot tests and GPU benchmarks run there with the same pipelines that draw windows. ([#282](https://github.com/zed-industries/gpui/pull/282))
- gpui_platform_windows: Files can be dragged out of a window into other apps, as on macOS and Wayland. ([#316](https://github.com/zed-industries/gpui/pull/316))
- gpui_scheduler: Add `dedicated()` to `BackgroundExecutor` and `LocalExecutor`, returning a `DedicatedBuilder` that names the thread dedicated work runs on: `executor.dedicated().name("worker").spawn(f)`. `Scheduler` implementations that create threads can override the new `Scheduler::spawn_dedicated_with` to honor the name. ([#352](https://github.com/zed-industries/gpui/pull/352))

### Changed

- gpui_platform_apple: Debug builds that compile `test-support` no longer turn off `framebufferOnly` on window layers, so they present windows the same way release builds do. `Window::render_to_image` renders offscreen and never needed it. ([#354](https://github.com/zed-industries/gpui/pull/354))
- gpui: No longer depends on `regex`. SVG text picks an emoji font using `icu_properties`, already a dependency through `url`, which also recognizes the emoji added in Unicode 17.
- gpui_platform_linux: No longer depends on `smol`, and `gpui`'s `hot-reload` feature uses `async-io` directly instead of `smol`. The Linux sleep and wake listener now runs on GPUI's background executor instead of smol's global executor. ([#297](https://github.com/zed-industries/gpui/pull/297))
- gpui: `FileDragPaths::new` resolves relative paths against the current working directory and leaves out paths that can't be resolved, such as empty ones, so a file dragged out of a window is the same file on every platform. On Wayland, relative paths were previously left out of the drag. ([#316](https://github.com/zed-industries/gpui/pull/316))
- gpui: The profiler and hang detector read the time from the app's scheduler clock instead of the system clock, so under `TestAppContext` they measure the deterministic test clock: work only takes time when the test advances the clock. ([#288](https://github.com/zed-industries/gpui/pull/288))

### Fixed

- gpui: Mutable entity borrows keep working on Rust 1.97.1 through the existing lease cleanup API.
- gpui_platform_macos: Window geometry can be compiled with Rust 1.97.1 and keeps the default behavior when a view or screen is unavailable.
- gpui_platform_windows: Omit the hidden native `TitleBar` from the Windows UI Automation tree when a window draws its own titlebar (`appears_transparent: true` or `titlebar: None`), so offscreen native Minimize/Maximize/Close buttons no longer duplicate custom caption buttons. ([#322](https://github.com/zed-industries/gpui/pull/322))
- gpui: `gpui::block_on` no longer deadlocks when called re-entrantly, by updating `pollster` to 1.0. ([#336](https://github.com/zed-industries/gpui/pull/336))
- gpui: Cached views redraw when the rem size changes through `Window::set_rem_size` or `Window::with_rem_size`, instead of replaying output laid out with the old rem size. ([#345](https://github.com/zed-industries/gpui/pull/345))
- gpui_platform_macos: `primary_display` returns `None` and windows open without a display when AppKit lists no screens, instead of panicking. ([#345](https://github.com/zed-industries/gpui/pull/345))
- gpui_platform_windows: Looking up a font that isn't installed no longer blocks the UI thread for a forced refresh of the system font collection. Fonts installed while the app runs are still found. ([#352](https://github.com/zed-industries/gpui/pull/352))
- gpui_platform_windows: Showing and dismissing system notifications no longer blocks the UI thread. Toasts are posted from a worker thread, as on macOS and Linux. ([#352](https://github.com/zed-industries/gpui/pull/352))
- gpui_platform_linux: Wayland layer-shell windows keep explicitly requested dimensions and use compositor suggestions only for dimensions requested as zero.
- gpui_platform_windows: A font's fallback families are found among the fonts added with `add_fonts` too, not only the system's, so a bundled fallback font such as an icon font is used. ([#312](https://github.com/zed-industries/gpui/pull/312))
- gpui_platform_windows: `all_font_names` lists typographic family names too, such as `Segoe UI Variable`, which DirectWrite knows only as `Segoe UI Variable Text`, `Segoe UI Variable Display` and others. ([#312](https://github.com/zed-industries/gpui/pull/312))
- gpui_platform_windows: A fallback family is used for every character any of its faces covers, not only the characters its regular face covers, so a fallback whose bold face has extra glyphs draws them in bold text. ([#341](https://github.com/zed-industries/gpui/pull/341))
- gpui: `#[gpui::bench]`, `bench_group!`, and `bench_main!` reach Criterion through gpui, so a benchmark crate no longer needs its own `criterion` dependency to use them. ([#286](https://github.com/zed-industries/gpui/pull/286))
- gpui: `actions!` and the code generated by gpui's derive and attribute macros name gpui by absolute path, so a local item called `gpui` no longer breaks them. ([#286](https://github.com/zed-industries/gpui/pull/286))
- gpui_util: `debug_panic!` no longer requires the calling crate to depend on `log`. ([#286](https://github.com/zed-industries/gpui/pull/286))
- gpui: A file dropped onto a window from another application is no longer ignored when the last input before the drag was a key press. ([#323](https://github.com/zed-industries/gpui/pull/323))
- gpui_platform_linux: On X11, `window_min_size` is converted to device pixels, so a window with a scale factor above 1 can no longer be resized smaller than its minimum size. ([#302](https://github.com/zed-industries/gpui/pull/302))
- gpui_platform_windows: Windows open at their requested position instead of a few pixels off (frameless windows 4 px too high, windows with a system title bar 12 px too low at 100% scale), because the window frame is no longer assumed to be split evenly on each side. ([#318](https://github.com/zed-industries/gpui/pull/318))
- gpui_platform_windows: Fonts with no family name in the user's locale or in English are listed under their first name instead of being left out with an error. ([#327](https://github.com/zed-industries/gpui/pull/327))
- gpui: `Window::layout_bounds` no longer panics with "parent absolute outer origin should be cached". ([#333](https://github.com/zed-industries/gpui/pull/333))
- gpui_platform_apple: A variable font added with `add_fonts` now provides each of its named instances, so asking for bold draws its Bold instance instead of the default one. Font collections added from bytes provide each of their fonts too. ([#313](https://github.com/zed-industries/gpui/pull/313))
- gpui_renderer_wgpu: A variable font is now loaded once per named instance, and glyphs are measured and drawn at the instance's weight, so asking for bold draws bold instead of the default instance. ([#313](https://github.com/zed-industries/gpui/pull/313))
- gpui_platform_windows: A font whose extra variation axes give it a different weight-stretch-style family name, such as a variable font with a `MONO` axis, can now be selected by its typographic family name. ([#313](https://github.com/zed-industries/gpui/pull/313))
- gpui_platform_windows: Send `MouseExited` when the pointer leaves a window, so hover listeners and tooltips end as they do on other platforms. Moving the pointer between a window's content and its title bar or frame no longer counts as leaving it. ([#326](https://github.com/zed-industries/gpui/pull/326))
