# glisp — Generix LIsp Shader Processor

> Part of the **[LILAC](https://github.com/cl-LILAC)** (*Lisp-Integrated Linux Architecture & Core*) ecosystem alongside [generix](https://github.com/cl-LILAC/generix), [glish](https://github.com/cl-LILAC/glish), [lilac-init](https://github.com/cl-LILAC/lilac-init), and [lilac-os](https://github.com/cl-LILAC/lilac-os).

`glisp` is a zero-dependency **Common Lisp → GLSL ES 3.00 fragment shader compiler**, pure-CL CPU fallback evaluator, and optional standalone surfaceless EGL/GLES3 offscreen GPU runtime (`libglisp_egl.so`) built on SBCL. Write live, composable, macro-powered GPU shaders in S-expressions and render them identically on real OpenGL ES 3.0+ hardware or headless software buffers.

## Core Features

1. **Typed Common Lisp → GLSL ES 3.00 Fragment Dialect**
   - Full static type inference across scalars (`:float`, `:int`, `:bool`), vectors (`:vec2..4`, `:ivec2..4`, `:bvec2..4`), matrices (`:mat2..4`), and `:sampler2d`.
   - Scalar-vector and matrix-vector broadcasting, dotted swizzles (`(.xy uv)`, `(.rgb col)`, `(setf (.xy v) ...)`), `let`/`let*`, `if`/`cond`/`when`/`unless`, `dotimes`/`for`, `discard`, `sample`/`tex-size`, and GLSL math builtins.
2. **Common Lisp Macros & Reusable GPU Helpers**
   - `define-shader-macro` expands DSL abstractions recursively before type checking.
   - `define-shader-fn` registers typed GPU helpers (`hash21`, `value-noise`, `fbm2`, `rot2`, `sd-rounded-box`, `palette-cos`, …) emitted transitively in topological order with recursion-cycle detection.
3. **Uniform Reflection & Fault Guard Hot-Reloading**
   - Declared uniforms carry defaults, slider ranges (`:min`, `:max`, `:step`), and docstrings for live UI inspection.
   - `compile-shader-from-string` reads with `*read-eval*` disabled and preserves the last-good GLSL, CPU evaluator, and revision if a live edit fails to compile.
4. **Pure-CL CPU Fallback Renderer**
   - Every shader compiles simultaneously to GLSL ES 3.00 and a native SBCL CPU lambda (`shader-eval-cpu`, `render-to-octets`, `render-to-sap`), supporting straight `:rgba` and premultiplied `:bgra-premul` buffers with optional downsampling.
5. **Standalone Surfaceless EGL/GLES3 Runtime (`glisp/egl`)**
   - Tiny C11 shared library (`c/glisp_egl.c` → `build/libglisp_egl.so`) using `EGL_PLATFORM_SURFACELESS_MESA` with SBCL MXCSR FP-trap guarding around every EGL/GL call.
   - Zero window-system or compositor dependencies; compiles, binds all uniform types + `sampler2D` textures, and renders directly to RGBA or premultiplied BGRA buffers.

## Quick Example

```lisp
(glisp:define-shader :my-wave
  (:title "My Wave"
   :kind :effect
   :animated-p t
   :doc "Simple animated sine-wave gradient."
   :uniforms ((u-speed :float :default 1.0 :min 0.0 :max 4.0 :step 0.1
                       :doc "Wave oscillation speed.")))
  (let* ((wave (+ 0.5 (* 0.5 (sin (+ (* (.x uv) 6.2831853) (* u-time u-speed))))))
         (col (mix (vec3 0.12 0.20 0.36) (vec3 0.88 0.36 0.20) wave)))
    (vec4 col 1.0)))
```

Emitted GLSL ES 3.00 (`(glisp:shader-glsl (glisp:find-shader :my-wave))`):

```glsl
#version 300 es
precision highp float;
precision highp int;

in vec2 v_uv;
out vec4 fragColor;

uniform vec2 u_resolution;
uniform float u_time;
uniform float u_scale;
uniform vec4 u_mouse;
uniform float u_speed;

void main() {
  vec2 uv = v_uv;
  vec2 frag_coord = uv * u_resolution;
  float wave = (0.5 + (0.5 * sin(((uv.x * 6.2831855) + (u_time * u_speed)))));
  vec3 col = mix(vec3(0.12, 0.2, 0.36), vec3(0.88, 0.36, 0.2), wave);
  vec4 _glisp_out = clamp((vec4(col, 1.0)), 0.0, 1.0);
  fragColor = vec4(_glisp_out.rgb * _glisp_out.a, _glisp_out.a);
}
```

## Building & Testing

```bash
make egl           # Build build/libglisp_egl.so (requires Mesa EGL & GLESv2 headers)
make test-compiler # Run pure Common Lisp compiler & CPU fallback tests
make test-egl      # Run headless Mesa EGL/GLES3 compilation & pixel parity tests
make test          # Run both suites
```

Loading via ASDF:

```lisp
(asdf:load-asd #P"/path/to/glisp/glisp.asd")
(asdf:load-system :glisp)      ; Pure Common Lisp compiler, library & CPU renderer
(asdf:load-system :glisp/egl)  ; Optional surfaceless EGL/GLES3 GPU runtime
```

## Relationship to Generix & LILAC

`glisp` powers [Generix](https://github.com/cl-LILAC/generix)'s procedural desktop backdrops (`:litho-archival`, `:motif-woven-sheen`, `:aurora-wave`, `:cadr-blueprint`), machined surface finishes (`:litho-bevel-sheen`), live Workbench Shader Playground, and Tier 0 GPU-resident FBOs — while remaining completely independent of Wayland, wlroots, or Generix UI internals.

Planned ecosystem integrations include Game Boy Color Studio LCD/CRT post-processing shaders and LispAmp real-time audio visualizers.
