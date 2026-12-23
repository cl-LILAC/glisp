;;;; Built-in reusable shader helper functions and procedural shader library
;;;; for glisp (Generix LIsp Shader Processor).

(in-package #:glisp)

;;; ---------------------------------------------------------------------------
;;; 1. Shared Procedural Helper Functions (Transitively Emitted On Demand)
;;; ---------------------------------------------------------------------------

(define-shader-fn hash21 ((p :vec2)) :float
  "Deterministic sine-free 2D-to-1D hash returning a float in [0, 1]."
  (let* ((q (fract (* (.xyx p) 0.1031)))
         (d (dot q (+ (.yzx q) 33.33))))
    (setf q (+ q d))
    (fract (* (+ (.x q) (.y q)) (.z q)))))

(define-shader-fn value-noise ((p :vec2)) :float
  "Smooth 2D value noise in [0, 1] built on HASH21."
  (let* ((cell (floor p))
         (f (fract p))
         (u (* f f (- 3.0 (* 2.0 f))))
         (a (hash21 cell))
         (b (hash21 (+ cell (vec2 1.0 0.0))))
         (c (hash21 (+ cell (vec2 0.0 1.0))))
         (d (hash21 (+ cell (vec2 1.0 1.0)))))
    (mix (mix a b (.x u))
         (mix c d (.x u))
         (.y u))))

(define-shader-fn fbm2 ((p :vec2)) :float
  "Four-octave 2D fractal Brownian motion in [0, 1] using VALUE-NOISE."
  (let ((val 0.0)
        (amp 0.5)
        (pos p))
    (dotimes (i 4)
      (setf val (+ val (* amp (value-noise pos))))
      (setf pos (+ (* pos 2.03) (vec2 17.1 31.7)))
      (setf amp (* amp 0.5)))
    val))

(define-shader-fn rot2 ((angle :float)) :mat2
  "Construct a 2x2 counter-clockwise rotation matrix for ANGLE radians."
  (let ((c (cos angle))
        (s (sin angle)))
    (mat2 c (- s) s c)))

(define-shader-fn sd-rounded-box ((p :vec2) (b :vec2) (r :float)) :float
  "Signed distance from P to an origin-centered rounded box of half-extents B and corner radius R."
  (let ((q (+ (- (abs p) b) r)))
    (- (+ (min (max (.x q) (.y q)) 0.0)
          (length (max q 0.0)))
       r)))

(define-shader-fn palette-cos ((phase :float) (a :vec3) (b :vec3) (c :vec3) (d :vec3)) :vec3
  "Cosine gradient palette: a + b * cos(2*pi*(c*phase + d))."
  (+ a (* b (cos (* 6.2831853 (+ (* c phase) d))))))

(define-shader-fn pcg-hash ((v :uint)) :uint
  "Fast trig-free 32-bit unsigned PCG hash (ES 3.00 / CPU bit-exact)."
  (let* ((state (+ (* v (uint 747796405)) (uint 2891336453)))
         (word (* (bit-xor (shr state (+ (shr state (uint 28)) (uint 4))) state)
                  (uint 277803737))))
    (bit-xor (shr word (uint 22)) word)))

(define-shader-fn pcg-hash21 ((p :uvec2)) :float
  "Fast trig-free 2D unsigned integer hash returning a float in [0, 1]."
  (* (float (pcg-hash (bit-xor (.x p) (pcg-hash (.y p)))))
     2.3283064e-10))

;;; ---------------------------------------------------------------------------
;;; 2. Built-in Procedural Backdrop, Effect & Surface Finish Shaders
;;; ---------------------------------------------------------------------------

(define-shader :litho-archival
  (:title "Litho Archival"
   :kind :backdrop
   :animated-p nil
   :doc "Chroma Lithograph warm archival paper grain with crisp 24px registration hairline grid and tonal vignette."
   :uniforms ((u-base :vec4 :default #(0.96 0.949 0.91 1.0)
                      :doc "Archival paper base color.")
              (u-ink :vec4 :default #(0.086 0.086 0.078 1.0)
                     :doc "Registration ink and vignette tint.")
              (u-accent :vec4 :default #(0.831 0.302 0.157 1.0)
                        :doc "Signal accent tint for registration cross ticks.")
              (u-grain :float :default 0.035 :min 0.0 :max 0.15 :step 0.005
                       :doc "Archival paper fiber grain amplitude.")
              (u-grid-alpha :float :default 0.08 :min 0.0 :max 0.4 :step 0.01
                            :doc "Opacity of the 24px registration hairline grid.")))
  (let* ((px (/ frag-coord u-scale))
         (grain (- (+ (* 0.6 (hash21 (floor px)))
                      (* 0.4 (value-noise (* px 0.12))))
                   0.5))
         (cell (mod px 24.0))
         (gx (- 1.0 (step 1.0 (.x cell))))
         (gy (- 1.0 (step 1.0 (.y cell))))
         (grid (max gx gy))
         (mcell (mod px 120.0))
         (tick (* (- 1.0 (step 3.0 (.x mcell)))
                  (- 1.0 (step 3.0 (.y mcell)))))
         (dv (- uv 0.5))
         (vig (smoothstep 0.25 0.95 (length dv)))
         (paper (+ (.rgb u-base) (* grain u-grain))))
    (setf paper (mix paper (.rgb u-ink) (* vig 0.055)))
    (setf paper (mix paper (.rgb u-ink) (* grid u-grid-alpha)))
    (setf paper (mix paper (.rgb u-accent) (* tick u-grid-alpha 1.6)))
    (vec4 paper 1.0)))

(define-shader :motif-woven-sheen
  (:title "Motif Woven Sheen"
   :kind :backdrop
   :animated-p nil
   :doc "Procedural Motif/CDE diagonal metallic twill weave with directional brushed highlight sheen."
   :uniforms ((u-base :vec4 :default #(0.235 0.369 0.412 1.0)
                      :doc "Primary woven backdrop tone.")
              (u-hi :vec4 :default #(0.51 0.64 0.68 1.0)
                    :doc "Highlight weave and brushed sheen tone.")
              (u-lo :vec4 :default #(0.13 0.21 0.25 1.0)
                    :doc "Shadow weave trough tone.")
              (u-accent :vec4 :default #(0.698 0.302 0.345 1.0)
                        :doc "Subtle specular accent tint.")
              (u-sheen :float :default 0.18 :min 0.0 :max 0.5 :step 0.01
                       :doc "Directional brushed metallic sheen intensity.")))
  (let* ((px (/ frag-coord u-scale))
         (diag (mod (+ (.x px) (.y px)) 6.0))
         (anti (mod (- (.x px) (.y px)) 6.0))
         (warp (smoothstep 0.5 2.0 (abs (- diag 3.0))))
         (weft (smoothstep 0.5 2.0 (abs (- anti 3.0))))
         (weave (* 0.5 (+ warp weft)))
         (sheen-pos (+ (* (.x uv) 0.72) (* (.y uv) 0.58)))
         (sheen-d (- sheen-pos 0.42))
         (band (exp (* -9.0 sheen-d sheen-d)))
         (micro (- (value-noise (vec2 (* (.x px) 0.04) (* (.y px) 0.35))) 0.5))
         (mid (mix (.rgb u-lo) (.rgb u-hi) weave))
         (col (mix (.rgb u-base) mid 0.28)))
    (setf col (mix col (.rgb u-hi) (* band u-sheen)))
    (setf col (mix col (.rgb u-accent) (* band u-sheen 0.16)))
    (setf col (+ col (* micro 0.025)))
    (vec4 col 1.0)))

(define-shader :aurora-wave
  (:title "Aurora Wave"
   :kind :backdrop
   :animated-p t
   :doc "Smooth multi-ribbon flowing aurora curtains tinted by palette base and signal accent."
   :uniforms ((u-base :vec4 :default #(0.10 0.16 0.24 1.0)
                      :doc "Deep sky ground color.")
              (u-accent :vec4 :default #(0.831 0.302 0.157 1.0)
                        :doc "Primary aurora ribbon accent tint.")
              (u-speed :float :default 0.45 :min 0.0 :max 2.0 :step 0.05
                       :doc "Aurora flow animation speed.")
              (u-intensity :float :default 0.65 :min 0.0 :max 1.5 :step 0.05
                           :doc "Aurora luminous ribbon intensity.")))
  (let* ((tt (* u-time u-speed))
         (p (vec2 (* (.x uv) 3.2) (* (.y uv) 2.2)))
         (n1 (fbm2 (+ p (vec2 (* tt 0.25) (* tt -0.12)))))
         (n2 (fbm2 (+ (* p 1.6) (vec2 (* tt -0.18) (* tt 0.22)))))
         (y1 (+ 0.38 (* 0.18 (sin (+ (* (.x uv) 5.0) tt (* n1 2.4))))))
         (r1 (exp (* -14.0 (abs (- (.y uv) y1)))))
         (y2 (+ 0.60 (* 0.16 (cos (+ (* (.x uv) 3.8) (* tt -0.8) (* n2 2.8))))))
         (r2 (exp (* -11.0 (abs (- (.y uv) y2)))))
         (aurora2 (palette-cos (+ (* (.x uv) 0.5) (* tt 0.08) (* n2 0.25))
                               (vec3 0.25 0.55 0.62)
                               (vec3 0.22 0.28 0.30)
                               (vec3 1.0 1.0 1.0)
                               (vec3 0.05 0.20 0.45)))
         (bg (mix (* (.rgb u-base) 0.42) (* (.rgb u-base) 0.78) (- 1.0 (.y uv))))
         (col (+ bg
                 (* (.rgb u-accent) r1 u-intensity 0.75)
                 (* aurora2 r2 u-intensity 0.65))))
    (vec4 col 1.0)))

(define-shader :cadr-blueprint
  (:title "CADR Blueprint"
   :kind :backdrop
   :animated-p t
   :doc "Symbolics CADR Lisp-Machine technical drafting blueprint grid with fine ticks and diagonal scan sweep."
   :uniforms ((u-base :vec4 :default #(0.11 0.24 0.38 1.0)
                      :doc "Blueprint substrate base color.")
              (u-accent :vec4 :default #(0.35 0.85 0.96 1.0)
                        :doc "Scanline sweep and registration tick highlight.")
              (u-speed :float :default 0.35 :min 0.0 :max 2.0 :step 0.05
                       :doc "Diagonal scan sweep speed.")))
  (let* ((px (/ frag-coord u-scale))
         (m16 (mod px 16.0))
         (g-minor (max (- 1.0 (step 1.0 (.x m16)))
                       (- 1.0 (step 1.0 (.y m16)))))
         (m64 (mod px 64.0))
         (g-major (max (- 1.0 (step 1.2 (.x m64)))
                       (- 1.0 (step 1.2 (.y m64)))))
         (tx (* (- 1.0 (step 4.0 (.x m64)))
                (- 1.0 (step 1.2 (.y m64)))))
         (ty (* (- 1.0 (step 1.2 (.x m64)))
                (- 1.0 (step 4.0 (.y m64)))))
         (ticks (max tx ty))
         (sweep-pos (fract (* u-time u-speed 0.14)))
         (diag (* 0.5 (+ (.x uv) (.y uv))))
         (scan (exp (* -28.0 (abs (- diag sweep-pos)))))
         (frame-d (sd-rounded-box (- uv 0.5) (vec2 0.47 0.46) 0.015))
         (frame-line (- 1.0 (smoothstep 0.001 0.004 (abs frame-d))))
         (bg (mix (* (.rgb u-base) 0.48)
                  (* (.rgb u-base) 0.66)
                  (- 1.0 (* 0.7 (length (- uv 0.5))))))
         (grid-col (mix (.rgb u-base) (vec3 0.72 0.88 0.98) 0.62))
         (col (mix bg grid-col (* g-minor 0.14))))
    (setf col (mix col grid-col (* g-major 0.34)))
    (setf col (mix col (.rgb u-accent) (* ticks 0.55)))
    (setf col (+ col (* (.rgb u-accent) scan (+ 0.12 (* g-major 0.35)))))
    (setf col (mix col (.rgb u-accent) (* frame-line 0.45)))
    (vec4 col 1.0)))

(define-shader :plasma-prism
  (:title "Plasma Prism"
   :kind :effect
   :animated-p t
   :doc "Vibrant cosine-palette wave interference plasma showcase for interactive shader playgrounds."
   :uniforms ((u-speed :float :default 0.8 :min 0.0 :max 3.0 :step 0.05
                       :doc "Interference phase animation speed.")
              (u-freq :float :default 3.5 :min 1.0 :max 10.0 :step 0.25
                      :doc "Spatial wave frequency.")
              (u-contrast :float :default 1.0 :min 0.2 :max 2.0 :step 0.05
                          :doc "Palette phase contrast multiplier.")))
  (let* ((tt (* u-time u-speed))
         (p (- (* uv 2.0) 1.0))
         (rp (* (rot2 (* tt 0.22)) p))
         (w1 (sin (+ (* (.x rp) u-freq) tt)))
         (w2 (sin (+ (* (.y rp) u-freq 1.15) (* tt -0.75))))
         (w3 (sin (+ (* (+ (.x p) (.y p)) u-freq 0.85) (* tt 0.6))))
         (w4 (sin (- (* (length p) u-freq 1.4) (* tt 1.1))))
         (v (* 0.25 (+ w1 w2 w3 w4)))
         (phase (+ 0.5 (* v 0.5 u-contrast) (* tt 0.06)))
         (col (palette-cos phase
                           (vec3 0.52 0.48 0.55)
                           (vec3 0.45 0.42 0.44)
                           (vec3 1.0 1.0 0.9)
                           (vec3 0.05 0.28 0.58))))
    (vec4 col 1.0)))

(define-shader :litho-bevel-sheen
  (:title "Litho Bevel Sheen"
   :kind :finish
   :animated-p nil
   :doc "Reusable Chroma Lithograph and machined surface finish with diagonal lighting sheen and micro-grain."
   :uniforms ((u-base :vec4 :default #(0.91 0.89 0.835 1.0)
                      :doc "Primary surface chrome or paper color.")
              (u-hi :vec4 :default #(0.98 0.973 0.941 1.0)
                    :doc "Specular highlight and top lip tone.")
              (u-lo :vec4 :default #(0.749 0.722 0.651 1.0)
                    :doc "Shadow ramp and bottom lip tone.")
              (u-sheen :float :default 0.22 :min 0.0 :max 0.6 :step 0.02
                       :doc "Diagonal specular highlight strength.")
              (u-grain :float :default 0.025 :min 0.0 :max 0.12 :step 0.005
                       :doc "Surface micro-grain amplitude.")))
  (let* ((px (/ frag-coord u-scale))
         (diag (+ (* (.x uv) 0.45) (* (.y uv) 0.55)))
         (sheen-grad (smoothstep 0.0 1.0 diag))
         (spec-d (- diag 0.28))
         (spec (exp (* -18.0 spec-d spec-d)))
         (top-lip (- 1.0 (smoothstep 0.0 0.08 (.y uv))))
         (bot-lip (smoothstep 0.90 1.0 (.y uv)))
         (grain (- (hash21 (floor px)) 0.5))
         (ramp (mix (.rgb u-hi) (.rgb u-lo) (* sheen-grad 0.35)))
         (col (mix (.rgb u-base) ramp 0.45)))
    (setf col (mix col (.rgb u-hi) (* (+ (* spec 0.75) (* top-lip 0.45)) u-sheen)))
    (setf col (mix col (.rgb u-lo) (* bot-lip 0.22)))
    (setf col (+ col (* grain u-grain)))
    (vec4 col 1.0)))
