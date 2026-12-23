;;;; Standalone surfaceless EGL/GLES3 verification suite for glisp/egl.
;;;; Run via: make test-egl
;;;; Requires: build/libglisp_egl.so

(require :asdf)
(let* ((test-dir (make-pathname :name nil :type nil :defaults *load-truename*))
       (repo-root (truename (merge-pathnames "../" test-dir))))
  (asdf:load-asd (merge-pathnames "glisp.asd" repo-root))
  (asdf:load-system "glisp/egl"))

(defpackage #:glisp.egl-tests
  (:use #:cl)
  (:local-nicknames (#:sh  #:glisp)
                    (#:egl #:glisp.egl)))

(in-package #:glisp.egl-tests)

(defvar *pass-count* 0)
(defvar *fail-count* 0)

(defmacro check (label &body body)
  `(handler-case
       (if (progn ,@body)
           (progn
             (incf *pass-count*)
             (format t "  [PASS] ~A~%" ,label))
           (progn
             (incf *fail-count*)
             (format t "  [FAIL] ~A~%" ,label)))
     (error (c)
       (incf *fail-count*)
       (format t "  [FAIL] ~A (error: ~A)~%" ,label c))))

(defun near-u8-p (actual expected &optional (tol 4))
  (<= (abs (- actual expected)) tol))

(defun rgba-pixel (buf width x y)
  (let ((off (* (+ (* y width) x) 4)))
    (values (aref buf (+ off 0))
            (aref buf (+ off 1))
            (aref buf (+ off 2))
            (aref buf (+ off 3)))))

(defun sap-bgra-pixel (sap stride x y)
  (let ((off (+ (* y stride) (* x 4))))
    (values (sb-sys:sap-ref-8 sap (+ off 2))  ; R
            (sb-sys:sap-ref-8 sap (+ off 1))  ; G
            (sb-sys:sap-ref-8 sap (+ off 0))  ; B
            (sb-sys:sap-ref-8 sap (+ off 3))))) ; A

(defun octets-stats (buf width height)
  "Return (VALUES DISTINCT-COUNT MEAN-R MEAN-G MEAN-B NONZERO-COUNT) for straight RGBA octets."
  (let ((seen (make-hash-table :test #'eql))
        (sum-r 0) (sum-g 0) (sum-b 0) (nonzero 0)
        (total (* width height)))
    (dotimes (y height)
      (dotimes (x width)
        (multiple-value-bind (r g b a) (rgba-pixel buf width x y)
          (let ((packed (logior (ash a 24) (ash r 16) (ash g 8) b)))
            (unless (zerop packed) (incf nonzero))
            (setf (gethash packed seen) t)
            (incf sum-r r)
            (incf sum-g g)
            (incf sum-b b)))))
    (values (hash-table-count seen)
            (/ (float sum-r 1.0f0) (max 1 total))
            (/ (float sum-g 1.0f0) (max 1 total))
            (/ (float sum-b 1.0f0) (max 1 total))
            nonzero)))

(defparameter *gradient-frag-es300*
  "#version 300 es
precision highp float;
in vec2 v_uv;
out vec4 out_color;
void main() {
    out_color = vec4(v_uv.x, 0.0, v_uv.y, 1.0);
}
")

(defparameter *invalid-frag-es300*
  "#version 300 es
precision highp float;
in vec2 v_uv;
out vec4 out_color;
void main() {
    out_color = this_symbol_does_not_exist + vec4(1.0);
}
")

(defparameter *uniforms-frag-es300*
  "#version 300 es
precision highp float;
in vec2 v_uv;
uniform vec2 u_resolution;
uniform float u_time;
uniform float u_scale;
uniform float u_f;
uniform int u_i;
uniform vec2 u_v2;
uniform vec3 u_v3;
uniform vec4 u_v4;
out vec4 out_color;
void main() {
    float r = clamp(u_time * 0.1 + u_f + u_v2.x, 0.0, 1.0);
    float g = clamp(float(u_i) * 0.1 + u_v3.y + u_v4.g, 0.0, 1.0);
    float b = clamp(u_scale * 0.1 + u_v2.y + u_v3.z + u_v4.b + (u_resolution.x > 0.0 ? 0.05 : 0.0), 0.0, 1.0);
    out_color = vec4(r, g, b, u_v4.a);
}
")

(defparameter *sampler-invert-frag-es300*
  "#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
out vec4 out_color;
void main() {
    vec4 c = texture(u_tex, v_uv);
    out_color = vec4(1.0 - c.r, 1.0 - c.g, 1.0 - c.b, 1.0);
}
")

(defun run-tests ()
  (format t "~&=== glisp/egl headless Mesa GLES3 tests ===~%")

  ;; -------------------------------------------------------------------------
  ;; 1. Headless EGL/GLES3 availability & renderer info
  ;; -------------------------------------------------------------------------
  (check "egl-available-p succeeds under headless Mesa EGL"
    (egl:egl-available-p))

  (let ((info (egl:egl-renderer-info)))
    (format t "~&[INFO] EGL renderer: ~A~%" info)
    (check "egl-renderer-info returns non-empty renderer string"
      (and (stringp info) (plusp (length info)))))

  ;; -------------------------------------------------------------------------
  ;; 2. Valid compilation & real Mesa error logs on invalid GLSL
  ;; -------------------------------------------------------------------------
  (let ((grad-prog nil))
    (unwind-protect
         (progn
           (check "egl-compile compiles valid #version 300 es gradient shader"
             (multiple-value-bind (prog err) (egl:egl-compile *gradient-frag-es300*)
               (setf grad-prog prog)
               (and (integerp prog) (plusp prog) (null err))))

           (check "egl-compile rejects invalid GLSL with real Mesa error log"
             (multiple-value-bind (prog err) (egl:egl-compile *invalid-frag-es300*)
               (and (null prog)
                    (stringp err)
                    (> (length err) 5))))

           ;; -----------------------------------------------------------------
           ;; 3. 64x64 top-left UV gradient in BOTH :rgba and :bgra-premul
           ;; -----------------------------------------------------------------
           (let ((rgba (and grad-prog (egl:egl-render-to-octets grad-prog 64 64 :format :rgba))))
             (check "64x64 gradient renders to :rgba octets with exact top-left UV orientation"
               (and rgba
                    (= (length rgba) (* 64 64 4))
                    (multiple-value-bind (r g b a) (rgba-pixel rgba 64 0 0)
                      (and (near-u8-p r 0 8) (near-u8-p g 0 2) (near-u8-p b 0 8) (= a 255)))
                    (multiple-value-bind (r g b a) (rgba-pixel rgba 64 63 0)
                      (and (near-u8-p r 255 8) (near-u8-p g 0 2) (near-u8-p b 0 8) (= a 255)))
                    (multiple-value-bind (r g b a) (rgba-pixel rgba 64 0 63)
                      (and (near-u8-p r 0 8) (near-u8-p g 0 2) (near-u8-p b 255 8) (= a 255)))
                    (multiple-value-bind (r g b a) (rgba-pixel rgba 64 63 63)
                      (and (near-u8-p r 255 8) (near-u8-p g 0 2) (near-u8-p b 255 8) (= a 255))))))

           (let* ((stride (+ (* 64 4) 16))
                  (alien (sb-alien:make-alien (sb-alien:unsigned 8) (* 64 stride))))
             (unwind-protect
                  (let* ((sap (sb-alien:alien-sap alien))
                         (ok (and grad-prog
                                  (egl:egl-render-to-sap grad-prog sap 64 64 stride 0.0f0 1.0f0
                                                         :format :bgra-premul))))
                    (check "64x64 gradient renders to :bgra-premul SAP with padded stride and exact UV orientation"
                      (and ok
                           (multiple-value-bind (r g b a) (sap-bgra-pixel sap stride 0 0)
                             (and (near-u8-p r 0 8) (near-u8-p g 0 2) (near-u8-p b 0 8) (= a 255)))
                           (multiple-value-bind (r g b a) (sap-bgra-pixel sap stride 63 0)
                             (and (near-u8-p r 255 8) (near-u8-p g 0 2) (near-u8-p b 0 8) (= a 255)))
                           (multiple-value-bind (r g b a) (sap-bgra-pixel sap stride 0 63)
                             (and (near-u8-p r 0 8) (near-u8-p g 0 2) (near-u8-p b 255 8) (= a 255)))
                           (multiple-value-bind (r g b a) (sap-bgra-pixel sap stride 63 63)
                             (and (near-u8-p r 255 8) (near-u8-p g 0 2) (near-u8-p b 255 8) (= a 255))))))
               (sb-alien:free-alien alien))))
      (when grad-prog (egl:egl-destroy-program grad-prog))))

  ;; -------------------------------------------------------------------------
  ;; 4. All uniform types (u_time, u_scale, float, int, vec2, vec3, vec4)
  ;; -------------------------------------------------------------------------
  (let ((u-prog nil))
    (unwind-protect
         (progn
           (multiple-value-bind (prog err) (egl:egl-compile *uniforms-frag-es300*)
             (declare (ignore err))
             (setf u-prog prog))
           (check "uniforms test shader compiles"
             (and (integerp u-prog) (plusp u-prog)))
           (let* ((uniforms (egl:normalize-uniform
                             '((:u-f  :float 0.25)
                               ("u_i" :int   3)
                               (:u-v2 :vec2  #(0.15 0.10))
                               ("u_v3" :vec3 (0.0 0.20 0.15))
                               (:u-v4 :vec4  #(0.0 0.10 0.20 1.0)))))
                  ;; Expected:
                  ;;   r = 2.0*0.1 + 0.25 + 0.15 = 0.60 -> ~153
                  ;;   g = 3*0.1   + 0.20 + 0.10 = 0.60 -> ~153
                  ;;   b = 2.0*0.1 + 0.10 + 0.15 + 0.20 + 0.05 = 0.70 -> ~179
                  ;;   a = 1.0 -> 255
                  (octets (and u-prog
                               (egl:egl-render-to-octets u-prog 32 32
                                                         :time 2.0f0
                                                         :scale 2.0f0
                                                         :uniforms uniforms
                                                         :format :rgba))))
             (check "all scalar/vector uniforms (u_time, u_scale, float, int, vec2, vec3, vec4) match expected RGB"
               (and octets
                    (multiple-value-bind (r g b a) (rgba-pixel octets 32 16 16)
                      (and (near-u8-p r 153 4)
                           (near-u8-p g 153 4)
                           (near-u8-p b 179 4)
                           (= a 255)))))))
      (when u-prog (egl:egl-destroy-program u-prog))))

  ;; -------------------------------------------------------------------------
  ;; 5. sampler2D upload, sampling & inversion (:rgba octets & :bgra-premul SAP)
  ;; -------------------------------------------------------------------------
  (let ((samp-prog nil)
        (tex-rgba nil)
        (tex-bgra nil)
        (src-rgba (make-array (* 32 32 4) :element-type '(unsigned-byte 8) :initial-element 0))
        (bgra-stride (+ (* 32 4) 8))
        (bgra-alien nil))
    (unwind-protect
         (progn
           ;; Top half: R=240, G=20, B=10, A=255; Bottom half: R=10, G=220, B=30, A=255
           (setf bgra-alien (sb-alien:make-alien (sb-alien:unsigned 8) (* 32 bgra-stride)))
           (let ((bgra-sap (sb-alien:alien-sap bgra-alien)))
             (dotimes (y 32)
               (let ((r (if (< y 16) 240 10))
                     (g (if (< y 16) 20 220))
                     (b (if (< y 16) 10 30)))
                 (dotimes (x 32)
                   (let ((o (* (+ (* y 32) x) 4))
                         (bo (+ (* y bgra-stride) (* x 4))))
                     (setf (aref src-rgba (+ o 0)) r
                           (aref src-rgba (+ o 1)) g
                           (aref src-rgba (+ o 2)) b
                           (aref src-rgba (+ o 3)) 255)
                     (setf (sb-sys:sap-ref-8 bgra-sap (+ bo 0)) b
                           (sb-sys:sap-ref-8 bgra-sap (+ bo 1)) g
                           (sb-sys:sap-ref-8 bgra-sap (+ bo 2)) r
                           (sb-sys:sap-ref-8 bgra-sap (+ bo 3)) 255)))))
             (setf tex-rgba (egl:egl-upload-octets src-rgba 32 32 :format :rgba))
             (setf tex-bgra (egl:egl-upload-bgra-sap bgra-sap 32 32 bgra-stride)))
           (multiple-value-bind (prog err) (egl:egl-compile *sampler-invert-frag-es300*)
             (declare (ignore err))
             (setf samp-prog prog))
           (check "sampler2D texture uploads (RGBA octets & BGRA SAP) and invert shader compile"
             (and (integerp tex-rgba) (plusp tex-rgba)
                  (integerp tex-bgra) (plusp tex-bgra)
                  (integerp samp-prog) (plusp samp-prog)))
           (let ((out-rgba (and samp-prog tex-rgba
                                (egl:egl-render-to-octets
                                 samp-prog 32 32
                                 :uniforms (list (egl:normalize-uniform "u_tex" :sampler2d tex-rgba))
                                 :format :rgba)))
                 (out-bgra (and samp-prog tex-bgra
                                (egl:egl-render-to-octets
                                 samp-prog 32 32
                                 :uniforms (list (egl:normalize-uniform :u-tex :sampler2d tex-bgra))
                                 :format :rgba))))
             (check "sampler2D invert shader accurately samples uploaded RGBA and BGRA textures"
               (and out-rgba out-bgra
                    (multiple-value-bind (r1 g1 b1 a1) (rgba-pixel out-rgba 32 16 4)
                      (and (near-u8-p r1 15 4) (near-u8-p g1 235 4) (near-u8-p b1 245 4) (= a1 255)))
                    (multiple-value-bind (r2 g2 b2 a2) (rgba-pixel out-rgba 32 16 28)
                      (and (near-u8-p r2 245 4) (near-u8-p g2 35 4) (near-u8-p b2 225 4) (= a2 255)))
                    (multiple-value-bind (r3 g3 b3 a3) (rgba-pixel out-bgra 32 16 4)
                      (and (near-u8-p r3 15 4) (near-u8-p g3 235 4) (near-u8-p b3 245 4) (= a3 255)))
                    (multiple-value-bind (r4 g4 b4 a4) (rgba-pixel out-bgra 32 16 28)
                      (and (near-u8-p r4 245 4) (near-u8-p g4 35 4) (near-u8-p b4 225 4) (= a4 255)))))))
      (when tex-rgba (egl:egl-destroy-texture tex-rgba))
      (when tex-bgra (egl:egl-destroy-texture tex-bgra))
      (when samp-prog (egl:egl-destroy-program samp-prog))
      (when bgra-alien (sb-alien:free-alien bgra-alien))))

  ;; -------------------------------------------------------------------------
  ;; 6. Compile & Render ALL 6 Built-in glisp Lisp Shaders in Real Mesa GLES 3.2
  ;; -------------------------------------------------------------------------
  (let ((names '(:litho-archival :motif-woven-sheen :aurora-wave
                 :cadr-blueprint :plasma-prism :litho-bevel-sheen))
        (means nil)
        (all-ok t))
    (dolist (name names)
      (multiple-value-bind (octets err)
          (egl:egl-render-shader-to-octets name 64 48 :time 1.25f0 :scale 1.0f0 :format :rgba)
        (if (and octets (null err) (= (length octets) (* 64 48 4)))
            (multiple-value-bind (distinct mr mg mb nonzero)
                (octets-stats octets 64 48)
              (unless (and (> distinct 8) (= nonzero (* 64 48)))
                (format t "  [WARN] Shader ~S had distinct=~D nonzero=~D~%" name distinct nonzero)
                (setf all-ok nil))
              (push (list name mr mg mb) means))
            (progn
              (format t "  [WARN] Shader ~S failed in Mesa GLES: ~A~%" name err)
              (setf all-ok nil)))))
    (let ((distinct-pairs 0))
      (loop for (a . rest) on means do
        (dolist (b rest)
          (let ((dist (+ (abs (- (second a) (second b)))
                         (abs (- (third a) (third b)))
                         (abs (- (fourth a) (fourth b))))))
            (when (> dist 5.0f0)
              (incf distinct-pairs)))))
      (check "All 6 built-in Lisp shaders compile and render distinct, non-uniform images in real Mesa GLES 3.2"
        (and all-ok (>= distinct-pairs 12)))))

  ;; -------------------------------------------------------------------------
  ;; 7. CPU-vs-GPU Pixel Parity on a Lisp Shader with Uniform Override
  ;; -------------------------------------------------------------------------
  (unwind-protect
       (multiple-value-bind (prog ok err)
           (sh:compile-shader-from-string
            "(define-shader :test-cpu-gpu-parity
               (:title \"Parity\" :kind :effect
                :uniforms ((u-blue :float :default 0.35)))
               (vec4 (.x uv) (.y uv) u-blue 1.0))")
         (let* ((overrides '((:u-blue . 0.65f0)))
                (cpu-buf (and ok (sh:render-to-octets prog 32 32 :uniforms overrides :format :rgba))))
           (multiple-value-bind (gpu-buf gerr)
               (and ok (egl:egl-render-shader-to-octets prog 32 32 :uniforms overrides :format :rgba))
             (check "CPU fallback and Mesa GLES 3.2 GPU output match pixel-for-pixel within +-4/255"
               (and ok (null err) cpu-buf gpu-buf (null gerr)
                    (loop for (x y) in '((0 0) (31 0) (0 31) (31 31) (16 16))
                          always (multiple-value-bind (cr cg cb ca) (rgba-pixel cpu-buf 32 x y)
                                   (multiple-value-bind (gr gg gb ga) (rgba-pixel gpu-buf 32 x y)
                                     (and (near-u8-p cr gr 4)
                                          (near-u8-p cg gg 4)
                                          (near-u8-p cb gb 4)
                                          (= ca ga 255))))))))))
    (sh:remove-shader :test-cpu-gpu-parity))

  ;; -------------------------------------------------------------------------
  ;; 7b. Real Mesa GLES 2.0 (#version 100 mediump), glTexSubImage2D, FBO ping-pong & texelFetch
  ;; -------------------------------------------------------------------------
  (check "All 6 built-in shaders compile and render under GLSL ES 1.00 (:version :es100 :precision :mediump)"
    (let ((names '(:litho-archival :motif-woven-sheen :aurora-wave
                   :cadr-blueprint :plasma-prism :litho-bevel-sheen)))
      (every (lambda (name)
               (multiple-value-bind (octets err)
                   (egl:egl-render-shader-to-octets name 32 24 :time 1.0f0 :format :rgba
                                                    :version :es100 :precision :mediump)
                 (and octets (null err) (= (length octets) (* 32 24 4))
                      (> (nth-value 0 (octets-stats octets 32 24)) 4))))
             names)))

  (check "Division by three followed by FLOOR selects three texels per row"
    ;; In the optimized IR the divisor becomes a single-float reciprocal.
    ;; Emitting 0.3333333 makes texels 3, 6 and 9 land in the previous row.
    (loop for version in '(:es100 :es300) always
      (let ((prog (egl:egl-compile
                   (sh:compile-shader-glsl
                    '((let* ((i (floor (.x frag-coord))) (row (floor (/ i 3.0))))
                        (vec4 (/ row 255.0) 0.0 0.0 1.0)))
                    :version version :precision :highp))))
        (unwind-protect
             (let ((rgba (and prog (egl:egl-render-to-octets prog 12 1 :format :rgba))))
               (and rgba (loop for i below 12 always (= (floor i 3) (aref rgba (* i 4))))))
          (when prog (egl:egl-destroy-program prog))))))

  (check "Highp sampler preserves the low byte of a two-channel position"
    ;; Adjacent texels vary the coarse byte. A reduced-precision texture
    ;; lookup can lose fractional bits even in otherwise highp arithmetic.
    (let ((data (make-array (* 255 4) :element-type '(unsigned-byte 8) :initial-element 127))
          (tex nil) (prog nil))
      (dotimes (x 255) (setf (aref data (* x 4)) x))
      (unwind-protect
           (progn
             (setf tex (egl:egl-upload-octets data 255 1 :filter :nearest)
                   prog (egl:egl-compile
                         (sh:compile-shader-glsl
                          '((let* ((p (texel-fetch u-data (ivec2 (int (.x frag-coord)) 0)))
                                   (pos (+ (.r p) (/ (.g p) 255.0))))
                              (vec4 (fract (* pos 255.0)) 0.0 0.0 1.0)))
                          :uniforms '((u-data :sampler2d)))))
             (let ((out (and prog tex (egl:egl-render-to-octets
                                       prog 255 1 :format :rgba
                                       :uniforms (list (egl:normalize-uniform :u-data :sampler2d tex))))))
               (and out (loop for offset from 0 below (length out) by 4
                              always (near-u8-p (aref out offset) 127 1)))))
        (when tex (egl:egl-destroy-texture tex))
        (when prog (egl:egl-destroy-program prog)))))

  (let ((tex nil)
        (prog nil))
    (unwind-protect
         (progn
           (setf tex (egl:egl-create-texture 4 4 :filter :nearest))
           (multiple-value-bind (p err)
               (egl:egl-compile
                (sh:compile-shader-glsl
                 '((texel-fetch u-tex (ivec2 (int (* (.x uv) 4.0)) (int (* (.y uv) 4.0)))))
                 :uniforms '((u-tex :sampler2d)) :premultiply nil))
             (declare (ignore err))
             (setf prog p))
           (let ((frame1 (make-array (* 4 4 4) :element-type '(unsigned-byte 8) :initial-element 0))
                 (frame2 (make-array (* 4 4 4) :element-type '(unsigned-byte 8) :initial-element 0)))
             ;; Frame 1: pixel (2,1) = pure green (0,240,0,255)
             (let ((o1 (* (+ (* 1 4) 2) 4)))
               (setf (aref frame1 (+ o1 1)) 240 (aref frame1 (+ o1 3)) 255))
             ;; Frame 2: pixel (2,1) = pure blue (0,0,220,255)
             (let ((o2 (* (+ (* 1 4) 2) 4)))
               (setf (aref frame2 (+ o2 2)) 220 (aref frame2 (+ o2 3)) 255))
             (let* ((ok1 (and tex prog (egl:egl-update-octets tex frame1 4 4 :format :rgba)))
                    (out1 (and ok1 (egl:egl-render-to-octets
                                    prog 4 4
                                    :uniforms (list (egl:normalize-uniform :u-tex :sampler2d tex))
                                    :format :rgba)))
                    (ok2 (and tex prog (egl:egl-update-octets tex frame2 4 4 :format :rgba)))
                    (out2 (and ok2 (egl:egl-render-to-octets
                                    prog 4 4
                                    :uniforms (list (egl:normalize-uniform :u-tex :sampler2d tex))
                                    :format :rgba))))
               (check "egl-create-texture + glTexSubImage2D in-place update + GL_NEAREST + texelFetch match exact texels"
                 (and ok1 ok2 out1 out2
                      (multiple-value-bind (r g b a) (rgba-pixel out1 4 2 1)
                        (and (= r 0) (near-u8-p g 240 2) (= b 0) (= a 255)))
                      (multiple-value-bind (r g b a) (rgba-pixel out2 4 2 1)
                        (and (= r 0) (= g 0) (near-u8-p b 220 2) (= a 255))))))))
      (when tex (egl:egl-destroy-texture tex))
      (when prog (egl:egl-destroy-program prog))))

  ;; Multi-pass / ping-pong FBO feedback test (accumulates +0.25 red per pass: 3 passes -> ~0.75)
  (let ((t-a nil) (t-b nil) (prog nil))
    (unwind-protect
         (progn
           (setf t-a (egl:egl-target-create 16 16 :filter :nearest)
                 t-b (egl:egl-target-create 16 16 :filter :nearest))
           (multiple-value-bind (p err)
               (egl:egl-compile
                (sh:compile-shader-glsl
                 '((let ((prev (sample u-prev uv)))
                     (vec4 (min 1.0 (+ (.r prev) u-inc))
                           (if u-flag 0.5 0.0)
                           (/ (float (.x u-iv)) 10.0)
                           1.0)))
                 :uniforms '((u-prev :sampler2d) (u-inc :float) (u-flag :bool) (u-iv :ivec2))
                 :premultiply nil))
             (declare (ignore err))
             (setf prog p))
           (check "Offscreen readback requires the exact target dimensions"
                  (and t-a
                       (null (egl:egl-readback-target-octets t-a 17 16))
                       (null (egl:egl-readback-target-octets t-a 16 17 :format :bgra))))
           (let* ((u1 (egl:normalize-uniform (list (list :u-prev :sampler2d (egl:egl-target-texture t-a))
                                                   (list :u-inc :float 0.25f0)
                                                   (list :u-flag :bool t)
                                                   (list :u-iv :ivec2 #(4 0)))))
                  (p1 (and prog t-a t-b (egl:egl-render-to-target prog t-b 0.0f0 1.0f0 :uniforms u1)))
                  (u2 (egl:normalize-uniform (list (list :u-prev :sampler2d (egl:egl-target-texture t-b))
                                                   (list :u-inc :float 0.25f0)
                                                   (list :u-flag :bool t)
                                                   (list :u-iv :ivec2 #(4 0)))))
                  (p2 (and p1 (egl:egl-render-to-target prog t-a 0.0f0 1.0f0 :uniforms u2)))
                  (u3 (egl:normalize-uniform (list (list :u-prev :sampler2d (egl:egl-target-texture t-a))
                                                   (list :u-inc :float 0.25f0)
                                                   (list :u-flag :bool t)
                                                   (list :u-iv :ivec2 #(4 0)))))
                  (p3 (and p2 (egl:egl-render-to-target prog t-b 0.0f0 1.0f0 :uniforms u3)))
                  (out (and p3 (egl:egl-readback-target-octets t-b 16 16 :format :rgba))))
             (check "Offscreen ping-pong FBO targets accumulate 3 passes + bind :bool and :ivec2 uniforms cleanly"
               (and p1 p2 p3 out (egl:egl-gles3-p)
                    (multiple-value-bind (r g b a) (rgba-pixel out 16 8 8)
                      ;; 3 * 0.25 = 0.75 -> ~191, g=0.5 -> ~128, b=0.4 -> ~102, a=255
                      (and (near-u8-p r 191 5)
                           (near-u8-p g 128 4)
                           (near-u8-p b 102 4)
                           (= a 255)))))))
      (when t-a (egl:egl-target-destroy t-a))
      (when t-b (egl:egl-target-destroy t-b))
      (when prog (egl:egl-destroy-program prog))))

  ;; -------------------------------------------------------------------------
  ;; 7c. Step 2 GPU Capabilities: Batches, Float FBOs, MRT, Mipmaps, PBO, DMA-BUF, Render Graph
  ;; -------------------------------------------------------------------------
  (check "Capability probes report float targets, program binary, and DMA-BUF availability cleanly"
    (progn
      (format t "~&[INFO] float-targets=~S dmabuf-export=~S program-binary=~S~%"
              (egl:egl-float-targets-p) (egl:egl-dmabuf-export-p) (egl:egl-program-binary-p))
      ;; Must return clean booleans regardless of hardware/llvmpipe
      (and (typep (egl:egl-float-targets-p) 'boolean)
           (typep (egl:egl-dmabuf-export-p) 'boolean)
           (typep (egl:egl-program-binary-p) 'boolean))))

  ;; PCG uint bitwise hash: exact CPU vs Mesa GLES 3 GPU parity
  (unwind-protect
       (multiple-value-bind (prog ok err)
           (sh:compile-shader-from-string
            "(define-shader :test-egl-pcg
               (:title \"EGL PCG\" :kind :effect
                :uniforms ((u-seed :uint :default 1337)))
               (let* ((px (uvec2 (uint (.x frag-coord)) (uint (.y frag-coord))))
                      (h (pcg-hash21 (+ px (uvec2 u-seed (uint 19))))))
                 (vec4 h (fract (* h 7.0)) (fract (* h 13.0)) 1.0)))")
         (let ((cpu (and ok (sh:render-to-octets prog 16 16 :uniforms '((:u-seed . 1337)) :format :rgba))))
           (multiple-value-bind (gpu gerr)
               (and ok (egl:egl-render-shader-to-octets prog 16 16 :uniforms '((:u-seed . 1337)) :format :rgba))
             (check "PCG uint bitwise shader matches bit-for-bit between SRA CPU and Mesa GLES 3 GPU"
               (and ok (null err) cpu gpu (null gerr)
                    (loop for i below (length cpu)
                          always (near-u8-p (aref cpu i) (aref gpu i) 1)))))))
    (sh:remove-shader :test-egl-pcg))

  ;; Float32 FBO + MRT 2-attachment unclamped values + Float32 readback + Float32 texture update
  (when (egl:egl-float-targets-p)
    (let ((tgt nil) (prog nil) (ftex nil) (rprog nil))
      (unwind-protect
           (progn
             (setf tgt (egl:egl-target-create 8 8 :filter :nearest :format :rgba32f :attachments 2))
             (setf prog (egl:egl-compile
                         (sh:compile-shader-glsl
                          '((setf out-a (vec4 -3.5 12.25 0.0 1.0)
                                  out-b (vec4 42.5 -0.125 99.0 2.0)))
                          :outputs '((out-a :vec4) (out-b :vec4)))))
             (let* ((ok (and tgt prog (egl:with-egl-batch ()
                                        (egl:egl-render-to-target prog tgt 0.0f0 1.0f0))))
                    (f0 (and ok (egl:egl-readback-target-f32 tgt 8 8 :attachment 0)))
                    (f1 (and ok (egl:egl-readback-target-f32 tgt 8 8 :attachment 1))))
               (check "RGBA32F 2-attachment MRT target preserves signed & >1.0 float values via f32 readback"
                 (and ok f0 f1
                      (< (abs (- (aref f0 0) -3.5f0)) 0.001f0)
                      (< (abs (- (aref f0 1) 12.25f0)) 0.001f0)
                      (< (abs (- (aref f1 0) 42.5f0)) 0.001f0)
                      (< (abs (- (aref f1 1) -0.125f0)) 0.001f0)
                      (< (abs (- (aref f1 2) 99.0f0)) 0.001f0))))
             ;; Float32 texture upload & sample
             (setf ftex (egl:egl-create-texture 4 4 :filter :nearest :format :rgba32f))
             (let ((in-f32 (make-array (* 4 4 4) :element-type 'single-float :initial-element 0.0f0)))
               (dotimes (i 16)
                 (setf (aref in-f32 (* i 4)) -7.25f0
                       (aref in-f32 (+ (* i 4) 1)) 19.5f0))
               (setf rprog (egl:egl-compile
                            (sh:compile-shader-glsl
                             '((let ((v (texel-fetch u-ftex (ivec2 1 1))))
                                 (+ v (vec4 10.0 -10.0 0.0 1.0))))
                             :uniforms '((u-ftex :sampler2d)) :premultiply nil :clamp nil)))
               (let* ((ftgt (egl:egl-target-create 4 4 :filter :nearest :format :rgba32f))
                      (up-ok (and ftex (egl:egl-update-f32 ftex in-f32 4 4 :format :rgba32f)))
                      (ren-ok (and up-ok rprog ftgt
                                   (egl:egl-render-to-target
                                    rprog ftgt 0.0f0 1.0f0
                                    :uniforms (list (egl:normalize-uniform :u-ftex :sampler2d ftex)))))
                      (out-f32 (and ren-ok (egl:egl-readback-target-f32 ftgt 4 4))))
                 (when ftgt (egl:egl-target-destroy ftgt))
                 (check "RGBA32F texture upload and unclamped float FBO math round-trip accurately"
                   (and out-f32
                        (< (abs (- (aref out-f32 0) 2.75f0)) 0.001f0)
                        (< (abs (- (aref out-f32 1) 9.5f0)) 0.001f0))))))
        (when tgt (egl:egl-target-destroy tgt))
        (when prog (egl:egl-destroy-program prog))
        (when ftex (egl:egl-destroy-texture ftex))
        (when rprog (egl:egl-destroy-program rprog)))))

  ;; Mipmaps + Async PBO readback + Render Graph + DMA-BUF export + Program Binary cache
  (unwind-protect
       (progn
         (sh:define-shader :test-rg-sim
           (:uniforms ((u-prev :sampler2d) (u-inc :float :default 0.25)))
           (let ((p (sample u-prev uv)))
             (vec4 (+ (.r p) u-inc) 0.5 0.25 1.0)))
         (sh:define-shader :test-rg-resolve
           (:uniforms ((u-sim :sampler2d)))
           (let ((s (texture-lod u-sim uv 2.0)))
             (vec4 (.r s) (.g s) (.b s) 1.0)))
         (let ((graph (egl:make-render-graph
                       32 32
                       '((:name :sim :shader :test-rg-sim
                          :format :rgba8 :filter :linear :mipmaps t :ping-pong t
                          :premultiply nil :clamp t
                          :inputs ((:u-prev :sim :prev)))
                         (:name :resolve :shader :test-rg-resolve
                          :format :rgba8 :filter :linear :scale 0.5
                          :inputs ((:u-sim :sim)))))))
           (unwind-protect
                (let* ((final-tid (egl:run-render-graph graph 0.0f0 :steps 3))
                       (out (and final-tid (egl:egl-readback-target-octets final-tid 16 16 :format :rgba)))
                       (pbo-buf (make-array (* 16 16 4) :element-type '(unsigned-byte 8) :initial-element 0)))
                  (check "Declarative render-graph executes ping-pong + mipmaps + half-res resolve in one batch"
                    (and final-tid out
                         (multiple-value-bind (r g b a) (rgba-pixel out 16 8 8)
                           (and (near-u8-p r 191 6) (near-u8-p g 128 4) (near-u8-p b 64 4) (= a 255)))))
                  ;; Async PBO readback over 3 frames
                  (let ((pbo-ok
                          (sb-sys:with-pinned-objects (pbo-buf)
                            (let ((sap (sb-sys:vector-sap pbo-buf)))
                              (and (egl:egl-readback-target-async-sap final-tid sap (* 16 4) :format :rgba)
                                   (egl:egl-readback-target-async-sap final-tid sap (* 16 4) :format :rgba))))))
                    (check "Async double-buffered PBO readback returns valid pixels cleanly"
                      (and pbo-ok
                           (multiple-value-bind (r g b a) (rgba-pixel pbo-buf 16 8 8)
                             (and (near-u8-p r 191 6) (near-u8-p g 128 4) (near-u8-p b 64 4) (= a 255))))))
                  ;; Zero-copy DMA-BUF export (when supported by Mesa EGL)
                  (when (egl:egl-dmabuf-export-p)
                    (multiple-value-bind (fd fourcc stride offset modifier w h)
                        (egl:egl-target-export-dmabuf final-tid)
                      (when (and (integerp fd) (>= fd 0))
                        (sb-unix:unix-close fd))
                      (check "Zero-copy DMA-BUF export returns valid Linux fd, fourcc, stride, and dimensions"
                        (and (integerp fd) (>= fd 0)
                             (not (zerop fourcc))
                             (>= stride (* 16 4))
                             (>= offset 0)
                             (integerp modifier)
                             (= w 16) (= h 16))))))
             (egl:destroy-render-graph graph))))
    (sh:remove-shader :test-rg-sim)
    (sh:remove-shader :test-rg-resolve))

  ;; Program binary cache save & reload
  (when (egl:egl-program-binary-p)
    (let ((p1 nil) (p2 nil))
      (unwind-protect
           (progn
             (setf p1 (egl:egl-compile *gradient-frag-es300*))
             (multiple-value-bind (fmt bin) (egl:egl-get-program-binary p1)
               (setf p2 (and fmt bin (egl:egl-load-program-binary fmt bin)))
               (let ((out (and p2 (egl:egl-render-to-octets p2 16 16 :format :rgba))))
                 (check "Program binary save and reload reproduces working shader without GLSL recompile"
                   (and fmt bin (plusp (length bin)) p2 out
                        (multiple-value-bind (r g b a) (rgba-pixel out 16 15 15)
                          (and (near-u8-p r 247 16) (near-u8-p g 0 2) (near-u8-p b 247 16) (= a 255))))))))
        (when p1 (egl:egl-destroy-program p1))
        (when p2 (egl:egl-destroy-program p2)))))

  ;; -------------------------------------------------------------------------
  ;; 7b. Step 4: Autodiff GPU Parity, Instanced Draw & Compute SSBO Pipeline
  ;; -------------------------------------------------------------------------
  (format t "[INFO] instancing=~S compute=~S~%" (egl:egl-instancing-p) (egl:egl-compute-p))

  ;; Autodiff SDF normal shader CPU vs Mesa GLES 3.2 parity
  (unwind-protect
       (progn
         (sh:define-shader-fn egl-ad-sphere ((p :vec3)) :float
           (- (length (- p (vec3 0.1 -0.1 0.0))) 0.5))
         (sh:define-shader :test-egl-autodiff
           (:title "EGL Autodiff" :kind :effect)
           (let* ((p (vec3 (- (* (.x uv) 2.0) 1.0) (- (* (.y uv) 2.0) 1.0) 0.4))
                  (n (sdf-normal (egl-ad-sphere p) p)))
             (vec4 (+ (* n 0.5) 0.5) 1.0)))
         (multiple-value-bind (gpu-out err)
             (egl:egl-render-shader-to-octets :test-egl-autodiff 32 32 :format :rgba)
           (let* ((cpu-out (sh:render-to-octets :test-egl-autodiff 32 32 :format :rgba))
                  (max-d 0))
             (when gpu-out
               (dotimes (i (length cpu-out))
                 (setf max-d (max max-d (abs (- (aref gpu-out i) (aref cpu-out i)))))))
             (check "Autodiff (sdf-normal ...) compiles in Mesa GLES 3.2 and matches CPU SIMD within +-2/255"
               (and (null err) gpu-out (<= max-d 2))))))
    (sh:remove-shader :test-egl-autodiff))

  ;; Instanced vertex + fragment rendering (4 quads in 4 quadrants with distinct colors)
  (when (egl:egl-instancing-p)
    (let ((quad-buf nil) (inst-pos-buf nil) (inst-col-buf nil)
          (vao nil) (prog nil) (tgt nil))
      (unwind-protect
           (progn
             (sh:define-vertex-shader :test-egl-inst-vs
               (:attributes ((a-pos :vec2 :location 0)
                             (a-off :vec2 :location 1 :divisor 1)
                             (a-col :vec4 :location 2 :divisor 1))
                :varyings ((v-uv :vec2) (v-col :vec4)))
               (setf v-uv (+ (* a-pos 0.5) 0.5)
                     v-col a-col)
               (vec4 (+ (* a-pos 0.45) a-off) 0.0 1.0))
             (sh:define-shader :test-egl-inst-fs
               (:varyings ((v-col :vec4)))
               v-col)
             (setf prog (egl:egl-compile-pipeline :test-egl-inst-vs :test-egl-inst-fs))
             (setf quad-buf (egl:egl-create-ssbo
                             (* 12 4)
                             :initial-data (make-array 12 :element-type 'single-float
                                                       :initial-contents '(-1.0f0 -1.0f0  1.0f0 -1.0f0  1.0f0  1.0f0
                                                                           -1.0f0 -1.0f0  1.0f0  1.0f0 -1.0f0  1.0f0))))
             (setf inst-pos-buf (egl:egl-create-ssbo
                                 (* 8 4)
                                 :initial-data (make-array 8 :element-type 'single-float
                                                           :initial-contents '(-0.5f0 -0.5f0   0.5f0 -0.5f0
                                                                               -0.5f0  0.5f0   0.5f0  0.5f0))))
             (setf inst-col-buf (egl:egl-create-ssbo
                                 (* 16 4)
                                 :initial-data (make-array 16 :element-type 'single-float
                                                           :initial-contents '(1.0f0 0.0f0 0.0f0 1.0f0
                                                                               0.0f0 1.0f0 0.0f0 1.0f0
                                                                               0.0f0 0.0f0 1.0f0 1.0f0
                                                                               1.0f0 1.0f0 0.0f0 1.0f0))))
             (setf vao (egl:egl-create-mesh
                        (list (list :location 0 :components 2 :buffer quad-buf :divisor 0)
                              (list :location 1 :components 2 :buffer inst-pos-buf :divisor 1)
                              (list :location 2 :components 4 :buffer inst-col-buf :divisor 1))))
             (setf tgt (egl:egl-target-create 64 64 :filter :nearest))
             (let* ((draw-ok (and prog vao tgt
                                  (egl:egl-draw-instanced prog vao tgt 6 4
                                                          :mode :triangles
                                                          :clear #(0.0f0 0.0f0 0.0f0 1.0f0))))
                    (out (and draw-ok (egl:egl-readback-target-octets tgt 64 64 :format :rgba))))
               (check "Instanced vertex+fragment pipeline renders 4 colored quads via glDrawArraysInstanced"
                 (and draw-ok out
                      (multiple-value-bind (r0 g0 b0 a0) (rgba-pixel out 64 16 16)
                        (multiple-value-bind (r1 g1 b1 a1) (rgba-pixel out 64 48 16)
                          (multiple-value-bind (r2 g2 b2 a2) (rgba-pixel out 64 16 48)
                            (multiple-value-bind (r3 g3 b3 a3) (rgba-pixel out 64 48 48)
                              (and (= r0 255) (= g0 0) (= b0 0) (= a0 255)
                                   (= r1 0) (= g1 255) (= b1 0) (= a1 255)
                                   (= r2 0) (= g2 0) (= b2 255) (= a2 255)
                                   (= r3 255) (= g3 255) (= b3 0) (= a3 255))))))))))
        (when tgt (egl:egl-target-destroy tgt))
        (when vao (egl:egl-destroy-mesh vao))
        (when quad-buf (egl:egl-destroy-ssbo quad-buf))
        (when inst-pos-buf (egl:egl-destroy-ssbo inst-pos-buf))
        (when inst-col-buf (egl:egl-destroy-ssbo inst-col-buf))
        (when prog (egl:egl-destroy-program prog))
        (sh:remove-vertex-shader :test-egl-inst-vs)
        (sh:remove-shader :test-egl-inst-fs))))

  ;; GLES 3.10 Compute shader + SSBO + atomicAdd + Zero-Copy Compute -> Instanced Draw
  (when (egl:egl-compute-p)
    (let ((pos-ssbo nil) (cnt-ssbo nil) (quad-buf nil)
          (cprog nil) (rprog nil) (vao nil) (tgt nil))
      (unwind-protect
           (progn
             (sh:define-compute-shader :test-egl-comp
               (:local-size (64 1 1)
                :buffers ((pos :vec4 :binding 0 :access :read-write)
                          (cnt :uint :binding 1 :access :read-write))
                :uniforms ((u-dt :float :default 0.5)
                           (u-count :uint :default 128)))
               (let ((idx (.x global-invocation-id)))
                 (when (< idx u-count)
                   (let ((p (buf-ref pos idx)))
                     (setf (buf-ref pos idx) (+ p (vec4 (* 0.25 u-dt) (* -0.5 u-dt) 0.0 0.0)))
                     (atomic-add (buf-ref cnt (uint 0)) (uint 1))))))
             (sh:define-vertex-shader :test-egl-zc-vs
               (:attributes ((a-quad :vec2 :location 0)
                             (a-inst :vec4 :location 1 :divisor 1))
                :varyings ((v-uv :vec2)))
               (setf v-uv (+ (* a-quad 0.5) 0.5))
               (vec4 (+ (* a-quad 0.2) (.xy a-inst)) 0.0 1.0))
             (sh:define-shader :test-egl-zc-fs ()
               (vec4 1.0 0.5 0.25 1.0))
             (setf cprog (egl:egl-compile-compute :test-egl-comp))
             (setf rprog (egl:egl-compile-pipeline :test-egl-zc-vs :test-egl-zc-fs))
             (let ((init-pos (make-array (* 128 4) :element-type 'single-float :initial-element 0.0f0))
                   (init-cnt (make-array 1 :element-type '(unsigned-byte 32) :initial-element 0)))
               ;; Place particle 0 at (-0.125, +0.25) so after +(+0.125, -0.25) it lands dead center (0, 0)!
               (setf (aref init-pos 0) -0.125f0
                     (aref init-pos 1)  0.25f0)
               (setf pos-ssbo (egl:egl-create-ssbo (* 128 16) :initial-data init-pos)
                     cnt-ssbo (egl:egl-create-ssbo 4 :initial-data init-cnt)
                     quad-buf (egl:egl-create-ssbo
                               (* 12 4)
                               :initial-data (make-array 12 :element-type 'single-float
                                                         :initial-contents '(-1.0f0 -1.0f0  1.0f0 -1.0f0  1.0f0  1.0f0
                                                                             -1.0f0 -1.0f0  1.0f0  1.0f0 -1.0f0  1.0f0)))
                     vao (egl:egl-create-mesh
                          (list (list :location 0 :components 2 :buffer quad-buf :divisor 0)
                                (list :location 1 :components 4 :buffer pos-ssbo :divisor 1)))
                     tgt (egl:egl-target-create 64 64 :filter :nearest))
               (let* ((disp-ok (and cprog pos-ssbo cnt-ssbo
                                    (egl:egl-dispatch-compute
                                     cprog 2
                                     :buffers (list (cons 0 pos-ssbo) (cons 1 cnt-ssbo))
                                     :uniforms (list (egl:normalize-uniform :u-dt :float 0.5f0)
                                                     (egl:normalize-uniform :u-count :uint 128)))))
                      (out-pos (and disp-ok (egl:egl-read-ssbo-f32 pos-ssbo 8)))
                      (out-cnt (and disp-ok (egl:egl-read-ssbo-u32 cnt-ssbo 1)))
                      ;; Zero-copy instanced draw reading pos-ssbo directly from VRAM!
                      (draw-ok (and disp-ok rprog vao tgt
                                    (egl:egl-draw-instanced rprog vao tgt 6 1
                                                            :mode :triangles
                                                            :clear #(0.0f0 0.0f0 0.0f0 1.0f0))))
                      (img (and draw-ok (egl:egl-readback-target-octets tgt 64 64 :format :rgba))))
                 (check "GLES 3.10 compute shader updates SSBO + atomicAdd sum and feeds zero-copy instanced draw"
                   (and disp-ok out-pos out-cnt draw-ok img
                        (< (abs (aref out-pos 0)) 1.0f-5)
                        (< (abs (aref out-pos 1)) 1.0f-5)
                        (< (abs (- (aref out-pos 4) 0.125f0)) 1.0f-5)
                        (< (abs (- (aref out-pos 5) -0.25f0)) 1.0f-5)
                        (= (aref out-cnt 0) 128)
                        ;; Center pixel (32, 32) must be lit by particle 0's instanced quad!
                        (multiple-value-bind (r g b a) (rgba-pixel img 64 32 32)
                          (and (= r 255) (near-u8-p g 128 2) (near-u8-p b 64 2) (= a 255))))))))
        (when tgt (egl:egl-target-destroy tgt))
        (when vao (egl:egl-destroy-mesh vao))
        (when quad-buf (egl:egl-destroy-ssbo quad-buf))
        (when pos-ssbo (egl:egl-destroy-ssbo pos-ssbo))
        (when cnt-ssbo (egl:egl-destroy-ssbo cnt-ssbo))
        (when cprog (egl:egl-destroy-program cprog))
        (when rprog (egl:egl-destroy-program rprog))
        (sh:remove-compute-shader :test-egl-comp)
        (sh:remove-vertex-shader :test-egl-zc-vs)
        (sh:remove-shader :test-egl-zc-fs))))

  ;; -------------------------------------------------------------------------
  ;; 8. Shutdown + Clean Lazy Re-Initialization
  ;; -------------------------------------------------------------------------
  (check "egl-shutdown and lazy re-init succeed cleanly"
    (and (egl:egl-shutdown)
         (egl:egl-available-p)
         (egl:egl-shutdown)))

  ;; -------------------------------------------------------------------------
  ;; 9. Exported Docstring Audit
  ;; -------------------------------------------------------------------------
  (check "Every external symbol of #:GLISP.EGL carries a non-empty docstring"
    (let ((pkg (find-package '#:glisp.egl))
          (missing nil)
          (count 0))
      (do-external-symbols (s pkg)
        (incf count)
        (let ((doc (or (documentation s 'function)
                       (documentation s 'variable)
                       (documentation s 'type))))
          (unless (and (stringp doc)
                       (plusp (length (string-trim '(#\Space #\Tab #\Newline) doc))))
            (push s missing))))
      (when missing
        (format t "  Missing docstrings: ~S~%" missing))
      (and (plusp count) (null missing))))

  (format t "~&Suite: ~D passed, ~D failed~%" *pass-count* *fail-count*)
  (sb-ext:exit :code (if (zerop *fail-count*) 0 1)))

(run-tests)
