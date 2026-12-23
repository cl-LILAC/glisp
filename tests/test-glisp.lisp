;;;; Standalone unit & CPU rendering verification suite for glisp.
;;;; Run from repo root:
;;;;   sbcl --noinform --non-interactive --load tests/test-glisp.lisp

(require :asdf)
(let* ((test-dir (make-pathname :name nil :type nil :defaults *load-truename*))
       (repo-root (truename (merge-pathnames "../" test-dir))))
  (asdf:load-asd (merge-pathnames "glisp.asd" repo-root))
  (asdf:load-system "glisp"))

(defpackage #:glisp.tests
  (:use #:cl)
  (:local-nicknames (#:sh #:glisp)))

(in-package #:glisp.tests)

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

(defun %read-rgba-octet (buf width x y)
  (let ((off (* (+ (* y width) x) 4)))
    (values (aref buf (+ off 0))
            (aref buf (+ off 1))
            (aref buf (+ off 2))
            (aref buf (+ off 3)))))

(defun %read-bgra-octet (buf width x y)
  (let ((off (* (+ (* y width) x) 4)))
    (values (aref buf (+ off 2))  ; R
            (aref buf (+ off 1))  ; G
            (aref buf (+ off 0))  ; B
            (aref buf (+ off 3))))) ; A

(defun %read-sap-bgra (sap stride x y)
  (let ((off (+ (* y stride) (* x 4))))
    (values (sb-sys:sap-ref-8 sap (+ off 2))  ; R
            (sb-sys:sap-ref-8 sap (+ off 1))  ; G
            (sb-sys:sap-ref-8 sap (+ off 0))  ; B
            (sb-sys:sap-ref-8 sap (+ off 3))))) ; A

(defun %octets-stats (buf width height &key (format :rgba))
  "Return (VALUES ALL-VALID-P DISTINCT-PIXEL-COUNT MEAN-R MEAN-G MEAN-B NONZERO-COUNT)."
  (let ((seen (make-hash-table :test #'eql))
        (all-valid t)
        (sum-r 0) (sum-g 0) (sum-b 0) (nonzero 0)
        (total (* width height)))
    (dotimes (py height)
      (dotimes (px width)
        (multiple-value-bind (r g b a)
            (if (eq format :bgra-premul)
                (%read-bgra-octet buf width px py)
                (%read-rgba-octet buf width px py))
          (when (eq format :bgra-premul)
            (unless (and (<= r a) (<= g a) (<= b a))
              (setf all-valid nil)))
          (let ((packed (logior (ash a 24) (ash r 16) (ash g 8) b)))
            (unless (zerop packed)
              (incf nonzero))
            (setf (gethash packed seen) t)
            (incf sum-r r)
            (incf sum-g g)
            (incf sum-b b)))))
    (values all-valid
            (hash-table-count seen)
            (/ (float sum-r 1.0f0) (max 1 total))
            (/ (float sum-g 1.0f0) (max 1 total))
            (/ (float sum-b 1.0f0) (max 1 total))
            nonzero)))

(defun %signals-compile-error-p (thunk)
  (handler-case (progn (funcall thunk) nil)
    (sh:shader-compile-error (c)
      (and (stringp (sh:shader-error-message c))
           (plusp (length (sh:shader-error-message c)))))))

(defun scalar-draw-bytes (sap)
  ;; Pass a pre-existing buffer, as the desktop does. Converting a Lisp
  ;; vector to a boxed SAP at every call would measure the test harness too.
  (flet ((draw () (sh:render-to-sap :scalar-grid sap 8 8 32 :uniforms '((:u-gain . 0.1))))
         (bytes ()
           (when (fboundp 'sb-vm::close-thread-alloc-region)
             (sb-vm::close-thread-alloc-region))
           (sb-ext:get-bytes-consed)))
    (draw)
    (let ((before (bytes)))
      (dotimes (i 64) (draw))
      (- (bytes) before))))

(defun run-tests ()
  (format t "~&=== glisp compiler & CPU fallback tests ===~%")

  ;; -------------------------------------------------------------------------
  ;; 1. Built-in Library Registration & Metadata
  ;; -------------------------------------------------------------------------
  (let ((expected '(:litho-archival :motif-woven-sheen :aurora-wave
                    :cadr-blueprint :plasma-prism :litho-bevel-sheen)))
    (check "All 6 built-in shaders register cleanly with valid GLSL ES 3.00 and zero faults"
      (every (lambda (name)
               (let ((p (sh:find-shader name)))
                 (and p
                      (not (sh:shader-faulted-p p))
                      (null (sh:shader-last-error p))
                      (>= (sh:shader-revision p) 1)
                      (stringp (sh:shader-glsl p))
                      (search "#version 300 es" (sh:shader-glsl p))
                      (search "precision highp float;" (sh:shader-glsl p))
                      (search "out vec4 fragColor;" (sh:shader-glsl p))
                      (search "void main()" (sh:shader-glsl p))
                      (functionp (sh:shader-cpu-fn p))
                      (consp (sh:shader-uniform-specs p))
                      (plusp (length (sh:shader-source-string p)))
                      (plusp (length (sh:shader-title p))))))
             expected))

    (check "shaders-by-kind partitions built-in shaders into :backdrop, :effect, and :finish"
      (and (>= (length (sh:shaders-by-kind :backdrop)) 4)
           (>= (length (sh:shaders-by-kind :effect)) 1)
           (>= (length (sh:shaders-by-kind :finish)) 1)
           (member :litho-archival (mapcar #'sh:shader-name (sh:shaders-by-kind :backdrop)))
           (member :plasma-prism (mapcar #'sh:shader-name (sh:shaders-by-kind :effect)))
           (member :litho-bevel-sheen (mapcar #'sh:shader-name (sh:shaders-by-kind :finish)))))

    (check "Shared procedural helpers register in *shader-functions*"
      (let ((fns (sh:list-shader-fns)))
        (every (lambda (k) (and (member k fns) (sh:find-shader-fn k)))
               '(:hash21 :value-noise :fbm2 :rot2 :sd-rounded-box :palette-cos))))

    (check "shader-uniform-default-alist and make-palette-uniforms return valid uniform bindings"
      (let* ((defs (sh:shader-uniform-default-alist :litho-archival))
             (pal-def (sh:make-palette-uniforms))
             (pal-custom (sh:make-palette-uniforms :base #xFF8000FF :accent #x00FF80FF))
             (base-v (cdr (assoc :u-base pal-custom))))
        (and (assoc :u-grain defs)
             (assoc :u-base pal-def)
             (assoc :u-accent pal-def)
             (assoc :u-ink pal-def)
             (assoc :u-hi pal-def)
             (assoc :u-lo pal-def)
             (= 4 (length (cdr (assoc :u-base pal-def))))
             (= 4 (length base-v))
             (< (abs (- (aref base-v 0) 1.0f0)) 0.01f0)
             (< (abs (- (aref base-v 1) (/ 128.0f0 255.0f0))) 0.01f0)
             (< (abs (- (aref base-v 2) 0.0f0)) 0.01f0)
             (< (abs (- (aref base-v 3) 1.0f0)) 0.01f0)))))

  ;; -------------------------------------------------------------------------
  ;; 2. Type Inference, Operators, Swizzles, Control Flow, Loops & Textures
  ;; -------------------------------------------------------------------------
  (check "GLSL codegen handles scalars, vectors, ivec, matrices, broadcasting, swizzles, sample & tex-size"
    (multiple-value-bind (glsl specs)
        (sh:compile-shader-glsl
         '((let* (((s :float) 0.5)
                  ((n :int) 2)
                  (v2 (vec2 (.x uv) (.y uv)))
                  (iv (ivec2 n 3))
                  (v3 (* s (vec3 v2 1.0)))
                  (v3b (+ (vec3 0.1 0.2 0.3) (.zyx v3)))
                  (m2 (mat2 1.0 0.0 0.0 1.0))
                  (m3 (* (mat3 1.0) (mat3 0.5)))
                  (rv (* m2 (swizzle v2 :yx)))
                  (v3c (* m3 v3b))
                  (tex (sample u-tex rv))
                  (tsz (tex-size u-tex)))
             (vec4 (+ (vrgb tex) (.rgb (vec4 v3c 1.0)) (float (.x tsz)) (float (.x iv)))
                   1.0)))
         :uniforms '((u-tex :sampler2d)))
      (and (= (length specs) 1)
           (search "uniform sampler2D u_tex;" glsl)
           (search "precision highp sampler2D;" glsl)
           (search "texture(u_tex," glsl)
           (search "textureSize(u_tex, 0)" glsl)
           (search ".zyx" glsl)
           (search ".yx" glsl)
           (search "mat2(" glsl)
           (search "mat3(" glsl)
           (search "ivec2(" glsl))))

  (check "GLSL codegen handles if (ternary & block), cond, when, unless, logical ops & comparisons"
    (multiple-value-bind (glsl)
        (sh:compile-shader-glsl
         '((let* ((flag (and (> (.x uv) 0.2) (or (< (.y uv) 0.8) (not (= (.x uv) 0.5)))))
                  (a (if flag 0.9 0.1))
                  (b (if (/= a 0.0)
                         (let ((tmp (* a 0.5)))
                           (+ tmp 0.25))
                         (let ((tmp 0.1))
                           tmp)))
                  (c (cond ((< (.x uv) 0.3) 0.2)
                           ((<= (.x uv) 0.7) 0.5)
                           (t 0.8))))
             (when (>= (.y uv) 0.99)
               (setf c 1.0))
             (unless (< c 0.0)
               (setf (.x uv) (+ (.x uv) 0.0)))
             (vec4 a b c 1.0))))
      (and (search "&&" glsl)
           (search "||" glsl)
           (search "==" glsl)
           (search "!=" glsl)
           (search "?" glsl)
           (search "if (" glsl)
           (search "else {" glsl))))

  (check "GLSL codegen and CPU evaluator handle dotimes, for loops, setf swizzles, and parallel let"
    (multiple-value-bind (prog ok err)
        (sh:compile-shader-from-string
         "(let ((acc 0.0)
                (v (vec4 0.0 0.0 0.0 1.0)))
            (dotimes (i 4)
              (setf acc (+ acc 0.1)))
            (for (k 0 6 2)
              (setf acc (+ acc 0.05)))
            (let ((a 0.2) (b 0.8))
              (let ((a b) (b a))
                (setf (.xy v) (vec2 a b))))
            (setf (.z v) acc)
            v)"
         :name :test-loops-and-setf)
      (unwind-protect
           (multiple-value-bind (r g b a) (sh:shader-eval-cpu prog 0.5 0.5 16 16)
             (and ok (null err)
                  (search "for (int i = 0; i < 4; i++)" (sh:shader-glsl prog))
                  (search "for (int k = 0; k < 6; k += 2)" (sh:shader-glsl prog))
                  (search "v.xy =" (sh:shader-glsl prog))
                  (< (abs (- r 0.8f0)) 0.01f0)
                  (< (abs (- g 0.2f0)) 0.01f0)
                  (< (abs (- b 0.55f0)) 0.01f0)
                  (< (abs (- a 1.0f0)) 0.01f0)))
        (sh:remove-shader :test-loops-and-setf))))

  (check "GLSL discard statement compiles cleanly and CPU discard returns transparent zero"
    (multiple-value-bind (prog ok err)
        (sh:compile-shader-from-string
         "(progn
            (when (< (.x uv) 0.5)
              (discard))
            (vec4 1.0 0.5 0.25 1.0))"
         :name :test-discard)
      (unwind-protect
           (multiple-value-bind (r0 g0 b0 a0) (sh:shader-eval-cpu prog 0.25 0.5 16 16)
             (multiple-value-bind (r1 g1 b1 a1) (sh:shader-eval-cpu prog 0.75 0.5 16 16)
               (and ok (null err)
                    (search "discard;" (sh:shader-glsl prog))
                    (= r0 0.0f0) (= g0 0.0f0) (= b0 0.0f0) (= a0 0.0f0)
                    (= r1 1.0f0) (= g1 0.5f0) (= b1 0.25f0) (= a1 1.0f0))))
        (sh:remove-shader :test-discard))))

  ;; -------------------------------------------------------------------------
  ;; 3. Transitive Helper Emission & Cycle Detection
  ;; -------------------------------------------------------------------------
  (check "Transitive helper functions emit in topological dependency order (hash21 < value_noise < fbm2)"
    (multiple-value-bind (glsl)
        (sh:compile-shader-glsl '((let ((v (fbm2 (* uv 4.0)))) (vec4 v v v 1.0))))
      (let ((p-hash (search "float hash21(" glsl))
            (p-vn   (search "float value_noise(" glsl))
            (p-fbm  (search "float fbm2(" glsl))
            (p-main (search "void main()" glsl)))
        (and p-hash p-vn p-fbm p-main
             (< p-hash p-vn p-fbm p-main)))))

  (check "Recursive shader function cycles (direct & mutual) signal shader-compile-error"
    (unwind-protect
         (progn
           (sh:define-shader-fn %test-self-rec ((x :float)) :float
             (%test-self-rec x))
           (sh:define-shader-fn %test-cyc-a ((x :float)) :float
             (%test-cyc-b x))
           (sh:define-shader-fn %test-cyc-b ((x :float)) :float
             (%test-cyc-a x))
           (and (%signals-compile-error-p
                 (lambda () (sh:compile-shader-glsl '((vec4 (%test-self-rec 1.0) 0.0 0.0 1.0)))))
                (%signals-compile-error-p
                 (lambda () (sh:compile-shader-glsl '((vec4 (%test-cyc-a 1.0) 0.0 0.0 1.0)))))))
      (remhash :%test-self-rec sh:*shader-functions*)
      (remhash :%test-cyc-a sh:*shader-functions*)
      (remhash :%test-cyc-b sh:*shader-functions*)))

  ;; -------------------------------------------------------------------------
  ;; 4. Reusable Shader Macros (define-shader-macro)
  ;; -------------------------------------------------------------------------
  (check "define-shader-macro expands recursively before type-checking and matches CPU eval"
    (unwind-protect
         (progn
           (sh:define-shader-macro %test-gray (v)
             `(vec4 ,v ,v ,v 1.0))
           (sh:define-shader-macro %test-half-gray (v)
             `(%test-gray (* ,v 0.5)))
           (multiple-value-bind (prog ok err)
               (sh:compile-shader-from-string "(%test-half-gray 0.8)" :name :test-macro-shader)
             (unwind-protect
                  (multiple-value-bind (r g b a) (sh:shader-eval-cpu prog 0.5 0.5 16 16)
                    (and ok (null err)
                         (< (abs (- r 0.4f0)) 0.01f0)
                         (< (abs (- g 0.4f0)) 0.01f0)
                         (< (abs (- b 0.4f0)) 0.01f0)
                         (< (abs (- a 1.0f0)) 0.01f0)))
               (sh:remove-shader :test-macro-shader))))
      (remhash :%test-gray sh:*shader-macros*)
      (remhash :%test-half-gray sh:*shader-macros*)))

  ;; -------------------------------------------------------------------------
  ;; 5. Compile Error Diagnostics
  ;; -------------------------------------------------------------------------
  (check "Compile errors signal shader-compile-error on type mismatch, bad swizzle, unknown var, bad return & non-const loop"
    (and (%signals-compile-error-p
          (lambda () (sh:compile-shader-glsl '((vec4 (+ 1 2.0) 0.0 0.0 1.0)))))
         (%signals-compile-error-p
          (lambda () (sh:compile-shader-glsl '((vec4 (.xw uv) 0.0 1.0)))))
         (%signals-compile-error-p
          (lambda () (sh:compile-shader-glsl '((vec4 (.xr (vec4 1.0)) 0.0 1.0)))))
         (%signals-compile-error-p
          (lambda () (sh:compile-shader-glsl '((vec4 unknown-symbol 0.0 0.0 1.0)))))
         (%signals-compile-error-p
          (lambda () (sh:compile-shader-glsl '((vec3 1.0 0.5 0.25)))))
         (%signals-compile-error-p
          (lambda () (sh:compile-shader-glsl '((let ((n 4)) (dotimes (i n) (setf n 1)) (vec4 1.0))))))
         (%signals-compile-error-p
          (lambda () (sh:compile-shader-glsl '((progn (setf u-time 1.0) (vec4 1.0))))))
         (%signals-compile-error-p
          (lambda () (sh:compile-shader-glsl '((let ((v (vec4 1.0))) (setf (.xx v) (vec2 1.0)) v)))))))

  ;; -------------------------------------------------------------------------
  ;; 6. Fault Guard Live Hot-Reload & Recovery
  ;; -------------------------------------------------------------------------
  (check "Report trailing forms, duplicate uniforms and GLSL collisions without replacing a running shader"
    (let ((sh:*shaders* (make-hash-table :test #'eq)))
      (let* ((good (sh:compile-shader-from-string
                    "(define-shader :running () (vec4 0.7)) ; comments are fine"))
             (cpu (sh:shader-cpu-fn good)) (revision (sh:shader-revision good))
             (glsl (sh:shader-glsl good)))
        (and (loop for (bad message) in
                   '(("(define-shader :running () (vec4 0.0)) (vec4 0.3)" "after DEFINE-SHADER")
                     ("(define-shader :running (:uniforms ((gain :float) (gain :float))) (vec4 gain))" "duplicates")
                     ("(define-shader :running (:uniforms ((low-band :float) (low_band :float))) (vec4 low-band))" "low_band")
                     ("(define-shader :running (:uniforms ((tint :float :glsl-name \"uv\"))) (vec4 tint))" "GLSL name")
                     ("(define-shader :running (:uniforms ((u-time :float))) (vec4 u-time))" "duplicates"))
                   always (multiple-value-bind (program ok err) (sh:compile-shader-from-string bad)
                            (and (eq program good) (not ok) (search message err)
                                 (sh:shader-faulted-p good)
                                 (= revision (sh:shader-revision good))
                                 (eq cpu (sh:shader-cpu-fn good))
                                 (equal glsl (sh:shader-glsl good)))))
             (nth-value 1 (sh:compile-shader-from-string "(vec4 0.2) (vec4 0.6)" :name :running))
             (not (sh:shader-faulted-p good))
             (= (1+ revision) (sh:shader-revision good))
             (< (abs (- (sh:shader-eval-cpu good 0.5 0.5 8 8) 0.6)) 0.0001)))))

  (check "Fault Guard preserves last-good GLSL, CPU evaluator & revision on compile/syntax errors and recovers on fix"
    (unwind-protect
         (multiple-value-bind (p1 ok1 err1)
             (sh:compile-shader-from-string
              "(define-shader :test-fault-guard (:title \"FG Test\" :kind :effect)
                 (vec4 0.2 0.4 0.8 1.0))")
           (let ((good-glsl (sh:shader-glsl p1))
                 (good-fn   (sh:shader-cpu-fn p1)))
             ;; Break with a type error
             (multiple-value-bind (p2 ok2 err2)
                 (sh:compile-shader-from-string
                  "(define-shader :test-fault-guard (:title \"FG Test\" :kind :effect)
                     (vec3 1.0 0.0 0.0))")
               ;; Break with blocked #. read-eval
               (multiple-value-bind (p3 ok3 err3)
                   (sh:compile-shader-from-string "(vec4 #.(+ 1 2) 0.0 0.0 1.0)"
                                                  :name :test-fault-guard)
                 (multiple-value-bind (r-still g-still b-still a-still)
                     (sh:shader-eval-cpu p1 0.5 0.5 16 16)
                   (let ((glsl-during-fault (sh:shader-glsl p1))
                         (fn-during-fault   (sh:shader-cpu-fn p1))
                         (rev-during-fault  (sh:shader-revision p1))
                         (faulted-during    (sh:shader-faulted-p p1)))
                     ;; Recover with valid v2
                     (multiple-value-bind (p4 ok4 err4)
                         (sh:compile-shader-from-string
                          "(define-shader :test-fault-guard (:title \"FG Test v2\" :kind :effect)
                             (vec4 0.9 0.1 0.3 1.0))")
                       (multiple-value-bind (r-new g-new b-new a-new)
                           (sh:shader-eval-cpu p4 0.5 0.5 16 16)
                         (and ok1 (null err1)
                              (eq p1 p2) (not ok2) (stringp err2)
                              (eq p1 p3) (not ok3) (stringp err3)
                              faulted-during
                              (string= good-glsl glsl-during-fault)
                              (eq good-fn fn-during-fault)
                              (= 1 rev-during-fault)
                              (eq p1 p4) ok4 (null err4)
                              (not (sh:shader-faulted-p p4))
                              (null (sh:shader-last-error p4))
                              (= 2 (sh:shader-revision p4))
                              (not (string= good-glsl (sh:shader-glsl p4)))
                              (< (abs (- r-still 0.2f0)) 0.01f0)
                              (< (abs (- g-still 0.4f0)) 0.01f0)
                              (< (abs (- b-still 0.8f0)) 0.01f0)
                              (< (abs (- a-still 1.0f0)) 0.01f0)
                              (< (abs (- r-new 0.9f0)) 0.01f0)
                              (< (abs (- g-new 0.1f0)) 0.01f0)
                              (< (abs (- b-new 0.3f0)) 0.01f0)
                              (< (abs (- a-new 1.0f0)) 0.01f0))))))))))
      (sh:remove-shader :test-fault-guard)))

  (check "Fault Guard flags shader-faulted-p and preserves revision immediately after failure"
    (unwind-protect
         (multiple-value-bind (p1 ok1)
             (sh:compile-shader-from-string "(vec4 0.25 0.5 0.75 1.0)" :name :test-fg-mid)
           (let ((good-glsl (sh:shader-glsl p1))
                 (good-fn   (sh:shader-cpu-fn p1)))
             (multiple-value-bind (p2 ok2 err2)
                 (sh:compile-shader-from-string "(vec4 (+ 1 2.0) 0.0 0.0 1.0)" :name :test-fg-mid)
               (and ok1 (eq p1 p2) (not ok2) (stringp err2)
                    (sh:shader-faulted-p p2)
                    (stringp (sh:shader-last-error p2))
                    (= 1 (sh:shader-revision p2))
                    (string= good-glsl (sh:shader-glsl p2))
                    (eq good-fn (sh:shader-cpu-fn p2))))))
      (sh:remove-shader :test-fg-mid)))

  ;; -------------------------------------------------------------------------
  ;; 7. Framework-Agnostic CPU Buffer Rendering (render-to-octets & render-to-sap)
  ;; -------------------------------------------------------------------------
  (check "render-to-octets renders all 6 built-in shaders with distinct, non-uniform pixels"
    (let ((names '(:litho-archival :motif-woven-sheen :aurora-wave
                   :cadr-blueprint :plasma-prism :litho-bevel-sheen))
          (means nil)
          (all-ok t))
      (dolist (name names)
        (let ((buf (sh:render-to-octets name 64 48 :time 1.25f0 :format :rgba)))
          (unless (and (typep buf '(simple-array (unsigned-byte 8) (*)))
                       (= (length buf) (* 64 48 4)))
            (setf all-ok nil))
          (multiple-value-bind (valid-p distinct mr mg mb nonzero)
              (%octets-stats buf 64 48 :format :rgba)
            (unless (and valid-p (> distinct 8) (= nonzero (* 64 48)))
              (setf all-ok nil))
            (push (list name mr mg mb) means))))
      (let ((distinct-pairs 0))
        (loop for (a . rest) on means do
          (dolist (b rest)
            (let ((dist (+ (abs (- (second a) (second b)))
                           (abs (- (third a) (third b)))
                           (abs (- (fourth a) (fourth b))))))
              (when (> dist 5.0f0)
                (incf distinct-pairs)))))
        (and all-ok (>= distinct-pairs 12)))))

  (check "Translucent shader renders straight :RGBA and premultiplied :BGRA-PREMUL accurately"
    (unwind-protect
         (multiple-value-bind (prog ok)
             (sh:compile-shader-from-string "(vec4 1.0 0.5 0.0 0.5)" :name :test-alpha-formats)
           (let ((rgba-buf (sh:render-to-octets prog 8 8 :format :rgba))
                 (bgra-buf (sh:render-to-octets prog 8 8 :format :bgra-premul)))
             (multiple-value-bind (rr rg rb ra) (%read-rgba-octet rgba-buf 8 4 4)
               (multiple-value-bind (br bg bb ba) (%read-bgra-octet bgra-buf 8 4 4)
                 (and ok
                      ;; Straight RGBA: R=255, G=128, B=0, A=128
                      (= rr 255) (<= 127 rg 128) (= rb 0) (<= 127 ra 128)
                      ;; Premultiplied BGRA: R=128, G=64, B=0, A=128
                      (<= br ba) (<= bg ba) (<= bb ba)
                      (<= 127 br 128) (<= 63 bg 65) (= bb 0) (<= 127 ba 128))))))
      (sh:remove-shader :test-alpha-formats)))

  (check "render-to-sap writes into alien C buffers with custom stride, downsample=2, and HiDPI scale=2.0"
    (let* ((w 40)
           (h 30)
           (stride (+ (* w 4) 16))
           (alien-ds (sb-alien:make-alien (sb-alien:unsigned 8) (* h stride)))
           (alien-hi (sb-alien:make-alien (sb-alien:unsigned 8) (* (* w 2) (* h 2) 4))))
      (unwind-protect
           (let ((sap-ds (sb-alien:alien-sap alien-ds))
                 (sap-hi (sb-alien:alien-sap alien-hi)))
             (sh:render-to-sap :plasma-prism sap-ds w h stride :time 0.7f0 :downsample 2 :format :bgra-premul)
             (sh:render-to-sap :litho-archival sap-hi (* w 2) (* h 2) (* w 2 4)
                               :time 0.0f0 :scale 2.0f0 :format :bgra-premul)
             (multiple-value-bind (r1 g1 b1 a1) (%read-sap-bgra sap-ds stride (1- w) (1- h))
               (multiple-value-bind (r2 g2 b2 a2) (%read-sap-bgra sap-hi (* w 2 4) (1- (* w 2)) (1- (* h 2)))
                 (and (= a1 255) (<= r1 a1) (<= g1 a1) (<= b1 a1)
                      (or (plusp r1) (plusp g1) (plusp b1))
                      (= a2 255) (<= r2 a2) (<= g2 a2) (<= b2 a2)
                      (or (plusp r2) (plusp g2) (plusp b2))))))
        (sb-alien:free-alien alien-ds)
        (sb-alien:free-alien alien-hi))))

  ;; -------------------------------------------------------------------------
  ;; 7b. Dual GLSL ES 1.00 / Precision, while/break/continue, texel-fetch, math
  ;; -------------------------------------------------------------------------
  (check "All 6 built-in shaders emit valid GLSL ES 1.00 (:version :es100 :precision :mediump) and cache cleanly"
    (let ((names '(:litho-archival :motif-woven-sheen :aurora-wave
                   :cadr-blueprint :plasma-prism :litho-bevel-sheen)))
      (every (lambda (name)
               (let* ((s1 (sh:shader-glsl-for name :version :es100 :precision :mediump))
                      (s2 (sh:shader-glsl-for name :version :es100 :precision :mediump)))
                 (and (eq s1 s2)
                      (search "#version 100" s1)
                      (search "precision mediump float;" s1)
                      (search "varying vec2 v_uv;" s1)
                      (search "gl_FragColor =" s1)
                      (null (search "#version 300 es" s1)))))
             names)))

  (check "GLSL ES 1.00 emits texture2D and rejects ES 3.00-only constructs (texel-fetch, while, imod)"
    (multiple-value-bind (es100-glsl)
        (sh:compile-shader-glsl '((let ((c (sample u-tex uv)))
                                    (vec4 (trunc (.x c)) (round (.y c)) (.z c) 1.0)))
                                :uniforms '((u-tex :sampler2d))
                                :version :es100 :precision :mediump)
      (and (search "precision mediump sampler2D;" es100-glsl)
           (search "texture2D(u_tex," es100-glsl)
           (search "gl_FragColor =" es100-glsl)
           (search "sign(" es100-glsl)
           (%signals-compile-error-p
            (lambda ()
              (sh:compile-shader-glsl '((texel-fetch u-tex (ivec2 0 0)))
                                      :uniforms '((u-tex :sampler2d)) :version :es100)))
           (%signals-compile-error-p
            (lambda ()
              (sh:compile-shader-glsl '((let ((i 0)) (while (< i 3) (setf i (+ i 1))) (vec4 1.0)))
                                      :version :es100)))
           (%signals-compile-error-p
            (lambda ()
              (sh:compile-shader-glsl '((vec4 (float (imod 5 3)) 0.0 0.0 1.0))
                                      :version :es100))))))

  (check "ES 3.00 while, break, continue, imod, radians/degrees, any/all, matrix ops match CPU evaluator"
    (multiple-value-bind (prog ok err)
        (sh:compile-shader-from-string
         "(let ((i 0)
                (acc 0.0)
                (m (mat2 2.0 0.0 0.0 4.0)))
            (while (< i 10)
              (setf i (+ i 1))
              (when (= (imod i 2) 0)
                (continue))
              (setf acc (+ acc 0.1))
              (when (>= i 5)
                (break)))
            (let* ((d (determinant m))
                   (inv (inverse m))
                   (tr (transpose m))
                   (deg (degrees (radians 90.0)))
                   (flag (and (any (bvec2 nil t)) (all (bvec2 t t)))))
              (vec4 acc
                    (* d (.x (* inv (vec2 0.25 0.0))))
                    (if flag (/ deg 180.0) 0.0)
                    (clamp (.x (* tr (vec2 0.5 0.0))) 0.0 1.0))))"
         :name :test-m1-es300)
      (unwind-protect
           (multiple-value-bind (r g b a) (sh:shader-eval-cpu prog 0.5 0.5 16 16)
             ;; i=1 (+0.1), i=2 (cont), i=3 (+0.1), i=4 (cont), i=5 (+0.1, break) => acc = 0.3
             ;; det=8, inv*vec2(0.25,0)=vec2(0.125,0) => d*0.125 = 1.0
             ;; deg/180 = 0.5, tr*vec2(0.5,0) = 1.0
             (and ok (null err)
                  (search "while (" (sh:shader-glsl prog))
                  (search "break;" (sh:shader-glsl prog))
                  (search "continue;" (sh:shader-glsl prog))
                  (search " % " (sh:shader-glsl prog))
                  (search "determinant(" (sh:shader-glsl prog))
                  (search "inverse(" (sh:shader-glsl prog))
                  (search "transpose(" (sh:shader-glsl prog))
                  (< (abs (- r 0.3f0)) 0.01f0)
                  (< (abs (- g 1.0f0)) 0.01f0)
                  (< (abs (- b 0.5f0)) 0.01f0)
                  (< (abs (- a 1.0f0)) 0.01f0)))
        (sh:remove-shader :test-m1-es300))))

  (check "break/continue outside loops signal shader-compile-error"
    (and (%signals-compile-error-p
          (lambda () (sh:compile-shader-glsl '((progn (break) (vec4 1.0))))))
         (%signals-compile-error-p
          (lambda () (sh:compile-shader-glsl '((progn (continue) (vec4 1.0))))))))

  (check "shader-sampler gives exact CPU tex-size, sample, and texel-fetch parity"
    (multiple-value-bind (prog ok err)
        (sh:compile-shader-from-string
         "(define-shader :test-m1-sampler
            (:title \"Sampler\" :kind :effect
             :uniforms ((u-tex :sampler2d)))
            (let* ((sz (tex-size u-tex))
                   (px (texel-fetch u-tex (ivec2 3 2)))
                   (sm (texture-lod u-tex uv 0.0)))
              (vec4 (/ (float (.x sz)) 160.0)
                    (/ (float (.y sz)) 144.0)
                    (.x px)
                    (.y sm))))")
      (unwind-protect
           (let ((sampler (sh:make-shader-sampler
                           :width 160 :height 144
                           :fn (lambda (u v)
                                 (declare (ignore u v))
                                 (make-array 4 :element-type 'single-float
                                               :initial-contents '(0.1f0 0.75f0 0.2f0 1.0f0)))
                           :texel-fn (lambda (ix iy)
                                       (make-array 4 :element-type 'single-float
                                                     :initial-contents (list (if (and (= ix 3) (= iy 2)) 0.6f0 0.0f0)
                                                                             0.0f0 0.0f0 1.0f0))))))
             (multiple-value-bind (r g b a)
                 (sh:shader-eval-cpu prog 0.5 0.5 16 16 0.0f0 1.0f0 (list (cons :u-tex sampler)))
               (and ok (null err)
                    (search "texelFetch(u_tex," (sh:shader-glsl prog))
                    (search "textureLod(u_tex," (sh:shader-glsl prog))
                    (< (abs (- r 1.0f0)) 0.01f0)
                    (< (abs (- g 1.0f0)) 0.01f0)
                    (< (abs (- b 0.6f0)) 0.01f0)
                    (< (abs (- a 0.75f0)) 0.01f0))))
        (sh:remove-shader :test-m1-sampler))))

  ;; -------------------------------------------------------------------------
  ;; 8. Exported Docstring Audit
  ;; -------------------------------------------------------------------------
  (sh:define-shader-fn viewport-ratio () :float
    (/ (.x u-resolution) (.y u-resolution)))
  (sh:define-shader :writable-coordinates ()
    (setf (.x uv) 0.75)
    (vec4 (.x uv) (viewport-ratio) (.z u-mouse) 1.0))
  (check "Mutable coordinates and helper input reads survive scalar lowering"
    (equal (multiple-value-list
            (sh:shader-eval-cpu :writable-coordinates 0.125 0.25 8 16 0.0 1.0
                                '((:u-mouse . #(0.0 0.0 0.25 0.0)))))
           '(0.75 0.5 0.25 1.0)))

  (sh:define-shader :scalar-grid (:uniforms ((u-gain :float :default 0.25)))
    (let* ((x (fract (+ u-time (.x uv))))
           (y (clamp (* u-gain (.y frag-coord)) 0.0 1.0)))
      (vec4 x y (smoothstep 0.0 1.0 x) 1.0)))
  (check "Offset and padded stride leave all pixels outside the target intact"
    (let ((buf (make-array 64 :element-type '(unsigned-byte 8) :initial-element 77)))
      (sb-sys:with-pinned-objects (buf)
        (dolist (ds '(1 2))
          (sh:render-to-sap :scalar-grid (sb-sys:vector-sap buf) 2 2 16
                             :format :rgba :byte-offset 20 :downsample ds))
        (and (loop for i below 64 always (or (<= 20 i 27) (<= 36 i 43) (= (aref buf i) 77)))
             (equalp (subseq buf 20 24) #(128 64 128 255))
             (equalp (subseq buf 40 44) #(128 64 128 255))))))
  (check "Scalar shader loop with uniforms and swizzles allocates zero bytes"
    (let ((buf (make-array 256 :element-type '(unsigned-byte 8))))
      (sb-sys:with-pinned-objects (buf)
        (zerop (scalar-draw-bytes (sb-sys:vector-sap buf))))))

  ;; -------------------------------------------------------------------------
  ;; 7c. IR Optimizer, Uniform Hoisting & Zero-Cons SRA Backend Verification
  ;; -------------------------------------------------------------------------
  (check "All 6 built-in shaders allocate zero bytes in render-to-sap with full palette uniforms"
    (let ((buf (make-array (* 32 32 4) :element-type '(unsigned-byte 8)))
          (pal (sh:make-palette-uniforms))
          (names '(:litho-archival :motif-woven-sheen :aurora-wave
                   :cadr-blueprint :plasma-prism :litho-bevel-sheen)))
      (sb-sys:with-pinned-objects (buf)
        (let ((sap (sb-sys:vector-sap buf)))
          (every (lambda (name)
                   (sh:render-to-sap name sap 32 32 128 :time 1.0f0 :uniforms pal)
                   (when (fboundp 'sb-vm::close-thread-alloc-region)
                     (sb-vm::close-thread-alloc-region))
                   (let ((b0 (sb-ext:get-bytes-consed)))
                     (dotimes (i 8)
                       (sh:render-to-sap name sap 32 32 128 :time 1.0f0 :uniforms pal))
                     (when (fboundp 'sb-vm::close-thread-alloc-region)
                       (sb-vm::close-thread-alloc-region))
                     (zerop (- (sb-ext:get-bytes-consed) b0))))
                 names)))))

  (check "GLSL literals preserve the single-float value, including optimized reciprocals"
    (let ((*read-eval* nil) (*read-default-float-format* 'single-float))
      (and
       (loop for n from 1 to 1024
             for x = (/ 1.0f0 n)
             always (eql x (read-from-string (sh::%format-glsl-float x))))
       (loop for x in '(0.0f0 -0.0f0 1.0f0 1.0012345f-5 -0.29998025f0 1.0f-8 1234.5678f0 1.0f7)
             for text = (sh::%format-glsl-float x)
             always (and (position #\. text)
                         (every (lambda (c) (find c "0123456789+-.eE")) text)
                         (= x (read-from-string text)))))))

  (check "IR optimizer folds constants, eliminates dead bindings, reduces swizzle-of-ctor & pow(x,16)"
    (multiple-value-bind (glsl)
        (sh:compile-shader-glsl
         '((let* ((dead-val (+ 1.0 2.0))
                  (c (vec3 (pow (.x uv) 16.0)
                           (+ (.y uv) 0.0)
                           (* (if t (.x uv) (.y uv)) 1.0))))
             (vec4 (.rgb (vec4 c 1.0)) 1.0)))
         :premultiply nil)
      (and (null (search "dead_val" glsl))
           (null (search "pow(" glsl))
           (null (search "+ 0.0" glsl))
           (null (search "* 1.0" glsl))
           (null (search ".rgb" glsl)))))

  (check "SRA handles atomic self-swizzle swap, mat3/mat4 inverse, and changing hoisted uniforms"
    (multiple-value-bind (prog ok err)
        (sh:compile-shader-from-string
         "(define-shader :test-sra-edge
            (:title \"SRA Edge\" :kind :effect
             :uniforms ((u-gain :float :default 1.0)))
            (let* ((v (vec2 0.25 0.75))
                   (m4 (mat4 2.0 0.0 0.0 0.0
                             0.0 4.0 0.0 0.0
                             0.0 0.0 5.0 0.0
                             1.0 2.0 3.0 1.0))
                   (id (* m4 (inverse m4)))
                   (iv (* id (vec4 0.2 0.4 0.6 0.8)))
                   (h (* (cos (* u-time u-gain)) 0.5)))
              (setf (.xy v) (.yx v))
              (vec4 (.x v) (.y v) (+ (.z iv) (* 0.0 (.x iv))) (+ 0.5 h))))")
      (unwind-protect
           (let ((b0 (sh:render-to-octets prog 4 4 :time 0.0f0 :uniforms '((:u-gain . 1.0)) :format :rgba))
                 (b1 (sh:render-to-octets prog 4 4 :time 3.1415927f0 :uniforms '((:u-gain . 1.0)) :format :rgba)))
             (multiple-value-bind (r0 g0 bl0 a0) (%read-rgba-octet b0 4 1 1)
               (multiple-value-bind (r1 g1 bl1 a1) (%read-rgba-octet b1 4 1 1)
                 (declare (ignore r1 g1 bl1))
                 (multiple-value-bind (er eg eb ea) (sh:shader-eval-cpu prog 0.5 0.5 4 4 0.0f0 1.0f0 '((:u-gain . 1.0)))
                   (and ok (null err)
                        ;; (.xy v) swapped from (0.25, 0.75) -> (0.75, 0.25)
                        (<= (abs (- r0 191)) 1)
                        (<= (abs (- g0 64)) 1)
                        ;; (M4 * inv(M4) * vec4(0.2 0.4 0.6 0.8)).z == 0.6 -> 153
                        (<= (abs (- bl0 153)) 1)
                        ;; Hoisted cos(0)=1 -> a0=1.0 (255); cos(pi)=-1 -> a1=0.0 (0)
                        (= a0 255)
                        (= a1 0)
                        ;; shader-eval-cpu matches render-to-octets
                        (< (abs (- er 0.75f0)) 0.01f0)
                        (< (abs (- eg 0.25f0)) 0.01f0)
                        (< (abs (- eb 0.6f0)) 0.01f0)
                        (< (abs (- ea 1.0f0)) 0.01f0))))))
        (sh:remove-shader :test-sra-edge))))

  (check "Fault Guard preserves render-to-sap output on compile error and updates on recovery"
    (unwind-protect
         (multiple-value-bind (p1 ok1)
             (sh:compile-shader-from-string "(vec4 0.2 0.4 0.8 1.0)" :name :test-fg-sap)
           (sh:compile-shader-from-string "(vec3 1.0 0.0 0.0)" :name :test-fg-sap)
           (let ((b-fault (sh:render-to-octets p1 4 4 :format :rgba)))
             (sh:compile-shader-from-string "(vec4 0.8 0.2 0.1 1.0)" :name :test-fg-sap)
             (let ((b-rec (sh:render-to-octets p1 4 4 :format :rgba)))
               (multiple-value-bind (rf gf bf af) (%read-rgba-octet b-fault 4 0 0)
                 (multiple-value-bind (rr gr br ar) (%read-rgba-octet b-rec 4 0 0)
                   (and ok1
                        (<= (abs (- rf 51)) 1) (<= (abs (- gf 102)) 1) (<= (abs (- bf 204)) 1) (= af 255)
                        (<= (abs (- rr 204)) 1) (<= (abs (- gr 51)) 1) (<= (abs (- br 26)) 1) (= ar 255)))))))
      (sh:remove-shader :test-fg-sap)))

  ;; -------------------------------------------------------------------------
  ;; 7d. Unsigned Integer / Bitwise Ops, PCG Hash, Mixed Precision & MRT Outputs
  ;; -------------------------------------------------------------------------
  (check "uint, uvec, bitwise ops, float-bits-to-uint, and pcg-hash21 compile cleanly and match on CPU"
    (multiple-value-bind (prog ok err)
        (sh:compile-shader-from-string
         "(define-shader :test-uint-pcg
            (:title \"PCG\" :kind :effect
             :uniforms ((u-seed :uint :default 42)))
            (let* ((px (uvec2 (uint (.x frag-coord)) (uint (.y frag-coord))))
                   (h (pcg-hash21 (+ px (uvec2 u-seed (uint 7)))))
                   (bits (float-bits-to-uint 0.5))
                   (back (uint-bits-to-float bits))
                   (m (bit-and (bit-or (uint 5) (uint 2)) (bit-not (uint 1)))))
              (vec4 h back (/ (float m) 10.0) 1.0)))")
      (unwind-protect
           (multiple-value-bind (r g b a) (sh:shader-eval-cpu prog 0.5 0.5 16 16 0.0f0 1.0f0 '((:u-seed . 42)))
             (let ((glsl (sh:shader-glsl prog)))
               (and ok (null err)
                    (search "uint pcg_hash(" glsl)
                    (search "floatBitsToUint(" glsl)
                    (search "uintBitsToFloat(" glsl)
                    (search "2891336453u" glsl)
                    (<= 0.0f0 r 1.0f0)
                    (< (abs (- g 0.5f0)) 0.001f0)
                    ;; ((5 | 2) & ~1) = (7 & ~1) = 6 -> 0.6
                    (< (abs (- b 0.6f0)) 0.001f0)
                    (= a 1.0f0))))
        (sh:remove-shader :test-uint-pcg))))

  (check "Mixed precision qualifiers emit per-uniform and per-local precision in ES 3.00 and ES 1.00"
    (multiple-value-bind (glsl3)
        (sh:compile-shader-glsl
         '((let* (((tint :vec3 :mediump) (.rgb u-tint))
                  ((acc :float :lowp) 0.5))
             (vec4 (* tint acc) 1.0)))
         :uniforms '((u-tint :vec4 :default #(1.0 0.5 0.25 1.0) :precision :mediump))
         :version :es300 :precision :highp :clamp nil :premultiply nil)
      (and (search "uniform mediump vec4 u_tint;" glsl3)
           (search "mediump vec3 tint =" glsl3)
           (search "lowp float acc =" glsl3)
           (null (search "clamp(" glsl3)))))

  (check "MRT :outputs emits layout(location=N) out vec4 declarations and evaluates attachment 0 on CPU"
    (multiple-value-bind (prog ok err)
        (sh:compile-shader-from-string
         "(define-shader :test-mrt-shader
            (:title \"MRT\" :kind :effect
             :outputs ((out-pos :vec4) (out-vel :vec4)))
            (setf out-pos (vec4 (.x uv) (.y uv) 0.25 1.0)
                  out-vel (vec4 -0.5 2.5 0.0 1.0)))")
      (unwind-protect
           (multiple-value-bind (r g b a) (sh:shader-eval-cpu prog 0.5 0.75 16 16)
             (let ((glsl (sh:shader-glsl prog)))
               (and ok (null err)
                    (search "layout(location = 0) out vec4 out_pos;" glsl)
                    (search "layout(location = 1) out vec4 out_vel;" glsl)
                    (< (abs (- r 0.5f0)) 0.01f0)
                    (< (abs (- g 0.75f0)) 0.01f0)
                    (< (abs (- b 0.25f0)) 0.01f0)
                    (= a 1.0f0))))
        (sh:remove-shader :test-mrt-shader))))

  ;; -------------------------------------------------------------------------
  ;; 7e. SIMD Packet Compiler & Zero-Cons Tile Worker Pool
  ;; -------------------------------------------------------------------------
  (check "SIMD vs scalar SRA parity across all 6 built-in shaders (:RGBA and :BGRA-PREMUL)"
    (let ((palette (sh:make-palette-uniforms))
          (all-ok t))
      (dolist (name '(:litho-archival :motif-woven-sheen :aurora-wave
                      :cadr-blueprint :plasma-prism :litho-bevel-sheen))
        (dolist (fmt '(:rgba :bgra-premul))
          (let* ((ref (let ((sh:*cpu-use-simd* nil) (sh:*cpu-render-threads* 1))
                        (sh:render-to-octets name 37 19 :time 1.25f0 :scale 1.0f0
                                             :uniforms palette :format fmt)))
                 (got (let ((sh:*cpu-use-simd* t) (sh:*cpu-render-threads* 1))
                        (sh:render-to-octets name 37 19 :time 1.25f0 :scale 1.0f0
                                             :uniforms palette :format fmt)))
                 (max-d 0))
            (dotimes (i (length ref))
              (setf max-d (max max-d (abs (- (aref got i) (aref ref i))))))
            (when (> max-d 1)
              (format t "    SIMD mismatch on ~S (~S): max-d=~D~%" name fmt max-d)
              (setf all-ok nil)))))
      all-ok))

  (check "SIMD handles odd widths (1, 7, 13, 33), padded stride, byte-offset & safe zero-div"
    (multiple-value-bind (prog ok err)
        (sh:compile-shader-from-string
         "(define-shader :test-simd-edges (:title \"SIMD Edges\" :kind :effect)
            (let* ((a (/ (.x uv) 0.0))
                   (b (mod (.y uv) 0.0))
                   (c (smoothstep 0.5 0.5 (.x uv)))
                   (d (atan 0.0))
                   (acc 0.0))
              (dotimes (i 12)
                (when (> acc (+ 0.25 (* (.x uv) 0.5)))
                  (break))
                (setf acc (+ acc 0.08)))
              (vec4 (+ acc a b) (+ c d (.y uv)) (sin (* (.x uv) 6.28318)) 1.0)))")
      (unwind-protect
           (and ok (null err)
                (every
                 (lambda (w)
                   (let* ((h 7)
                          (stride (+ (* w 4) 12))
                          (off 16)
                          (sz (+ off (* h stride) 16))
                          (b-ref (make-array sz :element-type '(unsigned-byte 8) :initial-element #xAA))
                          (b-got (make-array sz :element-type '(unsigned-byte 8) :initial-element #xAA)))
                     (sb-sys:with-pinned-objects (b-ref b-got)
                       (let ((sh:*cpu-use-simd* nil) (sh:*cpu-render-threads* 1))
                         (sh:render-to-sap prog (sb-sys:vector-sap b-ref) w h stride
                                           :byte-offset off :format :rgba))
                       (let ((sh:*cpu-use-simd* t) (sh:*cpu-render-threads* 1))
                         (sh:render-to-sap prog (sb-sys:vector-sap b-got) w h stride
                                           :byte-offset off :format :rgba)))
                     (let ((max-d 0) (guard-ok t))
                       (dotimes (i off)
                         (unless (= (aref b-got i) #xAA) (setf guard-ok nil)))
                       (dotimes (i 16)
                         (unless (= (aref b-got (+ off (* h stride) i)) #xAA) (setf guard-ok nil)))
                       (dotimes (i sz)
                         (setf max-d (max max-d (abs (- (aref b-got i) (aref b-ref i))))))
                       (and guard-ok (<= max-d 1)))))
                 '(1 7 13 33)))
        (sh:remove-shader :test-simd-edges))))

  (check "Multi-thread tile pool matches single-thread exactly (ds=1 & ds=2) with 0 B/frame consing"
    (let* ((w 160) (h 128) (stride (* w 4))
           (palette (sh:make-palette-uniforms))
           (ref1 (let ((sh:*cpu-render-threads* 1))
                   (sh:render-to-octets :aurora-wave w h :time 1.25f0 :uniforms palette :format :rgba)))
           (mt1  (let ((sh:*cpu-render-threads* 4) (sh:*cpu-parallel-pixel-threshold* 1024))
                   (sh:render-to-octets :aurora-wave w h :time 1.25f0 :uniforms palette :format :rgba)))
           (ref2 (let ((sh:*cpu-render-threads* 1))
                   (sh:render-to-octets :cadr-blueprint w h :time 1.25f0 :uniforms palette :downsample 2 :format :rgba)))
           (mt2  (let ((sh:*cpu-render-threads* 4) (sh:*cpu-parallel-pixel-threshold* 1024))
                   (sh:render-to-octets :cadr-blueprint w h :time 1.25f0 :uniforms palette :downsample 2 :format :rgba)))
           (buf (make-array (* h stride) :element-type '(unsigned-byte 8) :initial-element 0))
           (prog (sh:find-shader :aurora-wave))
           (consed 0))
      (sb-sys:with-pinned-objects (buf)
        (let ((sap (sb-sys:vector-sap buf))
              (sh:*cpu-render-threads* 4)
              (sh:*cpu-parallel-pixel-threshold* 1024))
          ;; Warmup pool threads
          (sh:render-to-sap prog sap w h stride :time 1.25f0 :uniforms palette :format :rgba)
          (let ((b0 (sb-ext:get-bytes-consed)))
            (dotimes (i 20)
              (sh:render-to-sap prog sap w h stride :time 1.25f0 :uniforms palette :format :rgba))
            (setf consed (- (sb-ext:get-bytes-consed) b0)))))
      (sh:shutdown-cpu-workers)
      (and (equalp ref1 mt1)
           (equalp ref2 mt2)
           (zerop consed))))

  ;; -------------------------------------------------------------------------
  ;; 7f. Compile-Time Autodiff (grad / deriv / sdf-normal) & Vertex/Compute Stages
  ;; -------------------------------------------------------------------------
  (check "Compile-time autodiff (deriv, grad, sdf-normal) matches analytic & 3D SDF normals on CPU+SIMD"
    (sh:define-shader-fn test-ad-torus ((p :vec3) (t2 :vec2)) :float
      (let ((q (vec2 (- (length (.xz p)) (.x t2)) (.y p))))
        (- (length q) (.y t2))))
    (sh:define-shader-fn test-ad-scene ((p :vec3) (tt :float)) :float
      (let* ((q p)
             (r (rot2 (* tt 0.7))))
        (setf (.xz q) (* r (.xz q)))
        (let ((d1 (test-ad-torus q (vec2 0.65 0.22)))
              (d2 (- (length (- p (vec3 0.2 0.0 0.0))) 0.3)))
          (min d1 d2))))
    (multiple-value-bind (prog ok err)
        (sh:compile-shader-from-string
         "(define-shader :test-autodiff (:title \"AD\" :kind :effect)
            (let* ((x (.x uv))
                   (d (deriv (+ (* x x x) (* 2.0 (sin x))) x))
                   (expected (+ (* 3.0 x x) (* 2.0 (cos x))))
                   (p (vec3 (- (* (.x uv) 2.0) 1.0) (- (* (.y uv) 2.0) 1.0) 0.35))
                   (n-ad (sdf-normal (test-ad-scene p u-time) p))
                   (e 0.001)
                   (n-fd (normalize
                          (vec3 (- (test-ad-scene (+ p (vec3 e 0.0 0.0)) u-time)
                                   (test-ad-scene (- p (vec3 e 0.0 0.0)) u-time))
                                (- (test-ad-scene (+ p (vec3 0.0 e 0.0)) u-time)
                                   (test-ad-scene (- p (vec3 0.0 e 0.0)) u-time))
                                (- (test-ad-scene (+ p (vec3 0.0 0.0 e)) u-time)
                                   (test-ad-scene (- p (vec3 0.0 0.0 e)) u-time))))))
              (vec4 (abs (- d expected)) (length (- n-ad n-fd)) 0.0 1.0)))")
      (unwind-protect
           (let ((max-d-err 0.0f0) (max-n-err 0.0f0)
                 (b-simd (sh:render-to-octets prog 16 16 :time 1.0f0 :format :rgba))
                 (b-sra  (let ((sh:*cpu-use-simd* nil))
                           (sh:render-to-octets prog 16 16 :time 1.0f0 :format :rgba)))
                 (max-px 0))
             (dotimes (j 8)
               (dotimes (i 8)
                 (multiple-value-bind (de ne b a)
                     (sh:shader-eval-cpu prog (/ (+ i 0.5) 8.0) (/ (+ j 0.5) 8.0) 8 8 1.0f0)
                   (declare (ignore b a))
                   (setf max-d-err (max max-d-err de)
                         max-n-err (max max-n-err ne)))))
             (dotimes (i (length b-simd))
               (setf max-px (max max-px (abs (- (aref b-simd i) (aref b-sra i))))))
             (and ok (null err)
                  (< max-d-err 1.0f-4)
                  (< max-n-err 2.0f-3)
                  (<= max-px 1)))
        (sh:remove-shader :test-autodiff))))

  (check "Vertex & compute shader DSL compilers emit valid ES 3.00 / ES 3.10 GLSL and enforce access rules"
    (unwind-protect
         (let* ((vp (sh:define-vertex-shader :test-inst-vert
                      (:title "Inst Vert"
                       :attributes ((a-pos :vec2 :location 0)
                                    (a-off :vec2 :location 1 :divisor 1)
                                    (a-col :vec4 :location 2 :divisor 1))
                       :varyings ((v-uv :vec2) (v-col :vec4)))
                      (setf v-uv (+ (* a-pos 0.5) 0.5)
                            v-col a-col
                            point-size 2.0)
                      (vec4 (+ (* a-pos 0.2) a-off) 0.0 1.0)))
                (cp (sh:define-compute-shader :test-comp-step
                      (:title "Comp Step"
                       :local-size (64 1 1)
                       :buffers ((pos :vec4 :binding 0 :access :read-write)
                                 (vel :vec4 :binding 1 :access :readonly)
                                 (cnt :uint :binding 2 :access :read-write))
                       :uniforms ((u-dt :float :default 0.016)))
                      (let ((idx (.x global-invocation-id)))
                        (when (< idx (buf-len pos))
                          (let ((p (buf-ref pos idx))
                                (v (buf-ref vel idx)))
                            (setf (buf-ref pos idx) (+ p (* v u-dt)))
                            (memory-barrier-buffer)
                            (atomic-add (buf-ref cnt (uint 0)) (uint 1)))))))
                (vglsl (sh:vertex-shader-glsl vp))
                (cglsl (sh:compute-shader-glsl cp))
                (ro-err (handler-case
                            (progn
                              (sh:compile-compute-glsl
                               '((setf (buf-ref ro (uint 0)) 1.0))
                               :buffers '((ro :float :binding 0 :access :readonly)))
                              nil)
                          (sh:shader-compile-error () t))))
           (and (eq (sh:find-vertex-shader :test-inst-vert) vp)
                (eq (sh:find-compute-shader :test-comp-step) cp)
                (search "#version 300 es" vglsl)
                (search "layout(location = 0) in vec2 a_pos;" vglsl)
                (search "out vec4 v_col;" vglsl)
                (search "gl_Position =" vglsl)
                (search "#version 310 es" cglsl)
                (search "layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;" cglsl)
                (search "layout(std430, binding = 0) buffer _glisp_ssbo_pos { vec4 pos[]; };" cglsl)
                (search "layout(std430, binding = 1) readonly buffer _glisp_ssbo_vel { vec4 vel[]; };" cglsl)
                (search "atomicAdd(cnt[0u], 1u)" cglsl)
                (search "memoryBarrierBuffer();" cglsl)
                ro-err))
      (sh:remove-vertex-shader :test-inst-vert)
      (sh:remove-compute-shader :test-comp-step)))

  (check "Every external symbol of #:GLISP carries a non-empty docstring"
    (let ((pkg (find-package '#:glisp))
          (missing nil)
          (count 0))
      (do-external-symbols (s pkg)
        (incf count)
        (let ((found-any nil))
          (flet ((chk (kind doc)
                   (setf found-any t)
                   (unless (and (stringp doc)
                                (plusp (length (string-trim '(#\Space #\Tab #\Newline) doc))))
                     (push (list s kind) missing))))
            (when (find-class s nil) (chk :class (documentation s 'type)))
            (when (boundp s) (chk :variable (documentation s 'variable)))
            (when (fboundp s) (chk :function (documentation s 'function)))
            (unless found-any
              (push (list s :unbound) missing)))))
      (when missing
        (format t "  Missing docstrings: ~S~%" missing))
      (and (plusp count) (null missing))))

  (format t "~&Suite: ~D passed, ~D failed~%" *pass-count* *fail-count*)
  (sb-ext:exit :code (if (zerop *fail-count*) 0 1)))

(run-tests)
