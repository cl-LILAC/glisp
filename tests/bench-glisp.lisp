;;;; Repeatable CPU/GLSL benchmark and pixel-parity harness for glisp.
;;;; Run from repo root:
;;;;   make bench
;;;;   sbcl --noinform --non-interactive --load tests/bench-glisp.lisp -- --save-ref /path/ref.bin
;;;;   sbcl --noinform --non-interactive --load tests/bench-glisp.lisp -- --check-ref /path/ref.bin

(require :asdf)
(let* ((test-dir (make-pathname :name nil :type nil :defaults *load-truename*))
       (repo-root (truename (merge-pathnames "../" test-dir))))
  (asdf:load-asd (merge-pathnames "glisp.asd" repo-root))
  (asdf:load-system "glisp"))

(defpackage #:glisp.bench
  (:use #:cl)
  (:local-nicknames (#:sh #:glisp)))

(in-package #:glisp.bench)

;;; ---------------------------------------------------------------------------
;;; Extra Benchmark Shaders (Demoscene Raymarcher & Sampler Feedback Kernel)
;;; ---------------------------------------------------------------------------

(sh:define-shader-fn bench-sd-torus ((p :vec3) (t2 :vec2)) :float
  (let ((q (vec2 (- (length (.xz p)) (.x t2)) (.y p))))
    (- (length q) (.y t2))))

(sh:define-shader-fn bench-map-scene ((p :vec3) (tt :float)) :float
  (let* ((q p)
         (r (rot2 (* tt 0.7))))
    (setf (.xz q) (* r (.xz q)))
    (setf (.xy q) (* (rot2 (* tt 0.43)) (.xy q)))
    (let ((d-torus (bench-sd-torus q (vec2 0.65 0.22)))
          (d-sphere (- (length (- p (vec3 (* 0.4 (sin tt)) 0.0 0.0))) 0.32)))
      (min d-torus d-sphere))))

(sh:define-shader-fn bench-calc-normal ((p :vec3) (tt :float)) :vec3
  (let ((e 0.002))
    (normalize
     (vec3 (- (bench-map-scene (+ p (vec3 e 0.0 0.0)) tt)
              (bench-map-scene (- p (vec3 e 0.0 0.0)) tt))
           (- (bench-map-scene (+ p (vec3 0.0 e 0.0)) tt)
              (bench-map-scene (- p (vec3 0.0 e 0.0)) tt))
           (- (bench-map-scene (+ p (vec3 0.0 0.0 e)) tt)
              (bench-map-scene (- p (vec3 0.0 0.0 e)) tt))))))

(sh:define-shader :bench-sdf-raymarch
  (:title "Bench SDF Raymarch"
   :kind :effect
   :animated-p t
   :doc "Demoscene 3D SDF torus+sphere raymarcher with analytic shading."
   :uniforms ((u-speed :float :default 1.0 :min 0.0 :max 4.0 :step 0.1)))
  (let* ((tt (* u-time u-speed))
         (p (/ (- (* frag-coord 2.0) u-resolution) (.y u-resolution)))
         (ro (vec3 0.0 0.0 2.4))
         (rd (normalize (vec3 p -1.6)))
         (dist 0.0)
         (hit nil))
    (dotimes (i 24)
      (let* ((pos (+ ro (* rd dist)))
             (d (bench-map-scene pos tt)))
        (when (< d 0.002)
          (setf hit t)
          (break))
        (setf dist (+ dist d))
        (when (> dist 6.0)
          (break))))
    (if hit
        (let* ((pos (+ ro (* rd dist)))
               (n (bench-calc-normal pos tt))
               (ldir (normalize (vec3 0.6 0.8 0.5)))
               (diff (max (dot n ldir) 0.0))
               (hdir (normalize (- ldir rd)))
               (spec (pow (max (dot n hdir) 0.0) 16.0))
               (base (palette-cos (+ (* 0.3 (.y n)) (* tt 0.15))
                                  (vec3 0.45 0.42 0.50)
                                  (vec3 0.42 0.38 0.35)
                                  (vec3 1.0 1.0 1.0)
                                  (vec3 0.05 0.25 0.55)))
               (col (+ (* base (+ 0.18 (* 0.82 diff))) (* (vec3 1.0 0.95 0.85) spec 0.65))))
          (vec4 col 1.0))
        (let ((bg (mix (vec3 0.04 0.06 0.11) (vec3 0.12 0.16 0.26) (- 1.0 (.y uv)))))
          (vec4 bg 1.0)))))

(sh:define-shader :bench-sampler-feedback
  (:title "Bench Sampler Feedback"
   :kind :effect
   :animated-p t
   :doc "Multi-tap sampler warp and feedback blend benchmark."
   :uniforms ((u-prev :sampler2d)
              (u-warp :float :default 0.02)))
  (let* ((sz (tex-size u-prev))
         (angle (* u-time 0.35))
         (c (- uv 0.5))
         (rc (+ 0.5 (* (rot2 (* u-warp (sin angle))) c)))
         (prev (sample u-prev rc))
         (tap (texel-fetch u-prev (ivec2 (imod (int (* (.x uv) (float (.x sz)))) (.x sz))
                                         (imod (int (* (.y uv) (float (.y sz)))) (.y sz)))))
         (ring (smoothstep 0.03 0.0 (abs (- (length c) (+ 0.25 (* 0.08 (sin (* u-time 2.0))))))))
         (col (+ (* (.rgb prev) 0.72)
                 (* (.rgb tap) 0.18)
                 (* (vec3 0.95 0.45 0.20) ring))))
    (vec4 col 1.0)))

;;; ---------------------------------------------------------------------------
;;; Timing, Allocation & Reference Pixel Utilities
;;; ---------------------------------------------------------------------------

(defun %bytes-consed ()
  (when (fboundp 'sb-vm::close-thread-alloc-region)
    (sb-vm::close-thread-alloc-region))
  (sb-ext:get-bytes-consed))

(defun %now-sec ()
  (/ (float (get-internal-real-time) 1.0d0)
     (float internal-time-units-per-second 1.0d0)))

(defun %make-bench-sampler ()
  (let ((w 64) (h 64)
        (img (make-array (* 64 64 4) :element-type 'single-float :initial-element 0.0f0)))
    (dotimes (y h)
      (dotimes (x w)
        (let ((off (* (+ (* y w) x) 4))
              (u (/ (float x 1.0f0) (float w 1.0f0)))
              (v (/ (float y 1.0f0) (float h 1.0f0))))
          (setf (aref img (+ off 0)) u
                (aref img (+ off 1)) v
                (aref img (+ off 2)) (* 0.5f0 (+ u v))
                (aref img (+ off 3)) 1.0f0))))
    (sh:make-shader-sampler
     :width w :height h
     :fn (lambda (u v)
           (declare (type single-float u v))
           (let* ((ix (max 0 (min (1- w) (truncate (* u (float w 1.0f0))))))
                  (iy (max 0 (min (1- h) (truncate (* v (float h 1.0f0))))))
                  (off (* (+ (* iy w) ix) 4))
                  (out (make-array 4 :element-type 'single-float)))
             (setf (aref out 0) (aref img (+ off 0))
                   (aref out 1) (aref img (+ off 1))
                   (aref out 2) (aref img (+ off 2))
                   (aref out 3) (aref img (+ off 3)))
             out))
     :texel-fn (lambda (ix iy)
                 (declare (type fixnum ix iy))
                 (let* ((cx (max 0 (min (1- w) ix)))
                        (cy (max 0 (min (1- h) iy)))
                        (off (* (+ (* cy w) cx) 4))
                        (out (make-array 4 :element-type 'single-float)))
                   (setf (aref out 0) (aref img (+ off 0))
                         (aref out 1) (aref img (+ off 1))
                         (aref out 2) (aref img (+ off 2))
                         (aref out 3) (aref img (+ off 3)))
                   out)))))

(defun %bench-cases ()
  (let ((sampler (%make-bench-sampler))
        (palette (sh:make-palette-uniforms)))
    (list
     (list :litho-archival        256 256 0.0f0  1.0f0 palette)
     (list :motif-woven-sheen     256 256 0.0f0  1.0f0 palette)
     (list :aurora-wave           128 128 1.25f0 1.0f0 palette)
     (list :cadr-blueprint        256 256 1.25f0 1.0f0 palette)
     (list :plasma-prism          256 256 1.25f0 1.0f0 nil)
     (list :litho-bevel-sheen     256 256 0.0f0  1.0f0 palette)
     (list :bench-sdf-raymarch    128 128 1.25f0 1.0f0 nil)
     (list :bench-sampler-feedback 128 128 1.25f0 1.0f0 (list (cons :u-prev sampler))))))

(defun %measure-case (name w h time scale uniforms &key (target-sec 0.15d0))
  (let* ((prog (sh:find-shader name))
         (stride (* w 4))
         (buf (make-array (* h stride) :element-type '(unsigned-byte 8) :initial-element 0)))
    (sb-sys:with-pinned-objects (buf)
      (let ((sap (sb-sys:vector-sap buf)))
        ;; Warmup & single-frame estimate
        (let ((t0 (%now-sec)))
          (sh:render-to-sap prog sap w h stride
                            :time time :scale scale :uniforms uniforms :format :rgba)
          (let* ((warm-sec (max 1.0d-6 (- (%now-sec) t0)))
                 (iters (max 2 (min 500 (ceiling (/ target-sec warm-sec))))))
            (sb-ext:gc :full nil)
            (let ((s0 (%now-sec))
                  (b0 (%bytes-consed)))
              (dotimes (i iters)
                (sh:render-to-sap prog sap w h stride
                                  :time time :scale scale :uniforms uniforms :format :rgba))
              (let* ((b1 (%bytes-consed))
                     (elapsed (- (%now-sec) s0))
                     (bytes (- b1 b0))
                     (ms (* 1000.0d0 (/ elapsed iters)))
                     (fps (/ (float iters 1.0d0) (max 1.0d-9 elapsed)))
                     (mpix (/ (* (float (* w h) 1.0d0) iters) (* 1.0d6 (max 1.0d-9 elapsed))))
                     (b-per-frame (round (/ bytes iters))))
                (values ms fps mpix b-per-frame iters buf)))))))))

(defun %write-u32 (stream n)
  (write-byte (ldb (byte 8 0) n) stream)
  (write-byte (ldb (byte 8 8) n) stream)
  (write-byte (ldb (byte 8 16) n) stream)
  (write-byte (ldb (byte 8 24) n) stream))

(defun %read-u32 (stream)
  (logior (read-byte stream)
          (ash (read-byte stream) 8)
          (ash (read-byte stream) 16)
          (ash (read-byte stream) 24)))

(defun %save-refs (path entries)
  (ensure-directories-exist path)
  (with-open-file (s path :direction :output :element-type '(unsigned-byte 8) :if-exists :supersede)
    (%write-u32 s (length entries))
    (dolist (e entries)
      (destructuring-bind (name w h buf) e
        (declare (ignore name))
        (%write-u32 s w)
        (%write-u32 s h)
        (write-sequence buf s)))))

(defun %check-refs (path entries)
  (let ((all-ok t))
    (with-open-file (s path :direction :input :element-type '(unsigned-byte 8))
      (let ((count (%read-u32 s)))
        (unless (= count (length entries))
          (error "Reference file has ~D entries, expected ~D" count (length entries)))
        (dolist (e entries)
          (destructuring-bind (name w h buf) e
            (let* ((rw (%read-u32 s))
                   (rh (%read-u32 s))
                   (ref (make-array (* rw rh 4) :element-type '(unsigned-byte 8))))
              (unless (and (= rw w) (= rh h))
                (error "Size mismatch for ~S: ref ~Dx~D vs ~Dx~D" name rw rh w h))
              (read-sequence ref s)
              (let ((max-diff 0)
                    (diff-channels 0))
                (dotimes (i (length buf))
                  (let ((d (abs (- (aref buf i) (aref ref i)))))
                    (when (plusp d)
                      (incf diff-channels)
                      (when (> d max-diff) (setf max-diff d)))))
                (format t "  [PARITY] ~24A max_delta=~D  diff_channels=~D/~D  ~A~%"
                        name max-diff diff-channels (length buf)
                        (if (<= max-diff 1) "OK" "MISMATCH"))
                (when (> max-diff 1)
                  (setf all-ok nil))))))))
    all-ok))

(defun %parse-arg (flag args)
  (let ((pos (position flag args :test #'string=)))
    (and pos (< (1+ pos) (length args)) (nth (1+ pos) args))))

(defun %has-flag (flag args)
  (not (null (member flag args :test #'string=))))

(defun %hd-cases ()
  (let ((palette (sh:make-palette-uniforms)))
    (list
     (list :litho-archival     1280 720 0.0f0  1.0f0 palette)
     (list :aurora-wave        1280 720 1.25f0 1.0f0 palette)
     (list :plasma-prism       1280 720 1.25f0 1.0f0 nil)
     (list :bench-sdf-raymarch 1280 720 1.25f0 1.0f0 nil))))

(defun run-bench ()
  (let* ((args (rest sb-ext:*posix-argv*))
         (save-ref (%parse-arg "--save-ref" args))
         (check-ref (%parse-arg "--check-ref" args))
         (threads-arg (%parse-arg "--threads" args))
         (scalar-p (%has-flag "--scalar" args))
         (hd-p (%has-flag "--hd" args))
         (sh:*cpu-use-simd* (not scalar-p))
         (sh:*cpu-render-threads*
           (if threads-arg
               (parse-integer threads-arg)
               sh:*cpu-render-threads*))
         (cases (%bench-cases))
         (rendered nil))
    (format t "~&=== glisp CPU Benchmark (~A ~A on ~A | simd=~A | threads=~A) ===~%"
            (lisp-implementation-type) (lisp-implementation-version) (machine-type)
            (if sh:*cpu-use-simd* "ON" "OFF")
            sh:*cpu-render-threads*)
    (format t "~24A ~9A ~9A ~8A ~8A ~12A ~6A~%"
            "Shader" "Size" "ms/frame" "FPS" "Mpix/s" "Bytes/frame" "Iters")
    (format t "~82,,,'-A~%" "")
    (dolist (c cases)
      (destructuring-bind (name w h time scale uniforms) c
        (multiple-value-bind (ms fps mpix bytes iters buf)
            (%measure-case name w h time scale uniforms)
          (format t "~24A ~9A ~9,3F ~8,1F ~8,2F ~12:D ~6D~%"
                  name (format nil "~Dx~D" w h) ms fps mpix bytes iters)
          (push (list name w h buf) rendered))))
    (setf rendered (nreverse rendered))
    (when hd-p
      (format t "~&--- 720p HD CPU Stress Cases (1280x720) ---~%")
      (dolist (c (%hd-cases))
        (destructuring-bind (name w h time scale uniforms) c
          (multiple-value-bind (ms fps mpix bytes iters buf)
              (%measure-case name w h time scale uniforms)
            (declare (ignore buf))
            (format t "~24A ~9A ~9,3F ~8,1F ~8,2F ~12:D ~6D~%"
                    name (format nil "~Dx~D" w h) ms fps mpix bytes iters)))))
    (when save-ref
      (%save-refs save-ref rendered)
      (format t "~&Saved reference pixels to ~A~%" save-ref))
    (when check-ref
      (format t "~&=== Pixel Parity vs ~A ===~%" check-ref)
      (unless (%check-refs check-ref rendered)
        (sh:shutdown-cpu-workers)
        (sb-ext:exit :code 1))))
  (sh:shutdown-cpu-workers)
  (sb-ext:exit :code 0))

(run-bench)
