;;;; Repeatable GPU (Mesa EGL/GLES3) benchmark for glisp/egl.
;;;; Compares:
;;;;   1. Unbatched vs. Batched (WITH-EGL-BATCH) multi-pass pipelines
;;;;   2. Sync glReadPixels vs. Async PBO vs. Zero-Readback GPU-resident vs. DMA-BUF export
;;;;   3. Float16/Float32 ping-pong GPGPU PDE (Gray-Scott reaction-diffusion)
;;;;
;;;; Run via: make bench-egl

(require :asdf)
(let* ((test-dir (make-pathname :name nil :type nil :defaults *load-truename*))
       (repo-root (truename (merge-pathnames "../" test-dir))))
  (asdf:load-asd (merge-pathnames "glisp.asd" repo-root))
  (asdf:load-system "glisp/egl"))

(defpackage #:glisp.egl-bench
  (:use #:cl)
  (:local-nicknames (#:sh  #:glisp)
                    (#:egl #:glisp.egl)))

(in-package #:glisp.egl-bench)

(defun %now-sec ()
  (/ (float (get-internal-real-time) 1.0d0)
     (float internal-time-units-per-second 1.0d0)))

(defun %bench-thunk (label thunk &key (target-sec 0.20d0) (min-iters 5))
  (funcall thunk) ; warmup
  (let* ((t0 (%now-sec))
         (_ (funcall thunk))
         (warm (max 1.0d-6 (- (%now-sec) t0)))
         (iters (max min-iters (min 2000 (ceiling (/ target-sec warm))))))
    (declare (ignore _))
    (let ((s0 (%now-sec)))
      (dotimes (i iters) (funcall thunk))
      (let* ((elapsed (- (%now-sec) s0))
             (ms (* 1000.0d0 (/ elapsed iters)))
             (fps (/ (float iters 1.0d0) (max 1.0d-9 elapsed))))
        (format t "~42A ~9,3F ms  ~8,1F FPS  (~D iters)~%" label ms fps iters)
        ms))))

;;; Gray-Scott reaction-diffusion ping-pong GPGPU kernel (runs in RGBA16F!)
(sh:define-shader :bench-gray-scott
  (:title "Gray-Scott Reaction Diffusion"
   :kind :effect
   :uniforms ((u-state :sampler2d)
              (u-feed :float :default 0.055)
              (u-kill :float :default 0.062)))
  (let* ((inv (/ 1.0 u-resolution))
         (c (.xy (sample u-state uv)))
         (n (.xy (sample u-state (+ uv (vec2 0.0 (.y inv))))))
         (s (.xy (sample u-state (- uv (vec2 0.0 (.y inv))))))
         (e (.xy (sample u-state (+ uv (vec2 (.x inv) 0.0)))))
         (w (.xy (sample u-state (- uv (vec2 (.x inv) 0.0)))))
         (lap (- (* (+ n s e w) 0.25) c))
         (a (.x c))
         (b (.y c))
         (abb (* a b b))
         (da (+ (* 1.0 (.x lap)) (- abb) (* u-feed (- 1.0 a))))
         (db (+ (* 0.5 (.y lap)) abb (- (* (+ u-kill u-feed) b)))))
    (vec4 (clamp (+ a (* da 0.8)) 0.0 1.0)
          (clamp (+ b (* db 0.8)) 0.0 1.0)
          0.0 1.0)))

(defun run-egl-bench ()
  (unless (egl:egl-available-p)
    (format t "~&EGL unavailable; skipping GPU benchmark.~%")
    (sb-ext:exit :code 0))
  (format t "~&=== glisp/egl GPU Benchmark ===~%")
  (format t "Renderer: ~A~%" (egl:egl-renderer-info))
  (format t "Features: gles3=~S float-targets=~S dmabuf-export=~S prog-binary=~S~%~%"
          (egl:egl-gles3-p) (egl:egl-float-targets-p)
          (egl:egl-dmabuf-export-p) (egl:egl-program-binary-p))

  ;; 1. Unbatched vs. Batched 4-pass render loop at 640x360
  (let* ((w 640) (h 360)
         (p-aurora (egl:egl-compile (sh:shader-glsl-for :aurora-wave)))
         (p-plasma (egl:egl-compile (sh:shader-glsl-for :plasma-prism)))
         (t0 (egl:egl-target-create w h :filter :linear))
         (t1 (egl:egl-target-create w h :filter :linear))
         (buf (make-array (* w h 4) :element-type '(unsigned-byte 8) :initial-element 0)))
    (unwind-protect
         (sb-sys:with-pinned-objects (buf)
           (let ((sap (sb-sys:vector-sap buf))
                 (stride (* w 4)))
             (format t "--- 4-pass frame @ ~Dx~D (GPU-resident vs. Readback paths) ---~%" w h)
             (let ((ms-unbatched
                     (%bench-thunk
                      "4 passes UNBATCHED (4x eglMakeCurrent)"
                      (lambda ()
                        (egl:egl-render-to-target p-aurora t0 1.0f0 1.0f0)
                        (egl:egl-render-to-target p-plasma t1 1.0f0 1.0f0)
                        (egl:egl-render-to-target p-aurora t0 1.1f0 1.0f0)
                        (egl:egl-render-to-target p-plasma t1 1.1f0 1.0f0))))
                   (ms-batched
                     (%bench-thunk
                      "4 passes BATCHED (1x eglMakeCurrent)"
                      (lambda ()
                        (egl:with-egl-batch ()
                          (egl:egl-render-to-target p-aurora t0 1.0f0 1.0f0)
                          (egl:egl-render-to-target p-plasma t1 1.0f0 1.0f0)
                          (egl:egl-render-to-target p-aurora t0 1.1f0 1.0f0)
                          (egl:egl-render-to-target p-plasma t1 1.1f0 1.0f0))))))
               (format t "  -> Batching speedup: ~,2Fx~%~%" (/ ms-unbatched (max 1.0d-6 ms-batched))))

             (format t "--- Presentation / Readback cost @ ~Dx~D (:plasma-prism) ---~%" w h)
             (%bench-thunk
              "GPU-only (render-to-target, 0 readback)"
              (lambda ()
                (egl:with-egl-batch ()
                  (egl:egl-render-to-target p-plasma t0 1.25f0 1.0f0))))
             (%bench-thunk
              "Render + Sync glReadPixels (:bgra-premul)"
              (lambda ()
                (egl:with-egl-batch ()
                  (egl:egl-render-to-target p-plasma t0 1.25f0 1.0f0)
                  (egl:egl-readback-target-sap t0 sap stride :format :bgra-premul))))
             (%bench-thunk
              "Render + Async PBO readback (:bgra-premul)"
              (lambda ()
                (egl:with-egl-batch ()
                  (egl:egl-render-to-target p-plasma t0 1.25f0 1.0f0)
                  (egl:egl-readback-target-async-sap t0 sap stride :format :bgra-premul))))
             (%bench-thunk
              "Render + Async PBO readback (:rgba)"
              (lambda ()
                (egl:with-egl-batch ()
                  (egl:egl-render-to-target p-plasma t0 1.25f0 1.0f0)
                  (egl:egl-readback-target-async-sap t0 sap stride :format :rgba))))
             (when (egl:egl-dmabuf-export-p)
               (%bench-thunk
                "Render + Zero-Copy DMA-BUF export + close"
                (lambda ()
                  (egl:with-egl-batch ()
                    (egl:egl-render-to-target p-plasma t0 1.25f0 1.0f0)
                    (multiple-value-bind (fd) (egl:egl-target-export-dmabuf t0)
                      (when (and (integerp fd) (>= fd 0))
                        (sb-unix:unix-close fd)))))))))
      (egl:egl-target-destroy t0)
      (egl:egl-target-destroy t1)
      (egl:egl-destroy-program p-aurora)
      (egl:egl-destroy-program p-plasma)))

  ;; 2. 1280x720 HD comparison
  (let* ((w 1280) (h 720)
         (p-aurora (egl:egl-compile (sh:shader-glsl-for :aurora-wave)))
         (t0 (egl:egl-target-create w h :filter :linear))
         (buf (make-array (* w h 4) :element-type '(unsigned-byte 8) :initial-element 0)))
    (unwind-protect
         (sb-sys:with-pinned-objects (buf)
           (let ((sap (sb-sys:vector-sap buf))
                 (stride (* w 4)))
             (format t "~&--- HD 1280x720 :aurora-wave ---~%")
             (%bench-thunk
              "720p :aurora-wave GPU-only (0 readback)"
              (lambda ()
                (egl:with-egl-batch ()
                  (egl:egl-render-to-target p-aurora t0 1.25f0 1.0f0))))
             (%bench-thunk
              "720p :aurora-wave Sync ReadPixels BGRA"
              (lambda ()
                (egl:with-egl-batch ()
                  (egl:egl-render-to-target p-aurora t0 1.25f0 1.0f0)
                  (egl:egl-readback-target-sap t0 sap stride :format :bgra-premul))))
             (%bench-thunk
              "720p :aurora-wave Async PBO BGRA"
              (lambda ()
                (egl:with-egl-batch ()
                  (egl:egl-render-to-target p-aurora t0 1.25f0 1.0f0)
                  (egl:egl-readback-target-async-sap t0 sap stride :format :bgra-premul))))
             (%bench-thunk
              "720p :aurora-wave Async PBO RGBA"
              (lambda ()
                (egl:with-egl-batch ()
                  (egl:egl-render-to-target p-aurora t0 1.25f0 1.0f0)
                  (egl:egl-readback-target-async-sap t0 sap stride :format :rgba))))))
      (egl:egl-target-destroy t0)
      (egl:egl-destroy-program p-aurora)))

  ;; 3. Float16 GPGPU Reaction-Diffusion (8 substeps per frame in one render-graph batch!)
  (when (egl:egl-float-targets-p)
    (let ((rg (egl:make-render-graph
               512 512
               '((:name :gs :shader :bench-gray-scott
                  :format :rgba16f :filter :linear :ping-pong t
                  :inputs ((:u-state :gs :prev)))))))
      (unwind-protect
           (progn
             (format t "~&--- GPGPU Float16 PDE (Gray-Scott 512x512 RGBA16F, 8 substeps/frame) ---~%")
             (%bench-thunk
              "Gray-Scott 512x512 RGBA16F x8 substeps"
              (lambda () (egl:run-render-graph rg 0.0f0 :steps 8))))
        (egl:destroy-render-graph rg))))

  ;; 4. Compute Shader (65,536 particles) + Zero-Copy Instanced Particle Draw
  (when (and (egl:egl-compute-p) (egl:egl-instancing-p))
    (sh:define-compute-shader :bench-particle-sim
      (:local-size (128 1 1)
       :buffers ((pos :vec4 :binding 0 :access :read-write)
                 (vel :vec4 :binding 1 :access :read-write))
       :uniforms ((u-dt :float :default 0.016)
                  (u-count :uint :default 65536)))
      (let ((idx (.x global-invocation-id)))
        (when (< idx u-count)
          (let* ((p (buf-ref pos idx))
                 (v (buf-ref vel idx))
                 (np (+ (.xy p) (* (.xy v) u-dt)))
                 (nv (+ (.xy v) (* (- np) (* 0.35 u-dt)))))
            (setf (buf-ref pos idx) (vec4 np (.zw p))
                  (buf-ref vel idx) (vec4 nv (.zw v)))))))
    (sh:define-vertex-shader :bench-particle-vs
      (:attributes ((a-quad :vec2 :location 0)
                    (a-inst :vec4 :location 1 :divisor 1))
       :varyings ((v-uv :vec2)))
      (setf v-uv (+ (* a-quad 0.5) 0.5))
      (vec4 (+ (* a-quad 0.008) (.xy a-inst)) 0.0 1.0))
    (sh:define-shader :bench-particle-fs ()
      (let* ((d (length (- uv 0.5)))
             (a (smoothstep 0.5 0.0 d)))
        (vec4 (* (vec3 0.9 0.45 0.15) a) (* a 0.25))))
    (let* ((n 65536)
           (groups (/ n 128))
           (cprog (egl:egl-compile-compute :bench-particle-sim))
           (rprog (egl:egl-compile-pipeline :bench-particle-vs :bench-particle-fs))
           (init-p (make-array (* n 4) :element-type 'single-float :initial-element 0.0f0))
           (init-v (make-array (* n 4) :element-type 'single-float :initial-element 0.0f0))
           (pos-ssbo (egl:egl-create-ssbo (* n 16) :initial-data init-p))
           (vel-ssbo (egl:egl-create-ssbo (* n 16) :initial-data init-v))
           (quad-buf (egl:egl-create-ssbo
                      (* 12 4)
                      :initial-data (make-array 12 :element-type 'single-float
                                                :initial-contents '(-1.0f0 -1.0f0  1.0f0 -1.0f0  1.0f0  1.0f0
                                                                    -1.0f0 -1.0f0  1.0f0  1.0f0 -1.0f0  1.0f0))))
           (vao (egl:egl-create-mesh
                 (list (list :location 0 :components 2 :buffer quad-buf :divisor 0)
                       (list :location 1 :components 4 :buffer pos-ssbo :divisor 1))))
           (tgt (egl:egl-target-create 1280 720 :filter :linear))
           (bufs (list (cons 0 pos-ssbo) (cons 1 vel-ssbo)))
           (unifs (list (egl:normalize-uniform :u-dt :float 0.016f0)
                        (egl:normalize-uniform :u-count :uint n))))
      (unwind-protect
           (progn
             (format t "~&--- Compute Shader + Zero-Copy Instanced Particles (65,536 particles, 1280x720) ---~%")
             (%bench-thunk
              "Compute 65,536 particles (SSBO step)"
              (lambda ()
                (egl:with-egl-batch ()
                  (egl:egl-dispatch-compute cprog groups :buffers bufs :uniforms unifs))))
             (%bench-thunk
              "Compute 65k + Zero-Copy 65k Instanced Draw"
              (lambda ()
                (egl:with-egl-batch ()
                  (egl:egl-dispatch-compute cprog groups :buffers bufs :uniforms unifs)
                  (egl:egl-draw-instanced rprog vao tgt 6 n
                                          :mode :triangles
                                          :clear #(0.02f0 0.03f0 0.05f0 1.0f0)
                                          :blend :additive)))))
        (egl:egl-target-destroy tgt)
        (egl:egl-destroy-mesh vao)
        (egl:egl-destroy-ssbo quad-buf)
        (egl:egl-destroy-ssbo pos-ssbo)
        (egl:egl-destroy-ssbo vel-ssbo)
        (egl:egl-destroy-program cprog)
        (egl:egl-destroy-program rprog))))

  (egl:egl-shutdown)
  (sb-ext:exit :code 0))

(run-egl-bench)
