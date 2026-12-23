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

  (egl:egl-shutdown)
  (sb-ext:exit :code 0))

(run-egl-bench)
