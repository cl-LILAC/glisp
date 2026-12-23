;;;; glisp — Zero-cons persistent tile multithreading worker pool
;;;; Partitions scanlines across SBCL worker threads with reusable job slots
;;;; and zero heap allocation per frame. Works on both x86-64 and ARM64.

(in-package #:glisp)

(eval-when (:compile-toplevel :load-toplevel :execute)
  #+x86-64
  (when (ignore-errors (require :sb-simd) t)
    (when (and (find-package :sb-simd)
               (find-package :sb-simd-avx2)
               (find-package :sb-simd-fma))
      (pushnew :glisp-sb-simd *features*)))
  #+arm64
  (when (ignore-errors (require :sb-simd) t)
    (when (and (find-package :sb-simd)
               (find-package :sb-simd-neon))
      (pushnew :glisp-sb-simd-neon *features*))))

;;; ---------------------------------------------------------------------------
;;; 1. Public Configuration & Core Detection
;;; ---------------------------------------------------------------------------

(defvar *cpu-render-threads* :auto
  "Number of CPU threads used by RENDER-TO-SAP and RENDER-TO-OCTETS.
When :AUTO (default), uses up to 8 detected hardware threads. Set to an integer >= 1
(e.g. 1 to force single-threaded execution).")

(defvar *cpu-parallel-pixel-threshold* 16384
  "Minimum pixel count (WIDTH * HEIGHT) required before RENDER-TO-SAP engages
the persistent tile worker pool. Default is 16384 (128x128).")

(defvar *cpu-use-simd* t
  "When non-NIL (default), RENDER-TO-SAP uses compiled SIMD packet kernels
(AVX2+FMA on x86-64, NEON on ARM64) whenever the shader is vectorizable and
DOWNSAMPLE is 1. Bind to NIL to force the scalar SRA CPU backend.")

(defvar *cpu-simd-compiler-hook* nil
  "Optional backend hook (FUNCTION (HOISTED-BINDINGS PIXEL-IR CTX UNIFORM-SPECS) -> (OR NULL FUNCTION))
installed by architecture-specific SIMD backends (simd-x86-64.lisp or simd-arm64.lisp).")

(defvar *detected-cpu-cores* nil)

(defun %detect-cpu-cores ()
  "Detect available logical CPU cores on Linux via /proc/cpuinfo (cached)."
  (or *detected-cpu-cores*
      (setf *detected-cpu-cores*
            (or (ignore-errors
                  (with-open-file (in "/proc/cpuinfo" :direction :input :if-does-not-exist nil)
                    (when in
                      (let ((count 0))
                        (loop for line = (read-line in nil nil)
                              while line
                              when (and (>= (length line) 9)
                                        (string= line "processor" :end1 9))
                                do (incf count))
                        (when (> count 0) count)))))
                4))))

(declaim (inline %effective-cpu-threads))
(defun %effective-cpu-threads (pw ph ds)
  (declare (type fixnum pw ph ds))
  (let* ((cfg *cpu-render-threads*)
         (req (cond
                ((eq cfg :auto) (min 8 (the fixnum (%detect-cpu-cores))))
                ((and (typep cfg 'fixnum) (> (the fixnum cfg) 0)) (min 32 (the fixnum cfg)))
                (t 1))))
    (declare (type fixnum req))
    (if (<= req 1)
        1
        (let ((pixels (the fixnum (* pw ph)))
              (thresh (the fixnum (if (typep *cpu-parallel-pixel-threshold* 'fixnum)
                                      *cpu-parallel-pixel-threshold*
                                      16384))))
          (declare (type fixnum pixels thresh))
          (if (< pixels thresh)
              1
              (let ((units (if (= ds 1)
                               ph
                               (the fixnum (ceiling ph ds)))))
                (declare (type fixnum units))
                (if (< units 2)
                    1
                    (min req units))))))))

;;; ---------------------------------------------------------------------------
;;; 2. Reusable Zero-Cons Worker Pool
;;; ---------------------------------------------------------------------------

(defstruct (%cpu-worker-pool (:conc-name %pool-))
  (dispatch-lock (sb-thread:make-mutex :name "glisp-cpu-dispatch"))
  (lock          (sb-thread:make-mutex :name "glisp-cpu-pool"))
  (go-cv         (sb-thread:make-waitqueue :name "glisp-cpu-go"))
  (done-cv       (sb-thread:make-waitqueue :name "glisp-cpu-done"))
  (threads       nil :type list)
  (n-workers     0   :type fixnum)
  (generation    0   :type fixnum)
  (active-workers 0  :type fixnum)
  (n-stripes     1   :type fixnum)
  (remaining     0   :type fixnum)
  (shutdown-p    nil :type boolean)
  ;; Reusable per-frame job payload (mutated in place, 0 B consed per dispatch)
  (fn            nil)
  (sap           (sb-sys:int-sap 0) :type sb-sys:system-area-pointer)
  (pw            0   :type fixnum)
  (ph            0   :type fixnum)
  (st            0   :type fixnum)
  (bo            0   :type fixnum)
  (ds            1   :type fixnum)
  (premul        nil :type boolean)
  (tf            0.0f0 :type single-float)
  (sf            1.0f0 :type single-float)
  (uniforms      nil)
  (error         nil))

(defvar *cpu-worker-pool* nil)

(declaim (inline %stripe-y-bounds))
(defun %stripe-y-bounds (stripe-idx n-stripes ph ds)
  (declare (type fixnum stripe-idx n-stripes ph ds)
           (optimize (speed 3) (safety 0)))
  (if (= ds 1)
      (values (the fixnum (truncate (the fixnum (* stripe-idx ph)) n-stripes))
              (the fixnum (truncate (the fixnum (* (the fixnum (1+ stripe-idx)) ph)) n-stripes)))
      (let* ((n-blocks (the fixnum (truncate (the fixnum (+ ph (the fixnum (1- ds)))) ds)))
             (b0 (the fixnum (truncate (the fixnum (* stripe-idx n-blocks)) n-stripes)))
             (b1 (the fixnum (truncate (the fixnum (* (the fixnum (1+ stripe-idx)) n-blocks)) n-stripes)))
             (y0 (the fixnum (* b0 ds)))
             (y1 (min ph (the fixnum (* b1 ds)))))
        (declare (type fixnum n-blocks b0 b1 y0 y1))
        (values y0 y1))))

(defun %cpu-worker-loop (pool worker-idx)
  (declare (type %cpu-worker-pool pool)
           (type fixnum worker-idx))
  (let ((lock (%pool-lock pool))
        (go-cv (%pool-go-cv pool))
        (done-cv (%pool-done-cv pool))
        (seen-gen 0))
    (declare (type fixnum seen-gen))
    (loop
      (let ((active nil)
            (fn nil)
            (sap (sb-sys:int-sap 0))
            (pw 0) (ph 0) (st 0) (bo 0) (ds 1) (n-stripes 1)
            (premul nil) (tf 0.0f0) (sf 1.0f0) (uniforms nil))
        (declare (type sb-sys:system-area-pointer sap)
                 (type fixnum pw ph st bo ds n-stripes)
                 (type single-float tf sf))
        (sb-thread:with-mutex (lock)
          (loop while (and (not (%pool-shutdown-p pool))
                           (= (%pool-generation pool) seen-gen))
                do (sb-thread:condition-wait go-cv lock))
          (when (%pool-shutdown-p pool)
            (return))
          (setf seen-gen (%pool-generation pool))
          (when (<= worker-idx (%pool-active-workers pool))
            (setf active t
                  fn (%pool-fn pool)
                  sap (%pool-sap pool)
                  pw (%pool-pw pool)
                  ph (%pool-ph pool)
                  st (%pool-st pool)
                  bo (%pool-bo pool)
                  ds (%pool-ds pool)
                  n-stripes (%pool-n-stripes pool)
                  premul (%pool-premul pool)
                  tf (%pool-tf pool)
                  sf (%pool-sf pool)
                  uniforms (%pool-uniforms pool))))
        (when active
          (let ((caught nil))
            (handler-case
                (multiple-value-bind (y0 y1)
                    (%stripe-y-bounds worker-idx n-stripes ph ds)
                  (declare (type fixnum y0 y1))
                  (when (< y0 y1)
                    (funcall (the function fn) sap pw ph y0 y1 st bo ds premul tf sf uniforms)))
              (error (e)
                (setf caught e)))
            (sb-thread:with-mutex (lock)
              (when (and caught (null (%pool-error pool)))
                (setf (%pool-error pool) caught))
              (let ((rem (the fixnum (1- (%pool-remaining pool)))))
                (declare (type fixnum rem))
                (setf (%pool-remaining pool) rem)
                (when (= rem 0)
                  (sb-thread:condition-notify done-cv))))))))))

(defun %ensure-cpu-worker-pool (needed-workers)
  (declare (type fixnum needed-workers))
  (let ((pool *cpu-worker-pool*))
    (when (null pool)
      (setf pool (make-%cpu-worker-pool)
            *cpu-worker-pool* pool))
    (when (< (%pool-n-workers pool) needed-workers)
      (sb-thread:with-mutex ((%pool-lock pool))
        (setf (%pool-shutdown-p pool) nil)
        (loop while (< (%pool-n-workers pool) needed-workers) do
          (let* ((idx (1+ (%pool-n-workers pool)))
                 (p pool)
                 (th (sb-thread:make-thread
                      (lambda () (%cpu-worker-loop p idx))
                      :name (format nil "glisp-cpu-~D" idx))))
            (push th (%pool-threads pool))
            (setf (%pool-n-workers pool) idx)))))
    pool))

(defun shutdown-cpu-workers ()
  "Terminate all persistent background CPU shader worker threads cleanly.
Safe to call repeatedly or before saving an SBCL core image."
  (let ((pool *cpu-worker-pool*))
    (when pool
      (let ((threads nil))
        (sb-thread:with-mutex ((%pool-dispatch-lock pool))
          (sb-thread:with-mutex ((%pool-lock pool))
            (setf (%pool-shutdown-p pool) t
                  threads (%pool-threads pool)
                  (%pool-threads pool) nil
                  (%pool-n-workers pool) 0)
            (sb-thread:condition-broadcast (%pool-go-cv pool))))
        (dolist (th threads)
          (when (sb-thread:thread-alive-p th)
            (ignore-errors (sb-thread:join-thread th)))))
      (setf *cpu-worker-pool* nil)))
  t)

#+sbcl
(pushnew 'shutdown-cpu-workers sb-ext:*save-hooks*)

(defun %dispatch-cpu-sap-render (sap-fn sap pw ph st bo ds premul tf sf uniforms)
  "Render SAP using SAP-FN across horizontal stripes, engaging the persistent
zero-cons worker pool when the frame size and *CPU-RENDER-THREADS* permit."
  (declare (type function sap-fn)
           (type sb-sys:system-area-pointer sap)
           (type fixnum pw ph st bo ds)
           (type single-float tf sf))
  (let ((n-threads (%effective-cpu-threads pw ph ds)))
    (declare (type fixnum n-threads))
    (when (<= n-threads 1)
      (return-from %dispatch-cpu-sap-render
        (funcall sap-fn sap pw ph 0 ph st bo ds premul tf sf uniforms)))
    (let* ((n-workers (the fixnum (1- n-threads)))
           (pool (%ensure-cpu-worker-pool n-workers))
           (dlock (%pool-dispatch-lock pool)))
      ;; If another Lisp thread is already using the shared pool, render inline without blocking.
      (unless (sb-thread:grab-mutex dlock :waitp nil)
        (return-from %dispatch-cpu-sap-render
          (funcall sap-fn sap pw ph 0 ph st bo ds premul tf sf uniforms)))
      (unwind-protect
           (let ((lock (%pool-lock pool))
                 (go-cv (%pool-go-cv pool))
                 (done-cv (%pool-done-cv pool))
                 (err nil))
             (sb-thread:with-mutex (lock)
               (setf (%pool-fn pool) sap-fn
                     (%pool-sap pool) sap
                     (%pool-pw pool) pw
                     (%pool-ph pool) ph
                     (%pool-st pool) st
                     (%pool-bo pool) bo
                     (%pool-ds pool) ds
                     (%pool-premul pool) (not (null premul))
                     (%pool-tf pool) tf
                     (%pool-sf pool) sf
                     (%pool-uniforms pool) uniforms
                     (%pool-n-stripes pool) n-threads
                     (%pool-active-workers pool) n-workers
                     (%pool-remaining pool) n-workers
                     (%pool-error pool) nil
                     (%pool-generation pool) (the fixnum (1+ (%pool-generation pool))))
               (sb-thread:condition-broadcast go-cv))
             ;; Caller executes stripe 0 concurrently with workers 1..n-workers
             (multiple-value-bind (y0 y1)
                 (%stripe-y-bounds 0 n-threads ph ds)
               (declare (type fixnum y0 y1))
               (when (< y0 y1)
                 (funcall sap-fn sap pw ph y0 y1 st bo ds premul tf sf uniforms)))
             ;; Wait for all workers to finish and release transient refs
             (sb-thread:with-mutex (lock)
               (loop while (> (%pool-remaining pool) 0)
                     do (sb-thread:condition-wait done-cv lock))
               (setf err (%pool-error pool)
                     (%pool-fn pool) nil
                     (%pool-uniforms pool) nil
                     (%pool-error pool) nil))
             (when err
               (error err))
             sap)
        (sb-thread:release-mutex dlock)))))
