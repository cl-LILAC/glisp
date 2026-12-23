;;;; Standalone surfaceless EGL/GLES3/GLES2 offscreen GPU execution runtime for glisp.
;;;;
;;;; Lazy-loads build/libglisp_egl.so (or the path in the GLISP_EGL_LIB
;;;; environment variable) and exposes a thread-safe, zero-dependency SBCL FFI
;;;; for compiling GLSL ES fragment shaders, creating/updating 2D textures in place,
;;;; managing offscreen FBO targets (for multi-pass & ping-pong feedback), and
;;;; rendering directly to C buffers (SAP) or Common Lisp octet vectors.

(defpackage #:glisp.egl
  (:use #:cl)
  (:export
   #:egl-available-p
   #:egl-renderer-info
   #:egl-gles3-p
   #:egl-float-targets-p
   #:egl-dmabuf-export-p
   #:egl-program-binary-p
   #:egl-begin-batch
   #:egl-end-batch
   #:with-egl-batch
   #:egl-compile
   #:egl-destroy-program
   #:egl-get-program-binary
   #:egl-load-program-binary
   #:egl-create-texture
   #:egl-update-rgba-sap
   #:egl-update-bgra-sap
   #:egl-update-octets
   #:egl-update-f32
   #:egl-set-texture-filter
   #:egl-upload-rgba-sap
   #:egl-upload-bgra-sap
   #:egl-upload-octets
   #:egl-destroy-texture
   #:egl-target-create
   #:egl-target-destroy
   #:egl-target-texture
   #:egl-target-generate-mipmaps
   #:egl-target-export-dmabuf
   #:egl-render-to-target
   #:egl-readback-target-sap
   #:egl-readback-target-async-sap
   #:egl-readback-target-octets
   #:egl-readback-target-f32
   #:egl-render-to-sap
   #:egl-render-to-octets
   #:egl-render-shader-to-octets
   #:egl-shutdown
   #:normalize-uniform
   ;; Declarative multi-pass render graph
   #:render-graph
   #:make-render-graph
   #:run-render-graph
   #:render-graph-target
   #:render-graph-texture
   #:destroy-render-graph))

(in-package #:glisp.egl)

;;; ---------------------------------------------------------------------------
;;; ABI Constants (must match c/glisp_egl.h glisp_uniform_t)
;;; ---------------------------------------------------------------------------

(eval-when (:compile-toplevel :load-toplevel :execute)
  (defconstant +glisp-uniform-float+ 1)
  (defconstant +glisp-uniform-int+   2)
  (defconstant +glisp-uniform-vec2+  3)
  (defconstant +glisp-uniform-vec3+  4)
  (defconstant +glisp-uniform-vec4+  5)
  (defconstant +glisp-uniform-tex+   6)
  (defconstant +glisp-uniform-bool+  7)
  (defconstant +glisp-uniform-ivec2+ 8)
  (defconstant +glisp-uniform-ivec3+ 9)
  (defconstant +glisp-uniform-ivec4+ 10)
  (defconstant +glisp-uniform-uint+  11)
  (defconstant +glisp-uniform-uvec2+ 12)
  (defconstant +glisp-uniform-uvec3+ 13)
  (defconstant +glisp-uniform-uvec4+ 14)

  (defconstant +glisp-filter-nearest+ 0)
  (defconstant +glisp-filter-linear+  1)

  (defconstant +glisp-fmt-rgba8+   0)
  (defconstant +glisp-fmt-rgba16f+ 1)
  (defconstant +glisp-fmt-rgba32f+ 2)
  (defconstant +glisp-fmt-r32f+    3)
  (defconstant +glisp-fmt-rg16f+   4)

  (defconstant +uniform-struct-size+ 32)
  (defconstant +dmabuf-struct-size+  32)
  (defconstant +max-shader-uniforms+ 64)
  (defconstant +err-scratch-cap+     4096))

(defparameter *source-directory*
  (let ((file '#.(or *compile-file-truename* *load-truename*)))
    (and file (make-pathname :name nil :type nil :version nil :defaults file)))
  "Directory containing lisp/egl.lisp, captured at compile or load time.")

;;; ---------------------------------------------------------------------------
;;; Compile-Time-Typed Dynamic Foreign Call Macro
;;; ---------------------------------------------------------------------------

(defmacro %foreign-call (addr-form result-type &rest typed-args)
  "Invoke the C function at integer address ADDR-FORM with compile-time-known
SB-ALIEN signature."
  `(sb-alien:alien-funcall
    (sb-alien:sap-alien (sb-sys:int-sap ,addr-form)
                        (function ,result-type ,@(mapcar #'first typed-args)))
    ,@(mapcar #'second typed-args)))

(defun %lookup-foreign-sym (name)
  (or (sb-sys:find-dynamic-foreign-symbol-address name)
      (sb-sys:find-foreign-symbol-address name)))

;;; ---------------------------------------------------------------------------
;;; Reusable Foreign Scratch Buffers & Uniform Packing
;;; ---------------------------------------------------------------------------

(defvar *egl-ffi-lock* (sb-thread:make-mutex :name "glisp EGL FFI")
  "Serializes foreign scratch buffers, lazy EGL initialization, and context lifecycle.")

(defvar *uniform-scratch-alien* nil)
(defvar *uniform-scratch-sap* (sb-sys:int-sap 0))
(defvar *err-scratch-alien* nil)
(defvar *err-scratch-sap* (sb-sys:int-sap 0))

(defvar *uniform-name-cache* (make-hash-table :test #'equal :synchronized t)
  "Maps uniform GLSL name strings to permanently allocated NUL-terminated C-string SAPs.")
(defvar *uniform-name-aliens* nil
  "Retains alien allocations backing *UNIFORM-NAME-CACHE*.")

(defun %ensure-scratch-buffers ()
  (when (null *uniform-scratch-alien*)
    (let ((u (sb-alien:make-alien (sb-alien:unsigned 8)
                                  (* +max-shader-uniforms+ +uniform-struct-size+)))
          (e (sb-alien:make-alien (sb-alien:unsigned 8) +err-scratch-cap+)))
      (setf *uniform-scratch-alien* u
            *uniform-scratch-sap* (sb-alien:alien-sap u)
            *err-scratch-alien* e
            *err-scratch-sap* (sb-alien:alien-sap e))))
  *uniform-scratch-sap*)

(defun %read-c-string-from-sap (sap max-len)
  (declare (type sb-sys:system-area-pointer sap)
           (type fixnum max-len))
  (let ((len 0))
    (declare (type fixnum len))
    (loop while (and (< len max-len)
                     (/= 0 (sb-sys:sap-ref-8 sap len)))
          do (incf len))
    (if (zerop len)
        ""
        (let ((octets (make-array len :element-type '(unsigned-byte 8))))
          (sb-kernel:copy-ub8-from-system-area sap 0 octets 0 len)
          (sb-ext:octets-to-string octets :external-format :utf-8)))))

(defun %uniform-kind-code (kind)
  (ecase kind
    (:float            +glisp-uniform-float+)
    (:int              +glisp-uniform-int+)
    (:bool             +glisp-uniform-bool+)
    (:vec2             +glisp-uniform-vec2+)
    (:vec3             +glisp-uniform-vec3+)
    (:vec4             +glisp-uniform-vec4+)
    (:ivec2            +glisp-uniform-ivec2+)
    (:ivec3            +glisp-uniform-ivec3+)
    (:ivec4            +glisp-uniform-ivec4+)
    (:uint             +glisp-uniform-uint+)
    (:uvec2            +glisp-uniform-uvec2+)
    (:uvec3            +glisp-uniform-uvec3+)
    (:uvec4            +glisp-uniform-uvec4+)
    ((:sampler2d :tex) +glisp-uniform-tex+)))

(defun %filter-code (filter)
  (ecase filter
    (:nearest +glisp-filter-nearest+)
    (:linear  +glisp-filter-linear+)))

(defun %tex-format-code (format)
  (ecase format
    (:rgba8   +glisp-fmt-rgba8+)
    (:rgba16f +glisp-fmt-rgba16f+)
    (:rgba32f +glisp-fmt-rgba32f+)
    (:r32f    +glisp-fmt-r32f+)
    (:rg16f   +glisp-fmt-rg16f+)))

(defun %normalize-uniform-name (name)
  (etypecase name
    (string name)
    (symbol (glisp:shader-glsl-identifier name :avoid-reserved nil))))

(defun %uniform-name-sap (name)
  (let ((key (%normalize-uniform-name name)))
    (or (gethash key *uniform-name-cache*)
        (sb-thread:with-recursive-lock (*egl-ffi-lock*)
          (or (gethash key *uniform-name-cache*)
              (let* ((octets (sb-ext:string-to-octets key :external-format :utf-8 :null-terminate t))
                     (len (length octets))
                     (alien (sb-alien:make-alien (sb-alien:unsigned 8) len))
                     (sap (sb-alien:alien-sap alien)))
                (sb-kernel:copy-ub8-to-system-area octets 0 sap 0 len)
                (push alien *uniform-name-aliens*)
                (setf (gethash key *uniform-name-cache*) sap)))))))

(defun normalize-uniform (spec-or-name &optional (kind nil kind-p) value)
  "Construct or normalize shader uniform specifications for EGL-RENDER-TO-SAP,
EGL-RENDER-TO-TARGET, and EGL-RENDER-TO-OCTETS.

With three arguments (NAME KIND VALUE), validates KIND (one of :FLOAT, :INT, :BOOL,
:VEC2, :VEC3, :VEC4, :IVEC2, :IVEC3, :IVEC4, :SAMPLER2D, or :TEX) and returns a
normalized entry (GLSL-NAME KIND VALUE). Lisp symbols such as :U-BASE are converted
to GLSL identifiers (\"u_base\"); strings are preserved verbatim.

With one argument (a list or vector of (NAME KIND VALUE) entries), validates
and normalizes every entry and returns a fresh list."
  (if kind-p
      (progn
        (%uniform-kind-code kind)
        (list (%normalize-uniform-name spec-or-name) kind value))
      (map 'list
           (lambda (entry)
             (destructuring-bind (name k val) entry
               (%uniform-kind-code k)
               (list (%normalize-uniform-name name) k val)))
           spec-or-name)))

(declaim (inline %seq-float %seq-int))
(defun %seq-float (val idx)
  (declare (type fixnum idx))
  (cond
    ((typep val '(simple-array single-float (*)))
     (if (< idx (length val)) (aref val idx) 0.0f0))
    ((vectorp val)
     (if (< idx (length val)) (float (aref val idx) 1.0f0) 0.0f0))
    ((consp val)
     (let ((elt (nth idx val)))
       (if elt (float elt 1.0f0) 0.0f0)))
    ((numberp val)
     (float val 1.0f0))
    (t 0.0f0)))

(defun %seq-int (val idx)
  (declare (type fixnum idx))
  (cond
    ((typep val '(simple-array fixnum (*)))
     (if (< idx (length val)) (aref val idx) 0))
    ((vectorp val)
     (if (< idx (length val))
         (let ((e (aref val idx)))
           (cond ((integerp e) e) ((numberp e) (truncate e)) (e 1) (t 0)))
         0))
    ((consp val)
     (let ((elt (nth idx val)))
       (cond ((integerp elt) elt) ((numberp elt) (truncate elt)) (elt 1) (t 0))))
    ((integerp val) val)
    ((numberp val) (truncate val))
    (val 1)
    (t 0)))

(defun %pack-uniform-entry (base off name kind value)
  (declare (type sb-sys:system-area-pointer base)
           (type fixnum off))
  (let ((name-sap (%uniform-name-sap name))
        (code (%uniform-kind-code kind)))
    (setf (sb-sys:sap-ref-sap base (+ off 0)) name-sap
          (sb-sys:sap-ref-32 base (+ off 8)) code
          (sb-sys:sap-ref-32 base (+ off 12)) 0)
    (case code
      (#.+glisp-uniform-float+
       (setf (sb-sys:sap-ref-single base (+ off 16)) (float value 1.0f0)
             (sb-sys:sap-ref-32 base (+ off 20)) 0
             (sb-sys:sap-ref-32 base (+ off 24)) 0
             (sb-sys:sap-ref-32 base (+ off 28)) 0))
      (#.+glisp-uniform-int+
       (setf (sb-sys:signed-sap-ref-32 base (+ off 16)) (truncate value)
             (sb-sys:sap-ref-32 base (+ off 20)) 0
             (sb-sys:sap-ref-32 base (+ off 24)) 0
             (sb-sys:sap-ref-32 base (+ off 28)) 0))
      (#.+glisp-uniform-bool+
       (setf (sb-sys:signed-sap-ref-32 base (+ off 16)) (if (and value (not (eql value 0))) 1 0)
             (sb-sys:sap-ref-32 base (+ off 20)) 0
             (sb-sys:sap-ref-32 base (+ off 24)) 0
             (sb-sys:sap-ref-32 base (+ off 28)) 0))
      (#.+glisp-uniform-vec2+
       (setf (sb-sys:sap-ref-single base (+ off 16)) (%seq-float value 0)
             (sb-sys:sap-ref-single base (+ off 20)) (%seq-float value 1)
             (sb-sys:sap-ref-32 base (+ off 24)) 0
             (sb-sys:sap-ref-32 base (+ off 28)) 0))
      (#.+glisp-uniform-vec3+
       (setf (sb-sys:sap-ref-single base (+ off 16)) (%seq-float value 0)
             (sb-sys:sap-ref-single base (+ off 20)) (%seq-float value 1)
             (sb-sys:sap-ref-single base (+ off 24)) (%seq-float value 2)
             (sb-sys:sap-ref-32 base (+ off 28)) 0))
      (#.+glisp-uniform-vec4+
       (setf (sb-sys:sap-ref-single base (+ off 16)) (%seq-float value 0)
             (sb-sys:sap-ref-single base (+ off 20)) (%seq-float value 1)
             (sb-sys:sap-ref-single base (+ off 24)) (%seq-float value 2)
             (sb-sys:sap-ref-single base (+ off 28)) (%seq-float value 3)))
      (#.+glisp-uniform-ivec2+
       (setf (sb-sys:signed-sap-ref-32 base (+ off 16)) (%seq-int value 0)
             (sb-sys:signed-sap-ref-32 base (+ off 20)) (%seq-int value 1)
             (sb-sys:sap-ref-32 base (+ off 24)) 0
             (sb-sys:sap-ref-32 base (+ off 28)) 0))
      (#.+glisp-uniform-ivec3+
       (setf (sb-sys:signed-sap-ref-32 base (+ off 16)) (%seq-int value 0)
             (sb-sys:signed-sap-ref-32 base (+ off 20)) (%seq-int value 1)
             (sb-sys:signed-sap-ref-32 base (+ off 24)) (%seq-int value 2)
             (sb-sys:sap-ref-32 base (+ off 28)) 0))
      (#.+glisp-uniform-ivec4+
       (setf (sb-sys:signed-sap-ref-32 base (+ off 16)) (%seq-int value 0)
             (sb-sys:signed-sap-ref-32 base (+ off 20)) (%seq-int value 1)
             (sb-sys:signed-sap-ref-32 base (+ off 24)) (%seq-int value 2)
             (sb-sys:signed-sap-ref-32 base (+ off 28)) (%seq-int value 3)))
      (#.+glisp-uniform-uint+
       (setf (sb-sys:sap-ref-32 base (+ off 16)) (logand #xFFFFFFFF (truncate value))
             (sb-sys:sap-ref-32 base (+ off 20)) 0
             (sb-sys:sap-ref-32 base (+ off 24)) 0
             (sb-sys:sap-ref-32 base (+ off 28)) 0))
      (#.+glisp-uniform-uvec2+
       (setf (sb-sys:sap-ref-32 base (+ off 16)) (logand #xFFFFFFFF (%seq-int value 0))
             (sb-sys:sap-ref-32 base (+ off 20)) (logand #xFFFFFFFF (%seq-int value 1))
             (sb-sys:sap-ref-32 base (+ off 24)) 0
             (sb-sys:sap-ref-32 base (+ off 28)) 0))
      (#.+glisp-uniform-uvec3+
       (setf (sb-sys:sap-ref-32 base (+ off 16)) (logand #xFFFFFFFF (%seq-int value 0))
             (sb-sys:sap-ref-32 base (+ off 20)) (logand #xFFFFFFFF (%seq-int value 1))
             (sb-sys:sap-ref-32 base (+ off 24)) (logand #xFFFFFFFF (%seq-int value 2))
             (sb-sys:sap-ref-32 base (+ off 28)) 0))
      (#.+glisp-uniform-uvec4+
       (setf (sb-sys:sap-ref-32 base (+ off 16)) (logand #xFFFFFFFF (%seq-int value 0))
             (sb-sys:sap-ref-32 base (+ off 20)) (logand #xFFFFFFFF (%seq-int value 1))
             (sb-sys:sap-ref-32 base (+ off 24)) (logand #xFFFFFFFF (%seq-int value 2))
             (sb-sys:sap-ref-32 base (+ off 28)) (logand #xFFFFFFFF (%seq-int value 3))))
      (#.+glisp-uniform-tex+
       (setf (sb-sys:sap-ref-64 base (+ off 16))
             (if (and (integerp value) (>= value 0)) value 0)
             (sb-sys:sap-ref-64 base (+ off 24)) 0)))))

(defun %pack-uniforms (uniforms)
  "Pack UNIFORMS (list or vector of (NAME KIND VALUE)) into *UNIFORM-SCRATCH-SAP*.
Returns (VALUES SAP COUNT). Must be called while holding *EGL-FFI-LOCK*."
  (let ((base (%ensure-scratch-buffers))
        (count 0))
    (declare (type fixnum count))
    (cond
      ((null uniforms)
       (values (sb-sys:int-sap 0) 0))
      ((listp uniforms)
       (dolist (entry uniforms)
         (when (< count +max-shader-uniforms+)
           (%pack-uniform-entry base (* count +uniform-struct-size+)
                                (first entry) (second entry) (third entry))
           (incf count)))
       (values base count))
      ((vectorp uniforms)
       (let ((n (min (length uniforms) +max-shader-uniforms+)))
         (dotimes (i n)
           (let ((entry (aref uniforms i)))
             (%pack-uniform-entry base (* count +uniform-struct-size+)
                                  (first entry) (second entry) (third entry))
             (incf count))))
       (values base count))
      (t
       (values (sb-sys:int-sap 0) 0)))))

;;; ---------------------------------------------------------------------------
;;; Lazy Shared Library Loading & Surfaceless EGL Context Management
;;; ---------------------------------------------------------------------------

(defvar *egl-lib-loaded* nil)
(defvar *egl-lib-rejected* nil)
(defvar *egl-last-error* nil)
(defvar *egl-ctx* nil)
;; Keep dimensions for Lisp-owned targets under the same lock as the context.
(defvar *egl-target-sizes* (make-hash-table :test #'eql))

(defvar *addr-egl-create* nil)
(defvar *addr-egl-destroy* nil)
(defvar *addr-egl-info* nil)
(defvar *addr-egl-is-gles3* nil)
(defvar *addr-egl-has-float* nil)
(defvar *addr-egl-has-dmabuf* nil)
(defvar *addr-egl-has-progbin* nil)
(defvar *addr-egl-begin-batch* nil)
(defvar *addr-egl-end-batch* nil)
(defvar *addr-egl-compile* nil)
(defvar *addr-egl-program-destroy* nil)
(defvar *addr-egl-get-progbin* nil)
(defvar *addr-egl-load-progbin* nil)
(defvar *addr-egl-create-texture* nil)
(defvar *addr-egl-create-texture-ex* nil)
(defvar *addr-egl-update-bgra* nil)
(defvar *addr-egl-update-rgba* nil)
(defvar *addr-egl-update-f32* nil)
(defvar *addr-egl-set-filter* nil)
(defvar *addr-egl-upload-bgra* nil)
(defvar *addr-egl-upload-rgba* nil)
(defvar *addr-egl-texture-destroy* nil)
(defvar *addr-egl-target-create* nil)
(defvar *addr-egl-target-create-ex* nil)
(defvar *addr-egl-target-destroy* nil)
(defvar *addr-egl-target-texture* nil)
(defvar *addr-egl-target-texture-at* nil)
(defvar *addr-egl-target-gen-mips* nil)
(defvar *addr-egl-target-export-dmabuf* nil)
(defvar *addr-egl-render-target* nil)
(defvar *addr-egl-readback-bgra* nil)
(defvar *addr-egl-readback-rgba* nil)
(defvar *addr-egl-readback-async-bgra* nil)
(defvar *addr-egl-readback-async-rgba* nil)
(defvar *addr-egl-readback-f32* nil)
(defvar *addr-egl-render-bgra* nil)
(defvar *addr-egl-render-rgba* nil)

(defun %egl-library-candidates ()
  (remove nil
          (list (let ((env (sb-ext:posix-getenv "GLISP_EGL_LIB")))
                  (and env (plusp (length env)) (sb-ext:parse-native-namestring env)))
                (merge-pathnames "build/libglisp_egl.so")
                (and *source-directory*
                     (merge-pathnames "../build/libglisp_egl.so" *source-directory*)))))

(defun %egl-try-load-library (path)
  (let* ((truename (ignore-errors (probe-file path)))
         (stamp (and truename (cons truename (ignore-errors (file-write-date truename))))))
    (when (and truename (not (equal stamp *egl-lib-rejected*)))
      (handler-case
          (progn
            (sb-alien:load-shared-object (namestring truename) :dont-save t)
            (let ((a-cre  (%lookup-foreign-sym "glisp_egl_create"))
                  (a-des  (%lookup-foreign-sym "glisp_egl_destroy"))
                  (a-inf  (%lookup-foreign-sym "glisp_egl_info"))
                  (a-es3  (%lookup-foreign-sym "glisp_egl_is_gles3"))
                  (a-hflt (%lookup-foreign-sym "glisp_egl_has_float_targets"))
                  (a-hdma (%lookup-foreign-sym "glisp_egl_has_dmabuf_export"))
                  (a-hpbn (%lookup-foreign-sym "glisp_egl_has_program_binary"))
                  (a-bbat (%lookup-foreign-sym "glisp_egl_begin_batch"))
                  (a-ebat (%lookup-foreign-sym "glisp_egl_end_batch"))
                  (a-cmp  (%lookup-foreign-sym "glisp_egl_compile"))
                  (a-pde  (%lookup-foreign-sym "glisp_egl_program_destroy"))
                  (a-gpbn (%lookup-foreign-sym "glisp_egl_get_program_binary"))
                  (a-lpbn (%lookup-foreign-sym "glisp_egl_load_program_binary"))
                  (a-ctex (%lookup-foreign-sym "glisp_egl_create_texture"))
                  (a-ctexx (%lookup-foreign-sym "glisp_egl_create_texture_ex"))
                  (a-upbg (%lookup-foreign-sym "glisp_egl_update_texture_bgra"))
                  (a-uprg (%lookup-foreign-sym "glisp_egl_update_texture_rgba"))
                  (a-upf3 (%lookup-foreign-sym "glisp_egl_update_texture_f32"))
                  (a-sflt (%lookup-foreign-sym "glisp_egl_texture_set_filter"))
                  (a-ubgr (%lookup-foreign-sym "glisp_egl_upload_texture_bgra"))
                  (a-urgb (%lookup-foreign-sym "glisp_egl_upload_texture_rgba"))
                  (a-tde  (%lookup-foreign-sym "glisp_egl_texture_destroy"))
                  (a-tcre (%lookup-foreign-sym "glisp_egl_target_create"))
                  (a-tcrx (%lookup-foreign-sym "glisp_egl_target_create_ex"))
                  (a-tdes (%lookup-foreign-sym "glisp_egl_target_destroy"))
                  (a-ttex (%lookup-foreign-sym "glisp_egl_target_texture"))
                  (a-ttxa (%lookup-foreign-sym "glisp_egl_target_texture_at"))
                  (a-tmip (%lookup-foreign-sym "glisp_egl_target_generate_mipmaps"))
                  (a-tdma (%lookup-foreign-sym "glisp_egl_target_export_dmabuf"))
                  (a-rtgt (%lookup-foreign-sym "glisp_egl_render_to_target"))
                  (a-rbbg (%lookup-foreign-sym "glisp_egl_readback_target_bgra"))
                  (a-rbrg (%lookup-foreign-sym "glisp_egl_readback_target_rgba"))
                  (a-rabg (%lookup-foreign-sym "glisp_egl_readback_target_async_bgra"))
                  (a-rarg (%lookup-foreign-sym "glisp_egl_readback_target_async_rgba"))
                  (a-rbf3 (%lookup-foreign-sym "glisp_egl_readback_target_f32"))
                  (a-rbgr (%lookup-foreign-sym "glisp_egl_render_bgra"))
                  (a-rrgb (%lookup-foreign-sym "glisp_egl_render_rgba")))
              (unless (and a-cre a-des a-inf a-cmp a-pde a-ubgr a-urgb a-tde a-rbgr a-rrgb)
                (error "Missing glisp_egl_* symbols in ~A" truename))
              (setf *addr-egl-create* a-cre
                    *addr-egl-destroy* a-des
                    *addr-egl-info* a-inf
                    *addr-egl-is-gles3* a-es3
                    *addr-egl-has-float* a-hflt
                    *addr-egl-has-dmabuf* a-hdma
                    *addr-egl-has-progbin* a-hpbn
                    *addr-egl-begin-batch* a-bbat
                    *addr-egl-end-batch* a-ebat
                    *addr-egl-compile* a-cmp
                    *addr-egl-program-destroy* a-pde
                    *addr-egl-get-progbin* a-gpbn
                    *addr-egl-load-progbin* a-lpbn
                    *addr-egl-create-texture* a-ctex
                    *addr-egl-create-texture-ex* a-ctexx
                    *addr-egl-update-bgra* a-upbg
                    *addr-egl-update-rgba* a-uprg
                    *addr-egl-update-f32* a-upf3
                    *addr-egl-set-filter* a-sflt
                    *addr-egl-upload-bgra* a-ubgr
                    *addr-egl-upload-rgba* a-urgb
                    *addr-egl-texture-destroy* a-tde
                    *addr-egl-target-create* a-tcre
                    *addr-egl-target-create-ex* a-tcrx
                    *addr-egl-target-destroy* a-tdes
                    *addr-egl-target-texture* a-ttex
                    *addr-egl-target-texture-at* a-ttxa
                    *addr-egl-target-gen-mips* a-tmip
                    *addr-egl-target-export-dmabuf* a-tdma
                    *addr-egl-render-target* a-rtgt
                    *addr-egl-readback-bgra* a-rbbg
                    *addr-egl-readback-rgba* a-rbrg
                    *addr-egl-readback-async-bgra* a-rabg
                    *addr-egl-readback-async-rgba* a-rarg
                    *addr-egl-readback-f32* a-rbf3
                    *addr-egl-render-bgra* a-rbgr
                    *addr-egl-render-rgba* a-rrgb
                    *egl-lib-loaded* truename
                    *egl-lib-rejected* nil
                    *egl-last-error* nil)
              truename))
        (error (c)
          (setf *egl-lib-rejected* stamp
                *egl-last-error* (princ-to-string c))
          nil)))))

(defun %ensure-egl-ctx ()
  (sb-thread:with-recursive-lock (*egl-ffi-lock*)
    (when (and *egl-ctx*
               (sb-sys:system-area-pointer-p *egl-ctx*)
               (not (sb-sys:sap= *egl-ctx* (sb-sys:int-sap 0))))
      (return-from %ensure-egl-ctx *egl-ctx*))
    (unless *egl-lib-loaded*
      (some #'%egl-try-load-library (%egl-library-candidates)))
    (when (and *egl-lib-loaded* *addr-egl-create*)
      (%ensure-scratch-buffers)
      (setf (sb-sys:sap-ref-8 *err-scratch-sap* 0) 0)
      (let ((ctx (%foreign-call *addr-egl-create* sb-sys:system-area-pointer
                                (sb-sys:system-area-pointer *err-scratch-sap*)
                                ((sb-alien:unsigned 32) +err-scratch-cap+))))
        (if (and (sb-sys:system-area-pointer-p ctx)
                 (not (sb-sys:sap= ctx (sb-sys:int-sap 0))))
            (progn
              (setf *egl-ctx* ctx
                    *egl-last-error* nil)
              ctx)
            (progn
              (setf *egl-last-error*
                    (%read-c-string-from-sap *err-scratch-sap* +err-scratch-cap+))
              nil))))))

;;; ---------------------------------------------------------------------------
;;; Public EGL/GLES Runtime API
;;; ---------------------------------------------------------------------------

(defun egl-available-p ()
  "Return T if the standalone surfaceless EGL/GLES shim (build/libglisp_egl.so)
can be loaded and initialized, or NIL if unavailable (caller should fall back to CPU)."
  (not (null (%ensure-egl-ctx))))

(defun egl-renderer-info ()
  "Return a string describing the active EGL shim's GL_RENDERER and GL_VERSION,
or NIL if the standalone EGL runtime is unavailable."
  (sb-thread:with-recursive-lock (*egl-ffi-lock*)
    (let ((ctx (%ensure-egl-ctx)))
      (when (and ctx *addr-egl-info*)
        (%ensure-scratch-buffers)
        (setf (sb-sys:sap-ref-8 *err-scratch-sap* 0) 0)
        (let ((n (%foreign-call *addr-egl-info* sb-alien:int
                                (sb-sys:system-area-pointer ctx)
                                (sb-sys:system-area-pointer *err-scratch-sap*)
                                ((sb-alien:unsigned 32) +err-scratch-cap+))))
          (when (plusp n)
            (%read-c-string-from-sap *err-scratch-sap* +err-scratch-cap+)))))))

(defun egl-gles3-p ()
  "Return T if the active standalone EGL context supports OpenGL ES 3.x (#version 300 es),
or NIL if it is GLES 2.0 (#version 100) or unavailable."
  (sb-thread:with-recursive-lock (*egl-ffi-lock*)
    (let ((ctx (%ensure-egl-ctx)))
      (when ctx
        (if *addr-egl-is-gles3*
            (not (zerop (%foreign-call *addr-egl-is-gles3* sb-alien:int
                                       (sb-sys:system-area-pointer ctx))))
            (let ((info (egl-renderer-info)))
              (and (stringp info) (not (null (search "OpenGL ES 3." info))))))))))

(defun egl-float-targets-p ()
  "Return T if the active EGL context supports floating-point FBO color targets
\(:RGBA16F, :RGBA32F, :R32F, :RG16F), or NIL otherwise."
  (sb-thread:with-recursive-lock (*egl-ffi-lock*)
    (let ((ctx (%ensure-egl-ctx)))
      (and ctx *addr-egl-has-float*
           (not (zerop (%foreign-call *addr-egl-has-float* sb-alien:int
                                      (sb-sys:system-area-pointer ctx))))))))

(defun egl-dmabuf-export-p ()
  "Return T if the active EGL context supports zero-copy DMA-BUF texture export
via EGL_MESA_image_dma_buf_export, or NIL otherwise."
  (sb-thread:with-recursive-lock (*egl-ffi-lock*)
    (let ((ctx (%ensure-egl-ctx)))
      (and ctx *addr-egl-has-dmabuf*
           (not (zerop (%foreign-call *addr-egl-has-dmabuf* sb-alien:int
                                      (sb-sys:system-area-pointer ctx))))))))

(defun egl-program-binary-p ()
  "Return T if the active EGL context supports GLES 3.0 program binary caching
via EGL-GET-PROGRAM-BINARY and EGL-LOAD-PROGRAM-BINARY."
  (sb-thread:with-recursive-lock (*egl-ffi-lock*)
    (let ((ctx (%ensure-egl-ctx)))
      (and ctx *addr-egl-has-progbin*
           (not (zerop (%foreign-call *addr-egl-has-progbin* sb-alien:int
                                      (sb-sys:system-area-pointer ctx))))))))

(defun egl-begin-batch ()
  "Enter a nestable EGL batch scope, keeping the EGL context bound and MXCSR
guarded across multiple texture updates, FBO draws, and readbacks to avoid
per-pass eglMakeCurrent stalls. Must be paired with EGL-END-BATCH. Returns T on success."
  (sb-thread:with-recursive-lock (*egl-ffi-lock*)
    (let ((ctx (%ensure-egl-ctx)))
      (and ctx *addr-egl-begin-batch*
           (zerop (%foreign-call *addr-egl-begin-batch* sb-alien:int
                                 (sb-sys:system-area-pointer ctx)))))))

(defun egl-end-batch ()
  "Leave the innermost EGL batch scope previously entered with EGL-BEGIN-BATCH."
  (sb-thread:with-recursive-lock (*egl-ffi-lock*)
    (when (and *egl-ctx* *addr-egl-end-batch*)
      (%foreign-call *addr-egl-end-batch* sb-alien:void
                     (sb-sys:system-area-pointer *egl-ctx*))))
  (values))

(defmacro with-egl-batch (() &body body)
  "Execute BODY inside an EGL batch scope so multi-pass FBO draws, texture
updates, mipmap generation, and readbacks share a single eglMakeCurrent call."
  (let ((entered (gensym "BATCH-ENTERED")))
    `(let ((,entered (egl-begin-batch)))
       (unwind-protect
            (progn ,@body)
         (when ,entered
           (egl-end-batch))))))

(defun egl-compile (frag-glsl)
  "Compile fragment shader source FRAG-GLSL using the standalone surfaceless
EGL/GLES shim. Returns (VALUES PROG-ID NIL) on success, or (VALUES NIL ERROR-STRING)
containing the real GLES/Mesa compiler or linker diagnostic on failure."
  (cond
    ((not (stringp frag-glsl))
     (values nil "Fragment shader source must be a string"))
    (t
     (sb-thread:with-recursive-lock (*egl-ffi-lock*)
       (let ((ctx (%ensure-egl-ctx)))
         (if (null ctx)
             (values nil (or *egl-last-error* "Standalone glisp EGL shim unavailable"))
             (progn
               (%ensure-scratch-buffers)
               (setf (sb-sys:sap-ref-8 *err-scratch-sap* 0) 0)
               (let ((prog (%foreign-call *addr-egl-compile* (sb-alien:unsigned 32)
                                          (sb-sys:system-area-pointer ctx)
                                          ((sb-alien:c-string :external-format :utf-8) frag-glsl)
                                          (sb-sys:system-area-pointer *err-scratch-sap*)
                                          ((sb-alien:unsigned 32) +err-scratch-cap+))))
                 (if (plusp prog)
                     (values prog nil)
                     (let ((err (%read-c-string-from-sap *err-scratch-sap* +err-scratch-cap+)))
                       (values nil (if (plusp (length err))
                                       err
                                       "EGL shader compilation failed"))))))))))))

(defun egl-destroy-program (prog-id)
  "Delete a compiled GL shader program PROG-ID previously returned by EGL-COMPILE."
  (when (and (integerp prog-id) (plusp prog-id))
    (sb-thread:with-recursive-lock (*egl-ffi-lock*)
      (when (and *egl-ctx* *addr-egl-program-destroy*)
        (%foreign-call *addr-egl-program-destroy* sb-alien:void
                       (sb-sys:system-area-pointer *egl-ctx*)
                       ((sb-alien:unsigned 32) prog-id)))))
  (values))

(defun egl-get-program-binary (prog-id)
  "Extract the driver-compiled program binary for PROG-ID.
Returns (VALUES FORMAT-UINT32 OCTETS) on success, or (VALUES NIL NIL) if unavailable."
  (when (and (integerp prog-id) (plusp prog-id))
    (sb-thread:with-recursive-lock (*egl-ffi-lock*)
      (let ((ctx (%ensure-egl-ctx)))
        (when (and ctx *addr-egl-get-progbin*)
          (let ((needed (%foreign-call *addr-egl-get-progbin* sb-alien:int
                                       (sb-sys:system-area-pointer ctx)
                                       ((sb-alien:unsigned 32) prog-id)
                                       (sb-sys:system-area-pointer (sb-sys:int-sap 0))
                                       (sb-sys:system-area-pointer (sb-sys:int-sap 0))
                                       ((sb-alien:unsigned 32) 0))))
            (when (plusp needed)
              (let ((buf (make-array needed :element-type '(unsigned-byte 8) :initial-element 0))
                    (fmt-arr (make-array 1 :element-type '(unsigned-byte 32) :initial-element 0)))
                (sb-sys:with-pinned-objects (buf fmt-arr)
                  (let ((written (%foreign-call *addr-egl-get-progbin* sb-alien:int
                                                (sb-sys:system-area-pointer ctx)
                                                ((sb-alien:unsigned 32) prog-id)
                                                (sb-sys:system-area-pointer (sb-sys:vector-sap fmt-arr))
                                                (sb-sys:system-area-pointer (sb-sys:vector-sap buf))
                                                ((sb-alien:unsigned 32) needed))))
                    (when (plusp written)
                      (return-from egl-get-program-binary
                        (values (aref fmt-arr 0)
                                (if (= written needed) buf (subseq buf 0 written))))))))))))))
  (values nil nil))

(defun egl-load-program-binary (format octets)
  "Create a linked GL program directly from cached binary FORMAT and OCTETS
previously returned by EGL-GET-PROGRAM-BINARY. Returns a positive PROG-ID or NIL."
  (when (and (integerp format) (vectorp octets) (plusp (length octets)))
    (let ((buf (if (typep octets '(simple-array (unsigned-byte 8) (*)))
                   octets
                   (coerce octets '(simple-array (unsigned-byte 8) (*))))))
      (sb-thread:with-recursive-lock (*egl-ffi-lock*)
        (let ((ctx (%ensure-egl-ctx)))
          (when (and ctx *addr-egl-load-progbin*)
            (sb-sys:with-pinned-objects (buf)
              (let ((prog (%foreign-call *addr-egl-load-progbin* (sb-alien:unsigned 32)
                                         (sb-sys:system-area-pointer ctx)
                                         ((sb-alien:unsigned 32) format)
                                         (sb-sys:system-area-pointer (sb-sys:vector-sap buf))
                                         ((sb-alien:unsigned 32) (length buf)))))
                (when (plusp prog) prog)))))))))

;;; ---------------------------------------------------------------------------
;;; Reusable Textures (Create, In-Place glTexSubImage2D Update, Filter, Upload)
;;; ---------------------------------------------------------------------------

(defun egl-create-texture (width height &key (filter :linear) (format :rgba8))
  "Allocate an empty persistent WIDTH x HEIGHT GL_TEXTURE_2D with FILTER
\(:LINEAR or :NEAREST) and FORMAT (:RGBA8 default, :RGBA16F, :RGBA32F, :R32F,
or :RG16F) for zero-allocation in-place updates. Returns a positive texture ID or NIL."
  (let ((fcode (%filter-code filter))
        (fmtcode (%tex-format-code format)))
    (when (and (integerp width) (plusp width)
               (integerp height) (plusp height))
      (sb-thread:with-recursive-lock (*egl-ffi-lock*)
        (let ((ctx (%ensure-egl-ctx)))
          (when ctx
            (let ((tex (if (and *addr-egl-create-texture-ex* (not (eq format :rgba8)))
                           (%foreign-call *addr-egl-create-texture-ex* (sb-alien:unsigned 32)
                                          (sb-sys:system-area-pointer ctx)
                                          ((sb-alien:unsigned 32) width)
                                          ((sb-alien:unsigned 32) height)
                                          ((sb-alien:unsigned 32) fcode)
                                          ((sb-alien:unsigned 32) fmtcode))
                           (when *addr-egl-create-texture*
                             (%foreign-call *addr-egl-create-texture* (sb-alien:unsigned 32)
                                            (sb-sys:system-area-pointer ctx)
                                            ((sb-alien:unsigned 32) width)
                                            ((sb-alien:unsigned 32) height)
                                            ((sb-alien:unsigned 32) fcode))))))
              (when (and tex (plusp tex)) tex))))))))

(defun egl-update-f32 (tex-id floats width height &key (format :rgba32f))
  "Update existing floating-point texture TEX-ID in place (via glTexSubImage2D)
from a SINGLE-FLOAT vector FLOATS matching FORMAT (:RGBA32F, :RGBA16F, :R32F, :RG16F).
Returns T on success or NIL on failure."
  (let* ((fmtcode (%tex-format-code format))
         (chans (ecase format (:r32f 1) (:rg16f 2) ((:rgba16f :rgba32f) 4))))
    (when (and (integerp tex-id) (plusp tex-id)
               (vectorp floats)
               (integerp width) (plusp width)
               (integerp height) (plusp height)
               (>= (length floats) (* width height chans)))
      (let ((buf (if (typep floats '(simple-array single-float (*)))
                     floats
                     (coerce floats '(simple-array single-float (*))))))
        (sb-thread:with-recursive-lock (*egl-ffi-lock*)
          (let ((ctx (%ensure-egl-ctx)))
            (when (and ctx *addr-egl-update-f32*)
              (sb-sys:with-pinned-objects (buf)
                (zerop (%foreign-call *addr-egl-update-f32* sb-alien:int
                                      (sb-sys:system-area-pointer ctx)
                                      ((sb-alien:unsigned 32) tex-id)
                                      ((sb-alien:unsigned 32) width)
                                      ((sb-alien:unsigned 32) height)
                                      ((sb-alien:unsigned 32) fmtcode)
                                      (sb-sys:system-area-pointer (sb-sys:vector-sap buf))))))))))))

(defun egl-update-rgba-sap (tex-id sap width height stride)
  "Update existing texture TEX-ID in place (via glTexSubImage2D, zero allocation)
from an RGBA8888 pixel buffer at C pointer SAP (WIDTH x HEIGHT, byte STRIDE).
Returns T on success or NIL on failure."
  (when (and (integerp tex-id) (plusp tex-id)
             (sb-sys:system-area-pointer-p sap)
             (not (sb-sys:sap= sap (sb-sys:int-sap 0)))
             (integerp width) (plusp width)
             (integerp height) (plusp height)
             (integerp stride) (>= stride (* width 4)))
    (sb-thread:with-recursive-lock (*egl-ffi-lock*)
      (let ((ctx (%ensure-egl-ctx)))
        (when (and ctx *addr-egl-update-rgba*)
          (zerop (%foreign-call *addr-egl-update-rgba* sb-alien:int
                                (sb-sys:system-area-pointer ctx)
                                ((sb-alien:unsigned 32) tex-id)
                                ((sb-alien:unsigned 32) width)
                                ((sb-alien:unsigned 32) height)
                                (sb-sys:system-area-pointer sap)
                                ((sb-alien:unsigned 32) stride))))))))

(defun egl-update-bgra-sap (tex-id sap width height stride)
  "Update existing texture TEX-ID in place (via glTexSubImage2D, reusing the C
swizzle buffer with zero malloc) from a BGRA8888 pixel buffer at SAP.
Returns T on success or NIL on failure."
  (when (and (integerp tex-id) (plusp tex-id)
             (sb-sys:system-area-pointer-p sap)
             (not (sb-sys:sap= sap (sb-sys:int-sap 0)))
             (integerp width) (plusp width)
             (integerp height) (plusp height)
             (integerp stride) (>= stride (* width 4)))
    (sb-thread:with-recursive-lock (*egl-ffi-lock*)
      (let ((ctx (%ensure-egl-ctx)))
        (when (and ctx *addr-egl-update-bgra*)
          (zerop (%foreign-call *addr-egl-update-bgra* sb-alien:int
                                (sb-sys:system-area-pointer ctx)
                                ((sb-alien:unsigned 32) tex-id)
                                ((sb-alien:unsigned 32) width)
                                ((sb-alien:unsigned 32) height)
                                (sb-sys:system-area-pointer sap)
                                ((sb-alien:unsigned 32) stride))))))))

(defun egl-update-octets (tex-id octets width height &key (format :rgba))
  "Update existing texture TEX-ID in place from a byte vector OCTETS of
WIDTH x HEIGHT x 4 bytes. FORMAT may be :RGBA (default) or :BGRA-PREMUL.
Returns T on success or NIL on failure."
  (let ((is-bgra (ecase format
                   (:rgba nil)
                   ((:bgra-premul :bgra) t))))
    (when (and (integerp tex-id) (plusp tex-id)
               (vectorp octets)
               (integerp width) (plusp width)
               (integerp height) (plusp height)
               (>= (length octets) (* width height 4)))
      (let ((buf (if (typep octets '(simple-array (unsigned-byte 8) (*)))
                     octets
                     (coerce octets '(simple-array (unsigned-byte 8) (*))))))
        (sb-sys:with-pinned-objects (buf)
          (if is-bgra
              (egl-update-bgra-sap tex-id (sb-sys:vector-sap buf) width height (* width 4))
              (egl-update-rgba-sap tex-id (sb-sys:vector-sap buf) width height (* width 4))))))))

(defun egl-set-texture-filter (tex-id filter)
  "Set the GL_TEXTURE_MIN_FILTER and GL_TEXTURE_MAG_FILTER of TEX-ID to FILTER
\(:NEAREST or :LINEAR)."
  (let ((fcode (%filter-code filter)))
    (when (and (integerp tex-id) (plusp tex-id))
      (sb-thread:with-recursive-lock (*egl-ffi-lock*)
        (let ((ctx (%ensure-egl-ctx)))
          (when (and ctx *addr-egl-set-filter*)
            (%foreign-call *addr-egl-set-filter* sb-alien:void
                           (sb-sys:system-area-pointer ctx)
                           ((sb-alien:unsigned 32) tex-id)
                           ((sb-alien:unsigned 32) fcode)))))))
  (values))

(defun egl-upload-rgba-sap (sap width height stride)
  "Upload an RGBA8888 pixel buffer at C pointer SAP (WIDTH x HEIGHT pixels,
row byte STRIDE) as a GL_TEXTURE_2D in the standalone EGL context.
Returns a positive texture ID suitable for :SAMPLER2D uniforms, or NIL on failure."
  (when (and (sb-sys:system-area-pointer-p sap)
             (not (sb-sys:sap= sap (sb-sys:int-sap 0)))
             (integerp width) (plusp width)
             (integerp height) (plusp height)
             (integerp stride) (>= stride (* width 4)))
    (sb-thread:with-recursive-lock (*egl-ffi-lock*)
      (let ((ctx (%ensure-egl-ctx)))
        (when (and ctx *addr-egl-upload-rgba*)
          (let ((tex (%foreign-call *addr-egl-upload-rgba* (sb-alien:unsigned 32)
                                    (sb-sys:system-area-pointer ctx)
                                    ((sb-alien:unsigned 32) width)
                                    ((sb-alien:unsigned 32) height)
                                    (sb-sys:system-area-pointer sap)
                                    ((sb-alien:unsigned 32) stride))))
            (when (plusp tex) tex)))))))

(defun egl-upload-bgra-sap (sap width height stride)
  "Upload a BGRA8888 pixel buffer at C pointer SAP (WIDTH x HEIGHT pixels,
row byte STRIDE) as a GL_TEXTURE_2D in the standalone EGL context.
Returns a positive texture ID suitable for :SAMPLER2D uniforms, or NIL on failure."
  (when (and (sb-sys:system-area-pointer-p sap)
             (not (sb-sys:sap= sap (sb-sys:int-sap 0)))
             (integerp width) (plusp width)
             (integerp height) (plusp height)
             (integerp stride) (>= stride (* width 4)))
    (sb-thread:with-recursive-lock (*egl-ffi-lock*)
      (let ((ctx (%ensure-egl-ctx)))
        (when (and ctx *addr-egl-upload-bgra*)
          (let ((tex (%foreign-call *addr-egl-upload-bgra* (sb-alien:unsigned 32)
                                    (sb-sys:system-area-pointer ctx)
                                    ((sb-alien:unsigned 32) width)
                                    ((sb-alien:unsigned 32) height)
                                    (sb-sys:system-area-pointer sap)
                                    ((sb-alien:unsigned 32) stride))))
            (when (plusp tex) tex)))))))

(defun egl-upload-octets (octets width height &key (format :rgba) (filter :linear))
  "Upload a byte vector OCTETS of WIDTH x HEIGHT x 4 bytes as a GL_TEXTURE_2D
in the standalone EGL context. FORMAT may be :RGBA (default) or :BGRA-PREMUL.
FILTER may be :LINEAR (default) or :NEAREST.
Returns a positive texture ID suitable for :SAMPLER2D uniforms, or NIL on failure."
  (let ((is-bgra (ecase format
                   (:rgba nil)
                   ((:bgra-premul :bgra) t))))
    (%filter-code filter)
    (when (and (vectorp octets)
               (integerp width) (plusp width)
               (integerp height) (plusp height)
               (>= (length octets) (* width height 4)))
      (let ((buf (if (typep octets '(simple-array (unsigned-byte 8) (*)))
                     octets
                     (coerce octets '(simple-array (unsigned-byte 8) (*))))))
        (let ((tex (sb-sys:with-pinned-objects (buf)
                     (if is-bgra
                         (egl-upload-bgra-sap (sb-sys:vector-sap buf) width height (* width 4))
                         (egl-upload-rgba-sap (sb-sys:vector-sap buf) width height (* width 4))))))
          (when (and tex (eq filter :nearest))
            (egl-set-texture-filter tex :nearest))
          tex)))))

(defun egl-destroy-texture (tex-id)
  "Delete a GL texture TEX-ID previously returned by EGL-CREATE-TEXTURE,
EGL-UPLOAD-*-SAP, or EGL-UPLOAD-OCTETS."
  (when (and (integerp tex-id) (plusp tex-id))
    (sb-thread:with-recursive-lock (*egl-ffi-lock*)
      (when (and *egl-ctx* *addr-egl-texture-destroy*)
        (%foreign-call *addr-egl-texture-destroy* sb-alien:void
                       (sb-sys:system-area-pointer *egl-ctx*)
                       ((sb-alien:unsigned 32) tex-id)))))
  (values))

;;; ---------------------------------------------------------------------------
;;; Explicit Offscreen FBO Targets (Multi-Pass & Ping-Pong Feedback)
;;; ---------------------------------------------------------------------------

(defun egl-target-create (width height &key (filter :linear) (format :rgba8) (mipmaps nil) (attachments 1))
  "Allocate an offscreen FBO render target of WIDTH x HEIGHT pixels with color
attachment texture(s) filtered by FILTER (:LINEAR or :NEAREST), pixel FORMAT
\(:RGBA8 default, :RGBA16F, :RGBA32F, :R32F, or :RG16F), optional MIPMAPS, and
1..4 MRT ATTACHMENTS, zero-cleared. Returns a positive TARGET-ID or NIL."
  (let ((fcode (%filter-code filter))
        (fmtcode (%tex-format-code format))
        (mip-i (if mipmaps 1 0))
        (n-att (truncate attachments)))
    (when (and (integerp width) (plusp width)
               (integerp height) (plusp height)
               (<= 1 n-att 4))
      (sb-thread:with-recursive-lock (*egl-ffi-lock*)
        (let ((ctx (%ensure-egl-ctx)))
          (when ctx
            (let ((tid (if (and *addr-egl-target-create-ex*
                                (or (not (eq format :rgba8)) mipmaps (> n-att 1)))
                           (%foreign-call *addr-egl-target-create-ex* (sb-alien:unsigned 32)
                                          (sb-sys:system-area-pointer ctx)
                                          ((sb-alien:unsigned 32) width)
                                          ((sb-alien:unsigned 32) height)
                                          ((sb-alien:unsigned 32) fcode)
                                          ((sb-alien:unsigned 32) fmtcode)
                                          ((sb-alien:unsigned 32) mip-i)
                                          ((sb-alien:unsigned 32) n-att))
                           (when *addr-egl-target-create*
                             (%foreign-call *addr-egl-target-create* (sb-alien:unsigned 32)
                                            (sb-sys:system-area-pointer ctx)
                                            ((sb-alien:unsigned 32) width)
                                            ((sb-alien:unsigned 32) height)
                                            ((sb-alien:unsigned 32) fcode))))))
              (when (and tid (plusp tid))
                (setf (gethash tid *egl-target-sizes*) (cons width height))
                tid))))))))

(defun egl-target-destroy (target-id)
  "Destroy an offscreen FBO render target TARGET-ID and its backing texture."
  (when (and (integerp target-id) (plusp target-id))
    (sb-thread:with-recursive-lock (*egl-ffi-lock*)
      (remhash target-id *egl-target-sizes*)
      (when (and *egl-ctx* *addr-egl-target-destroy*)
        (%foreign-call *addr-egl-target-destroy* sb-alien:void
                       (sb-sys:system-area-pointer *egl-ctx*)
                       ((sb-alien:unsigned 32) target-id)))))
  (values))

(defun egl-target-texture (target-id &key (attachment 0))
  "Return the GL texture ID backing offscreen FBO target TARGET-ID (color
ATTACHMENT 0..3, default 0) so it can be bound as a :SAMPLER2D uniform."
  (when (and (integerp target-id) (plusp target-id)
             (integerp attachment) (<= 0 attachment 3))
    (sb-thread:with-recursive-lock (*egl-ffi-lock*)
      (let ((ctx (%ensure-egl-ctx)))
        (when ctx
          (let ((tex (if (and *addr-egl-target-texture-at* (plusp attachment))
                         (%foreign-call *addr-egl-target-texture-at* (sb-alien:unsigned 32)
                                        (sb-sys:system-area-pointer ctx)
                                        ((sb-alien:unsigned 32) target-id)
                                        ((sb-alien:unsigned 32) attachment))
                         (when *addr-egl-target-texture*
                           (%foreign-call *addr-egl-target-texture* (sb-alien:unsigned 32)
                                          (sb-sys:system-area-pointer ctx)
                                          ((sb-alien:unsigned 32) target-id))))))
            (when (and tex (plusp tex)) tex)))))))

(defun egl-target-generate-mipmaps (target-id)
  "Generate the hardware mipmap pyramid for offscreen FBO target TARGET-ID
\(created with :MIPMAPS T). Returns T on success or NIL on failure."
  (when (and (integerp target-id) (plusp target-id))
    (sb-thread:with-recursive-lock (*egl-ffi-lock*)
      (let ((ctx (%ensure-egl-ctx)))
        (when (and ctx *addr-egl-target-gen-mips*)
          (zerop (%foreign-call *addr-egl-target-gen-mips* sb-alien:int
                                (sb-sys:system-area-pointer ctx)
                                ((sb-alien:unsigned 32) target-id))))))))

(defun egl-target-export-dmabuf (target-id &key (attachment 0))
  "Export offscreen FBO target TARGET-ID (color ATTACHMENT 0..3) as a zero-copy
Linux DMA-BUF via EGL_MESA_image_dma_buf_export.
Returns (VALUES FD FOURCC STRIDE OFFSET MODIFIER WIDTH HEIGHT) on success,
where the caller owns FD and must close it when finished, or NIL on failure."
  (when (and (integerp target-id) (plusp target-id)
             (integerp attachment) (<= 0 attachment 3))
    (sb-thread:with-recursive-lock (*egl-ffi-lock*)
      (let ((ctx (%ensure-egl-ctx)))
        (when (and ctx *addr-egl-target-export-dmabuf*)
          (let ((info-buf (make-array +dmabuf-struct-size+ :element-type '(unsigned-byte 8)
                                                           :initial-element 0)))
            (sb-sys:with-pinned-objects (info-buf)
              (let ((sap (sb-sys:vector-sap info-buf)))
                (when (zerop (%foreign-call *addr-egl-target-export-dmabuf* sb-alien:int
                                            (sb-sys:system-area-pointer ctx)
                                            ((sb-alien:unsigned 32) target-id)
                                            ((sb-alien:unsigned 32) attachment)
                                            (sb-sys:system-area-pointer sap)))
                  (values (sb-sys:signed-sap-ref-32 sap 0)
                          (sb-sys:signed-sap-ref-32 sap 4)
                          (sb-sys:signed-sap-ref-32 sap 8)
                          (sb-sys:signed-sap-ref-32 sap 12)
                          (sb-sys:sap-ref-64 sap 16)
                          (sb-sys:sap-ref-32 sap 24)
                          (sb-sys:sap-ref-32 sap 28)))))))))))

(defun egl-render-to-target (prog-id target-id time-sec scale &key uniforms)
  "Execute compiled GL program PROG-ID into offscreen FBO target TARGET-ID
without reading pixels back to CPU. Returns T on success or NIL on failure."
  (when (and (integerp prog-id) (plusp prog-id)
             (integerp target-id) (plusp target-id))
    (sb-thread:with-recursive-lock (*egl-ffi-lock*)
      (let ((ctx (%ensure-egl-ctx)))
        (when (and ctx *addr-egl-render-target*)
          (multiple-value-bind (u-sap u-count) (%pack-uniforms uniforms)
            (zerop (%foreign-call *addr-egl-render-target* sb-alien:int
                                  (sb-sys:system-area-pointer ctx)
                                  ((sb-alien:unsigned 32) prog-id)
                                  ((sb-alien:unsigned 32) target-id)
                                  (sb-alien:single-float (float (or time-sec 0.0f0) 1.0f0))
                                  (sb-alien:single-float (float (or scale 1.0f0) 1.0f0))
                                  (sb-sys:system-area-pointer u-sap)
                                  ((sb-alien:unsigned 32) u-count)))))))))

(defun egl-readback-target-sap (target-id sap stride &key (format :bgra-premul))
  "Read pixels back from offscreen FBO target TARGET-ID into C buffer SAP
with row byte STRIDE. FORMAT may be :BGRA-PREMUL (default) or :RGBA.
Returns T on success or NIL on failure."
  (let ((is-bgra (ecase format
                   ((:bgra-premul :bgra) t)
                   (:rgba nil))))
    (when (and (integerp target-id) (plusp target-id)
               (sb-sys:system-area-pointer-p sap)
               (not (sb-sys:sap= sap (sb-sys:int-sap 0)))
               (integerp stride) (plusp stride))
      (sb-thread:with-recursive-lock (*egl-ffi-lock*)
        (let ((ctx (%ensure-egl-ctx))
              (fn-addr (if is-bgra *addr-egl-readback-bgra* *addr-egl-readback-rgba*)))
          (when (and ctx fn-addr)
            (zerop (%foreign-call fn-addr sb-alien:int
                                  (sb-sys:system-area-pointer ctx)
                                  ((sb-alien:unsigned 32) target-id)
                                  (sb-sys:system-area-pointer sap)
                                  ((sb-alien:unsigned 32) stride)))))))))

(defun egl-readback-target-async-sap (target-id sap stride &key (format :bgra-premul))
  "Read pixels back from offscreen FBO target TARGET-ID using a double-buffered
GLES 3.0 Pixel Buffer Object (PBO) ring so the GPU packs frame N asynchronously
while CPU copies completed frame N-1. Falls back to synchronous read on frame 0
or GLES 2.0. FORMAT may be :BGRA-PREMUL (default) or :RGBA. Returns T or NIL."
  (let ((is-bgra (ecase format
                   ((:bgra-premul :bgra) t)
                   (:rgba nil))))
    (when (and (integerp target-id) (plusp target-id)
               (sb-sys:system-area-pointer-p sap)
               (not (sb-sys:sap= sap (sb-sys:int-sap 0)))
               (integerp stride) (plusp stride))
      (sb-thread:with-recursive-lock (*egl-ffi-lock*)
        (let ((ctx (%ensure-egl-ctx))
              (fn-addr (if is-bgra
                           (or *addr-egl-readback-async-bgra* *addr-egl-readback-bgra*)
                           (or *addr-egl-readback-async-rgba* *addr-egl-readback-rgba*))))
          (when (and ctx fn-addr)
            (zerop (%foreign-call fn-addr sb-alien:int
                                  (sb-sys:system-area-pointer ctx)
                                  ((sb-alien:unsigned 32) target-id)
                                  (sb-sys:system-area-pointer sap)
                                  ((sb-alien:unsigned 32) stride)))))))))

(defun egl-readback-target-f32 (target-id width height &key (attachment 0))
  "Read RGBA32F floating-point pixels back from offscreen FBO target TARGET-ID
\(color ATTACHMENT 0..3, WIDTH x HEIGHT) into a freshly allocated
\(SIMPLE-ARRAY SINGLE-FLOAT (*)) of WIDTH * HEIGHT * 4 floats. Returns the vector or NIL."
  (when (and (integerp target-id) (plusp target-id)
             (integerp attachment) (<= 0 attachment 3))
    (sb-thread:with-recursive-lock (*egl-ffi-lock*)
      (let ((size (gethash target-id *egl-target-sizes*))
            (ctx (%ensure-egl-ctx)))
        (when (and ctx *addr-egl-readback-f32* size
                   (eql width (car size)) (eql height (cdr size)))
          (let* ((n-floats (* width height 4))
                 (buf (make-array n-floats :element-type 'single-float :initial-element 0.0f0)))
            (sb-sys:with-pinned-objects (buf)
              (when (zerop (%foreign-call *addr-egl-readback-f32* sb-alien:int
                                          (sb-sys:system-area-pointer ctx)
                                          ((sb-alien:unsigned 32) target-id)
                                          ((sb-alien:unsigned 32) attachment)
                                          (sb-sys:system-area-pointer (sb-sys:vector-sap buf))
                                          ((sb-alien:unsigned 32) n-floats)))
                buf))))))))

(defun egl-readback-target-octets (target-id width height &key (format :rgba))
  "Read pixels back from offscreen FBO target TARGET-ID (of WIDTH x HEIGHT) into
a freshly allocated (SIMPLE-ARRAY (UNSIGNED-BYTE 8) (*)) of WIDTH * HEIGHT * 4 bytes.
FORMAT may be :RGBA (default) or :BGRA-PREMUL. Returns NIL on failure, including
an unknown target or dimensions that differ from those passed to EGL-TARGET-CREATE."
  (ecase format (:rgba t) (:bgra-premul t) (:bgra t))
  ;; The shim writes all rows of the target. Check before allocating, and
  ;; exclude destruction or reuse of the ID until the readback finishes.
  (sb-thread:with-recursive-lock (*egl-ffi-lock*)
    (let ((size (gethash target-id *egl-target-sizes*)))
      (when (and size (eql width (car size)) (eql height (cdr size)))
        (let ((buf (make-array (* width height 4) :element-type '(unsigned-byte 8) :initial-element 0)))
          (sb-sys:with-pinned-objects (buf)
            (when (egl-readback-target-sap target-id (sb-sys:vector-sap buf) (* width 4) :format format)
              buf)))))))

;;; ---------------------------------------------------------------------------
;;; Single-Pass Convenience Rendering
;;; ---------------------------------------------------------------------------

(defun egl-render-to-sap (prog-id sap width height stride time-sec scale
                          &key uniforms (format :bgra-premul))
  "Render compiled GL program PROG-ID into a C pixel buffer at SAP (WIDTH x HEIGHT
pixels, row byte STRIDE) using the standalone surfaceless EGL/GLES shim.
Passes TIME-SEC, SCALE, and optional UNIFORMS (list or vector of (NAME KIND VALUE)).
FORMAT may be :BGRA-PREMUL (default) or :RGBA. Returns T on success or NIL on failure."
  (let ((is-bgra (ecase format
                   ((:bgra-premul :bgra) t)
                   (:rgba nil))))
    (when (and (integerp prog-id) (plusp prog-id)
               (sb-sys:system-area-pointer-p sap)
               (not (sb-sys:sap= sap (sb-sys:int-sap 0)))
               (integerp width) (plusp width)
               (integerp height) (plusp height)
               (integerp stride) (>= stride (* width 4)))
      (sb-thread:with-recursive-lock (*egl-ffi-lock*)
        (let ((ctx (%ensure-egl-ctx))
              (fn-addr (if is-bgra *addr-egl-render-bgra* *addr-egl-render-rgba*)))
          (when (and ctx fn-addr)
            (multiple-value-bind (u-sap u-count) (%pack-uniforms uniforms)
              (zerop (%foreign-call fn-addr sb-alien:int
                                    (sb-sys:system-area-pointer ctx)
                                    ((sb-alien:unsigned 32) prog-id)
                                    ((sb-alien:unsigned 32) width)
                                    ((sb-alien:unsigned 32) height)
                                    (sb-alien:single-float (float (or time-sec 0.0f0) 1.0f0))
                                    (sb-alien:single-float (float (or scale 1.0f0) 1.0f0))
                                    (sb-sys:system-area-pointer u-sap)
                                    ((sb-alien:unsigned 32) u-count)
                                    (sb-sys:system-area-pointer sap)
                                    ((sb-alien:unsigned 32) stride))))))))))

(defun egl-render-to-octets (prog-id width height
                             &key (time 0.0f0) (scale 1.0f0) uniforms (format :rgba))
  "Render compiled GL program PROG-ID into a freshly allocated
\(SIMPLE-ARRAY (UNSIGNED-BYTE 8) (*)) of WIDTH * HEIGHT * 4 bytes using the
standalone EGL/GLES shim. FORMAT may be :RGBA (default) or :BGRA-PREMUL.
Returns the byte vector on success, or NIL on failure."
  (ecase format (:rgba t) (:bgra-premul t) (:bgra t))
  (when (and (integerp width) (plusp width)
             (integerp height) (plusp height))
    (let ((buf (make-array (* width height 4) :element-type '(unsigned-byte 8) :initial-element 0)))
      (sb-sys:with-pinned-objects (buf)
        (when (egl-render-to-sap prog-id (sb-sys:vector-sap buf)
                                 width height (* width 4)
                                 time scale
                                 :uniforms uniforms
                                 :format format)
          buf)))))

(defun %entry-triple-p (entry)
  (and (consp entry)
       (consp (cdr entry))
       (consp (cddr entry))
       (null (cdddr entry))
       (keywordp (second entry))
       (member (second entry) '(:float :int :bool :vec2 :vec3 :vec4
                                :ivec2 :ivec3 :ivec4 :uint :uvec2 :uvec3 :uvec4
                                :sampler2d :tex))))

(defun %build-shader-uniforms (prog overrides)
  "Merge PROG's declared SHADER-UNIFORM-SPECS defaults with OVERRIDES (an alist
of (NAME . VALUE) pairs and/or (NAME KIND VALUE) tuples) into normalized EGL uniforms."
  (let ((override-list (cond
                         ((null overrides) nil)
                         ((listp overrides) overrides)
                         ((vectorp overrides) (coerce overrides 'list))
                         (t nil)))
        (result nil)
        (handled (make-hash-table :test #'equal)))
    ;; Seed every declared uniform from SHADER-UNIFORM-SPECS, overriding where supplied
    (dolist (spec (glisp:shader-uniform-specs prog))
      (let* ((u-key  (glisp:shader-uniform-name spec))
             (u-glsl (glisp:shader-uniform-glsl-name spec))
             (u-ty   (glisp:shader-uniform-type spec))
             (u-val  (glisp:shader-uniform-default spec)))
        (when (member u-ty '(:float :int :uint :bool :vec2 :vec3 :vec4
                             :ivec2 :ivec3 :ivec4 :uvec2 :uvec3 :uvec4 :sampler2d))
          (dolist (ov override-list)
            (when (and (consp ov)
                       (or (and (symbolp (car ov))
                                (string-equal (symbol-name (car ov)) (symbol-name u-key)))
                           (and (stringp (car ov))
                                (string-equal (car ov) u-glsl))))
              (setf u-val (if (%entry-triple-p ov) (third ov) (cdr ov)))
              (return)))
          (unless (and (eq u-ty :sampler2d) (null u-val))
            (setf (gethash u-glsl handled) t)
            (push (list u-glsl u-ty u-val) result)))))
    ;; Forward explicit extra (NAME KIND VALUE) entries and optional :U-MOUSE alist entry
    (dolist (ov override-list)
      (cond
        ((%entry-triple-p ov)
         (let ((gname (%normalize-uniform-name (first ov))))
           (unless (gethash gname handled)
             (setf (gethash gname handled) t)
             (push (list gname (second ov) (third ov)) result))))
        ((and (consp ov)
              (or (and (symbolp (car ov)) (string-equal (symbol-name (car ov)) "U-MOUSE"))
                  (and (stringp (car ov)) (string-equal (car ov) "u_mouse")))
              (not (gethash "u_mouse" handled)))
         (setf (gethash "u_mouse" handled) t)
         (push (list "u_mouse" :vec4 (cdr ov)) result))))
    (nreverse result)))

(defun egl-render-shader-to-octets (shader width height
                                    &key (time 0.0f0) (scale 1.0f0) uniforms (format :rgba)
                                      (version :auto) (precision :highp))
  "Compile and render a glisp SHADER-PROGRAM (or registered keyword shader name)
into a freshly allocated (SIMPLE-ARRAY (UNSIGNED-BYTE 8) (*)) of WIDTH * HEIGHT * 4
bytes via the standalone EGL/GLES shim. VERSION may be :AUTO (uses :ES300 when
supported else :ES100), :ES300, or :ES100.
Returns (VALUES OCTETS NIL) on success or (VALUES NIL ERROR-STRING) on failure."
  (let ((prog (glisp:find-shader shader)))
    (unless prog
      (return-from egl-render-shader-to-octets
        (values nil (format nil "Unknown shader ~S" shader))))
    (let* ((eff-ver (if (eq version :auto)
                        (if (egl-gles3-p) :es300 :es100)
                        version))
           (glsl (glisp:shader-glsl-for prog :version eff-ver :precision precision :premultiply t)))
      (multiple-value-bind (prog-id err) (egl-compile glsl)
        (if (null prog-id)
            (values nil err)
            (unwind-protect
                 (let* ((merged (%build-shader-uniforms prog uniforms))
                        (octets (egl-render-to-octets prog-id width height
                                                      :time time
                                                      :scale scale
                                                      :uniforms merged
                                                      :format format)))
                   (if octets
                       (values octets nil)
                       (values nil "EGL shader render failed")))
              (egl-destroy-program prog-id)))))))

(defun egl-shutdown ()
  "Destroy the standalone surfaceless EGL/GLES context and release its GPU
resources. Safe to call repeatedly; subsequent EGL-* calls lazily re-create a
fresh context."
  (sb-thread:with-recursive-lock (*egl-ffi-lock*)
    (when (and *egl-ctx* *addr-egl-destroy*)
      (%foreign-call *addr-egl-destroy* sb-alien:void
                     (sb-sys:system-area-pointer *egl-ctx*))
      (setf *egl-ctx* nil))
    (clrhash *egl-target-sizes*))
  t)
