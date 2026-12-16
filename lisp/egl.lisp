;;;; Standalone surfaceless EGL/GLES3 offscreen GPU execution runtime for glisp.
;;;;
;;;; Lazy-loads build/libglisp_egl.so (or the path in the GLISP_EGL_LIB
;;;; environment variable) and exposes a thread-safe, zero-dependency SBCL FFI
;;;; for compiling GLSL ES 3.00 fragment shaders, uploading 2D textures, and
;;;; rendering directly to C buffers (SAP) or Common Lisp octet vectors.

(defpackage #:glisp.egl
  (:use #:cl)
  (:export
   #:egl-available-p
   #:egl-renderer-info
   #:egl-compile
   #:egl-destroy-program
   #:egl-upload-rgba-sap
   #:egl-upload-bgra-sap
   #:egl-upload-octets
   #:egl-destroy-texture
   #:egl-render-to-sap
   #:egl-render-to-octets
   #:egl-render-shader-to-octets
   #:egl-shutdown
   #:normalize-uniform))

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

  (defconstant +uniform-struct-size+ 32)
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
    (:vec2             +glisp-uniform-vec2+)
    (:vec3             +glisp-uniform-vec3+)
    (:vec4             +glisp-uniform-vec4+)
    ((:sampler2d :tex) +glisp-uniform-tex+)))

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
  "Construct or normalize shader uniform specifications for EGL-RENDER-TO-SAP
and EGL-RENDER-TO-OCTETS.

With three arguments (NAME KIND VALUE), validates KIND (one of :FLOAT, :INT,
:VEC2, :VEC3, :VEC4, :SAMPLER2D, or :TEX) and returns a normalized entry
\(GLSL-NAME KIND VALUE). Lisp symbols such as :U-BASE are converted to GLSL
identifiers (\"u_base\"); strings are preserved verbatim.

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

(declaim (inline %seq-float))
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

(defvar *addr-egl-create* nil)
(defvar *addr-egl-destroy* nil)
(defvar *addr-egl-info* nil)
(defvar *addr-egl-compile* nil)
(defvar *addr-egl-program-destroy* nil)
(defvar *addr-egl-upload-bgra* nil)
(defvar *addr-egl-upload-rgba* nil)
(defvar *addr-egl-texture-destroy* nil)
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
                  (a-cmp  (%lookup-foreign-sym "glisp_egl_compile"))
                  (a-pde  (%lookup-foreign-sym "glisp_egl_program_destroy"))
                  (a-ubgr (%lookup-foreign-sym "glisp_egl_upload_texture_bgra"))
                  (a-urgb (%lookup-foreign-sym "glisp_egl_upload_texture_rgba"))
                  (a-tde  (%lookup-foreign-sym "glisp_egl_texture_destroy"))
                  (a-rbgr (%lookup-foreign-sym "glisp_egl_render_bgra"))
                  (a-rrgb (%lookup-foreign-sym "glisp_egl_render_rgba")))
              (unless (and a-cre a-des a-inf a-cmp a-pde a-ubgr a-urgb a-tde a-rbgr a-rrgb)
                (error "Missing glisp_egl_* symbols in ~A" truename))
              (setf *addr-egl-create* a-cre
                    *addr-egl-destroy* a-des
                    *addr-egl-info* a-inf
                    *addr-egl-compile* a-cmp
                    *addr-egl-program-destroy* a-pde
                    *addr-egl-upload-bgra* a-ubgr
                    *addr-egl-upload-rgba* a-urgb
                    *addr-egl-texture-destroy* a-tde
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
;;; Public EGL/GLES3 Runtime API
;;; ---------------------------------------------------------------------------

(defun egl-available-p ()
  "Return T if the standalone surfaceless EGL/GLES3 shim (build/libglisp_egl.so)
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

(defun egl-compile (frag-glsl)
  "Compile fragment shader source FRAG-GLSL using the standalone surfaceless
EGL/GLES3 shim. Returns (VALUES PROG-ID NIL) on success, or (VALUES NIL ERROR-STRING)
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

(defun egl-upload-octets (octets width height &key (format :rgba))
  "Upload a byte vector OCTETS of WIDTH x HEIGHT x 4 bytes as a GL_TEXTURE_2D
in the standalone EGL context. FORMAT may be :RGBA (default) or :BGRA-PREMUL.
Returns a positive texture ID suitable for :SAMPLER2D uniforms, or NIL on failure."
  (let ((is-bgra (ecase format
                   (:rgba nil)
                   ((:bgra-premul :bgra) t))))
    (when (and (vectorp octets)
               (integerp width) (plusp width)
               (integerp height) (plusp height)
               (>= (length octets) (* width height 4)))
      (let ((buf (if (typep octets '(simple-array (unsigned-byte 8) (*)))
                     octets
                     (coerce octets '(simple-array (unsigned-byte 8) (*))))))
        (sb-sys:with-pinned-objects (buf)
          (if is-bgra
              (egl-upload-bgra-sap (sb-sys:vector-sap buf) width height (* width 4))
              (egl-upload-rgba-sap (sb-sys:vector-sap buf) width height (* width 4))))))))

(defun egl-destroy-texture (tex-id)
  "Delete a GL texture TEX-ID previously returned by EGL-UPLOAD-*-SAP or EGL-UPLOAD-OCTETS."
  (when (and (integerp tex-id) (plusp tex-id))
    (sb-thread:with-recursive-lock (*egl-ffi-lock*)
      (when (and *egl-ctx* *addr-egl-texture-destroy*)
        (%foreign-call *addr-egl-texture-destroy* sb-alien:void
                       (sb-sys:system-area-pointer *egl-ctx*)
                       ((sb-alien:unsigned 32) tex-id)))))
  (values))

(defun egl-render-to-sap (prog-id sap width height stride time-sec scale
                          &key uniforms (format :bgra-premul))
  "Render compiled GL program PROG-ID into a C pixel buffer at SAP (WIDTH x HEIGHT
pixels, row byte STRIDE) using the standalone surfaceless EGL/GLES3 shim.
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
standalone EGL/GLES3 shim. FORMAT may be :RGBA (default) or :BGRA-PREMUL.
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
       (member (second entry) '(:float :int :vec2 :vec3 :vec4 :sampler2d :tex))))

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
        (when (member u-ty '(:float :int :vec2 :vec3 :vec4 :sampler2d))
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
                                    &key (time 0.0f0) (scale 1.0f0) uniforms (format :rgba))
  "Compile and render a glisp SHADER-PROGRAM (or registered keyword shader name)
into a freshly allocated (SIMPLE-ARRAY (UNSIGNED-BYTE 8) (*)) of WIDTH * HEIGHT * 4
bytes via the standalone EGL/GLES3 shim. Automatically seeds all declared shader
uniforms from SHADER-UNIFORM-SPECS defaults, overlaid with UNIFORMS (which may be
an alist of (NAME . VALUE) pairs such as from GLISP:MAKE-PALETTE-UNIFORMS or a
list of (NAME KIND VALUE) entries from NORMALIZE-UNIFORM).
Returns (VALUES OCTETS NIL) on success or (VALUES NIL ERROR-STRING) on failure."
  (let ((prog (glisp:find-shader shader)))
    (unless prog
      (return-from egl-render-shader-to-octets
        (values nil (format nil "Unknown shader ~S" shader))))
    (multiple-value-bind (prog-id err) (egl-compile (glisp:shader-glsl prog))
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
            (egl-destroy-program prog-id))))))

(defun egl-shutdown ()
  "Destroy the standalone surfaceless EGL/GLES3 context and release its GPU
resources. Safe to call repeatedly; subsequent EGL-* calls lazily re-create a
fresh context."
  (sb-thread:with-recursive-lock (*egl-ffi-lock*)
    (when (and *egl-ctx* *addr-egl-destroy*)
      (%foreign-call *addr-egl-destroy* sb-alien:void
                     (sb-sys:system-area-pointer *egl-ctx*))
      (setf *egl-ctx* nil)))
  t)
