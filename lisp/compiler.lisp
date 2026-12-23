;;;; glisp — Generix LIsp Shader Processor
;;;; Typed Common Lisp -> GLSL ES 3.00 fragment shader compiler,
;;;; pure-CL CPU fallback evaluator, uniform reflection, and Fault Guard registry.

(defpackage #:glisp
  (:nicknames #:glisp.compiler)
  (:use #:cl)
  (:export
   ;; Compile error condition & accessors
   #:shader-compile-error
   #:shader-error-form
   #:shader-error-message
   ;; Uniform specification struct & accessors
   #:shader-uniform-spec
   #:make-shader-uniform-spec
   #:shader-uniform-spec-p
   #:shader-uniform-name
   #:shader-uniform-glsl-name
   #:shader-uniform-type
   #:shader-uniform-default
   #:shader-uniform-min
   #:shader-uniform-max
   #:shader-uniform-step
   #:shader-uniform-doc
   ;; CPU sampler descriptor struct & accessors
   #:shader-sampler
   #:make-shader-sampler
   #:shader-sampler-p
   #:shader-sampler-width
   #:shader-sampler-height
   #:shader-sampler-fn
   #:shader-sampler-texel-fn
   ;; Shader program CLOS class & accessors
   #:shader-program
   #:shader-name
   #:shader-title
   #:shader-kind
   #:shader-doc
   #:shader-animated-p
   #:shader-source-form
   #:shader-source-string
   #:shader-uniform-specs
   #:shader-glsl
   #:shader-glsl-for
   #:shader-cpu-fn
   #:shader-revision
   #:shader-last-error
   #:shader-faulted-p
   ;; Registries
   #:*shaders*
   #:*shader-functions*
   #:*shader-macros*
   ;; Defining macros
   #:define-shader
   #:define-shader-fn
   #:define-shader-macro
   ;; Compilation, lookup, palette & CPU rendering helpers
   #:shader-glsl-identifier
   #:compile-shader-glsl
   #:compile-shader-from-string
   #:find-shader
   #:list-shaders
   #:remove-shader
   #:shaders-by-kind
   #:find-shader-fn
   #:list-shader-fns
   #:shader-uniform-default-alist
   #:make-palette-uniforms
   #:shader-eval-cpu
   #:render-to-sap
   #:render-to-octets
   ;; CPU SIMD & parallel rendering controls
   #:*cpu-render-threads*
   #:*cpu-parallel-pixel-threshold*
   #:*cpu-use-simd*
   #:shader-simd-p
   #:shutdown-cpu-workers
   ;; Vertex & compute stage specs, classes, registries & compilers
   #:shader-attribute-spec
   #:make-shader-attribute-spec
   #:shader-attribute-spec-p
   #:shader-attribute-name
   #:shader-attribute-glsl-name
   #:shader-attribute-type
   #:shader-attribute-location
   #:shader-attribute-divisor
   #:shader-varying-spec
   #:make-shader-varying-spec
   #:shader-varying-spec-p
   #:shader-varying-name
   #:shader-varying-glsl-name
   #:shader-varying-type
   #:shader-buffer-spec
   #:make-shader-buffer-spec
   #:shader-buffer-spec-p
   #:shader-buffer-name
   #:shader-buffer-glsl-name
   #:shader-buffer-element-type
   #:shader-buffer-binding
   #:shader-buffer-access
   #:vertex-shader-program
   #:vertex-shader-name
   #:vertex-shader-title
   #:vertex-shader-doc
   #:vertex-shader-attributes
   #:vertex-shader-varyings
   #:vertex-shader-uniform-specs
   #:vertex-shader-glsl
   #:*vertex-shaders*
   #:define-vertex-shader
   #:compile-vertex-glsl
   #:find-vertex-shader
   #:list-vertex-shaders
   #:remove-vertex-shader
   #:compute-shader-program
   #:compute-shader-name
   #:compute-shader-title
   #:compute-shader-doc
   #:compute-shader-local-size
   #:compute-shader-buffers
   #:compute-shader-uniform-specs
   #:compute-shader-glsl
   #:*compute-shaders*
   #:define-compute-shader
   #:compile-compute-glsl
   #:find-compute-shader
   #:list-compute-shaders
   #:remove-compute-shader))

(in-package #:glisp)

(declaim (special *cpu-use-simd*))
(declaim (ftype function %analyze-form %analyze-body %emit-glsl-stmt
                         %optimize-ir %differentiate-ir
                         %parse-varying-spec
                         %compile-shader-cpu-backends
                         %dispatch-cpu-sap-render))

;;; ---------------------------------------------------------------------------
;;; 1. Conditions & Structured Diagnostics
;;; ---------------------------------------------------------------------------

(define-condition shader-compile-error (error)
  ((form :initarg :form :initform nil :reader shader-error-form)
   (message :initarg :message :initform "Shader compilation error" :reader shader-error-message))
  (:documentation "Condition signaled when Common Lisp shader compilation fails due to syntax, type, swizzle, scope, or recursion errors.")
  (:report (lambda (c stream)
             (format stream "Shader compile error: ~A~@[ (in form ~S)~]"
                     (shader-error-message c)
                     (shader-error-form c)))))

(setf (documentation 'shader-error-form 'function)
      "Return the offending Lisp form associated with a SHADER-COMPILE-ERROR."
      (documentation 'shader-error-message 'function)
      "Return the human-readable diagnostic message of a SHADER-COMPILE-ERROR.")

(defun %compile-error (form fmt &rest args)
  (error 'shader-compile-error
         :form form
         :message (apply #'format nil fmt args)))

;;; ---------------------------------------------------------------------------
;;; 2. Uniform Specs, Function Specs, Shader Program Class & Registries
;;; ---------------------------------------------------------------------------

(defstruct (shader-uniform-spec (:conc-name shader-uniform-))
  "Metadata and reflection descriptor for a shader uniform parameter."
  (name :u-param :type keyword)
  (glsl-name "u_param" :type string)
  (type :float :type keyword)
  (default 0.0f0)
  (min nil)
  (max nil)
  (step nil)
  (precision nil)
  (doc "" :type string))

(dolist (pair '((make-shader-uniform-spec . "Construct a SHADER-UNIFORM-SPEC descriptor.")
                (shader-uniform-spec-p    . "Return true if object is a SHADER-UNIFORM-SPEC.")
                (shader-uniform-name      . "Return the keyword Lisp name of a SHADER-UNIFORM-SPEC.")
                (shader-uniform-glsl-name . "Return the sanitized GLSL identifier of a SHADER-UNIFORM-SPEC.")
                (shader-uniform-type      . "Return the shader type keyword (:float, :vec4, :sampler2d, etc.) of a SHADER-UNIFORM-SPEC.")
                (shader-uniform-default   . "Return the default Lisp value of a SHADER-UNIFORM-SPEC.")
                (shader-uniform-min       . "Return the optional minimum slider bound of a SHADER-UNIFORM-SPEC.")
                (shader-uniform-max       . "Return the optional maximum slider bound of a SHADER-UNIFORM-SPEC.")
                (shader-uniform-step      . "Return the optional slider step increment of a SHADER-UNIFORM-SPEC.")
                (shader-uniform-doc       . "Return the documentation string of a SHADER-UNIFORM-SPEC.")))
  (setf (documentation (car pair) 'function) (cdr pair)))

(defstruct (shader-fn-spec (:conc-name sfn-))
  "Registered reusable shader helper function definition."
  (name :fn :type keyword)
  (glsl-name "fn" :type string)
  (params nil :type list)       ; list of (param-key . param-type)
  (return-type :float :type keyword)
  (doc "" :type string)
  (body nil :type list))

(defstruct (shader-sampler (:conc-name shader-sampler-))
  "CPU fallback 2D texture sampler binding width, height, normalized UV evaluator FN (u v -> vec4),
and optional integer texel evaluator TEXEL-FN (ix iy -> vec4)."
  (width 1 :type fixnum)
  (height 1 :type fixnum)
  (fn nil)
  (texel-fn nil))

(defstruct (shader-attribute-spec (:conc-name shader-attribute-))
  "Descriptor for a vertex shader input attribute (layout location and instancing divisor)."
  (name :a-pos :type keyword)
  (glsl-name "a_pos" :type string)
  (type :vec2 :type keyword)
  (location 0 :type fixnum)
  (divisor 0 :type fixnum))

(defstruct (shader-varying-spec (:conc-name shader-varying-))
  "Descriptor for a vertex-to-fragment varying interface variable."
  (name :v-uv :type keyword)
  (glsl-name "v_uv" :type string)
  (type :vec2 :type keyword))

(defstruct (shader-buffer-spec (:conc-name shader-buffer-))
  "Descriptor for a GLES 3.10 std430 shader storage buffer object (SSBO) binding."
  (name :buf :type keyword)
  (glsl-name "buf" :type string)
  (element-type :vec4 :type keyword)
  (binding 0 :type fixnum)
  (access :read-write :type keyword))

(dolist (pair '((make-shader-sampler    . "Construct a CPU SHADER-SAMPLER descriptor for :SAMPLER2D uniforms.")
                (shader-sampler-p       . "Return true if object is a SHADER-SAMPLER.")
                (shader-sampler-width   . "Return the width in texels of a SHADER-SAMPLER.")
                (shader-sampler-height  . "Return the height in texels of a SHADER-SAMPLER.")
                (shader-sampler-fn      . "Return the normalized (u v -> vec4) sampling function of a SHADER-SAMPLER.")
                (shader-sampler-texel-fn . "Return the optional integer (ix iy -> vec4) texel fetch function of a SHADER-SAMPLER.")))
  (setf (documentation (car pair) 'function) (cdr pair)))

(defclass shader-program ()
  ((name          :initarg :name          :initform nil :accessor shader-name)
   (title         :initarg :title         :initform ""  :accessor shader-title)
   (kind          :initarg :kind          :initform :effect :accessor shader-kind)
   (doc           :initarg :doc           :initform ""  :accessor shader-doc)
   (animated-p    :initarg :animated-p    :initform nil :accessor shader-animated-p)
   (source-form   :initarg :source-form   :initform nil :accessor shader-source-form)
   (source-string :initarg :source-string :initform ""  :accessor shader-source-string)
   (body-forms    :initarg :body-forms    :initform nil :accessor %shader-body-forms)
   (output-specs  :initarg :output-specs  :initform nil :accessor %shader-output-specs)
   (varying-specs :initarg :varying-specs :initform nil :accessor %shader-varying-specs)
   (uniform-specs :initarg :uniform-specs :initform nil :accessor shader-uniform-specs)
   (glsl          :initarg :glsl          :initform ""  :accessor shader-glsl)
   (glsl-cache    :initarg :glsl-cache    :initform nil :accessor %shader-glsl-cache)
   (cpu-fn        :initarg :cpu-fn        :initform nil :accessor shader-cpu-fn)
   (cpu-sap-fn    :initarg :cpu-sap-fn    :initform nil :accessor %shader-cpu-sap-fn)
   (cpu-simd-sap-fn :initarg :cpu-simd-sap-fn :initform nil :accessor %shader-cpu-simd-sap-fn)
   (revision      :initarg :revision      :initform 1   :accessor shader-revision)
   (last-error    :initarg :last-error    :initform nil :accessor shader-last-error)
   (faulted-p     :initarg :faulted-p     :initform nil :accessor shader-faulted-p))
  (:documentation "Compiled glisp shader program holding active GLSL ES 3.00 / ES 1.00 source, compiled pure-CL CPU fallback function, uniform reflection metadata, and Fault Guard state."))

(dolist (pair '((shader-name          . "Return or set the keyword identifier of a SHADER-PROGRAM.")
                (shader-title         . "Return or set the display title of a SHADER-PROGRAM.")
                (shader-kind          . "Return or set the category keyword (:backdrop, :finish, :effect, :visualizer) of a SHADER-PROGRAM.")
                (shader-doc           . "Return or set the documentation string of a SHADER-PROGRAM.")
                (shader-animated-p    . "Return or set whether a SHADER-PROGRAM animates over time (uses u-time).")
                (shader-source-form   . "Return or set the original Lisp definition form of a SHADER-PROGRAM.")
                (shader-source-string . "Return or set the editable Lisp source string of a SHADER-PROGRAM.")
                (shader-uniform-specs . "Return or set the list of SHADER-UNIFORM-SPEC descriptors of a SHADER-PROGRAM.")
                (shader-glsl          . "Return or set the active last-good GLSL ES 3.00 fragment shader source string.")
                (shader-cpu-fn        . "Return or set the active last-good compiled pure-CL fallback evaluator function.")
                (shader-revision      . "Return or set the monotonic revision counter incremented on each successful compile.")
                (shader-last-error    . "Return or set the latest compilation error string, or NIL when healthy.")
                (shader-faulted-p     . "Return or set whether the latest recompilation attempt failed under Fault Guard.")))
  (setf (documentation (car pair) 'function) (cdr pair)))

(defvar *shaders* (make-hash-table :test #'eq)
  "Registry mapping keyword shader names to compiled SHADER-PROGRAM instances.")

(defvar *shader-functions* (make-hash-table :test #'eq)
  "Registry mapping canonical keyword names to reusable shader helper function definitions.")

(defvar *shader-macros* (make-hash-table :test #'eq)
  "Registry mapping canonical keyword names to shader DSL macro expander functions.")

;;; ---------------------------------------------------------------------------
;;; 3. Canonical Symbol Keys, Type System & GLSL Identifier Sanitization
;;; ---------------------------------------------------------------------------

(defun %sym-key (sym)
  "Normalize symbol, keyword, or string SYM into an uppercase keyword."
  (cond
    ((keywordp sym) sym)
    ((symbolp sym) (intern (string-upcase (symbol-name sym)) :keyword))
    ((stringp sym) (intern (string-upcase sym) :keyword))
    (t (%compile-error sym "Expected a symbol or name, got ~S" sym))))

(defparameter *glsl-reserved-words*
  '("attribute" "const" "uniform" "varying" "layout" "centroid" "flat" "smooth"
    "break" "continue" "do" "for" "while" "switch" "case" "default" "if" "else"
    "in" "out" "inout" "float" "int" "void" "bool" "true" "false" "invariant"
    "discard" "return" "mat2" "mat3" "mat4" "vec2" "vec3" "vec4"
    "ivec2" "ivec3" "ivec4" "bvec2" "bvec3" "bvec4" "uint" "uvec2" "uvec3" "uvec4"
    "lowp" "mediump" "highp" "precision" "sampler2d" "sampler3d" "samplercube"
    "struct" "main" "sample" "texture" "texturesize" "fragcolor" "v_uv"))

(defun shader-glsl-identifier (name &key (avoid-reserved t))
  "Convert Lisp symbol, keyword, or string NAME into a valid GLSL ES 3.00 identifier."
  (let* ((raw (string-downcase (typecase name
                                 (symbol (symbol-name name))
                                 (string name)
                                 (t (princ-to-string name)))))
         (out (with-output-to-string (s)
                (loop for ch across raw do
                  (cond
                    ((or (and (char>= ch #\a) (char<= ch #\z))
                         (and (char>= ch #\0) (char<= ch #\9))
                         (char= ch #\_))
                     (write-char ch s))
                    ((char= ch #\-) (write-char #\_ s))
                    ((char= ch #\?) (write-string "_p" s))
                    ((char= ch #\!) (write-string "_bang" s))
                    ((char= ch #\*) (write-string "_s_" s))
                    ((char= ch #\+) (write-string "_plus_" s))
                    ((char= ch #\/) (write-string "_div_" s))
                    (t (write-char #\_ s))))))
         ;; Collapse double underscores (reserved in GLSL ES 3.00)
         (clean (with-output-to-string (s)
                  (let ((prev-under nil))
                    (loop for ch across out do
                      (if (char= ch #\_)
                          (unless prev-under
                            (write-char #\_ s)
                            (setf prev-under t))
                          (progn
                            (write-char ch s)
                            (setf prev-under nil))))))))
    (when (zerop (length clean))
      (setf clean "glisp_id"))
    (when (digit-char-p (char clean 0))
      (setf clean (concatenate 'string "glisp_" clean)))
    (when (and (>= (length clean) 3)
               (string= (subseq clean 0 3) "gl_"))
      (setf clean (concatenate 'string "glisp_" clean)))
    (when (and avoid-reserved (member clean *glsl-reserved-words* :test #'string=))
      (setf clean (concatenate 'string "glisp_" clean)))
    clean))

(defun %valid-shader-type-p (ty)
  (and (member ty '(:float :int :uint :bool :void
                    :vec2 :vec3 :vec4
                    :ivec2 :ivec3 :ivec4
                    :uvec2 :uvec3 :uvec4
                    :bvec2 :bvec3 :bvec4
                    :mat2 :mat3 :mat4
                    :sampler2d))
       t))

(defun %type-glsl-name (ty)
  (ecase ty
    (:float "float") (:int "int") (:uint "uint") (:bool "bool") (:void "void")
    (:vec2 "vec2") (:vec3 "vec3") (:vec4 "vec4")
    (:ivec2 "ivec2") (:ivec3 "ivec3") (:ivec4 "ivec4")
    (:uvec2 "uvec2") (:uvec3 "uvec3") (:uvec4 "uvec4")
    (:bvec2 "bvec2") (:bvec3 "bvec3") (:bvec4 "bvec4")
    (:mat2 "mat2") (:mat3 "mat3") (:mat4 "mat4")
    (:sampler2d "sampler2D")))

(defun %type-scalar-base (ty)
  (case ty
    ((:float :vec2 :vec3 :vec4 :mat2 :mat3 :mat4) :float)
    ((:int :ivec2 :ivec3 :ivec4) :int)
    ((:uint :uvec2 :uvec3 :uvec4) :uint)
    ((:bool :bvec2 :bvec3 :bvec4) :bool)
    (otherwise nil)))

(defun %type-arity (ty)
  (case ty
    ((:float :int :uint :bool) 1)
    ((:vec2 :ivec2 :uvec2 :bvec2) 2)
    ((:vec3 :ivec3 :uvec3 :bvec3) 3)
    ((:vec4 :ivec4 :uvec4 :bvec4) 4)
    (:mat2 4)
    (:mat3 9)
    (:mat4 16)
    (otherwise 0)))

(defun %scalar-type-p (ty)
  (and (member ty '(:float :int :uint :bool)) t))

(defun %vector-type-p (ty)
  (and (member ty '(:vec2 :vec3 :vec4 :ivec2 :ivec3 :ivec4 :uvec2 :uvec3 :uvec4 :bvec2 :bvec3 :bvec4)) t))

(defun %matrix-type-p (ty)
  (and (member ty '(:mat2 :mat3 :mat4)) t))

(defun %matrix-dim (ty)
  (case ty (:mat2 2) (:mat3 3) (:mat4 4) (otherwise 0)))

(defun %float-gen-type-p (ty)
  (and (member ty '(:float :vec2 :vec3 :vec4)) t))

(defun %int-gen-type-p (ty)
  (and (member ty '(:int :ivec2 :ivec3 :ivec4)) t))

(defun %uint-gen-type-p (ty)
  (and (member ty '(:uint :uvec2 :uvec3 :uvec4)) t))

(defun %integer-gen-type-p (ty)
  (or (%int-gen-type-p ty) (%uint-gen-type-p ty)))

(defun %numeric-gen-type-p (ty)
  (or (%float-gen-type-p ty) (%int-gen-type-p ty) (%uint-gen-type-p ty)))

(defun %make-vector-type (base arity)
  (if (= arity 1)
      base
      (ecase base
        (:float (ecase arity (2 :vec2) (3 :vec3) (4 :vec4)))
        (:int   (ecase arity (2 :ivec2) (3 :ivec3) (4 :ivec4)))
        (:uint  (ecase arity (2 :uvec2) (3 :uvec3) (4 :uvec4)))
        (:bool  (ecase arity (2 :bvec2) (3 :bvec3) (4 :bvec4))))))

(defun %format-glsl-float (val)
  "Format real number VAL as a guaranteed valid GLSL ES 3.00 float literal."
  (let* ((f (float val 1.0f0))
         (f (if (= f 0.0f0) 0.0f0 f)) ; eliminate -0.0
         (af (abs f)))
    (cond
      ((and (not (= af 0.0f0)) (or (< af 1.0f-5) (>= af 1.0f7)))
       (let* ((*read-default-float-format* 'single-float)
              (s (format nil "~E" f)))
         ;; Normalize any Lisp exponent marker (d/D/f/F/s/S/l/L/E) to lowercase 'e'
         (map 'string (lambda (c)
                        (if (find c "dDfFsSlLE") #\e c))
              s)))
      (t
       (let* ((raw (format nil "~,7F" f))
              (dot (position #\. raw)))
         (if (null dot)
             (concatenate 'string raw ".0")
             (let ((end (length raw)))
               (loop while (and (> end (+ dot 2))
                                (char= (char raw (1- end)) #\0))
                     do (decf end))
               (subseq raw 0 end))))))))

;;; ---------------------------------------------------------------------------
;;; 4. Typed IR Nodes
;;; ---------------------------------------------------------------------------

(defstruct ir-node
  (type :void :type keyword))

(defstruct (ir-lit (:include ir-node))
  (value 0))

(defstruct (ir-var (:include ir-node))
  (key :x :type keyword)
  (glsl-name "x" :type string)
  (kind :local :type keyword)) ; :local, :param, :uniform, :builtin

(defstruct (ir-unary (:include ir-node))
  (op :neg :type keyword)
  (arg nil))

(defstruct (ir-binary (:include ir-node))
  (op :add :type keyword)
  (left nil)
  (right nil))

(defstruct (ir-ctor (:include ir-node))
  (target-type :vec4 :type keyword)
  (args nil :type list))

(defstruct (ir-swizzle (:include ir-node))
  (expr nil)
  (components "x" :type string)
  (indices nil :type list)) ; list of 0..3 ints

(defstruct (ir-call (:include ir-node))
  (kind :builtin :type keyword) ; :builtin or :user-fn
  (name :sin :type keyword)
  (glsl-name "sin" :type string)
  (args nil :type list))

(defstruct (ir-let (:include ir-node))
  ;; Each binding is (var-key glsl-name var-type init-ir)
  (bindings nil :type list)
  (body nil :type list))

(defstruct (ir-progn (:include ir-node))
  (forms nil :type list))

(defstruct (ir-set (:include ir-node))
  (target nil)
  (value nil))

(defstruct (ir-if (:include ir-node))
  (test nil)
  (then-branch nil)
  (else-branch nil))

(defstruct (ir-for (:include ir-node))
  (var-key :i :type keyword)
  (var-glsl "i" :type string)
  (start 0 :type integer)
  (end 0 :type integer)
  (step 1 :type integer)
  (body nil :type list))

(defstruct (ir-while (:include ir-node))
  (test nil)
  (body nil :type list))

(defstruct (ir-break (:include ir-node)))

(defstruct (ir-continue (:include ir-node)))

(defstruct (ir-discard (:include ir-node)))

(defstruct (ir-buf-ref (:include ir-node))
  (buf-key :buf :type keyword)
  (buf-glsl "buf" :type string)
  (index-ir nil))

(defstruct (ir-buf-len (:include ir-node))
  (buf-key :buf :type keyword)
  (buf-glsl "buf" :type string))

(defstruct (ir-barrier (:include ir-node))
  (kind :workgroup :type keyword))

(defstruct (ir-atomic (:include ir-node))
  (op :add :type keyword)
  (glsl-name "atomicAdd" :type string)
  (target-ir nil)
  (val-ir nil))

(defstruct ir-fn-compiled
  (name :fn :type keyword)
  (glsl-name "fn" :type string)
  (params nil :type list) ; list of (var-key glsl-name var-type)
  (return-type :float :type keyword)
  (body-ir nil))

;;; ---------------------------------------------------------------------------
;;; 5. Compilation Context, Lexical Environment & Macro Expansion
;;; ---------------------------------------------------------------------------

(defstruct compile-ctx
  (stage :fragment :type keyword)             ; :fragment, :vertex, or :compute
  (uniforms nil :type list)                   ; list of shader-uniform-spec
  (outputs nil :type list)                    ; optional list of (key glsl-name :vec4) for MRT
  (varyings nil :type list)                   ; optional list of shader-varying-spec
  (buffers nil :type list)                    ; optional list of shader-buffer-spec (compute SSBOs)
  (version :es300 :type keyword)              ; :es300, :es100, or :es310
  (precision :highp :type keyword)            ; :highp, :mediump, or :lowp
  (loop-depth 0 :type fixnum)                 ; nesting depth for break/continue validation
  (compiled-fns (make-hash-table :test #'eq)) ; key -> ir-fn-compiled
  (fn-order nil :type list)                   ; pushed in post-order; reverse -> topo order
  (fn-stack nil :type list)                   ; cycle detection stack of fn keys
  (used-names (make-hash-table :test #'equal)) ; per-function GLSL name counter
  (temp-counter 0 :type fixnum))

(defstruct env-binding
  (key :x :type keyword)
  (glsl-name "x" :type string)
  (type :float :type keyword)
  (kind :local :type keyword)
  (writable-p t :type boolean))

(defun %fresh-glsl-name (ctx base-name)
  (let* ((clean (shader-glsl-identifier base-name :avoid-reserved t))
         (tbl (compile-ctx-used-names ctx))
         (n (gethash clean tbl 0)))
    (setf (gethash clean tbl) (1+ n))
    (if (zerop n)
        clean
        (format nil "~A_~D" clean n))))

(defun %fresh-temp-name (ctx)
  (format nil "_t~D" (incf (compile-ctx-temp-counter ctx))))

(defun %env-lookup (env key)
  (find key env :key #'env-binding-key :test #'eq))

(defun %make-base-env (uniform-specs &key include-frag-inputs)
  (let ((env nil))
    ;; Built-in uniforms available everywhere
    (dolist (spec '((:u-resolution "u_resolution" :vec2)
                    (:u-time       "u_time"       :float)
                    (:u-scale      "u_scale"      :float)
                    (:u-mouse      "u_mouse"      :vec4)))
      (push (make-env-binding :key (first spec)
                              :glsl-name (second spec)
                              :type (third spec)
                              :kind :uniform
                              :writable-p nil)
            env))
    ;; Built-in fragment inputs (local copies inside main())
    (when include-frag-inputs
      (push (make-env-binding :key :uv :glsl-name "uv" :type :vec2 :kind :builtin :writable-p t) env)
      (push (make-env-binding :key :frag-coord :glsl-name "frag_coord" :type :vec2 :kind :builtin :writable-p t) env))
    ;; The Lisp evaluator looks up keys, while the GPU looks up GLSL
    ;; identifiers. Reject ambiguous bindings before either backend runs.
    (dolist (u uniform-specs)
      (let* ((key (shader-uniform-name u)) (name (shader-uniform-glsl-name u))
             (other (find name env :test #'string= :key #'env-binding-glsl-name)))
        (when (%env-lookup env key)
          (%compile-error key "Uniform ~S duplicates a uniform or fragment input" key))
        (when other
          (%compile-error key "Uniform ~S and ~S both use the GLSL name ~A"
                          key (env-binding-key other) name)))
      (push (make-env-binding :key (shader-uniform-name u)
                              :glsl-name (shader-uniform-glsl-name u)
                              :type (shader-uniform-type u)
                              :kind :uniform
                              :writable-p nil)
            env))
    env))

(defun %expand-shader-macros (form &optional (depth 0))
  (when (> depth 256)
    (%compile-error form "Shader macro expansion exceeded maximum depth (possible infinite recursion)"))
  (if (and (consp form) (symbolp (car form)))
      (let* ((key (%sym-key (car form)))
             (expander (gethash key *shader-macros*)))
        (if expander
            (%expand-shader-macros (apply expander (cdr form)) (1+ depth))
            form))
      form))

;;; ---------------------------------------------------------------------------
;;; 6. Uniform Spec Parsing & Default Value Normalization
;;; ---------------------------------------------------------------------------

(defun %default-value-for-type (ty)
  (case ty
    (:float 0.0f0)
    (:int 0)
    (:uint 0)
    (:bool nil)
    (:vec2 (make-array 2 :element-type 'single-float :initial-element 0.0f0))
    (:vec3 (make-array 3 :element-type 'single-float :initial-element 0.0f0))
    (:vec4 (make-array 4 :element-type 'single-float :initial-element 0.0f0))
    (:ivec2 (make-array 2 :element-type 'fixnum :initial-element 0))
    (:ivec3 (make-array 3 :element-type 'fixnum :initial-element 0))
    (:ivec4 (make-array 4 :element-type 'fixnum :initial-element 0))
    (:uvec2 (make-array 2 :element-type '(unsigned-byte 32) :initial-element 0))
    (:uvec3 (make-array 3 :element-type '(unsigned-byte 32) :initial-element 0))
    (:uvec4 (make-array 4 :element-type '(unsigned-byte 32) :initial-element 0))
    (:bvec2 (make-array 2 :initial-element nil))
    (:bvec3 (make-array 3 :initial-element nil))
    (:bvec4 (make-array 4 :initial-element nil))
    (:mat2 (make-array 4 :element-type 'single-float :initial-contents '(1.0f0 0.0f0 0.0f0 1.0f0)))
    (:mat3 (make-array 9 :element-type 'single-float :initial-contents '(1.0f0 0.0f0 0.0f0 0.0f0 1.0f0 0.0f0 0.0f0 0.0f0 1.0f0)))
    (:mat4 (make-array 16 :element-type 'single-float
                       :initial-contents '(1.0f0 0.0f0 0.0f0 0.0f0
                                           0.0f0 1.0f0 0.0f0 0.0f0
                                           0.0f0 0.0f0 1.0f0 0.0f0
                                           0.0f0 0.0f0 0.0f0 1.0f0)))
    (:sampler2d nil)
    (otherwise 0.0f0)))

(defun %coerce-uniform-value (ty val)
  (cond
    ((null val)
     (if (eq ty :bool) nil (%default-value-for-type ty)))
    ((eq ty :float) (float val 1.0f0))
    ((eq ty :int) (truncate val))
    ((eq ty :uint) (logand #xFFFFFFFF (truncate val)))
    ((eq ty :bool) (not (null val)))
    ((eq ty :sampler2d) val)
    ((member ty '(:vec2 :vec3 :vec4 :mat2 :mat3 :mat4))
     (let* ((n (%type-arity ty))
            (arr (make-array n :element-type 'single-float :initial-element 0.0f0)))
       (cond
         ((numberp val)
          (let ((fv (float val 1.0f0)))
            (dotimes (i n arr) (setf (aref arr i) fv))))
         ((or (vectorp val) (listp val))
          (let ((len (length val)))
            (dotimes (i (min n len) arr)
              (setf (aref arr i) (float (elt val i) 1.0f0)))))
         (t arr))))
    ((member ty '(:ivec2 :ivec3 :ivec4))
     (let* ((n (%type-arity ty))
            (arr (make-array n :element-type 'fixnum :initial-element 0)))
       (cond
         ((numberp val)
          (let ((iv (truncate val)))
            (dotimes (i n arr) (setf (aref arr i) iv))))
         ((or (vectorp val) (listp val))
          (let ((len (length val)))
            (dotimes (i (min n len) arr)
              (setf (aref arr i) (truncate (elt val i))))))
         (t arr))))
    ((member ty '(:uvec2 :uvec3 :uvec4))
     (let* ((n (%type-arity ty))
            (arr (make-array n :element-type '(unsigned-byte 32) :initial-element 0)))
       (cond
         ((numberp val)
          (let ((uv (logand #xFFFFFFFF (truncate val))))
            (dotimes (i n arr) (setf (aref arr i) uv))))
         ((or (vectorp val) (listp val))
          (let ((len (length val)))
            (dotimes (i (min n len) arr)
              (setf (aref arr i) (logand #xFFFFFFFF (truncate (elt val i)))))))
         (t arr))))
    ((member ty '(:bvec2 :bvec3 :bvec4))
     (let* ((n (%type-arity ty))
            (arr (make-array n :initial-element nil)))
       (when (or (vectorp val) (listp val))
         (let ((len (length val)))
           (dotimes (i (min n len) arr)
             (setf (aref arr i) (not (null (elt val i)))))))
       arr))
    (t val)))

(defun %parse-uniform-spec (raw)
  (cond
    ((shader-uniform-spec-p raw) raw)
    ((and (consp raw) (>= (length raw) 2))
     (let* ((name (%sym-key (first raw)))
            (ty (second raw))
            (rest (cddr raw))
            (default-supplied nil)
            (default-val nil)
            (plist nil))
       (unless (and (keywordp ty) (%valid-shader-type-p ty) (not (eq ty :void)))
         (%compile-error raw "Invalid uniform type ~S for uniform ~S" ty name))
       (cond
         ((null rest)
          (setf plist nil))
         ((keywordp (first rest))
          (setf plist rest))
         (t
          (setf default-supplied t
                default-val (first rest)
                plist (rest rest))))
       (let* ((def (cond
                     (default-supplied default-val)
                     ((member :default plist) (getf plist :default))
                     (t (%default-value-for-type ty))))
              (glsl-name (or (getf plist :glsl-name)
                             (shader-glsl-identifier name :avoid-reserved t)))
              (min-v (getf plist :min))
              (max-v (getf plist :max))
              (step-v (getf plist :step))
              (prec-v (getf plist :precision))
              (doc (or (getf plist :doc) (getf plist :documentation) "")))
         (when (and prec-v (not (member prec-v '(:highp :mediump :lowp))))
           (%compile-error raw "Invalid uniform precision ~S (expected :HIGHP, :MEDIUMP, or :LOWP)" prec-v))
         (make-shader-uniform-spec
          :name name
          :glsl-name glsl-name
          :type ty
          :default (%coerce-uniform-value ty def)
          :min min-v
          :max max-v
          :step step-v
          :precision prec-v
          :doc (if (stringp doc) doc (princ-to-string doc))))))
    (t
     (%compile-error raw "Malformed uniform specification ~S" raw))))

;;; ---------------------------------------------------------------------------
;;; 7. Swizzle Parsing & Validation
;;; ---------------------------------------------------------------------------

(defun %swizzle-char-info (ch)
  "Return (VALUES SET-ID INDEX) for a GLSL swizzle character, or NIL."
  (case (char-downcase ch)
    (#\x (values :xyzw 0)) (#\y (values :xyzw 1)) (#\z (values :xyzw 2)) (#\w (values :xyzw 3))
    (#\r (values :rgba 0)) (#\g (values :rgba 1)) (#\b (values :rgba 2)) (#\a (values :rgba 3))
    (#\s (values :stpq 0)) (#\t (values :stpq 1)) (#\p (values :stpq 2)) (#\q (values :stpq 3))
    (otherwise (values nil nil))))

(defun %parse-swizzle-spec (spec-str src-type form)
  (unless (%vector-type-p src-type)
    (%compile-error form "Cannot apply swizzle .~A to non-vector type ~S" spec-str src-type))
  (let ((len (length spec-str))
        (arity (%type-arity src-type))
        (set-id nil)
        (indices nil))
    (unless (<= 1 len 4)
      (%compile-error form "Invalid swizzle .~A (must be 1 to 4 components)" spec-str))
    (loop for ch across spec-str do
      (multiple-value-bind (sid idx) (%swizzle-char-info ch)
        (unless sid
          (%compile-error form "Invalid swizzle component '~C' in .~A" ch spec-str))
        (if set-id
            (unless (eq set-id sid)
              (%compile-error form "Swizzle .~A mixes component sets (~S and ~S)" spec-str set-id sid))
            (setf set-id sid))
        (unless (< idx arity)
          (%compile-error form "Swizzle .~A accesses component ~D out of range for ~S"
                          spec-str idx src-type))
        (push idx indices)))
    (values (string-downcase spec-str)
            (nreverse indices)
            (%make-vector-type (%type-scalar-base src-type) len))))

(defun %swizzle-head-string (sym)
  "If SYM is a dotted swizzle head (.xy, .rgb) or alias (vx, vxy, vrgb), return swizzle string."
  (let ((name (symbol-name sym)))
    (cond
      ((and (>= (length name) 2) (char= (char name 0) #\.))
       (string-downcase (subseq name 1)))
      ((string-equal name "VX") "x")
      ((string-equal name "VY") "y")
      ((string-equal name "VZ") "z")
      ((string-equal name "VW") "w")
      ((string-equal name "VXY") "xy")
      ((string-equal name "VXYZ") "xyz")
      ((string-equal name "VRGB") "rgb")
      (t nil))))

;;; ---------------------------------------------------------------------------
;;; 8. Compile-Time Constant Integer Evaluator (for DOTIMES / FOR bounds)
;;; ---------------------------------------------------------------------------

(defun %eval-const-int (form)
  (cond
    ((integerp form) form)
    ((and (consp form) (symbolp (car form)))
     (let ((op (%sym-key (car form)))
           (args (cdr form)))
       (case op
         (:+ (reduce #'+ (mapcar #'%eval-const-int args) :initial-value 0))
         (:- (let ((vals (mapcar #'%eval-const-int args)))
               (cond ((null vals) (%compile-error form "Empty (-) in constant integer expression"))
                     ((null (cdr vals)) (- (car vals)))
                     (t (reduce #'- vals)))))
         (:* (reduce #'* (mapcar #'%eval-const-int args) :initial-value 1))
         (otherwise (%compile-error form "Loop bound must be a compile-time constant integer, got ~S" form)))))
    (t (%compile-error form "Loop bound must be a compile-time constant integer, got ~S" form))))

;;; ---------------------------------------------------------------------------
;;; 9. Type Checking & IR Lowering
;;; ---------------------------------------------------------------------------

(defun %binary-arith-result-type (op lt rt form)
  (cond
    ;; Exact same type
    ((eq lt rt)
     (if (or (%numeric-gen-type-p lt) (%matrix-type-p lt))
         lt
         (%compile-error form "Operator ~S requires numeric or matrix operands, got ~S" op lt)))
    ;; Scalar-vector broadcasting (float <-> vecN, int <-> ivecN)
    ((and (eq lt :float) (member rt '(:vec2 :vec3 :vec4))) rt)
    ((and (member lt '(:vec2 :vec3 :vec4)) (eq rt :float)) lt)
    ((and (eq lt :int) (member rt '(:ivec2 :ivec3 :ivec4))) rt)
    ((and (member lt '(:ivec2 :ivec3 :ivec4)) (eq rt :int)) lt)
    ((and (eq lt :uint) (member rt '(:uvec2 :uvec3 :uvec4))) rt)
    ((and (member lt '(:uvec2 :uvec3 :uvec4)) (eq rt :uint)) lt)
    ;; Scalar-matrix broadcasting
    ((and (eq lt :float) (%matrix-type-p rt)) rt)
    ((and (%matrix-type-p lt) (eq rt :float)) lt)
    ;; Matrix-vector multiplication
    ((and (eq op :mul)
          (or (and (eq lt :mat2) (eq rt :vec2)) (and (eq lt :vec2) (eq rt :mat2))))
     :vec2)
    ((and (eq op :mul)
          (or (and (eq lt :mat3) (eq rt :vec3)) (and (eq lt :vec3) (eq rt :mat3))))
     :vec3)
    ((and (eq op :mul)
          (or (and (eq lt :mat4) (eq rt :vec4)) (and (eq lt :vec4) (eq rt :mat4))))
     :vec4)
    (t
     (%compile-error form "Type mismatch in ~S: cannot combine ~S and ~S" op lt rt))))

(defun %analyze-ctor (target-type args form env ctx)
  (when (null args)
    (%compile-error form "Constructor ~S requires at least one argument" target-type))
  (when (%uint-gen-type-p target-type)
    (%require-es300 ctx form target-type))
  (let ((arg-irs (mapcar (lambda (a) (%analyze-form a env ctx t)) args)))
    (dolist (a arg-irs)
      (when (or (eq (ir-node-type a) :void) (eq (ir-node-type a) :sampler2d))
        (%compile-error form "Invalid argument type ~S to constructor ~S" (ir-node-type a) target-type)))
    (cond
      ;; Direct unsigned integer literal (uint N) -> ir-lit :uint (avoids signed int32 overflow in GLSL)
      ((and (eq target-type :uint)
            (= (length arg-irs) 1)
            (ir-lit-p (first arg-irs))
            (integerp (ir-lit-value (first arg-irs))))
       (make-ir-lit :type :uint :value (logand #xFFFFFFFF (ir-lit-value (first arg-irs)))))
      ;; Scalar constructor: 1 scalar or vector arg
      ((%scalar-type-p target-type)
       (unless (= (length arg-irs) 1)
         (%compile-error form "Scalar constructor ~S expects 1 argument, got ~D" target-type (length arg-irs)))
       (make-ir-ctor :type target-type :target-type target-type :args arg-irs))
      ;; Vector constructor
      ((%vector-type-p target-type)
       (let ((need (%type-arity target-type)))
         (cond
           ;; Single scalar splat or single vector conversion/truncation
           ((= (length arg-irs) 1)
            (let ((at (ir-node-type (first arg-irs))))
              (cond
                ((%scalar-type-p at)
                 (make-ir-ctor :type target-type :target-type target-type :args arg-irs))
                ((and (%vector-type-p at) (>= (%type-arity at) need))
                 (make-ir-ctor :type target-type :target-type target-type :args arg-irs))
                (t
                 (%compile-error form "Constructor ~S cannot be built from single ~S argument"
                                 target-type at)))))
           (t
            (let ((total 0))
              (dolist (a arg-irs)
                (let ((at (ir-node-type a)))
                  (when (%matrix-type-p at)
                    (%compile-error form "Matrix ~S not allowed in vector constructor ~S" at target-type))
                  (incf total (%type-arity at))))
              (unless (= total need)
                (%compile-error form "Constructor ~S requires ~D components, got ~D"
                                target-type need total))
              (make-ir-ctor :type target-type :target-type target-type :args arg-irs))))))
      ;; Matrix constructor
      ((%matrix-type-p target-type)
       (let ((need (%type-arity target-type)))
         (cond
           ((and (= (length arg-irs) 1)
                 (or (%scalar-type-p (ir-node-type (first arg-irs)))
                     (%matrix-type-p (ir-node-type (first arg-irs)))))
            (make-ir-ctor :type target-type :target-type target-type :args arg-irs))
           (t
            (let ((total 0))
              (dolist (a arg-irs)
                (let ((at (ir-node-type a)))
                  (when (%matrix-type-p at)
                    (%compile-error form "Cannot mix matrix ~S with other args in ~S" at target-type))
                  (incf total (%type-arity at))))
              (unless (= total need)
                (%compile-error form "Matrix constructor ~S requires ~D components, got ~D"
                                target-type need total))
              (make-ir-ctor :type target-type :target-type target-type :args arg-irs))))))
      (t
       (%compile-error form "Unknown constructor type ~S" target-type)))))

(defparameter *unary-float-builtins*
  '((:floor . "floor") (:ceil . "ceil") (:fract . "fract")
    (:trunc . "trunc") (:round . "round")
    (:radians . "radians") (:degrees . "degrees")
    (:sin . "sin") (:cos . "cos") (:tan . "tan")
    (:asin . "asin") (:acos . "acos")
    (:sinh . "sinh") (:cosh . "cosh") (:tanh . "tanh")
    (:exp . "exp") (:log . "log") (:exp2 . "exp2") (:log2 . "log2")
    (:sqrt . "sqrt") (:inversesqrt . "inversesqrt")
    (:dfdx . "dFdx") (:dfdy . "dFdy") (:fwidth . "fwidth")
    (:normalize . "normalize")))

(defparameter *es300-only-unary-builtins*
  '(:sinh :cosh :tanh :dfdx :dfdy :fwidth))

(defun %require-es300 (ctx form feature)
  (when (eq (compile-ctx-version ctx) :es100)
    (%compile-error form "~A requires GLSL ES 3.00 (:version :es300)" feature)))

(defun %analyze-builtin (op args form env ctx)
  (let ((arg-irs (mapcar (lambda (a) (%analyze-form a env ctx t)) args)))
    (flet ((check-arity (n)
             (unless (= (length arg-irs) n)
               (%compile-error form "Builtin ~S expects ~D argument~:P, got ~D" op n (length arg-irs))))
           (a-type (i) (ir-node-type (nth i arg-irs))))
      (cond
        ;; abs, sign: float-gen or int-gen
        ((member op '(:abs :sign))
         (check-arity 1)
         (let ((ty (a-type 0)))
           (unless (%numeric-gen-type-p ty)
             (%compile-error form "Builtin ~S requires numeric scalar or vector, got ~S" op ty))
           (make-ir-call :type ty :kind :builtin :name op
                         :glsl-name (string-downcase (symbol-name op))
                         :args arg-irs)))
        ;; Standard unary float-gen builtins
        ((assoc op *unary-float-builtins*)
         (check-arity 1)
         (when (member op *es300-only-unary-builtins*)
           (%require-es300 ctx form op))
         (let ((ty (a-type 0)))
           (unless (%float-gen-type-p ty)
             (%compile-error form "Builtin ~S requires float or vec2/3/4, got ~S" op ty))
           (make-ir-call :type ty :kind :builtin :name op
                         :glsl-name (cdr (assoc op *unary-float-builtins*))
                         :args arg-irs)))
        ;; atan: 1 or 2 args
        ((eq op :atan)
         (unless (or (= (length arg-irs) 1) (= (length arg-irs) 2))
           (%compile-error form "Builtin ATAN expects 1 or 2 arguments, got ~D" (length arg-irs)))
         (let ((t0 (a-type 0)))
           (unless (%float-gen-type-p t0)
             (%compile-error form "ATAN requires float/vec arguments, got ~S" t0))
           (when (= (length arg-irs) 2)
             (unless (eq t0 (a-type 1))
               (%compile-error form "2-arg ATAN requires matching types, got ~S and ~S" t0 (a-type 1))))
           (make-ir-call :type t0 :kind :builtin :name :atan :glsl-name "atan" :args arg-irs)))
        ;; min, max: (gen, gen) or (gen, scalar) for float-gen or int-gen
        ((member op '(:min :max))
         (check-arity 2)
         (let ((t0 (a-type 0)) (t1 (a-type 1)))
           (cond
             ((and (%numeric-gen-type-p t0) (eq t0 t1))
              (make-ir-call :type t0 :kind :builtin :name op
                            :glsl-name (string-downcase (symbol-name op)) :args arg-irs))
             ((and (%float-gen-type-p t0) (eq t1 :float))
              (make-ir-call :type t0 :kind :builtin :name op
                            :glsl-name (string-downcase (symbol-name op)) :args arg-irs))
             ((and (%int-gen-type-p t0) (eq t1 :int))
              (make-ir-call :type t0 :kind :builtin :name op
                            :glsl-name (string-downcase (symbol-name op)) :args arg-irs))
             ((and (%uint-gen-type-p t0) (eq t1 :uint))
              (make-ir-call :type t0 :kind :builtin :name op
                            :glsl-name (string-downcase (symbol-name op)) :args arg-irs))
             (t (%compile-error form "Type mismatch in ~S: ~S and ~S" op t0 t1)))))
        ;; mod: (float-gen, float-gen) or (float-gen, :float)
        ((eq op :mod)
         (check-arity 2)
         (let ((t0 (a-type 0)) (t1 (a-type 1)))
           (unless (and (%float-gen-type-p t0) (or (eq t0 t1) (eq t1 :float)))
             (%compile-error form "MOD requires (float/vec, matching-or-float), got ~S and ~S" t0 t1))
           (make-ir-call :type t0 :kind :builtin :name :mod :glsl-name "mod" :args arg-irs)))
        ;; pow: (float-gen, float-gen) or auto-splatted (vecN, :float)
        ((eq op :pow)
         (check-arity 2)
         (let ((t0 (a-type 0)) (t1 (a-type 1)))
           (cond
             ((and (%float-gen-type-p t0) (eq t0 t1))
              (make-ir-call :type t0 :kind :builtin :name :pow :glsl-name "pow" :args arg-irs))
             ((and (%float-gen-type-p t0) (not (eq t0 :float)) (eq t1 :float))
              ;; GLSL ES 3.00 requires matching genType for pow(), so splat scalar exponent cleanly
              (make-ir-call :type t0 :kind :builtin :name :pow :glsl-name "pow"
                            :args (list (first arg-irs)
                                        (make-ir-ctor :type t0 :target-type t0 :args (list (second arg-irs))))))
             (t (%compile-error form "POW requires float/vec arguments, got ~S and ~S" t0 t1)))))
        ;; step: (gen, gen) or (:float, gen)
        ((eq op :step)
         (check-arity 2)
         (let ((t0 (a-type 0)) (t1 (a-type 1)))
           (unless (and (%float-gen-type-p t1) (or (eq t0 t1) (eq t0 :float)))
             (%compile-error form "STEP requires (float-or-matching, float/vec), got ~S and ~S" t0 t1))
           (make-ir-call :type t1 :kind :builtin :name :step :glsl-name "step" :args arg-irs)))
        ;; clamp: (gen, gen, gen) or (gen, scalar, scalar)
        ((eq op :clamp)
         (check-arity 3)
         (let ((t0 (a-type 0)) (t1 (a-type 1)) (t2 (a-type 2)))
           (cond
             ((and (%numeric-gen-type-p t0) (eq t0 t1) (eq t0 t2))
              (make-ir-call :type t0 :kind :builtin :name :clamp :glsl-name "clamp" :args arg-irs))
             ((and (%float-gen-type-p t0) (eq t1 :float) (eq t2 :float))
              (make-ir-call :type t0 :kind :builtin :name :clamp :glsl-name "clamp" :args arg-irs))
             ((and (%int-gen-type-p t0) (eq t1 :int) (eq t2 :int))
              (make-ir-call :type t0 :kind :builtin :name :clamp :glsl-name "clamp" :args arg-irs))
             ((and (%uint-gen-type-p t0) (eq t1 :uint) (eq t2 :uint))
              (make-ir-call :type t0 :kind :builtin :name :clamp :glsl-name "clamp" :args arg-irs))
             (t (%compile-error form "Type mismatch in CLAMP: ~S, ~S, ~S" t0 t1 t2)))))
        ;; mix: (gen, gen, gen) or (gen, gen, :float)
        ((eq op :mix)
         (check-arity 3)
         (let ((t0 (a-type 0)) (t1 (a-type 1)) (t2 (a-type 2)))
           (unless (and (%float-gen-type-p t0) (eq t0 t1) (or (eq t2 t0) (eq t2 :float)))
             (%compile-error form "Type mismatch in MIX: ~S, ~S, ~S" t0 t1 t2))
           (make-ir-call :type t0 :kind :builtin :name :mix :glsl-name "mix" :args arg-irs)))
        ;; smoothstep: (gen, gen, gen) or (:float, :float, gen)
        ((eq op :smoothstep)
         (check-arity 3)
         (let ((t0 (a-type 0)) (t1 (a-type 1)) (t2 (a-type 2)))
           (unless (and (%float-gen-type-p t2)
                        (or (and (eq t0 t2) (eq t1 t2))
                            (and (eq t0 :float) (eq t1 :float))))
             (%compile-error form "Type mismatch in SMOOTHSTEP: ~S, ~S, ~S" t0 t1 t2))
           (make-ir-call :type t2 :kind :builtin :name :smoothstep :glsl-name "smoothstep" :args arg-irs)))
        ;; length: (float-gen) -> :float
        ((eq op :length)
         (check-arity 1)
         (unless (%float-gen-type-p (a-type 0))
           (%compile-error form "LENGTH requires float/vec, got ~S" (a-type 0)))
         (make-ir-call :type :float :kind :builtin :name :length :glsl-name "length" :args arg-irs))
        ;; distance, dot: (float-gen, matching) -> :float
        ((member op '(:distance :dot))
         (check-arity 2)
         (let ((t0 (a-type 0)) (t1 (a-type 1)))
           (unless (and (%float-gen-type-p t0) (eq t0 t1))
             (%compile-error form "~S requires matching float/vec arguments, got ~S and ~S" op t0 t1))
           (make-ir-call :type :float :kind :builtin :name op
                         :glsl-name (string-downcase (symbol-name op)) :args arg-irs)))
        ;; cross: (:vec3, :vec3) -> :vec3
        ((eq op :cross)
         (check-arity 2)
         (unless (and (eq (a-type 0) :vec3) (eq (a-type 1) :vec3))
           (%compile-error form "CROSS requires (:VEC3, :VEC3), got ~S and ~S" (a-type 0) (a-type 1)))
         (make-ir-call :type :vec3 :kind :builtin :name :cross :glsl-name "cross" :args arg-irs))
        ;; reflect: (float-gen, matching) -> float-gen
        ((eq op :reflect)
         (check-arity 2)
         (let ((t0 (a-type 0)) (t1 (a-type 1)))
           (unless (and (%float-gen-type-p t0) (eq t0 t1))
             (%compile-error form "REFLECT requires matching float/vec arguments, got ~S and ~S" t0 t1))
           (make-ir-call :type t0 :kind :builtin :name :reflect :glsl-name "reflect" :args arg-irs)))
        ;; refract: (float-gen, matching, :float) -> float-gen
        ((eq op :refract)
         (check-arity 3)
         (let ((t0 (a-type 0)) (t1 (a-type 1)) (t2 (a-type 2)))
           (unless (and (%float-gen-type-p t0) (eq t0 t1) (eq t2 :float))
             (%compile-error form "REFRACT requires (gen, gen, :FLOAT), got ~S, ~S, ~S" t0 t1 t2))
           (make-ir-call :type t0 :kind :builtin :name :refract :glsl-name "refract" :args arg-irs)))
        ;; faceforward: (gen, gen, gen) -> gen
        ((eq op :faceforward)
         (check-arity 3)
         (let ((t0 (a-type 0)) (t1 (a-type 1)) (t2 (a-type 2)))
           (unless (and (%float-gen-type-p t0) (eq t0 t1) (eq t0 t2))
             (%compile-error form "FACEFORWARD requires 3 matching float/vec args, got ~S, ~S, ~S" t0 t1 t2))
           (make-ir-call :type t0 :kind :builtin :name :faceforward :glsl-name "faceforward" :args arg-irs)))
        ;; imod / %: integer or unsigned integer modulo (ES 3.00)
        ((member op '(:imod :%))
         (%require-es300 ctx form op)
         (check-arity 2)
         (let ((t0 (a-type 0)) (t1 (a-type 1)))
           (unless (or (and (%int-gen-type-p t0) (or (eq t0 t1) (eq t1 :int)))
                       (and (%uint-gen-type-p t0) (or (eq t0 t1) (eq t1 :uint))))
             (%compile-error form "~S requires (int/ivec or uint/uvec), got ~S and ~S" op t0 t1))
           (make-ir-call :type t0 :kind :builtin :name :imod :glsl-name "%" :args arg-irs)))
        ;; Bitwise operators: bit-and, bit-or, bit-xor, bit-not, shl, shr (ES 3.00)
        ((member op '(:bit-and :bit-or :bit-xor))
         (%require-es300 ctx form op)
         (check-arity 2)
         (let ((t0 (a-type 0)) (t1 (a-type 1)))
           (unless (or (and (%int-gen-type-p t0) (or (eq t0 t1) (eq t1 :int)))
                       (and (%uint-gen-type-p t0) (or (eq t0 t1) (eq t1 :uint))))
             (%compile-error form "~S requires matching int/uint scalar/vector, got ~S and ~S" op t0 t1))
           (make-ir-call :type t0 :kind :builtin :name op
                         :glsl-name (ecase op (:bit-and "&") (:bit-or "|") (:bit-xor "^"))
                         :args arg-irs)))
        ((eq op :bit-not)
         (%require-es300 ctx form :bit-not)
         (check-arity 1)
         (let ((t0 (a-type 0)))
           (unless (%integer-gen-type-p t0)
             (%compile-error form "BIT-NOT requires int/ivec/uint/uvec, got ~S" t0))
           (make-ir-call :type t0 :kind :builtin :name :bit-not :glsl-name "~" :args arg-irs)))
        ((member op '(:shl :shr))
         (%require-es300 ctx form op)
         (check-arity 2)
         (let ((t0 (a-type 0)) (t1 (a-type 1)))
           (unless (and (%integer-gen-type-p t0)
                        (%integer-gen-type-p t1)
                        (or (= (%type-arity t0) (%type-arity t1))
                            (= (%type-arity t1) 1)))
             (%compile-error form "~S requires integer/uint operand and shift amount, got ~S and ~S" op t0 t1))
           (make-ir-call :type t0 :kind :builtin :name op
                         :glsl-name (ecase op (:shl "<<") (:shr ">>"))
                         :args arg-irs)))
        ;; IEEE-754 bitcasts (ES 3.00)
        ((eq op :float-bits-to-uint)
         (%require-es300 ctx form :float-bits-to-uint)
         (check-arity 1)
         (let ((t0 (a-type 0)))
           (unless (%float-gen-type-p t0)
             (%compile-error form "FLOAT-BITS-TO-UINT requires float/vec, got ~S" t0))
           (make-ir-call :type (%make-vector-type :uint (%type-arity t0))
                         :kind :builtin :name :float-bits-to-uint
                         :glsl-name "floatBitsToUint" :args arg-irs)))
        ((eq op :uint-bits-to-float)
         (%require-es300 ctx form :uint-bits-to-float)
         (check-arity 1)
         (let ((t0 (a-type 0)))
           (unless (%uint-gen-type-p t0)
             (%compile-error form "UINT-BITS-TO-FLOAT requires uint/uvec, got ~S" t0))
           (make-ir-call :type (%make-vector-type :float (%type-arity t0))
                         :kind :builtin :name :uint-bits-to-float
                         :glsl-name "uintBitsToFloat" :args arg-irs)))
        ((eq op :float-bits-to-int)
         (%require-es300 ctx form :float-bits-to-int)
         (check-arity 1)
         (let ((t0 (a-type 0)))
           (unless (%float-gen-type-p t0)
             (%compile-error form "FLOAT-BITS-TO-INT requires float/vec, got ~S" t0))
           (make-ir-call :type (%make-vector-type :int (%type-arity t0))
                         :kind :builtin :name :float-bits-to-int
                         :glsl-name "floatBitsToInt" :args arg-irs)))
        ((eq op :int-bits-to-float)
         (%require-es300 ctx form :int-bits-to-float)
         (check-arity 1)
         (let ((t0 (a-type 0)))
           (unless (%int-gen-type-p t0)
             (%compile-error form "INT-BITS-TO-FLOAT requires int/ivec, got ~S" t0))
           (make-ir-call :type (%make-vector-type :float (%type-arity t0))
                         :kind :builtin :name :int-bits-to-float
                         :glsl-name "intBitsToFloat" :args arg-irs)))
        ;; any, all: (bvec2..4) -> :bool
        ((member op '(:any :all))
         (check-arity 1)
         (unless (member (a-type 0) '(:bvec2 :bvec3 :bvec4))
           (%compile-error form "~S requires :BVEC2, :BVEC3, or :BVEC4, got ~S" op (a-type 0)))
         (make-ir-call :type :bool :kind :builtin :name op
                       :glsl-name (string-downcase (symbol-name op)) :args arg-irs))
        ;; transpose, inverse: (matN) -> matN (ES 3.00)
        ((member op '(:transpose :inverse))
         (%require-es300 ctx form op)
         (check-arity 1)
         (unless (%matrix-type-p (a-type 0))
           (%compile-error form "~S requires :MAT2, :MAT3, or :MAT4, got ~S" op (a-type 0)))
         (make-ir-call :type (a-type 0) :kind :builtin :name op
                       :glsl-name (string-downcase (symbol-name op)) :args arg-irs))
        ;; determinant: (matN) -> :float (ES 3.00)
        ((eq op :determinant)
         (%require-es300 ctx form :determinant)
         (check-arity 1)
         (unless (%matrix-type-p (a-type 0))
           (%compile-error form "DETERMINANT requires :MAT2, :MAT3, or :MAT4, got ~S" (a-type 0)))
         (make-ir-call :type :float :kind :builtin :name :determinant
                       :glsl-name "determinant" :args arg-irs))
        ;; sample: (:sampler2d, :vec2) -> :vec4
        ((eq op :sample)
         (check-arity 2)
         (unless (and (eq (a-type 0) :sampler2d) (eq (a-type 1) :vec2))
           (%compile-error form "SAMPLE requires (:SAMPLER2D, :VEC2), got ~S and ~S" (a-type 0) (a-type 1)))
         (make-ir-call :type :vec4 :kind :builtin :name :sample
                       :glsl-name (if (eq (compile-ctx-version ctx) :es100) "texture2D" "texture")
                       :args arg-irs))
        ;; texel-fetch: (:sampler2d, :ivec2 [, :int]) -> :vec4 (ES 3.00)
        ((eq op :texel-fetch)
         (%require-es300 ctx form :texel-fetch)
         (unless (or (= (length arg-irs) 2) (= (length arg-irs) 3))
           (%compile-error form "TEXEL-FETCH expects 2 or 3 arguments, got ~D" (length arg-irs)))
         (unless (and (eq (a-type 0) :sampler2d) (eq (a-type 1) :ivec2))
           (%compile-error form "TEXEL-FETCH requires (:SAMPLER2D, :IVEC2 [, :INT]), got ~S and ~S"
                           (a-type 0) (a-type 1)))
         (when (= (length arg-irs) 3)
           (unless (eq (a-type 2) :int)
             (%compile-error form "TEXEL-FETCH optional LOD must be :INT, got ~S" (a-type 2))))
         (let ((full-args (if (= (length arg-irs) 3)
                              arg-irs
                              (list (first arg-irs) (second arg-irs)
                                    (make-ir-lit :type :int :value 0)))))
           (make-ir-call :type :vec4 :kind :builtin :name :texel-fetch
                         :glsl-name "texelFetch" :args full-args)))
        ;; texture-lod: (:sampler2d, :vec2, :float) -> :vec4 (ES 3.00)
        ((eq op :texture-lod)
         (%require-es300 ctx form :texture-lod)
         (check-arity 3)
         (unless (and (eq (a-type 0) :sampler2d) (eq (a-type 1) :vec2) (eq (a-type 2) :float))
           (%compile-error form "TEXTURE-LOD requires (:SAMPLER2D, :VEC2, :FLOAT), got ~S, ~S, ~S"
                           (a-type 0) (a-type 1) (a-type 2)))
         (make-ir-call :type :vec4 :kind :builtin :name :texture-lod
                       :glsl-name "textureLod" :args arg-irs))
        ;; tex-size: (:sampler2d) -> :ivec2 (ES 3.00)
        ((eq op :tex-size)
         (%require-es300 ctx form :tex-size)
         (check-arity 1)
         (unless (eq (a-type 0) :sampler2d)
           (%compile-error form "TEX-SIZE requires :SAMPLER2D, got ~S" (a-type 0)))
         (make-ir-call :type :ivec2 :kind :builtin :name :tex-size :glsl-name "textureSize" :args arg-irs))
        (t nil)))))

(defun %compile-user-fn (fn-key ctx form)
  (when (member fn-key (compile-ctx-fn-stack ctx) :test #'eq)
    (%compile-error form "Recursive shader function cycle detected involving ~S (stack: ~S)"
                    fn-key (reverse (compile-ctx-fn-stack ctx))))
  (or (gethash fn-key (compile-ctx-compiled-fns ctx))
      (let ((spec (gethash fn-key *shader-functions*)))
        (unless spec
          (%compile-error form "Unknown shader function ~S" fn-key))
        ;; Each helper function gets its own local variable name table so local names stay clean
        (let* ((saved-used (compile-ctx-used-names ctx))
               (fn-used (make-hash-table :test #'equal))
               (base-env (%make-base-env (compile-ctx-uniforms ctx) :include-frag-inputs nil))
               (param-entries nil))
          (setf (compile-ctx-used-names ctx) fn-used)
          (push fn-key (compile-ctx-fn-stack ctx))
          (unwind-protect
               (progn
                 (dolist (p (sfn-params spec))
                   (let* ((pkey (car p))
                          (pty (cdr p))
                          (pglsl (%fresh-glsl-name ctx pkey)))
                     (push (make-env-binding :key pkey :glsl-name pglsl :type pty
                                             :kind :param :writable-p t)
                           base-env)
                     (push (list pkey pglsl pty) param-entries)))
                 (setf param-entries (nreverse param-entries))
                 (let* ((ret-ty (sfn-return-type spec))
                        (body-ir (%analyze-body (sfn-body spec) base-env ctx (not (eq ret-ty :void)) form)))
                   (unless (or (eq ret-ty :void) (eq (ir-node-type body-ir) ret-ty))
                     (%compile-error form "Shader function ~S declared return type ~S, but body returns ~S"
                                     fn-key ret-ty (ir-node-type body-ir)))
                   (let ((compiled (make-ir-fn-compiled
                                    :name fn-key
                                    :glsl-name (sfn-glsl-name spec)
                                    :params param-entries
                                    :return-type ret-ty
                                    :body-ir body-ir)))
                     (setf (gethash fn-key (compile-ctx-compiled-fns ctx)) compiled)
                     (push compiled (compile-ctx-fn-order ctx))
                     compiled)))
            (pop (compile-ctx-fn-stack ctx))
            (setf (compile-ctx-used-names ctx) saved-used))))))

(defun %analyze-body (forms env ctx value-needed-p parent-form)
  (when (null forms)
    (if value-needed-p
        (%compile-error parent-form "Empty body where a value is required")
        (return-from %analyze-body (make-ir-progn :type :void :forms nil))))
  (if (null (cdr forms))
      (%analyze-form (car forms) env ctx value-needed-p)
      (let ((irs nil))
        (loop for tail on forms do
          (let ((last-p (null (cdr tail))))
            (push (%analyze-form (car tail) env ctx (and last-p value-needed-p)) irs)))
        (let* ((ordered (nreverse irs))
               (last-ty (if value-needed-p (ir-node-type (car (last ordered))) :void)))
          (make-ir-progn :type last-ty :forms ordered)))))

(defun %parse-let-binding-lhs (lhs form)
  (cond
    ((and (symbolp lhs) (not (keywordp lhs)) (not (member lhs '(t nil))))
     (values (%sym-key lhs) nil nil))
    ((and (consp lhs) (<= 2 (length lhs) 3)
          (symbolp (first lhs)) (not (keywordp (first lhs))) (not (member (first lhs) '(t nil)))
          (keywordp (second lhs)))
     (let ((ty (second lhs))
           (prec (third lhs)))
       (unless (and (%valid-shader-type-p ty) (not (eq ty :void)))
         (%compile-error form "Invalid explicit variable type ~S in ~S" ty lhs))
       (when (and prec (not (member prec '(:highp :mediump :lowp))))
         (%compile-error form "Invalid variable precision ~S in ~S (expected :HIGHP, :MEDIUMP, or :LOWP)" prec lhs))
       (values (%sym-key (first lhs)) ty prec)))
    (t (%compile-error form "Invalid binding target ~S in LET/LET*" lhs))))

(defun %analyze-let (sequential-p raw-bindings body form env ctx value-needed-p)
  (unless (listp raw-bindings)
    (%compile-error form "LET/LET* bindings must be a list, got ~S" raw-bindings))
  (let ((cur-env env)
        (ir-bindings nil)
        (pending-env-entries nil))
    (dolist (b raw-bindings)
      (unless (and (consp b) (= (length b) 2))
        (%compile-error form "Malformed LET/LET* binding ~S (expected (var init))" b))
      (multiple-value-bind (vkey decl-ty decl-prec) (%parse-let-binding-lhs (first b) form)
        (let* ((init-ir (%analyze-form (second b) (if sequential-p cur-env env) ctx t))
               (init-ty (ir-node-type init-ir)))
          (when (eq init-ty :void)
            (%compile-error form "Cannot bind variable ~S to :VOID expression" vkey))
          (when (and decl-ty (not (eq decl-ty init-ty)))
            (%compile-error form "Type mismatch in LET binding ~S: declared ~S, got ~S"
                            vkey decl-ty init-ty))
          (let* ((glsl-name (%fresh-glsl-name ctx vkey))
                 (entry (make-env-binding :key vkey :glsl-name glsl-name :type init-ty
                                          :kind :local :writable-p t)))
            (push (if decl-prec
                      (list vkey glsl-name init-ty init-ir decl-prec)
                      (list vkey glsl-name init-ty init-ir))
                  ir-bindings)
            (if sequential-p
                (push entry cur-env)
                (push entry pending-env-entries))))))
    (unless sequential-p
      (dolist (e (nreverse pending-env-entries))
        (push e cur-env)))
    (let* ((body-ir (%analyze-body body cur-env ctx value-needed-p form))
           (body-forms (if (ir-progn-p body-ir) (ir-progn-forms body-ir) (list body-ir))))
      (make-ir-let :type (if value-needed-p (ir-node-type body-ir) :void)
                   :bindings (nreverse ir-bindings)
                   :body body-forms))))

(defun %analyze-place (place form env ctx)
  (let ((expanded (%expand-shader-macros place)))
    (cond
      ((symbolp expanded)
       (let* ((key (%sym-key expanded))
              (binding (%env-lookup env key)))
         (unless binding
           (%compile-error form "Cannot assign to unknown variable ~S" expanded))
         (unless (env-binding-writable-p binding)
           (%compile-error form "Cannot assign to read-only uniform ~S" expanded))
         (make-ir-var :type (env-binding-type binding)
                      :key key
                      :glsl-name (env-binding-glsl-name binding)
                      :kind (env-binding-kind binding))))
      ((and (consp expanded) (symbolp (car expanded)))
       (let ((swiz-str (%swizzle-head-string (car expanded))))
         (cond
           (swiz-str
            (unless (= (length expanded) 2)
              (%compile-error form "Swizzle ~S expects 1 argument" expanded))
            (let ((base (%analyze-place (second expanded) form env ctx)))
              (unless (or (ir-var-p base) (ir-buf-ref-p base))
                (%compile-error form "Swizzle assignment target must be a variable or buf-ref, got ~S" (second expanded)))
              (multiple-value-bind (comps idxs res-ty)
                  (%parse-swizzle-spec swiz-str (ir-node-type base) form)
                (when (/= (length idxs) (length (remove-duplicates idxs)))
                  (%compile-error form "Swizzle lvalue .~A cannot contain duplicate components" comps))
                (make-ir-swizzle :type res-ty :expr base :components comps :indices idxs))))
           ((eq (%sym-key (car expanded)) :buf-ref)
            (unless (= (length expanded) 3)
              (%compile-error form "BUF-REF place expects 2 arguments: (buf-ref buffer index)"))
            (let* ((bkey (%sym-key (second expanded)))
                   (bspec (find bkey (compile-ctx-buffers ctx) :key #'shader-buffer-name :test #'eq)))
              (unless bspec
                (%compile-error form "Unknown compute buffer ~S in BUF-REF" (second expanded)))
              (when (eq (shader-buffer-access bspec) :readonly)
                (%compile-error form "Cannot write to :READONLY compute buffer ~S" (second expanded)))
              (let ((idx-ir (%analyze-form (third expanded) env ctx t)))
                (unless (member (ir-node-type idx-ir) '(:int :uint))
                  (%compile-error form "BUF-REF index must be :INT or :UINT, got ~S" (ir-node-type idx-ir)))
                (make-ir-buf-ref :type (shader-buffer-element-type bspec)
                                 :buf-key bkey
                                 :buf-glsl (shader-buffer-glsl-name bspec)
                                 :index-ir idx-ir))))
           ((eq (%sym-key (car expanded)) :swizzle)
            (unless (= (length expanded) 3)
              (%compile-error form "SWIZZLE expects 2 arguments: (swizzle vec :xy)"))
            (let ((base (%analyze-place (second expanded) form env ctx))
                  (spec (third expanded)))
              (unless (ir-var-p base)
                (%compile-error form "Swizzle assignment target must be a variable, got ~S" (second expanded)))
              (unless (or (symbolp spec) (stringp spec))
                (%compile-error form "SWIZZLE component must be symbol/keyword/string, got ~S" spec))
              (multiple-value-bind (comps idxs res-ty)
                  (%parse-swizzle-spec (string spec) (ir-node-type base) form)
                (when (/= (length idxs) (length (remove-duplicates idxs)))
                  (%compile-error form "Swizzle lvalue .~A cannot contain duplicate components" comps))
                (make-ir-swizzle :type res-ty :expr base :components comps :indices idxs))))
           (t
            (%compile-error form "Invalid assignment target ~S" place)))))
      (t
       (%compile-error form "Invalid assignment target ~S" place)))))

(defun %analyze-form (raw-form env ctx &optional (value-needed-p t))
  (let ((form (%expand-shader-macros raw-form)))
    (cond
      ;; Boolean literals T / NIL
      ((eq form t)
       (make-ir-lit :type :bool :value t))
      ((null form)
       (make-ir-lit :type :bool :value nil))
      ;; Numeric literals
      ((integerp form)
       (make-ir-lit :type :int :value form))
      ((realp form)
       (make-ir-lit :type :float :value (float form 1.0f0)))
      ;; Variable references
      ((symbolp form)
       (let* ((key (%sym-key form))
              (binding (%env-lookup env key)))
         (unless binding
           (%compile-error form "Unknown variable ~S" form))
         (make-ir-var :type (env-binding-type binding)
                      :key key
                      :glsl-name (env-binding-glsl-name binding)
                      :kind (env-binding-kind binding))))
      ;; Compound forms
      ((consp form)
       (unless (symbolp (car form))
         (%compile-error form "Form head must be a symbol, got ~S" (car form)))
       (let* ((head-sym (car form))
              (head (%sym-key head-sym))
              (args (cdr form)))
         (cond
           ;; Special forms
           ((eq head :progn)
            (%analyze-body args env ctx value-needed-p form))
           ((eq head :let)
            (when (null args) (%compile-error form "LET requires bindings and body"))
            (%analyze-let nil (first args) (rest args) form env ctx value-needed-p))
           ((eq head :let*)
            (when (null args) (%compile-error form "LET* requires bindings and body"))
            (%analyze-let t (first args) (rest args) form env ctx value-needed-p))
           ((member head '(:setf :setq))
            (when (or (null args) (oddp (length args)))
              (%compile-error form "~S requires an even non-zero number of place/value pairs" head))
            (let ((sets nil))
              (loop for (place val-form) on args by #'cddr do
                (let* ((target-ir (%analyze-place place form env ctx))
                       (val-ir (%analyze-form val-form env ctx t)))
                  (unless (eq (ir-node-type target-ir) (ir-node-type val-ir))
                    (%compile-error form "Type mismatch in ~S: target ~S has type ~S, value has type ~S"
                                    head place (ir-node-type target-ir) (ir-node-type val-ir)))
                  (push (make-ir-set :type (ir-node-type target-ir)
                                     :target target-ir
                                     :value val-ir)
                        sets)))
              (setf sets (nreverse sets))
              (if (null (cdr sets))
                  (first sets)
                  (make-ir-progn :type (ir-node-type (car (last sets))) :forms sets))))
           ((eq head :if)
            (unless (<= 2 (length args) 3)
              (%compile-error form "IF expects 2 or 3 arguments, got ~D" (length args)))
            (let ((test-ir (%analyze-form (first args) env ctx t)))
              (unless (eq (ir-node-type test-ir) :bool)
                (%compile-error form "IF condition must be :BOOL, got ~S" (ir-node-type test-ir)))
              (cond
                ((= (length args) 2)
                 (when value-needed-p
                   (%compile-error form "IF without else branch cannot be used as a value expression"))
                 (let ((then-ir (%analyze-form (second args) env ctx nil)))
                   (make-ir-if :type :void :test test-ir :then-branch then-ir :else-branch nil)))
                ((not value-needed-p)
                 (let ((then-ir (%analyze-form (second args) env ctx nil))
                       (else-ir (%analyze-form (third args) env ctx nil)))
                   (make-ir-if :type :void :test test-ir :then-branch then-ir :else-branch else-ir)))
                (t
                 (let ((then-ir (%analyze-form (second args) env ctx t))
                       (else-ir (%analyze-form (third args) env ctx t)))
                   (unless (eq (ir-node-type then-ir) (ir-node-type else-ir))
                     (%compile-error form "IF branch type mismatch: then is ~S, else is ~S"
                                     (ir-node-type then-ir) (ir-node-type else-ir)))
                   (make-ir-if :type (ir-node-type then-ir)
                               :test test-ir :then-branch then-ir :else-branch else-ir))))))
           ((eq head :when)
            (when (null args) (%compile-error form "WHEN requires condition and body"))
            (when value-needed-p
              (%compile-error form "WHEN cannot be used as a value expression (use IF/COND with else)"))
            (let ((test-ir (%analyze-form (first args) env ctx t))
                  (body-ir (%analyze-body (rest args) env ctx nil form)))
              (unless (eq (ir-node-type test-ir) :bool)
                (%compile-error form "WHEN condition must be :BOOL, got ~S" (ir-node-type test-ir)))
              (make-ir-if :type :void :test test-ir :then-branch body-ir :else-branch nil)))
           ((eq head :unless)
            (when (null args) (%compile-error form "UNLESS requires condition and body"))
            (when value-needed-p
              (%compile-error form "UNLESS cannot be used as a value expression"))
            (let ((test-ir (%analyze-form (first args) env ctx t))
                  (body-ir (%analyze-body (rest args) env ctx nil form)))
              (unless (eq (ir-node-type test-ir) :bool)
                (%compile-error form "UNLESS condition must be :BOOL, got ~S" (ir-node-type test-ir)))
              (make-ir-if :type :void
                          :test (make-ir-unary :type :bool :op :not :arg test-ir)
                          :then-branch body-ir :else-branch nil)))
           ((eq head :cond)
            (when (null args)
              (%compile-error form "Empty COND form"))
            (labels ((desugar (clauses)
                       (let* ((clause (first clauses))
                              (more (rest clauses)))
                         (unless (and (consp clause) (not (null clause)))
                           (%compile-error form "Malformed COND clause ~S" clause))
                         (let* ((test (first clause))
                                (body (or (rest clause) (list test)))
                                (body-form (if (null (cdr body)) (first body) `(progn ,@body))))
                           (cond
                             ((or (eq test t)
                                  (and (symbolp test) (string-equal (symbol-name test) "OTHERWISE")))
                              body-form)
                             ((null more)
                              (if value-needed-p
                                  (%compile-error form "COND in value position requires a final T or OTHERWISE clause")
                                  `(if ,test ,body-form)))
                             (t
                              `(if ,test ,body-form ,(desugar more))))))))
              (%analyze-form (desugar args) env ctx value-needed-p)))
           ((eq head :dotimes)
            (when value-needed-p
              (%compile-error form "DOTIMES is a statement and cannot produce a value"))
            (unless (and (consp args) (consp (first args)) (= (length (first args)) 2))
              (%compile-error form "DOTIMES expects (dotimes (var count) body...)"))
            (let* ((spec (first args))
                   (var-sym (first spec))
                   (count (%eval-const-int (second spec))))
              (unless (and (symbolp var-sym) (not (keywordp var-sym)))
                (%compile-error form "DOTIMES loop variable must be a symbol, got ~S" var-sym))
              (when (< count 0)
                (%compile-error form "DOTIMES count must be non-negative, got ~D" count))
              (let* ((vkey (%sym-key var-sym))
                     (vglsl (%fresh-glsl-name ctx vkey))
                     (inner-env (cons (make-env-binding :key vkey :glsl-name vglsl :type :int
                                                        :kind :local :writable-p nil)
                                      env))
                     (body-ir (progn
                                (incf (compile-ctx-loop-depth ctx))
                                (unwind-protect
                                     (%analyze-body (rest args) inner-env ctx nil form)
                                  (decf (compile-ctx-loop-depth ctx)))))
                     (body-forms (if (ir-progn-p body-ir) (ir-progn-forms body-ir) (list body-ir))))
                (make-ir-for :type :void :var-key vkey :var-glsl vglsl
                             :start 0 :end count :step 1 :body body-forms))))
           ((eq head :for)
            (when value-needed-p
              (%compile-error form "FOR is a statement and cannot produce a value"))
            (unless (and (consp args) (consp (first args)) (<= 3 (length (first args)) 4))
              (%compile-error form "FOR expects (for (var start end [step]) body...)"))
            (let* ((spec (first args))
                   (var-sym (first spec))
                   (start (%eval-const-int (second spec)))
                   (end (%eval-const-int (third spec)))
                   (step (if (= (length spec) 4) (%eval-const-int (fourth spec)) 1)))
              (unless (and (symbolp var-sym) (not (keywordp var-sym)))
                (%compile-error form "FOR loop variable must be a symbol, got ~S" var-sym))
              (when (zerop step)
                (%compile-error form "FOR loop step cannot be zero"))
              (let* ((vkey (%sym-key var-sym))
                     (vglsl (%fresh-glsl-name ctx vkey))
                     (inner-env (cons (make-env-binding :key vkey :glsl-name vglsl :type :int
                                                        :kind :local :writable-p nil)
                                      env))
                     (body-ir (progn
                                (incf (compile-ctx-loop-depth ctx))
                                (unwind-protect
                                     (%analyze-body (rest args) inner-env ctx nil form)
                                  (decf (compile-ctx-loop-depth ctx)))))
                     (body-forms (if (ir-progn-p body-ir) (ir-progn-forms body-ir) (list body-ir))))
                (make-ir-for :type :void :var-key vkey :var-glsl vglsl
                             :start start :end end :step step :body body-forms))))
           ((eq head :while)
            (when value-needed-p
              (%compile-error form "WHILE is a statement and cannot produce a value"))
            (%require-es300 ctx form :while)
            (when (null args)
              (%compile-error form "WHILE requires a boolean condition and body"))
            (let ((test-ir (%analyze-form (first args) env ctx t)))
              (unless (eq (ir-node-type test-ir) :bool)
                (%compile-error form "WHILE condition must be :BOOL, got ~S" (ir-node-type test-ir)))
              (let* ((body-ir (progn
                                (incf (compile-ctx-loop-depth ctx))
                                (unwind-protect
                                     (%analyze-body (rest args) env ctx nil form)
                                  (decf (compile-ctx-loop-depth ctx)))))
                     (body-forms (if (ir-progn-p body-ir) (ir-progn-forms body-ir) (list body-ir))))
                (make-ir-while :type :void :test test-ir :body body-forms))))
           ((eq head :break)
            (when value-needed-p
              (%compile-error form "BREAK is a statement and cannot produce a value"))
            (unless (null args)
              (%compile-error form "BREAK takes no arguments"))
            (unless (plusp (compile-ctx-loop-depth ctx))
              (%compile-error form "BREAK may only appear inside DOTIMES, FOR, or WHILE"))
            (make-ir-break :type :void))
           ((eq head :continue)
            (when value-needed-p
              (%compile-error form "CONTINUE is a statement and cannot produce a value"))
            (unless (null args)
              (%compile-error form "CONTINUE takes no arguments"))
            (unless (plusp (compile-ctx-loop-depth ctx))
              (%compile-error form "CONTINUE may only appear inside DOTIMES, FOR, or WHILE"))
            (make-ir-continue :type :void))
           ((eq head :discard)
            (unless (null args)
              (%compile-error form "DISCARD takes no arguments"))
            (make-ir-discard :type :void))
           ;; Compute SSBO buffer read, length, barriers, and atomics (#version 310 es)
           ((eq head :buf-ref)
            (unless (= (length args) 2)
              (%compile-error form "BUF-REF expects 2 arguments: (buf-ref buffer index)"))
            (let* ((bkey (%sym-key (first args)))
                   (bspec (find bkey (compile-ctx-buffers ctx) :key #'shader-buffer-name :test #'eq)))
              (unless bspec
                (%compile-error form "Unknown compute buffer ~S in BUF-REF" (first args)))
              (when (eq (shader-buffer-access bspec) :writeonly)
                (%compile-error form "Cannot read from :WRITEONLY compute buffer ~S" (first args)))
              (let ((idx-ir (%analyze-form (second args) env ctx t)))
                (unless (member (ir-node-type idx-ir) '(:int :uint))
                  (%compile-error form "BUF-REF index must be :INT or :UINT, got ~S" (ir-node-type idx-ir)))
                (make-ir-buf-ref :type (shader-buffer-element-type bspec)
                                 :buf-key bkey
                                 :buf-glsl (shader-buffer-glsl-name bspec)
                                 :index-ir idx-ir))))
           ((eq head :buf-len)
            (unless (= (length args) 1)
              (%compile-error form "BUF-LEN expects 1 argument: (buf-len buffer)"))
            (let* ((bkey (%sym-key (first args)))
                   (bspec (find bkey (compile-ctx-buffers ctx) :key #'shader-buffer-name :test #'eq)))
              (unless bspec
                (%compile-error form "Unknown compute buffer ~S in BUF-LEN" (first args)))
              (make-ir-buf-len :type :uint :buf-key bkey :buf-glsl (shader-buffer-glsl-name bspec))))
           ((member head '(:barrier :memory-barrier :memory-barrier-buffer))
            (unless (null args)
              (%compile-error form "~S takes no arguments" head))
            (unless (eq (compile-ctx-stage ctx) :compute)
              (%compile-error form "~S is only valid inside a compute shader" head))
            (make-ir-barrier :type :void
                             :kind (ecase head
                                     (:barrier :workgroup)
                                     (:memory-barrier :memory)
                                     (:memory-barrier-buffer :buffer))))
           ((member head '(:atomic-add :atomic-min :atomic-max :atomic-and
                           :atomic-or :atomic-xor :atomic-exchange))
            (unless (= (length args) 2)
              (%compile-error form "~S expects 2 arguments: (~A (buf-ref buf idx) val)"
                              head (string-downcase (symbol-name head))))
            (unless (eq (compile-ctx-stage ctx) :compute)
              (%compile-error form "~S is only valid inside a compute shader" head))
            (let* ((target-ir (%analyze-place (first args) form env ctx))
                   (val-ir (%analyze-form (second args) env ctx t))
                   (ty (ir-node-type target-ir)))
              (unless (ir-buf-ref-p target-ir)
                (%compile-error form "~S target must be a (buf-ref buf idx) SSBO element" head))
              (unless (member ty '(:int :uint))
                (%compile-error form "~S requires :INT or :UINT SSBO element, got ~S" head ty))
              (unless (eq ty (ir-node-type val-ir))
                (%compile-error form "~S value type ~S does not match target type ~S"
                                head (ir-node-type val-ir) ty))
              (make-ir-atomic :type ty
                              :op head
                              :glsl-name (ecase head
                                           (:atomic-add "atomicAdd")
                                           (:atomic-min "atomicMin")
                                           (:atomic-max "atomicMax")
                                           (:atomic-and "atomicAnd")
                                           (:atomic-or "atomicOr")
                                           (:atomic-xor "atomicXor")
                                           (:atomic-exchange "atomicExchange"))
                              :target-ir target-ir
                              :val-ir val-ir)))
           ;; Logical operators
           ((eq head :not)
            (unless (= (length args) 1)
              (%compile-error form "NOT expects 1 argument"))
            (let ((a (%analyze-form (first args) env ctx t)))
              (unless (eq (ir-node-type a) :bool)
                (%compile-error form "NOT requires :BOOL operand, got ~S" (ir-node-type a)))
              (make-ir-unary :type :bool :op :not :arg a)))
           ((member head '(:and :or))
            (cond
              ((null args)
               (make-ir-lit :type :bool :value (eq head :and)))
              (t
               (let ((irs (mapcar (lambda (a) (%analyze-form a env ctx t)) args)))
                 (dolist (a irs)
                   (unless (eq (ir-node-type a) :bool)
                     (%compile-error form "~S requires :BOOL operands, got ~S" head (ir-node-type a))))
                 (reduce (lambda (l r) (make-ir-binary :type :bool :op head :left l :right r)) irs)))))
           ;; Arithmetic operators
           ((member head '(:+ :- :* :/))
            (when (null args)
              (%compile-error form "Operator ~S requires at least 1 argument" head))
            (let ((irs (mapcar (lambda (a) (%analyze-form a env ctx t)) args)))
              (cond
                ((= (length irs) 1)
                 (let* ((a (first irs)) (at (ir-node-type a)))
                   (unless (or (%numeric-gen-type-p at) (%matrix-type-p at))
                     (%compile-error form "Unary ~S requires numeric/matrix operand, got ~S" head at))
                   (case head
                     (:+ a)
                     (:- (make-ir-unary :type at :op :neg :arg a))
                     (:* a)
                     (:/ (if (eq at :float)
                             (make-ir-binary :type :float :op :div
                                             :left (make-ir-lit :type :float :value 1.0f0) :right a)
                             (%compile-error form "Unary / requires :FLOAT operand, got ~S" at))))))
                (t
                 (let ((bin-op (ecase head (:+ :add) (:- :sub) (:* :mul) (:/ :div))))
                   (reduce (lambda (l r)
                             (let ((rt (%binary-arith-result-type bin-op (ir-node-type l) (ir-node-type r) form)))
                               (make-ir-binary :type rt :op bin-op :left l :right r)))
                           irs))))))
           ;; Comparisons
           ((member head '(:= :/= :< :<= :> :>=))
            (unless (= (length args) 2)
              (%compile-error form "Comparison ~S expects 2 arguments, got ~D" head (length args)))
            (let* ((l (%analyze-form (first args) env ctx t))
                   (r (%analyze-form (second args) env ctx t))
                   (lt (ir-node-type l))
                   (rt (ir-node-type r))
                   (op (ecase head (:= :eq) (:/= :neq) (:< :lt) (:<= :lte) (:> :gt) (:>= :gte))))
              (unless (eq lt rt)
                (%compile-error form "Comparison ~S type mismatch: ~S vs ~S" head lt rt))
              (if (member op '(:eq :neq))
                  (when (or (eq lt :void) (eq lt :sampler2d))
                    (%compile-error form "Cannot compare ~S with ~S" lt head))
                  (unless (member lt '(:float :int :uint))
                    (%compile-error form "Ordering comparison ~S requires :FLOAT, :INT, or :UINT, got ~S" head lt)))
              (make-ir-binary :type :bool :op op :left l :right r)))
           ;; Constructors
           ((member head '(:float :int :uint :bool
                           :vec2 :vec3 :vec4
                           :ivec2 :ivec3 :ivec4
                           :uvec2 :uvec3 :uvec4
                           :bvec2 :bvec3 :bvec4
                           :mat2 :mat3 :mat4))
            (%analyze-ctor head args form env ctx))
           ;; Compile-time automatic differentiation: (grad expr var), (deriv expr var), (sdf-normal expr var)
           ((member head '(:grad :deriv :sdf-normal))
            (unless (= (length args) 2)
              (%compile-error form "~S expects 2 arguments: (~A expr var)" head (string-downcase (symbol-name head))))
            (let* ((expr-ir (%analyze-form (first args) env ctx t))
                   (var-form (second args)))
              (unless (symbolp var-form)
                (%compile-error form "~S differentiation target must be a variable symbol, got ~S" head var-form))
              (let ((var-ir (%analyze-form var-form env ctx t)))
                (unless (ir-var-p var-ir)
                  (%compile-error form "~S target ~S must resolve to a variable" head var-form))
                (let ((grad-ir (%differentiate-ir expr-ir (ir-var-glsl-name var-ir) (ir-node-type var-ir) ctx form)))
                  (if (eq head :sdf-normal)
                      (make-ir-call :type (ir-node-type grad-ir)
                                    :kind :builtin
                                    :name :normalize
                                    :glsl-name "normalize"
                                    :args (list grad-ir))
                      grad-ir)))))
           ;; Explicit swizzle form (swizzle expr :xy)
           ((eq head :swizzle)
            (unless (= (length args) 2)
              (%compile-error form "SWIZZLE expects 2 arguments: (swizzle expr :xy)"))
            (let ((expr-ir (%analyze-form (first args) env ctx t))
                  (spec (second args)))
              (unless (or (symbolp spec) (stringp spec))
                (%compile-error form "SWIZZLE component must be a symbol/keyword/string, got ~S" spec))
              (multiple-value-bind (comps idxs res-ty)
                  (%parse-swizzle-spec (string spec) (ir-node-type expr-ir) form)
                (make-ir-swizzle :type res-ty :expr expr-ir :components comps :indices idxs))))
           ;; Dotted swizzle (.xy v) or alias (vxy v)
           ((%swizzle-head-string head-sym)
            (unless (= (length args) 1)
              (%compile-error form "Swizzle ~S expects 1 argument, got ~D" head-sym (length args)))
            (let ((expr-ir (%analyze-form (first args) env ctx t)))
              (multiple-value-bind (comps idxs res-ty)
                  (%parse-swizzle-spec (%swizzle-head-string head-sym) (ir-node-type expr-ir) form)
                (make-ir-swizzle :type res-ty :expr expr-ir :components comps :indices idxs))))
           ;; User-defined shader helper functions
           ((gethash head *shader-functions*)
            (let* ((compiled-fn (%compile-user-fn head ctx form))
                   (arg-irs (mapcar (lambda (a) (%analyze-form a env ctx t)) args))
                   (params (ir-fn-compiled-params compiled-fn)))
              (unless (= (length arg-irs) (length params))
                (%compile-error form "Shader function ~S expects ~D argument~:P, got ~D"
                                head (length params) (length arg-irs)))
              (loop for arg-ir in arg-irs
                    for (pkey nil pty) in params
                    for idx from 1 do
                      (unless (eq (ir-node-type arg-ir) pty)
                        (%compile-error form "Argument ~D (~S) to ~S expects ~S, got ~S"
                                        idx pkey head pty (ir-node-type arg-ir))))
              (make-ir-call :type (ir-fn-compiled-return-type compiled-fn)
                            :kind :user-fn
                            :name head
                            :glsl-name (ir-fn-compiled-glsl-name compiled-fn)
                            :args arg-irs)))
           ;; Builtins
           (t
            (or (%analyze-builtin head args form env ctx)
                (%compile-error form "Unknown shader operator, builtin, or function ~S" head-sym))))))
      (t
       (%compile-error form "Unsupported literal or form ~S in shader" form)))))

;;; ---------------------------------------------------------------------------
;;; 10. GLSL ES 3.00 Code Generator
;;; ---------------------------------------------------------------------------

(defun %ir-pure-expr-p (ir)
  "Return true if IR can be emitted inline as a pure GLSL expression without statements."
  (typecase ir
    ((or ir-lit ir-var) t)
    (ir-unary (%ir-pure-expr-p (ir-unary-arg ir)))
    (ir-binary (and (%ir-pure-expr-p (ir-binary-left ir))
                    (%ir-pure-expr-p (ir-binary-right ir))))
    (ir-ctor (every #'%ir-pure-expr-p (ir-ctor-args ir)))
    (ir-swizzle (%ir-pure-expr-p (ir-swizzle-expr ir)))
    (ir-call (every #'%ir-pure-expr-p (ir-call-args ir)))
    (ir-if (and (not (eq (ir-node-type ir) :void))
                (ir-if-else-branch ir)
                (%ir-pure-expr-p (ir-if-test ir))
                (%ir-pure-expr-p (ir-if-then-branch ir))
                (%ir-pure-expr-p (ir-if-else-branch ir))))
    (ir-buf-ref (%ir-pure-expr-p (ir-buf-ref-index-ir ir)))
    (ir-buf-len t)
    (t nil)))

(defun %write-indent (stream indent)
  (dotimes (i indent) (write-char #\Space stream)))

(defun %glsl-binop-str (op)
  (ecase op
    (:add "+") (:sub "-") (:mul "*") (:div "/")
    (:eq "==") (:neq "!=") (:lt "<") (:lte "<=") (:gt ">") (:gte ">=")
    (:and "&&") (:or "||")))

(defun %emit-glsl-expr (ir ctx stream indent)
  "Emit prerequisite statements for IR to STREAM and return a GLSL expression string."
  (etypecase ir
    (ir-lit
     (ecase (ir-node-type ir)
       (:float (%format-glsl-float (ir-lit-value ir)))
       (:int   (format nil "~D" (ir-lit-value ir)))
       (:uint  (format nil "~Du" (logand #xFFFFFFFF (ir-lit-value ir))))
       (:bool  (if (ir-lit-value ir) "true" "false"))))
    (ir-var
     (ir-var-glsl-name ir))
    (ir-unary
     (let ((a (%emit-glsl-expr (ir-unary-arg ir) ctx stream indent)))
       (ecase (ir-unary-op ir)
         (:neg (format nil "(- ~A)" a))
         (:not (format nil "(!~A)" a)))))
    (ir-binary
     (let ((op (ir-binary-op ir)))
       (if (and (member op '(:and :or)) (not (%ir-pure-expr-p (ir-binary-right ir))))
           ;; Short-circuit when RHS emits statements
           (let ((tmp (%fresh-temp-name ctx))
                 (lhs (%emit-glsl-expr (ir-binary-left ir) ctx stream indent)))
             (%write-indent stream indent)
             (format stream "bool ~A = ~A;~%" tmp lhs)
             (%write-indent stream indent)
             (format stream "if (~A~A) {~%" (if (eq op :or) "!" "") tmp)
             (let ((rhs (%emit-glsl-expr (ir-binary-right ir) ctx stream (+ indent 2))))
               (%write-indent stream (+ indent 2))
               (format stream "~A = ~A;~%" tmp rhs))
             (%write-indent stream indent)
             (format stream "}~%")
             tmp)
           (let ((l (%emit-glsl-expr (ir-binary-left ir) ctx stream indent))
                 (r (%emit-glsl-expr (ir-binary-right ir) ctx stream indent)))
             (format nil "(~A ~A ~A)" l (%glsl-binop-str op) r)))))
    (ir-ctor
     (let ((arg-strs (mapcar (lambda (a) (%emit-glsl-expr a ctx stream indent))
                             (ir-ctor-args ir))))
       (format nil "~A(~{~A~^, ~})" (%type-glsl-name (ir-ctor-target-type ir)) arg-strs)))
    (ir-swizzle
     (let* ((base-ir (ir-swizzle-expr ir))
            (base (%emit-glsl-expr base-ir ctx stream indent)))
       (if (ir-var-p base-ir)
           (format nil "~A.~A" base (ir-swizzle-components ir))
           (format nil "(~A).~A" base (ir-swizzle-components ir)))))
    (ir-call
     (let ((arg-strs (mapcar (lambda (a) (%emit-glsl-expr a ctx stream indent))
                             (ir-call-args ir)))
           (es100-p (eq (compile-ctx-version ctx) :es100)))
       (cond
         ((and (eq (ir-call-kind ir) :builtin) (eq (ir-call-name ir) :tex-size))
          (format nil "textureSize(~A, 0)" (first arg-strs)))
         ((and (eq (ir-call-kind ir) :builtin)
               (member (ir-call-name ir) '(:imod :bit-and :bit-or :bit-xor :shl :shr)))
          (format nil "(~A ~A ~A)" (first arg-strs) (ir-call-glsl-name ir) (second arg-strs)))
         ((and (eq (ir-call-kind ir) :builtin) (eq (ir-call-name ir) :bit-not))
          (format nil "(~~~A)" (first arg-strs)))
         ((and es100-p (eq (ir-call-kind ir) :builtin) (eq (ir-call-name ir) :trunc))
          (let ((a (first arg-strs)))
            (format nil "(sign(~A) * floor(abs(~A)))" a a)))
         ((and es100-p (eq (ir-call-kind ir) :builtin) (eq (ir-call-name ir) :round))
          (format nil "floor((~A) + 0.5)" (first arg-strs)))
         (t
          (format nil "~A(~{~A~^, ~})" (ir-call-glsl-name ir) arg-strs)))))
    (ir-let
     (dolist (b (ir-let-bindings ir))
       (let* ((glsl-name (second b))
              (ty (third b))
              (init-ir (fourth b))
              (bprec (fifth b))
              (init-expr (%emit-glsl-expr init-ir ctx stream indent)))
         (%write-indent stream indent)
         (if bprec
             (format stream "~A ~A ~A = ~A;~%"
                     (%precision-glsl-name bprec) (%type-glsl-name ty) glsl-name init-expr)
             (format stream "~A ~A = ~A;~%" (%type-glsl-name ty) glsl-name init-expr))))
     (let ((forms (ir-let-body ir)))
       (loop for tail on forms do
         (if (null (cdr tail))
             (return (if (eq (ir-node-type ir) :void)
                         (progn (%emit-glsl-stmt (car tail) ctx stream indent) "")
                         (%emit-glsl-expr (car tail) ctx stream indent)))
             (%emit-glsl-stmt (car tail) ctx stream indent)))))
    (ir-progn
     (let ((forms (ir-progn-forms ir)))
       (if (null forms)
           ""
           (loop for tail on forms do
             (if (null (cdr tail))
                 (return (if (eq (ir-node-type ir) :void)
                             (progn (%emit-glsl-stmt (car tail) ctx stream indent) "")
                             (%emit-glsl-expr (car tail) ctx stream indent)))
                 (%emit-glsl-stmt (car tail) ctx stream indent))))))
    (ir-set
     (let ((target-str (%emit-glsl-expr (ir-set-target ir) ctx stream indent))
           (val-str (%emit-glsl-expr (ir-set-value ir) ctx stream indent)))
       (%write-indent stream indent)
       (format stream "~A = ~A;~%" target-str val-str)
       target-str))
    (ir-if
     (let ((ty (ir-node-type ir))
           (test-str (%emit-glsl-expr (ir-if-test ir) ctx stream indent)))
       (cond
         ((eq ty :void)
          (%write-indent stream indent)
          (format stream "if (~A) {~%" test-str)
          (%emit-glsl-stmt (ir-if-then-branch ir) ctx stream (+ indent 2))
          (%write-indent stream indent)
          (if (ir-if-else-branch ir)
              (progn
                (format stream "} else {~%")
                (%emit-glsl-stmt (ir-if-else-branch ir) ctx stream (+ indent 2))
                (%write-indent stream indent)
                (format stream "}~%"))
              (format stream "}~%"))
          "")
         ((and (%ir-pure-expr-p (ir-if-then-branch ir))
               (%ir-pure-expr-p (ir-if-else-branch ir)))
          (let ((then-s (%emit-glsl-expr (ir-if-then-branch ir) ctx stream indent))
                (else-s (%emit-glsl-expr (ir-if-else-branch ir) ctx stream indent)))
            (format nil "(~A ? ~A : ~A)" test-str then-s else-s)))
         (t
          (let ((tmp (%fresh-temp-name ctx)))
            (%write-indent stream indent)
            (format stream "~A ~A;~%" (%type-glsl-name ty) tmp)
            (%write-indent stream indent)
            (format stream "if (~A) {~%" test-str)
            (let ((then-s (%emit-glsl-expr (ir-if-then-branch ir) ctx stream (+ indent 2))))
              (%write-indent stream (+ indent 2))
              (format stream "~A = ~A;~%" tmp then-s))
            (%write-indent stream indent)
            (format stream "} else {~%")
            (let ((else-s (%emit-glsl-expr (ir-if-else-branch ir) ctx stream (+ indent 2))))
              (%write-indent stream (+ indent 2))
              (format stream "~A = ~A;~%" tmp else-s))
            (%write-indent stream indent)
            (format stream "}~%")
            tmp)))))
    (ir-for
     (let ((v (ir-for-var-glsl ir))
           (s (ir-for-start ir))
           (e (ir-for-end ir))
           (st (ir-for-step ir)))
       (%write-indent stream indent)
       (format stream "for (int ~A = ~D; ~A ~A ~D; ~A) {~%"
               v s v (if (plusp st) "<" ">") e
               (cond ((= st 1) (format nil "~A++" v))
                     ((= st -1) (format nil "~A--" v))
                     (t (format nil "~A += ~D" v st))))
       (dolist (bf (ir-for-body ir))
         (%emit-glsl-stmt bf ctx stream (+ indent 2)))
       (%write-indent stream indent)
       (format stream "}~%")
       ""))
    (ir-while
     (let ((test-str (%emit-glsl-expr (ir-while-test ir) ctx stream indent)))
       (%write-indent stream indent)
       (format stream "while (~A) {~%" test-str)
       (dolist (bf (ir-while-body ir))
         (%emit-glsl-stmt bf ctx stream (+ indent 2)))
       (%write-indent stream indent)
       (format stream "}~%")
       ""))
    (ir-break
     (%write-indent stream indent)
     (format stream "break;~%")
     "")
    (ir-continue
     (%write-indent stream indent)
     (format stream "continue;~%")
     "")
    (ir-discard
     (%write-indent stream indent)
     (format stream "discard;~%")
     "")
    (ir-buf-ref
     (let ((idx-s (%emit-glsl-expr (ir-buf-ref-index-ir ir) ctx stream indent)))
       (format nil "~A[~A]" (ir-buf-ref-buf-glsl ir) idx-s)))
    (ir-buf-len
     (format nil "uint(~A.length())" (ir-buf-len-buf-glsl ir)))
    (ir-barrier
     (%write-indent stream indent)
     (format stream "~A;~%"
             (ecase (ir-barrier-kind ir)
               (:workgroup "barrier()")
               (:buffer "memoryBarrierBuffer()")
               (:memory "memoryBarrier()")))
     "")
    (ir-atomic
     (let ((t-s (%emit-glsl-expr (ir-atomic-target-ir ir) ctx stream indent))
           (v-s (%emit-glsl-expr (ir-atomic-val-ir ir) ctx stream indent)))
       (format nil "~A(~A, ~A)" (ir-atomic-glsl-name ir) t-s v-s)))))

(defun %emit-glsl-stmt (ir ctx stream indent)
  (typecase ir
    ((or ir-let ir-progn ir-set ir-if ir-for ir-while ir-break ir-continue ir-discard ir-barrier)
     (%emit-glsl-expr ir ctx stream indent))
    (t
     (let ((expr (%emit-glsl-expr ir ctx stream indent)))
       (when (plusp (length expr))
         (%write-indent stream indent)
         (format stream "~A;~%" expr))))))

(defun %precision-glsl-name (prec)
  (ecase prec
    (:highp "highp")
    (:mediump "mediump")
    (:lowp "lowp")))

(defun %emit-glsl-program (root-ir ctx uniform-specs &key (premultiply t) (clamp t))
  (let* ((es100-p (eq (compile-ctx-version ctx) :es100))
         (prec (%precision-glsl-name (compile-ctx-precision ctx)))
         (outputs (compile-ctx-outputs ctx))
         (varyings (compile-ctx-varyings ctx))
         (out-var (if es100-p "gl_FragColor" "fragColor")))
    (with-output-to-string (s)
      (if es100-p
          (progn
            (format s "#version 100~%")
            (format s "precision ~A float;~%" prec)
            (format s "precision ~A int;~%~%" prec)
            (format s "varying vec2 v_uv;~%")
            (dolist (v varyings)
              (unless (string= (shader-varying-glsl-name v) "v_uv")
                (format s "varying ~A ~A;~%" (%type-glsl-name (shader-varying-type v))
                        (shader-varying-glsl-name v))))
            (format s "~%"))
          (progn
            (format s "#version 300 es~%")
            (format s "precision ~A float;~%" prec)
            (format s "precision ~A int;~%~%" prec)
            (format s "in vec2 v_uv;~%")
            (dolist (v varyings)
              (unless (string= (shader-varying-glsl-name v) "v_uv")
                (format s "in ~A ~A;~%" (%type-glsl-name (shader-varying-type v))
                        (shader-varying-glsl-name v))))
            (if outputs
                (loop for (nil oglsl oty) in outputs
                      for loc from 0 do
                        (format s "layout(location = ~D) out ~A ~A;~%" loc (%type-glsl-name oty) oglsl))
                (format s "out vec4 fragColor;~%"))
            (format s "~%")))
      ;; A float precision declaration does not apply to sampler results.
      ;; Preserve the requested precision when decoding packed texture data.
      (when (find :sampler2d uniform-specs :key #'shader-uniform-type)
        (format s "precision ~A sampler2D;~%~%" prec))
      (format s "uniform vec2 u_resolution;~%")
      (format s "uniform float u_time;~%")
      (format s "uniform float u_scale;~%")
      (format s "uniform vec4 u_mouse;~%")
      (dolist (u uniform-specs)
        (if (shader-uniform-precision u)
            (format s "uniform ~A ~A ~A;~%"
                    (%precision-glsl-name (shader-uniform-precision u))
                    (%type-glsl-name (shader-uniform-type u))
                    (shader-uniform-glsl-name u))
            (format s "uniform ~A ~A;~%"
                    (%type-glsl-name (shader-uniform-type u))
                    (shader-uniform-glsl-name u))))
      (format s "~%")
      ;; Helper functions in topological order
      (dolist (fn-ir (reverse (compile-ctx-fn-order ctx)))
        (format s "~A ~A("
                (%type-glsl-name (ir-fn-compiled-return-type fn-ir))
                (ir-fn-compiled-glsl-name fn-ir))
        (loop for tail on (ir-fn-compiled-params fn-ir) do
          (destructuring-bind (pkey pglsl pty) (car tail)
            (declare (ignore pkey))
            (format s "~A ~A~@[, ~]" (%type-glsl-name pty) pglsl (not (null (cdr tail))))))
        (format s ") {~%")
        (if (eq (ir-fn-compiled-return-type fn-ir) :void)
            (%emit-glsl-stmt (ir-fn-compiled-body-ir fn-ir) ctx s 2)
            (let ((res (%emit-glsl-expr (ir-fn-compiled-body-ir fn-ir) ctx s 2)))
              (format s "  return ~A;~%" res)))
        (format s "}~%~%"))
      ;; Main fragment entry point
      (format s "void main() {~%")
      (format s "  vec2 uv = v_uv;~%")
      (format s "  vec2 frag_coord = uv * u_resolution;~%")
      (if outputs
          (%emit-glsl-stmt root-ir ctx s 2)
          (let ((res (%emit-glsl-expr root-ir ctx s 2)))
            (if clamp
                (format s "  vec4 _glisp_out = clamp((~A), 0.0, 1.0);~%" res)
                (format s "  vec4 _glisp_out = (~A);~%" res))
            (if premultiply
                (format s "  ~A = vec4(_glisp_out.rgb * _glisp_out.a, _glisp_out.a);~%" out-var)
                (format s "  ~A = _glisp_out;~%" out-var))))
      (format s "}~%"))))

;;; ---------------------------------------------------------------------------
;;; 11. Pure-CL CPU Fallback Runtime & Compiled Evaluator
;;; ---------------------------------------------------------------------------

(declaim (inline %f %s-clamp %s-fract %s-mod %s-sign %s-step %s-smoothstep %s-mix
                 %s-div %s-sqrt %s-inversesqrt %s-log %s-log2 %s-exp %s-exp2 %s-pow))

(defun %f (x) (float x 1.0f0))

(defun %s-clamp (x lo hi)
  (let ((xf (%f x)) (lf (%f lo)) (hf (%f hi)))
    (max lf (min hf xf))))

(defun %s-fract (x)
  (let ((xf (%f x)))
    (- xf (the single-float (values (ffloor xf))))))

(defun %s-mod (x y)
  (let ((xf (%f x)) (yf (%f y)))
    (if (= yf 0.0f0) 0.0f0 (- xf (* yf (the single-float (values (ffloor (/ xf yf)))))))))

(defun %s-sign (x)
  (let ((xf (%f x)))
    (cond ((> xf 0.0f0) 1.0f0) ((< xf 0.0f0) -1.0f0) (t 0.0f0))))

(defun %s-step (edge x)
  (if (< (%f x) (%f edge)) 0.0f0 1.0f0))

(defun %s-smoothstep (e0 e1 x)
  (let* ((a (%f e0)) (b (%f e1)) (d (- b a))
         (u (if (= d 0.0f0) 0.0f0 (/ (- (%f x) a) d)))
         (c (max 0.0f0 (min 1.0f0 u))))
    (* c c (- 3.0f0 (* 2.0f0 c)))))

(defun %s-mix (a b f)
  (let ((af (%f a)) (bf (%f b)) (ff (%f f)))
    (+ (* af (- 1.0f0 ff)) (* bf ff))))

(defun %s-div (a b)
  (let ((bf (%f b)))
    (if (= bf 0.0f0) 0.0f0 (/ (%f a) bf))))

(defun %s-sqrt (x)
  (the single-float (sqrt (max 0.0f0 (%f x)))))

(defun %s-inversesqrt (x)
  (/ 1.0f0 (the single-float (sqrt (max 1.0f-12 (%f x))))))

(defun %s-log (x)
  (float (log (max 1.0f-12 (%f x))) 1.0f0))

(defun %s-log2 (x)
  (float (log (max 1.0f-12 (%f x)) 2.0f0) 1.0f0))

(defun %s-exp (x)
  (float (exp (max -80.0f0 (min 80.0f0 (%f x)))) 1.0f0))

(defun %s-exp2 (x)
  (float (expt 2.0f0 (max -80.0f0 (min 80.0f0 (%f x)))) 1.0f0))

(defun %s-pow (x y)
  (let ((xf (%f x)) (yf (%f y)))
    (cond
      ((> xf 0.0f0) (float (expt xf yf) 1.0f0))
      ((= xf 0.0f0) (if (> yf 0.0f0) 0.0f0 1.0f0))
      (t (float (expt (abs xf) yf) 1.0f0)))))

(defun %copy-if-vec (v)
  (if (arrayp v) (copy-seq v) v))

(defun %v2 (x y)
  (let ((a (make-array 2 :element-type 'single-float)))
    (setf (aref a 0) (%f x) (aref a 1) (%f y))
    a))

(defun %v3 (x y z)
  (let ((a (make-array 3 :element-type 'single-float)))
    (setf (aref a 0) (%f x) (aref a 1) (%f y) (aref a 2) (%f z))
    a))

(defun %v4 (x y z w)
  (let ((a (make-array 4 :element-type 'single-float)))
    (setf (aref a 0) (%f x) (aref a 1) (%f y) (aref a 2) (%f z) (aref a 3) (%f w))
    a))

(defun %flatten-fargs (args)
  (let ((out nil))
    (dolist (a args)
      (cond
        ((arrayp a)
         (dotimes (i (length a))
           (push (let ((e (aref a i)))
                   (cond ((numberp e) (%f e)) (e 1.0f0) (t 0.0f0)))
                 out)))
        ((numberp a) (push (%f a) out))
        (a (push 1.0f0 out))
        (t (push 0.0f0 out))))
    (nreverse out)))

(defun %flatten-iargs (args)
  (let ((out nil))
    (dolist (a args)
      (cond
        ((arrayp a)
         (dotimes (i (length a))
           (let ((e (aref a i)))
             (push (cond ((integerp e) e) ((numberp e) (truncate e)) (e 1) (t 0)) out))))
        ((integerp a) (push a out))
        ((numberp a) (push (truncate a) out))
        (a (push 1 out))
        (t (push 0 out))))
    (nreverse out)))

(defun %flatten-bargs (args)
  (let ((out nil))
    (dolist (a args)
      (cond
        ((arrayp a)
         (dotimes (i (length a))
           (let ((e (aref a i)))
             (push (cond ((numberp e) (not (zerop e))) (t (not (null e)))) out))))
        ((numberp a) (push (not (zerop a)) out))
        (t (push (not (null a)) out))))
    (nreverse out)))

(defun %cpu-ctor (target-type &rest args)
  (cond
    ((eq target-type :float)
     (let ((a (first args)))
       (cond ((arrayp a) (%f (aref a 0)))
             ((numberp a) (%f a))
             (a 1.0f0)
             (t 0.0f0))))
    ((eq target-type :int)
     (let ((a (first args)))
       (cond ((arrayp a) (truncate (aref a 0)))
             ((integerp a) a)
             ((numberp a) (truncate a))
             (a 1)
             (t 0))))
    ((eq target-type :bool)
     (let ((a (first args)))
       (cond ((arrayp a) (let ((e (aref a 0))) (if (numberp e) (not (zerop e)) (not (null e)))))
             ((numberp a) (not (zerop a)))
             (t (not (null a))))))
    ((member target-type '(:vec2 :vec3 :vec4))
     (let* ((n (%type-arity target-type))
            (res (make-array n :element-type 'single-float :initial-element 0.0f0)))
       (if (and (= (length args) 1) (not (arrayp (first args))))
           (let ((fv (let ((x (first args))) (cond ((numberp x) (%f x)) (x 1.0f0) (t 0.0f0)))))
             (dotimes (i n res) (setf (aref res i) fv)))
           (let ((flat (%flatten-fargs args)))
             (dotimes (i (min n (length flat)) res)
               (setf (aref res i) (nth i flat)))))))
    ((member target-type '(:ivec2 :ivec3 :ivec4))
     (let* ((n (%type-arity target-type))
            (res (make-array n :element-type 'fixnum :initial-element 0)))
       (if (and (= (length args) 1) (not (arrayp (first args))))
           (let ((iv (let ((x (first args))) (cond ((numberp x) (truncate x)) (x 1) (t 0)))))
             (dotimes (i n res) (setf (aref res i) iv)))
           (let ((flat (%flatten-iargs args)))
             (dotimes (i (min n (length flat)) res)
               (setf (aref res i) (nth i flat)))))))
    ((member target-type '(:bvec2 :bvec3 :bvec4))
     (let* ((n (%type-arity target-type))
            (res (make-array n :initial-element nil)))
       (if (and (= (length args) 1) (not (arrayp (first args))))
           (let ((bv (let ((x (first args))) (if (numberp x) (not (zerop x)) (not (null x))))))
             (dotimes (i n res) (setf (aref res i) bv)))
           (let ((flat (%flatten-bargs args)))
             (dotimes (i (min n (length flat)) res)
               (setf (aref res i) (nth i flat)))))))
    ((%matrix-type-p target-type)
     (let* ((dim (%matrix-dim target-type))
            (n (* dim dim))
            (res (make-array n :element-type 'single-float :initial-element 0.0f0)))
       (cond
         ;; Diagonal scalar constructor (matN s)
         ((and (= (length args) 1) (numberp (first args)))
          (let ((s (%f (first args))))
            (dotimes (i dim res)
              (setf (aref res (+ (* i dim) i)) s))))
         ;; Matrix-to-matrix resize constructor
         ((and (= (length args) 1) (arrayp (first args))
               (member (length (first args)) '(4 9 16)))
          (let* ((src (first args))
                 (sdim (isqrt (length src)))
                 (m (min dim sdim)))
            (dotimes (i dim)
              (setf (aref res (+ (* i dim) i)) 1.0f0))
            (dotimes (c m res)
              (dotimes (r m)
                (setf (aref res (+ (* c dim) r)) (aref src (+ (* c sdim) r)))))))
         (t
          (let ((flat (%flatten-fargs args)))
            (dotimes (i (min n (length flat)) res)
              (setf (aref res i) (nth i flat))))))))
    (t (first args))))

(defun %cpu-swiz-get (vec indices res-type)
  (if (null (cdr indices))
      (aref vec (car indices))
      (let* ((n (length indices))
             (base (%type-scalar-base res-type))
             (out (ecase base
                    (:float (make-array n :element-type 'single-float))
                    (:int   (make-array n :element-type 'fixnum))
                    (:bool  (make-array n)))))
        (loop for idx in indices
              for k from 0 do
                (setf (aref out k) (aref vec idx)))
        out)))

(defun %cpu-swiz-set (vec indices val)
  (if (null (cdr indices))
      (setf (aref vec (car indices)) val)
      (loop for idx in indices
            for k from 0 do
              (setf (aref vec idx) (aref val k))))
  val)

(defun %cpu-vec-unary (fn a int-p)
  (if (arrayp a)
      (let* ((n (length a))
             (out (if int-p
                      (make-array n :element-type 'fixnum)
                      (make-array n :element-type 'single-float))))
        (dotimes (i n out)
          (setf (aref out i) (funcall fn (aref a i)))))
      (funcall fn a)))

(defun %cpu-vec-binary (fn a b int-p)
  (cond
    ((and (arrayp a) (arrayp b))
     (let* ((n (length a))
            (out (if int-p
                     (make-array n :element-type 'fixnum)
                     (make-array n :element-type 'single-float))))
       (dotimes (i n out)
         (setf (aref out i) (funcall fn (aref a i) (aref b i))))))
    ((arrayp a)
     (let* ((n (length a))
            (out (if int-p
                     (make-array n :element-type 'fixnum)
                     (make-array n :element-type 'single-float))))
       (dotimes (i n out)
         (setf (aref out i) (funcall fn (aref a i) b)))))
    ((arrayp b)
     (let* ((n (length b))
            (out (if int-p
                     (make-array n :element-type 'fixnum)
                     (make-array n :element-type 'single-float))))
       (dotimes (i n out)
         (setf (aref out i) (funcall fn a (aref b i))))))
    (t (funcall fn a b))))

(defun %cpu-vec-ternary (fn a b c int-p)
  (let ((n (cond ((arrayp a) (length a))
                 ((arrayp b) (length b))
                 ((arrayp c) (length c))
                 (t 0))))
    (if (zerop n)
        (funcall fn a b c)
        (let ((out (if int-p
                       (make-array n :element-type 'fixnum)
                       (make-array n :element-type 'single-float))))
          (dotimes (i n out)
            (setf (aref out i)
                  (funcall fn
                           (if (arrayp a) (aref a i) a)
                           (if (arrayp b) (aref b i) b)
                           (if (arrayp c) (aref c i) c))))))))

(defun %cpu-mat-vec-mul (m v dim)
  (let ((out (make-array dim :element-type 'single-float :initial-element 0.0f0)))
    (dotimes (r dim out)
      (let ((sum 0.0f0))
        (dotimes (c dim)
          (incf sum (* (aref m (+ (* c dim) r)) (aref v c))))
        (setf (aref out r) sum)))))

(defun %cpu-vec-mat-mul (v m dim)
  (let ((out (make-array dim :element-type 'single-float :initial-element 0.0f0)))
    (dotimes (c dim out)
      (let ((sum 0.0f0))
        (dotimes (r dim)
          (incf sum (* (aref v r) (aref m (+ (* c dim) r)))))
        (setf (aref out c) sum)))))

(defun %cpu-mat-mat-mul (a b dim)
  (let ((out (make-array (* dim dim) :element-type 'single-float :initial-element 0.0f0)))
    (dotimes (c dim out)
      (dotimes (r dim)
        (let ((sum 0.0f0))
          (dotimes (k dim)
            (incf sum (* (aref a (+ (* k dim) r)) (aref b (+ (* c dim) k)))))
          (setf (aref out (+ (* c dim) r)) sum))))))

(defun %cpu-dot (a b)
  (if (arrayp a)
      (let ((sum 0.0f0))
        (dotimes (i (length a) sum)
          (incf sum (* (aref a i) (aref b i)))))
      (* (%f a) (%f b))))

(defun %cpu-length (a)
  (%s-sqrt (%cpu-dot a a)))

(defun %cpu-distance (a b)
  (%cpu-length (%cpu-vec-binary #'- a b nil)))

(defun %cpu-normalize (a)
  (let ((len (%cpu-length a)))
    (if (< len 1.0f-12)
        (if (arrayp a)
            (make-array (length a) :element-type 'single-float :initial-element 0.0f0)
            0.0f0)
        (%cpu-vec-binary #'/ a len nil))))

(defun %cpu-cross (a b)
  (%v3 (- (* (aref a 1) (aref b 2)) (* (aref a 2) (aref b 1)))
       (- (* (aref a 2) (aref b 0)) (* (aref a 0) (aref b 2)))
       (- (* (aref a 0) (aref b 1)) (* (aref a 1) (aref b 0)))))

(defun %cpu-reflect (i n)
  (let ((d (* 2.0f0 (%cpu-dot n i))))
    (%cpu-vec-binary #'- i (%cpu-vec-binary #'* n d nil) nil)))

(defun %cpu-refract (i n eta)
  (let* ((ef (%f eta))
         (ni (%cpu-dot n i))
         (k (- 1.0f0 (* ef ef (- 1.0f0 (* ni ni))))))
    (if (< k 0.0f0)
        (if (arrayp i)
            (make-array (length i) :element-type 'single-float :initial-element 0.0f0)
            0.0f0)
        (let ((scale (+ (* ef ni) (%s-sqrt k))))
          (%cpu-vec-binary #'- (%cpu-vec-binary #'* i ef nil)
                           (%cpu-vec-binary #'* n scale nil) nil)))))

(defun %cpu-faceforward (n i nref)
  (if (< (%cpu-dot nref i) 0.0f0)
      (%copy-if-vec n)
      (%cpu-vec-unary #'- n nil)))

(defun %cpu-eq (a b)
  (if (and (arrayp a) (arrayp b))
      (and (= (length a) (length b))
           (loop for i below (length a) always (equalp (aref a i) (aref b i))))
      (equalp a b)))

(defun %cpu-builtin-call (name res-type &rest args)
  (let ((int-p (%int-gen-type-p res-type)))
    (case name
      (:abs (%cpu-vec-unary #'abs (first args) int-p))
      (:sign (%cpu-vec-unary (if int-p
                                 (lambda (x) (cond ((> x 0) 1) ((< x 0) -1) (t 0)))
                                 #'%s-sign)
                             (first args) int-p))
      (:floor (%cpu-vec-unary (lambda (x) (the single-float (values (ffloor (%f x))))) (first args) nil))
      (:ceil (%cpu-vec-unary (lambda (x) (the single-float (values (fceiling (%f x))))) (first args) nil))
      (:fract (%cpu-vec-unary #'%s-fract (first args) nil))
      (:trunc (%cpu-vec-unary (lambda (x) (the single-float (values (ftruncate (%f x))))) (first args) nil))
      (:round (%cpu-vec-unary (lambda (x) (the single-float (values (fround (%f x))))) (first args) nil))
      (:sin (%cpu-vec-unary (lambda (x) (float (sin (%f x)) 1.0f0)) (first args) nil))
      (:cos (%cpu-vec-unary (lambda (x) (float (cos (%f x)) 1.0f0)) (first args) nil))
      (:tan (%cpu-vec-unary (lambda (x) (float (tan (%f x)) 1.0f0)) (first args) nil))
      (:asin (%cpu-vec-unary (lambda (x) (float (asin (max -1.0f0 (min 1.0f0 (%f x)))) 1.0f0)) (first args) nil))
      (:acos (%cpu-vec-unary (lambda (x) (float (acos (max -1.0f0 (min 1.0f0 (%f x)))) 1.0f0)) (first args) nil))
      (:atan (if (= (length args) 1)
                 (%cpu-vec-unary (lambda (x) (float (atan (%f x)) 1.0f0)) (first args) nil)
                 (%cpu-vec-binary (lambda (y x)
                                    (let ((yf (%f y)) (xf (%f x)))
                                      (if (and (= yf 0.0f0) (= xf 0.0f0)) 0.0f0 (float (atan yf xf) 1.0f0))))
                                  (first args) (second args) nil)))
      (:sinh (%cpu-vec-unary (lambda (x) (float (sinh (max -40.0f0 (min 40.0f0 (%f x)))) 1.0f0)) (first args) nil))
      (:cosh (%cpu-vec-unary (lambda (x) (float (cosh (max -40.0f0 (min 40.0f0 (%f x)))) 1.0f0)) (first args) nil))
      (:tanh (%cpu-vec-unary (lambda (x) (float (tanh (%f x)) 1.0f0)) (first args) nil))
      (:exp (%cpu-vec-unary #'%s-exp (first args) nil))
      (:log (%cpu-vec-unary #'%s-log (first args) nil))
      (:exp2 (%cpu-vec-unary #'%s-exp2 (first args) nil))
      (:log2 (%cpu-vec-unary #'%s-log2 (first args) nil))
      (:sqrt (%cpu-vec-unary #'%s-sqrt (first args) nil))
      (:inversesqrt (%cpu-vec-unary #'%s-inversesqrt (first args) nil))
      ((:dfdx :dfdy :fwidth)
       (if (arrayp (first args))
           (make-array (length (first args)) :element-type 'single-float :initial-element 0.0f0)
           0.0f0))
      (:min (%cpu-vec-binary #'min (first args) (second args) int-p))
      (:max (%cpu-vec-binary #'max (first args) (second args) int-p))
      (:mod (%cpu-vec-binary #'%s-mod (first args) (second args) nil))
      (:pow (%cpu-vec-binary #'%s-pow (first args) (second args) nil))
      (:step (%cpu-vec-binary #'%s-step (first args) (second args) nil))
      (:clamp (%cpu-vec-ternary (if int-p
                                    (lambda (x lo hi) (max lo (min hi x)))
                                    #'%s-clamp)
                                (first args) (second args) (third args) int-p))
      (:mix (%cpu-vec-ternary #'%s-mix (first args) (second args) (third args) nil))
      (:smoothstep (%cpu-vec-ternary #'%s-smoothstep (first args) (second args) (third args) nil))
      (:length (%cpu-length (first args)))
      (:distance (%cpu-distance (first args) (second args)))
      (:dot (%cpu-dot (first args) (second args)))
      (:cross (%cpu-cross (first args) (second args)))
      (:normalize (%cpu-normalize (first args)))
      (:reflect (%cpu-reflect (first args) (second args)))
      (:radians (%cpu-vec-unary (lambda (x) (* (%f x) #.(float (/ pi 180.0d0) 1.0f0))) (first args) nil))
      (:degrees (%cpu-vec-unary (lambda (x) (* (%f x) #.(float (/ 180.0d0 pi) 1.0f0))) (first args) nil))
      (:imod (%cpu-vec-binary (lambda (a b) (if (zerop b) 0 (rem a b))) (first args) (second args) t))
      (:any (and (some #'identity (first args)) t))
      (:all (and (every #'identity (first args)) t))
      (:transpose
       (let* ((m (first args))
              (dim (isqrt (length m)))
              (out (make-array (* dim dim) :element-type 'single-float :initial-element 0.0f0)))
         (dotimes (c dim out)
           (dotimes (r dim)
             (setf (aref out (+ (* r dim) c)) (aref m (+ (* c dim) r)))))))
      (:determinant
       (let* ((m (first args))
              (len (length m)))
         (ecase len
           (4 (- (* (aref m 0) (aref m 3)) (* (aref m 2) (aref m 1))))
           (9 (let ((a (aref m 0)) (b (aref m 3)) (c (aref m 6))
                    (d (aref m 1)) (e (aref m 4)) (f (aref m 7))
                    (g (aref m 2)) (h (aref m 5)) (i (aref m 8)))
                (+ (* a (- (* e i) (* f h)))
                   (- (* b (- (* d i) (* f g))))
                   (* c (- (* d h) (* e g))))))
           (16 ;; 4x4 cofactor expansion along row 0
            (flet ((det3 (m00 m01 m02 m10 m11 m12 m20 m21 m22)
                     (+ (* m00 (- (* m11 m22) (* m12 m21)))
                        (- (* m01 (- (* m10 m22) (* m12 m20))))
                        (* m02 (- (* m10 m21) (* m11 m20))))))
              (let ((c0 (det3 (aref m 5) (aref m 9) (aref m 13)
                              (aref m 6) (aref m 10) (aref m 14)
                              (aref m 7) (aref m 11) (aref m 15)))
                    (c1 (det3 (aref m 1) (aref m 9) (aref m 13)
                              (aref m 2) (aref m 10) (aref m 14)
                              (aref m 3) (aref m 11) (aref m 15)))
                    (c2 (det3 (aref m 1) (aref m 5) (aref m 13)
                              (aref m 2) (aref m 6) (aref m 14)
                              (aref m 3) (aref m 7) (aref m 15)))
                    (c3 (det3 (aref m 1) (aref m 5) (aref m 9)
                              (aref m 2) (aref m 6) (aref m 10)
                              (aref m 3) (aref m 7) (aref m 11))))
                (+ (* (aref m 0) c0) (- (* (aref m 4) c1))
                   (* (aref m 8) c2) (- (* (aref m 12) c3)))))))))
      (:inverse
       (let* ((m (first args))
              (len (length m)))
         (ecase len
           (4 (let* ((det (- (* (aref m 0) (aref m 3)) (* (aref m 2) (aref m 1))))
                     (inv (if (< (abs det) 1.0f-12) 0.0f0 (/ 1.0f0 det)))
                     (out (make-array 4 :element-type 'single-float)))
                (setf (aref out 0) (* (aref m 3) inv)
                      (aref out 1) (* (- (aref m 1)) inv)
                      (aref out 2) (* (- (aref m 2)) inv)
                      (aref out 3) (* (aref m 0) inv))
                out))
           (9 (let* ((a (aref m 0)) (b (aref m 3)) (c (aref m 6))
                     (d (aref m 1)) (e (aref m 4)) (f (aref m 7))
                     (g (aref m 2)) (h (aref m 5)) (i (aref m 8))
                     (c00 (- (* e i) (* f h))) (c01 (- (- (* d i) (* f g)))) (c02 (- (* d h) (* e g)))
                     (c10 (- (- (* b i) (* c h)))) (c11 (- (* a i) (* c g))) (c12 (- (- (* a h) (* b g))))
                     (c20 (- (* b f) (* c e))) (c21 (- (- (* a f) (* c d)))) (c22 (- (* a e) (* b d)))
                     (det (+ (* a c00) (* b c01) (* c c02)))
                     (inv (if (< (abs det) 1.0f-12) 0.0f0 (/ 1.0f0 det)))
                     (out (make-array 9 :element-type 'single-float)))
                (setf (aref out 0) (* c00 inv) (aref out 3) (* c10 inv) (aref out 6) (* c20 inv)
                      (aref out 1) (* c01 inv) (aref out 4) (* c11 inv) (aref out 7) (* c21 inv)
                      (aref out 2) (* c02 inv) (aref out 5) (* c12 inv) (aref out 8) (* c22 inv))
                out))
           (16 ;; Gauss-Jordan 4x4 inverse
            (let ((a (make-array '(4 8) :element-type 'single-float :initial-element 0.0f0)))
              (dotimes (r 4)
                (dotimes (c 4)
                  (setf (aref a r c) (aref m (+ (* c 4) r))))
                (setf (aref a r (+ r 4)) 1.0f0))
              (dotimes (p 4)
                (let ((piv (aref a p p)))
                  (when (> (abs piv) 1.0f-12)
                    (let ((invp (/ 1.0f0 piv)))
                      (dotimes (c 8) (setf (aref a p c) (* (aref a p c) invp)))
                      (dotimes (r 4)
                        (unless (= r p)
                          (let ((f (aref a r p)))
                            (dotimes (c 8)
                              (decf (aref a r c) (* f (aref a p c)))))))))))
              (let ((out (make-array 16 :element-type 'single-float)))
                (dotimes (c 4 out)
                  (dotimes (r 4)
                    (setf (aref out (+ (* c 4) r)) (aref a r (+ c 4)))))))))))
      (:refract (%cpu-refract (first args) (second args) (third args)))
      (:faceforward (%cpu-faceforward (first args) (second args) (third args)))
      ((:sample :texture-lod)
       (let ((sampler (first args))
             (uv (second args)))
         (cond
           ((shader-sampler-p sampler)
            (let ((fn (shader-sampler-fn sampler)))
              (if (functionp fn)
                  (funcall fn (aref uv 0) (aref uv 1))
                  (%v4 0.0f0 0.0f0 0.0f0 1.0f0))))
           ((functionp sampler)
            (funcall sampler (aref uv 0) (aref uv 1)))
           (t (%v4 0.0f0 0.0f0 0.0f0 1.0f0)))))
      (:texel-fetch
       (let ((sampler (first args))
             (iv (second args)))
         (cond
           ((shader-sampler-p sampler)
            (let ((tfn (shader-sampler-texel-fn sampler))
                  (fn (shader-sampler-fn sampler))
                  (ix (aref iv 0))
                  (iy (aref iv 1)))
              (cond
                ((functionp tfn) (funcall tfn ix iy))
                ((functionp fn)
                 (funcall fn
                          (/ (+ (float ix 1.0f0) 0.5f0) (float (max 1 (shader-sampler-width sampler)) 1.0f0))
                          (/ (+ (float iy 1.0f0) 0.5f0) (float (max 1 (shader-sampler-height sampler)) 1.0f0))))
                (t (%v4 0.0f0 0.0f0 0.0f0 1.0f0)))))
           ((functionp sampler)
            (funcall sampler (float (aref iv 0) 1.0f0) (float (aref iv 1) 1.0f0)))
           (t (%v4 0.0f0 0.0f0 0.0f0 1.0f0)))))
      (:tex-size
       (let ((sampler (first args))
             (a (make-array 2 :element-type 'fixnum)))
         (if (shader-sampler-p sampler)
             (setf (aref a 0) (shader-sampler-width sampler)
                   (aref a 1) (shader-sampler-height sampler))
             (setf (aref a 0) 1 (aref a 1) 1))
         a))
      (otherwise (error "Unhandled CPU shader builtin ~S" name)))))

(defun %cpu-lookup-uniform (alist key glsl-name ty default)
  (let ((cell (or (assoc key alist :test #'eq)
                  (find-if (lambda (entry)
                             (let ((k (car entry)))
                               (or (and (symbolp k) (eq (%sym-key k) key))
                                   (and (stringp k) (string-equal k glsl-name)))))
                           alist))))
    (if cell
        (%coerce-uniform-value ty (cdr cell))
        (%copy-if-vec default))))

(defvar *cl-loop-break-stack* nil)
(defvar *cl-loop-continue-stack* nil)

(defun %scalar-builtin-form (name args)
  ;; Typed float arguments need neither the vector dispatcher nor its &rest
  ;; list. Use the same domain guards as %CPU-BUILTIN-CALL.
  (case name
    ((:abs :min :max :sin :cos :tan)
     `(,(ecase name (:abs 'abs) (:min 'min) (:max 'max)
                     (:sin 'sin) (:cos 'cos) (:tan 'tan)) ,@args))
    (:floor `(values (ffloor ,@args)))
    (:ceil `(values (fceiling ,@args)))
    (:fract `(%s-fract ,@args))
    (:mod `(%s-mod ,@args))
    (:sqrt `(%s-sqrt ,@args))
    (:inversesqrt `(%s-inversesqrt ,@args))
    (:step `(%s-step ,@args))
    (:sign `(%s-sign ,@args))
    (:mix `(%s-mix ,@args))
    (:clamp `(%s-clamp ,@args))
    (:smoothstep `(%s-smoothstep ,@args))))

(defun %ir->cl (ir var-map fn-map)
  "Translate typed shader IR node into a fast Common Lisp form for SBCL compilation."
  (etypecase ir
    (ir-lit
     (ir-lit-value ir))
    (ir-var
     (or (gethash (ir-var-glsl-name ir) var-map)
         (error "Internal compiler error: missing CPU binding for ~A" (ir-var-glsl-name ir))))
    (ir-unary
     (let ((arg (%ir->cl (ir-unary-arg ir) var-map fn-map))
           (ty (ir-node-type ir)))
       (ecase (ir-unary-op ir)
         (:not `(not ,arg))
         (:neg (if (%scalar-type-p ty)
                   `(- ,arg)
                   `(%cpu-vec-unary #'- ,arg ,(%int-gen-type-p ty)))))))
    (ir-binary
     (let* ((op (ir-binary-op ir))
            (l-ir (ir-binary-left ir))
            (r-ir (ir-binary-right ir))
            (lt (ir-node-type l-ir))
            (rt (ir-node-type r-ir))
            (l (%ir->cl l-ir var-map fn-map))
            (r (%ir->cl r-ir var-map fn-map))
            (res-ty (ir-node-type ir)))
       (case op
         (:and `(and ,l ,r))
         (:or  `(or ,l ,r))
         (:eq  (cond ((eq lt :bool) `(eq ,l ,r))
                     ((%scalar-type-p lt) `(= ,l ,r))
                     (t `(%cpu-eq ,l ,r))))
         (:neq (cond ((eq lt :bool) `(not (eq ,l ,r)))
                     ((%scalar-type-p lt) `(/= ,l ,r))
                     (t `(not (%cpu-eq ,l ,r)))))
         (:lt  `(< ,l ,r))
         (:lte `(<= ,l ,r))
         (:gt  `(> ,l ,r))
         (:gte `(>= ,l ,r))
         (:add (if (%scalar-type-p res-ty)
                   `(+ ,l ,r)
                   `(%cpu-vec-binary #'+ ,l ,r ,(%int-gen-type-p res-ty))))
         (:sub (if (%scalar-type-p res-ty)
                   `(- ,l ,r)
                   `(%cpu-vec-binary #'- ,l ,r ,(%int-gen-type-p res-ty))))
         (:div (cond
                 ((eq res-ty :float) `(%s-div ,l ,r))
                 ((eq res-ty :int) `(let ((_d ,r)) (if (zerop _d) 0 (truncate ,l _d))))
                 ((%int-gen-type-p res-ty)
                  `(%cpu-vec-binary (lambda (a b) (if (zerop b) 0 (truncate a b))) ,l ,r t))
                 (t `(%cpu-vec-binary #'%s-div ,l ,r nil))))
         (:mul (cond
                 ((%scalar-type-p res-ty) `(* ,l ,r))
                 ((and (%matrix-type-p lt) (%vector-type-p rt))
                  `(%cpu-mat-vec-mul ,l ,r ,(%matrix-dim lt)))
                 ((and (%vector-type-p lt) (%matrix-type-p rt))
                  `(%cpu-vec-mat-mul ,l ,r ,(%matrix-dim rt)))
                 ((and (%matrix-type-p lt) (%matrix-type-p rt))
                  `(%cpu-mat-mat-mul ,l ,r ,(%matrix-dim lt)))
                 (t `(%cpu-vec-binary #'* ,l ,r ,(%int-gen-type-p res-ty))))))))
    (ir-ctor
     (let ((ty (ir-ctor-target-type ir))
           (args (mapcar (lambda (a) (%ir->cl a var-map fn-map)) (ir-ctor-args ir))))
       (cond
         ((and (eq ty :vec2) (= (length args) 2)
               (every (lambda (a) (%scalar-type-p (ir-node-type a))) (ir-ctor-args ir)))
          `(%v2 ,@args))
         ((and (eq ty :vec3) (= (length args) 3)
               (every (lambda (a) (%scalar-type-p (ir-node-type a))) (ir-ctor-args ir)))
          `(%v3 ,@args))
         ((and (eq ty :vec4) (= (length args) 4)
               (every (lambda (a) (%scalar-type-p (ir-node-type a))) (ir-ctor-args ir)))
          `(%v4 ,@args))
         (t `(%cpu-ctor ,ty ,@args)))))
    (ir-swizzle
     (let ((base (%ir->cl (ir-swizzle-expr ir) var-map fn-map))
           (idxs (ir-swizzle-indices ir)))
       (if (null (cdr idxs))
           `(aref ,base ,(car idxs))
           `(%cpu-swiz-get ,base ',idxs ,(ir-node-type ir)))))
    (ir-call
     (let ((args (mapcar (lambda (a)
                           (let ((code (%ir->cl a var-map fn-map)))
                             (if (or (%vector-type-p (ir-node-type a))
                                     (%matrix-type-p (ir-node-type a)))
                                 `(%copy-if-vec ,code)
                                 code)))
                         (ir-call-args ir))))
       (if (eq (ir-call-kind ir) :user-fn)
           `(,(gethash (ir-call-name ir) fn-map) ,@args)
           (or (and (eq (ir-node-type ir) :float)
                    (every (lambda (arg) (eq (ir-node-type arg) :float)) (ir-call-args ir))
                    (%scalar-builtin-form (ir-call-name ir) args))
               `(%cpu-builtin-call ,(ir-call-name ir) ,(ir-node-type ir) ,@args)))))
    (ir-let
     (let ((cl-bindings nil))
       (dolist (b (ir-let-bindings ir))
         (destructuring-bind (vkey glsl-name ty init-ir) b
           (declare (ignore vkey))
           (let* ((sym (gensym (string-upcase glsl-name)))
                  (init-code (%ir->cl init-ir var-map fn-map))
                  (safe-init (if (or (%vector-type-p ty) (%matrix-type-p ty))
                                 `(%copy-if-vec ,init-code)
                                 init-code)))
             (setf (gethash glsl-name var-map) sym)
             (push (list sym safe-init) cl-bindings))))
       `(let* ,(nreverse cl-bindings)
          ,@(mapcar (lambda (bf) (%ir->cl bf var-map fn-map)) (ir-let-body ir)))))
    (ir-progn
     `(progn ,@(mapcar (lambda (f) (%ir->cl f var-map fn-map)) (ir-progn-forms ir))))
    (ir-set
     (let* ((target (ir-set-target ir))
            (val-code (%ir->cl (ir-set-value ir) var-map fn-map))
            (safe-val (if (or (%vector-type-p (ir-node-type target))
                              (%matrix-type-p (ir-node-type target)))
                          `(%copy-if-vec ,val-code)
                          val-code)))
       (etypecase target
         (ir-var
          `(setf ,(gethash (ir-var-glsl-name target) var-map) ,safe-val))
         (ir-swizzle
          `(%cpu-swiz-set ,(%ir->cl (ir-swizzle-expr target) var-map fn-map)
                          ',(ir-swizzle-indices target)
                          ,safe-val)))))
    (ir-if
     (let ((test (%ir->cl (ir-if-test ir) var-map fn-map))
           (then (%ir->cl (ir-if-then-branch ir) var-map fn-map))
           (else (and (ir-if-else-branch ir)
                      (%ir->cl (ir-if-else-branch ir) var-map fn-map))))
       (if else
           `(if ,test ,then ,else)
           `(when ,test ,then))))
    (ir-for
     (let* ((sym (gensym (string-upcase (ir-for-var-glsl ir))))
            (brk (gensym "FOR-BRK"))
            (cnt (gensym "FOR-CNT"))
            (s (ir-for-start ir))
            (e (ir-for-end ir))
            (st (ir-for-step ir)))
       (setf (gethash (ir-for-var-glsl ir) var-map) sym)
       (let ((*cl-loop-break-stack* (cons brk *cl-loop-break-stack*))
             (*cl-loop-continue-stack* (cons cnt *cl-loop-continue-stack*)))
         (let ((body-forms (mapcar (lambda (bf) (%ir->cl bf var-map fn-map)) (ir-for-body ir))))
           `(block ,brk
              ,(if (plusp st)
                   `(loop for ,sym fixnum from ,s below ,e by ,st
                          do (block ,cnt ,@body-forms))
                   `(loop for ,sym fixnum downfrom ,s above ,e by ,(- st)
                          do (block ,cnt ,@body-forms))))))))
    (ir-while
     (let* ((brk (gensym "WHILE-BRK"))
            (cnt (gensym "WHILE-CNT"))
            (guard (gensym "WHILE-GUARD"))
            (test (%ir->cl (ir-while-test ir) var-map fn-map)))
       (let ((*cl-loop-break-stack* (cons brk *cl-loop-break-stack*))
             (*cl-loop-continue-stack* (cons cnt *cl-loop-continue-stack*)))
         (let ((body-forms (mapcar (lambda (bf) (%ir->cl bf var-map fn-map)) (ir-while-body ir))))
           `(block ,brk
              (loop for ,guard fixnum below 10000
                    while ,test
                    do (block ,cnt ,@body-forms)))))))
    (ir-break
     `(return-from ,(first *cl-loop-break-stack*) nil))
    (ir-continue
     `(return-from ,(first *cl-loop-continue-stack*) nil))
    (ir-discard
     '(return-from %glisp-shader-frag (values 0.0f0 0.0f0 0.0f0 0.0f0)))))

(defparameter *default-mouse-vec4*
  (make-array 4 :element-type 'single-float :initial-element 0.0f0))

(defun %cpu-fragment-result (form)
  ;; A final vec4 of scalars is already the four values our caller needs.
  ;; Some SBCL backends heap-allocate even dynamic-extent specialized arrays.
  (case (and (consp form) (first form))
    ((let* progn)
     (append (butlast form) (list (%cpu-fragment-result (car (last form))))))
    (%v4
     `(values ,@(loop for arg in (rest form) collect `(%s-clamp ,arg 0.0f0 1.0f0))))
    (otherwise
     `(let ((out ,form))
        (values ,@(loop for i below 4 collect `(%s-clamp (aref out ,i) 0.0f0 1.0f0)))))))

(defun %cpu-fragment-inputs (bindings body helpers)
  ;; Generated input symbols are unique. Replace constant component reads
  ;; only if *all* uses are reads. Assignment, swizzle mutation, passing the
  ;; vector to a helper, etc. keep the original binding and access semantics.
  (labels ((used-p (sym tree)
             (if (consp tree)
                 (or (used-p sym (car tree)) (used-p sym (cdr tree)))
                 (eq tree sym))))
    (let ((retained nil))
      (dolist (binding bindings)
        (destructuring-bind (sym init) binding
          (let* ((reads (when (eq (first init) '%v2)
                          (list (cons `(aref ,sym 0) (second init))
                                (cons `(aref ,sym 1) (third init)))))
                 (new-body (if reads (sublis reads body :test #'equal) body))
                 (new-helpers (if reads (sublis reads helpers :test #'equal) helpers)))
            (if (or (used-p sym new-body) (used-p sym new-helpers))
                (push binding retained)
                (setf body new-body helpers new-helpers)))))
      (values (nreverse retained) body helpers))))

(defun %compile-shader-cpu-fn (root-ir ctx uniform-specs)
  "Compile typed shader IR and helper functions into a native SBCL CPU fallback lambda."
  (let* ((u-res-sym (gensym "U-RESOLUTION"))
         (u-time-sym (gensym "U-TIME"))
         (u-scale-sym (gensym "U-SCALE"))
         (u-mouse-sym (gensym "U-MOUSE"))
         (uv-sym (gensym "UV"))
         (fc-sym (gensym "FRAG-COORD"))
         (x-sym (gensym "X"))
         (y-sym (gensym "Y"))
         (w-sym (gensym "W"))
         (h-sym (gensym "H"))
         (t-sym (gensym "TIME"))
         (s-sym (gensym "SCALE"))
         (ualist-sym (gensym "UNIFORMS"))
         (base-var-map (make-hash-table :test #'equal))
         (fn-map (make-hash-table :test #'eq))
         (uniform-bindings nil)
         (label-defs nil))
    (setf (gethash "u_resolution" base-var-map) u-res-sym
          (gethash "u_time" base-var-map) u-time-sym
          (gethash "u_scale" base-var-map) u-scale-sym
          (gethash "u_mouse" base-var-map) u-mouse-sym)
    (dolist (u uniform-specs)
      (let ((usym (gensym (string-upcase (shader-uniform-glsl-name u)))))
        (setf (gethash (shader-uniform-glsl-name u) base-var-map) usym)
        (let ((value `(%cpu-lookup-uniform ,ualist-sym
                                          ,(shader-uniform-name u)
                                          ,(shader-uniform-glsl-name u)
                                          ,(shader-uniform-type u)
                                          ',(shader-uniform-default u))))
          (push (list usym (if (eq (shader-uniform-type u) :float)
                               `(the single-float ,value) value))
                uniform-bindings))))
    (setf uniform-bindings (nreverse uniform-bindings))
    ;; Pre-allocate Lisp symbols for helper functions
    (dolist (fn-ir (reverse (compile-ctx-fn-order ctx)))
      (setf (gethash (ir-fn-compiled-name fn-ir) fn-map)
            (gensym (string-upcase (ir-fn-compiled-glsl-name fn-ir)))))
    ;; Translate helper functions into LABELS clauses
    (dolist (fn-ir (reverse (compile-ctx-fn-order ctx)))
      (let ((f-vmap (make-hash-table :test #'equal))
            (param-syms nil))
        (maphash (lambda (k v) (setf (gethash k f-vmap) v)) base-var-map)
        (dolist (p (ir-fn-compiled-params fn-ir))
          (destructuring-bind (pkey pglsl pty) p
            (declare (ignore pkey pty))
            (let ((psym (gensym (string-upcase pglsl))))
              (setf (gethash pglsl f-vmap) psym)
              (push psym param-syms))))
        (push `(,(gethash (ir-fn-compiled-name fn-ir) fn-map) ,(nreverse param-syms)
                ,(%ir->cl (ir-fn-compiled-body-ir fn-ir) f-vmap fn-map))
              label-defs)))
    (setf label-defs (nreverse label-defs))
    ;; Translate main body
    (let ((main-vmap (make-hash-table :test #'equal)))
      (maphash (lambda (k v) (setf (gethash k main-vmap) v)) base-var-map)
      (setf (gethash "uv" main-vmap) uv-sym
            (gethash "frag_coord" main-vmap) fc-sym)
      (multiple-value-bind (inputs main-body helpers)
          (%cpu-fragment-inputs
           `((,u-res-sym (%v2 wf hf))
             (,uv-sym (%v2 (/ xf wf) (/ yf hf)))
             (,fc-sym (%v2 xf yf))
             (,u-mouse-sym (%cpu-lookup-uniform ,ualist-sym :u-mouse "u_mouse"
                                                :vec4 *default-mouse-vec4*)))
           (%ir->cl root-ir main-vmap fn-map) label-defs)
        (let ((form
               `(lambda (,x-sym ,y-sym ,w-sym ,h-sym ,t-sym ,s-sym ,ualist-sym)
                  (declare (optimize (speed 2) (safety 1)))
                  (block %glisp-shader-frag
                    (let* ((wf (max 1.0f0 (%f ,w-sym)))
                           (hf (max 1.0f0 (%f ,h-sym)))
                           (xf (%f ,x-sym))
                           (yf (%f ,y-sym))
                           (,u-time-sym (%f ,t-sym))
                           (,u-scale-sym (max 0.25f0 (%f ,s-sym)))
                           ,@inputs
                           ,@uniform-bindings)
                      (declare (ignorable xf yf wf hf ,u-time-sym ,u-scale-sym
                                          ,@(mapcar #'first uniform-bindings)))
                      (labels ,helpers
                        ,(%cpu-fragment-result main-body)))))))
          (handler-bind ((style-warning #'muffle-warning)
                         (sb-ext:compiler-note #'muffle-warning))
            (compile nil form)))))))

;;; ---------------------------------------------------------------------------
;;; 12. Pure Functional Compiler, Defining Macros & Fault Guard Registry
;;; ---------------------------------------------------------------------------

(defun %known-dsl-head-p (sym)
  (let ((k (%sym-key sym)))
    (or (member k '(:progn :let :let* :setf :setq :if :when :unless :cond
                    :dotimes :for :while :break :continue :discard
                    :not :and :or :+ :- :* :/
                    := :/= :< :<= :> :>= :swizzle
                    :float :int :uint :bool :vec2 :vec3 :vec4
                    :ivec2 :ivec3 :ivec4 :uvec2 :uvec3 :uvec4
                    :bvec2 :bvec3 :bvec4 :mat2 :mat3 :mat4
                    :abs :sign :atan :min :max :mod :imod :% :pow :step :clamp :mix
                    :bit-and :bit-or :bit-xor :bit-not :shl :shr
                    :float-bits-to-uint :uint-bits-to-float
                    :float-bits-to-int :int-bits-to-float
                    :smoothstep :length :distance :dot :cross :reflect :refract
                    :faceforward :any :all :transpose :inverse :determinant
                    :sample :texel-fetch :texture-lod :tex-size
                    :grad :deriv :sdf-normal
                    :buf-ref :buf-len :barrier :memory-barrier :memory-barrier-buffer
                    :atomic-add :atomic-min :atomic-max :atomic-and
                    :atomic-or :atomic-xor :atomic-exchange))
        (assoc k *unary-float-builtins*)
        (%swizzle-head-string sym)
        (gethash k *shader-functions*)
        (gethash k *shader-macros*))))

(defun %normalize-body-forms (body-forms)
  (cond
    ((null body-forms)
     (%compile-error nil "Shader body cannot be empty"))
    ((and (consp body-forms) (symbolp (car body-forms))
          (or (cdr body-forms) (%known-dsl-head-p (car body-forms))))
     (list body-forms))
    ((listp body-forms) body-forms)
    (t (list body-forms))))

(defun %parse-output-specs (outputs)
  (let ((parsed nil))
    (dolist (raw outputs)
      (unless (and (consp raw) (= (length raw) 2)
                   (symbolp (first raw)) (eq (second raw) :vec4))
        (%compile-error raw "MRT output spec must be (name :vec4), got ~S" raw))
      (let* ((okey (%sym-key (first raw)))
             (oglsl (shader-glsl-identifier okey :avoid-reserved t)))
        (push (list okey oglsl :vec4) parsed)))
    (setf parsed (nreverse parsed))
    (when (> (length parsed) 4)
      (%compile-error outputs "At most 4 MRT :OUTPUTS are supported, got ~D" (length parsed)))
    parsed))

(defun compile-shader-glsl (body-forms &key uniforms outputs varyings (premultiply t) (clamp t)
                                         (version :es300) (precision :highp))
  "Compile Common Lisp shader BODY-FORMS (with optional UNIFORMS, VARYINGS, and MRT OUTPUTS specs)
into GLSL ES. VERSION may be :ES300 (#version 300 es, default) or :ES100 (#version 100 / GLES 2.0).
PRECISION may be :HIGHP (default), :MEDIUMP, or :LOWP.
When PREMULTIPLY is true (default), output writes premultiplied alpha; when NIL, straight RGBA.
When CLAMP is true (default), single-target output is clamped to [0, 1]; pass NIL for HDR/float FBOs.
OUTPUTS is an optional list of 1..4 (NAME :VEC4) MRT attachments (ES 3.00 only).
VARYINGS is an optional list of (NAME TYPE) fragment inputs produced by a custom vertex shader.
Returns (VALUES GLSL-STRING UNIFORM-SPECS COMPILED-AST-PAIR) where COMPILED-AST-PAIR is (CONS ROOT-IR CTX)."
  (unless (member version '(:es300 :es100))
    (%compile-error version "Unsupported GLSL target version ~S (expected :ES300 or :ES100)" version))
  (unless (member precision '(:highp :mediump :lowp))
    (%compile-error precision "Unsupported GLSL precision ~S (expected :HIGHP, :MEDIUMP, or :LOWP)" precision))
  (when (and outputs (eq version :es100))
    (%compile-error outputs "Multiple render target :OUTPUTS require GLSL ES 3.00 (:version :es300)"))
  (let* ((forms (%normalize-body-forms body-forms))
         (u-specs (mapcar #'%parse-uniform-spec uniforms))
         (out-specs (%parse-output-specs outputs))
         (v-specs (mapcar #'%parse-varying-spec varyings))
         (ctx (make-compile-ctx :stage :fragment :uniforms u-specs :outputs out-specs
                                :varyings v-specs :version version :precision precision))
         (env (%make-base-env u-specs :include-frag-inputs t)))
    ;; Reserve built-in variable names in main() so user locals never shadow them in GLSL
    (dolist (reserved '("uv" "frag_coord" "u_resolution" "u_time" "u_scale" "u_mouse"))
      (setf (gethash reserved (compile-ctx-used-names ctx)) 1))
    (dolist (u u-specs)
      (setf (gethash (shader-uniform-glsl-name u) (compile-ctx-used-names ctx)) 1))
    (dolist (v v-specs)
      (let ((vglsl (shader-varying-glsl-name v)))
        (setf (gethash vglsl (compile-ctx-used-names ctx)) 1)
        (unless (string= vglsl "v_uv")
          (push (make-env-binding :key (shader-varying-name v)
                                  :glsl-name vglsl
                                  :type (shader-varying-type v)
                                  :kind :varying
                                  :writable-p nil)
                env))))
    (dolist (o out-specs)
      (destructuring-bind (okey oglsl oty) o
        (setf (gethash oglsl (compile-ctx-used-names ctx)) 1)
        (push (make-env-binding :key okey :glsl-name oglsl :type oty
                                :kind :builtin :writable-p t)
              env)))
    (let ((root-ir (%analyze-body forms env ctx (null out-specs) forms)))
      (unless (or out-specs (eq (ir-node-type root-ir) :vec4))
        (%compile-error forms "Fragment shader body must return :VEC4, got ~S"
                        (ir-node-type root-ir)))
      (setf root-ir (%optimize-ir root-ir ctx))
      (let ((glsl (%emit-glsl-program root-ir ctx u-specs
                                      :premultiply premultiply
                                      :clamp clamp)))
        (values glsl u-specs (cons root-ir ctx))))))

(defun shader-glsl-for (shader &key (version :es300) (precision :highp) (premultiply t) (clamp t))
  "Return cached GLSL source for registered SHADER targeting VERSION (:ES300 or :ES100),
PRECISION (:HIGHP, :MEDIUMP, or :LOWP), PREMULTIPLY (T or NIL), and CLAMP (T or NIL).
Allocates 0 B on repeated lookups for the default (:ES300 :HIGHP T T) or any previously cached variant."
  (let ((prog (find-shader shader)))
    (unless prog
      (error "Unknown shader ~S" shader))
    (when (and (eq version :es300) (eq precision :highp) premultiply clamp)
      (return-from shader-glsl-for (shader-glsl prog)))
    (let ((cache (%shader-glsl-cache prog))
          (pm (not (null premultiply)))
          (cl (not (null clamp))))
      (dolist (entry cache)
        (let ((k (car entry)))
          (when (and (eq (first k) version)
                     (eq (second k) precision)
                     (eq (third k) pm)
                     (eq (fourth k) cl))
            (return-from shader-glsl-for (cdr entry)))))
      (multiple-value-bind (glsl)
          (compile-shader-glsl (%shader-body-forms prog)
                               :uniforms (shader-uniform-specs prog)
                               :outputs (%shader-output-specs prog)
                               :varyings (%shader-varying-specs prog)
                               :premultiply pm
                               :clamp cl
                               :version version
                               :precision precision)
        (push (cons (list version precision pm cl) glsl)
              (%shader-glsl-cache prog))
        glsl))))

(defun %format-shader-source (form)
  (with-standard-io-syntax
    (let ((*print-readably* nil)
          (*print-case* :downcase)
          (*print-pretty* t)
          (*print-right-margin* 88)
          (*package* (find-package '#:glisp)))
      (prin1-to-string form))))

(defun %register-shader-internal (name options body-forms &key source-form source-string)
  "Compile and register (or update with Fault Guard) shader NAME in *SHADERS*."
  (let* ((key (and name (%sym-key name)))
         (existing (and key (gethash key *shaders*)))
         (title (or (getf options :title)
                    (and existing (shader-title existing))
                    (if key (string-capitalize (substitute #\Space #\- (symbol-name key))) "Untitled Shader")))
         (kind (or (getf options :kind)
                   (and existing (shader-kind existing))
                   :effect))
         (animated-p (if (member :animated-p options)
                         (not (null (getf options :animated-p)))
                         (and existing (shader-animated-p existing))))
         (doc (or (getf options :doc)
                  (getf options :documentation)
                  (and existing (shader-doc existing))
                  ""))
         (uniforms (if (member :uniforms options)
                       (getf options :uniforms)
                       (and existing (shader-uniform-specs existing))))
         (outputs (if (member :outputs options)
                      (getf options :outputs)
                      (and existing (%shader-output-specs existing))))
         (varyings (if (member :varyings options)
                       (getf options :varyings)
                       (and existing (%shader-varying-specs existing))))
         (src-form (or source-form
                       `(define-shader ,(or key :anonymous) ,options ,@body-forms)))
         (src-str (or source-string (%format-shader-source src-form))))
    (multiple-value-bind (glsl u-specs ast-pair)
        (compile-shader-glsl body-forms :uniforms uniforms :outputs outputs :varyings varyings)
      (multiple-value-bind (cpu-fn cpu-sap-fn cpu-simd-sap-fn)
          (if varyings
              (values (lambda (&rest ignored) (declare (ignore ignored)) (values 0.0f0 0.0f0 0.0f0 1.0f0)) nil nil)
              (%compile-shader-cpu-backends (car ast-pair) (cdr ast-pair) u-specs))
        (if existing
            (progn
              (setf (shader-title existing) title
                    (shader-kind existing) kind
                    (shader-doc existing) doc
                    (shader-animated-p existing) animated-p
                    (shader-source-form existing) src-form
                    (shader-source-string existing) src-str
                    (%shader-body-forms existing) body-forms
                    (%shader-output-specs existing) outputs
                    (%shader-varying-specs existing) varyings
                    (shader-uniform-specs existing) u-specs
                    (shader-glsl existing) glsl
                    (%shader-glsl-cache existing) nil
                    (shader-cpu-fn existing) cpu-fn
                    (%shader-cpu-sap-fn existing) cpu-sap-fn
                    (%shader-cpu-simd-sap-fn existing) cpu-simd-sap-fn
                    (shader-last-error existing) nil
                    (shader-faulted-p existing) nil)
              (incf (shader-revision existing))
              existing)
            (let ((prog (make-instance 'shader-program
                                       :name key
                                       :title title
                                       :kind kind
                                       :doc doc
                                       :animated-p animated-p
                                       :source-form src-form
                                       :source-string src-str
                                       :body-forms body-forms
                                       :output-specs outputs
                                       :varying-specs varyings
                                       :uniform-specs u-specs
                                       :glsl glsl
                                       :glsl-cache nil
                                       :cpu-fn cpu-fn
                                       :cpu-sap-fn cpu-sap-fn
                                       :cpu-simd-sap-fn cpu-simd-sap-fn
                                       :revision 1
                                       :last-error nil
                                       :faulted-p nil)))
              (when key
                (setf (gethash key *shaders*) prog))
              prog))))))

(defmacro define-shader-macro (name lambda-list &body body)
  "Register a reusable shader DSL macro NAME expanded recursively prior to type-checking."
  (let ((body-forms (if (and (stringp (first body)) (rest body)) (rest body) body)))
    `(progn
       (setf (gethash ,(%sym-key name) *shader-macros*)
             (lambda ,lambda-list ,@body-forms))
       ',(%sym-key name))))

(defmacro define-shader-fn (name params return-type &body body)
  "Register a reusable typed shader helper function NAME in *SHADER-FUNCTIONS*."
  (let* ((doc (if (and (stringp (first body)) (rest body)) (first body) ""))
         (body-forms (if (and (stringp (first body)) (rest body)) (rest body) body))
         (fn-key (%sym-key name))
         (parsed-params
           (mapcar (lambda (p)
                     (unless (and (consp p) (= (length p) 2)
                                  (symbolp (first p)) (keywordp (second p))
                                  (%valid-shader-type-p (second p))
                                  (not (eq (second p) :void)))
                       (%compile-error p "Invalid parameter spec ~S in DEFINE-SHADER-FN ~S" p name))
                     (cons (%sym-key (first p)) (second p)))
                   params)))
    (unless (%valid-shader-type-p return-type)
      (%compile-error return-type "Invalid return type ~S in DEFINE-SHADER-FN ~S" return-type name))
    (let ((pkeys (mapcar #'car parsed-params)))
      (when (/= (length pkeys) (length (remove-duplicates pkeys)))
        (%compile-error params "Duplicate parameter names in DEFINE-SHADER-FN ~S" name)))
    `(progn
       (setf (gethash ,fn-key *shader-functions*)
             (make-shader-fn-spec
              :name ,fn-key
              :glsl-name ,(shader-glsl-identifier name :avoid-reserved t)
              :params ',parsed-params
              :return-type ,return-type
              :doc ,doc
              :body ',body-forms))
       ',fn-key)))

(defmacro define-shader (name options &body body)
  "Compile and register a glisp fragment shader NAME with metadata OPTIONS and Lisp BODY."
  (let ((key (%sym-key name)))
    `(%register-shader-internal
      ',key
      ',options
      ',body
      :source-form '(define-shader ,key ,options ,@body))))

(defun %read-all-forms-safely (source-string)
  (with-input-from-string (stream source-string)
    (let ((*read-eval* nil)
          (*package* (find-package '#:glisp))
          (eof (gensym "EOF"))
          (forms nil))
      (loop for f = (read stream nil eof)
            until (eq f eof)
            do (push f forms))
      (nreverse forms))))

(defun compile-shader-from-string (source-string &key name title kind (animated-p nil animated-p-supplied) doc uniforms)
  "Compile SOURCE-STRING with *READ-EVAL* NIL. Supply one DEFINE-SHADER form or
one or more raw fragment body forms. Uniform keys and their GLSL names must be distinct.
Applies Fault Guard: if compilation fails on an existing shader, its active GLSL, CPU evaluator, and
revision are preserved while SHADER-FAULTED-P and SHADER-LAST-ERROR record the failure.
Returns (VALUES PROGRAM OK-P ERROR-STRING)."
  (let* ((target-key (and name (%sym-key name)))
         (fallback-prog (and target-key (gethash target-key *shaders*))))
    (handler-case
        (let ((forms (%read-all-forms-safely source-string)))
          (when (null forms)
            (%compile-error nil "Shader source string is empty"))
          (let ((first-form (first forms)))
            (if (and (consp first-form)
                     (symbolp (car first-form))
                     (string-equal (symbol-name (car first-form)) "DEFINE-SHADER"))
                (progn
                  (unless (>= (length first-form) 4)
                    (%compile-error first-form "DEFINE-SHADER expects (define-shader name (options...) body...)"))
                  (let* ((form-name (%sym-key (second first-form)))
                         (effective-name (or target-key form-name))
                         (form-opts (copy-list (third first-form)))
                         (body-forms (cdddr first-form)))
                    (setf fallback-prog (or fallback-prog (gethash effective-name *shaders*)))
                    (when (rest forms)
                      (%compile-error (second forms)
                                      "Unexpected form after DEFINE-SHADER ~S. Move it inside the body or compile it separately."
                                      effective-name))
                    (when title (setf (getf form-opts :title) title))
                    (when kind (setf (getf form-opts :kind) kind))
                    (when animated-p-supplied (setf (getf form-opts :animated-p) animated-p))
                    (when doc (setf (getf form-opts :doc) doc))
                    (when uniforms (setf (getf form-opts :uniforms) uniforms))
                    (let ((prog (%register-shader-internal
                                 effective-name form-opts body-forms
                                 :source-form first-form
                                 :source-string source-string)))
                      (values prog t nil))))
                ;; Raw fragment body form(s)
                (let ((opts nil))
                  (when title (setf (getf opts :title) title))
                  (when kind (setf (getf opts :kind) kind))
                  (when animated-p-supplied (setf (getf opts :animated-p) animated-p))
                  (when doc (setf (getf opts :doc) doc))
                  (when uniforms (setf (getf opts :uniforms) uniforms))
                  (let ((prog (%register-shader-internal
                               target-key opts forms
                               :source-form (if (null (cdr forms)) (first forms) `(progn ,@forms))
                               :source-string source-string)))
                    (values prog t nil))))))
      (error (e)
        (let ((msg (princ-to-string e)))
          (when fallback-prog
            (setf (shader-faulted-p fallback-prog) t
                  (shader-last-error fallback-prog) msg))
          (values fallback-prog nil msg))))))

;;; ---------------------------------------------------------------------------
;;; 13. Registry Query & Uniform Reflection Helpers
;;; ---------------------------------------------------------------------------

(defun find-shader (name)
  "Look up a registered SHADER-PROGRAM by keyword/symbol NAME, or return NIL."
  (when name
    (if (typep name 'shader-program)
        name
        (gethash (%sym-key name) *shaders*))))

(defun list-shaders ()
  "Return a list of all registered SHADER-PROGRAM instances sorted by name."
  (let ((out nil))
    (maphash (lambda (k v) (declare (ignore k)) (push v out)) *shaders*)
    (sort out #'string< :key (lambda (p) (symbol-name (shader-name p))))))

(defun remove-shader (name)
  "Remove shader NAME from *SHADERS*. Returns true if an entry was removed."
  (when name
    (remhash (%sym-key name) *shaders*)))

(defun shaders-by-kind (kind)
  "Return all registered SHADER-PROGRAM instances matching KIND (e.g. :backdrop, :effect, :screensaver)."
  (remove-if-not (lambda (p) (eq (shader-kind p) kind)) (list-shaders)))

(defun find-shader-fn (name)
  "Return the registered shader helper function spec for NAME, or NIL."
  (when name
    (gethash (%sym-key name) *shader-functions*)))

(defun list-shader-fns ()
  "Return a sorted list of keyword names of all registered reusable shader helper functions."
  (let ((out nil))
    (maphash (lambda (k v) (declare (ignore v)) (push k out)) *shader-functions*)
    (sort out #'string< :key #'symbol-name)))

(defun shader-uniform-default-alist (shader)
  "Return a fresh alist of (UNIFORM-KEYWORD . DEFAULT-VALUE) pairs for SHADER."
  (let ((prog (find-shader shader)))
    (unless prog
      (error "Unknown shader ~S" shader))
    (mapcar (lambda (u)
              (cons (shader-uniform-name u)
                    (%copy-if-vec (shader-uniform-default u))))
            (shader-uniform-specs prog))))

(defun %rgba32->vec4 (rgba)
  (%v4 (/ (float (ldb (byte 8 24) rgba) 1.0f0) 255.0f0)
       (/ (float (ldb (byte 8 16) rgba) 1.0f0) 255.0f0)
       (/ (float (ldb (byte 8  8) rgba) 1.0f0) 255.0f0)
       (/ (float (ldb (byte 8  0) rgba) 1.0f0) 255.0f0)))

(defun make-palette-uniforms (&key (base #xE8E3D5FF)
                                   (accent #xD44D28FF)
                                   (ink #x161614FF)
                                   (hi #xFAF8F0FF)
                                   (lo #xBFB8A6FF))
  "Build a standard five-color float4 uniform alist (:U-BASE, :U-ACCENT, :U-INK,
:U-HI, and :U-LO) from 32-bit 0xRRGGBBAA integer colors. Defaults correspond to
the Chroma Lithograph archival stone palette."
  (list (cons :u-base   (%rgba32->vec4 base))
        (cons :u-accent (%rgba32->vec4 accent))
        (cons :u-ink    (%rgba32->vec4 ink))
        (cons :u-hi     (%rgba32->vec4 hi))
        (cons :u-lo     (%rgba32->vec4 lo))))

;;; ---------------------------------------------------------------------------
;;; 14. CPU Fallback Evaluation & Framework-Agnostic Buffer Rendering
;;; ---------------------------------------------------------------------------

(defun shader-eval-cpu (shader u v w h &optional (time 0.0f0) (scale 1.0f0) uniforms)
  "Evaluate compiled SHADER (program or keyword name) on CPU at normalized UV (U, V)
for target dimensions W x H, TIME seconds, HiDPI SCALE, and optional UNIFORMS alist.
Returns (VALUES R G B A) as clamped single-floats in [0.0, 1.0]."
  (let ((prog (find-shader shader)))
    (unless prog
      (error "Unknown shader ~S" shader))
    (let* ((fn (shader-cpu-fn prog))
           (wf (max 1.0f0 (%f w)))
           (hf (max 1.0f0 (%f h))))
      (funcall fn (* (%f u) wf) (* (%f v) hf) wf hf (%f time) (%f scale) uniforms))))

(declaim (inline %pack-pixel-bytes))
(defun %pack-pixel-bytes (r g b a premul-bgra-p)
  (declare (type single-float r g b a))
  (if premul-bgra-p
      (let ((b0 (the (unsigned-byte 8) (truncate (+ (* b a 255.0f0) 0.5f0))))
            (b1 (the (unsigned-byte 8) (truncate (+ (* g a 255.0f0) 0.5f0))))
            (b2 (the (unsigned-byte 8) (truncate (+ (* r a 255.0f0) 0.5f0))))
            (b3 (the (unsigned-byte 8) (truncate (+ (* a 255.0f0) 0.5f0)))))
        (values b0 b1 b2 b3))
      (let ((b0 (the (unsigned-byte 8) (truncate (+ (* r 255.0f0) 0.5f0))))
            (b1 (the (unsigned-byte 8) (truncate (+ (* g 255.0f0) 0.5f0))))
            (b2 (the (unsigned-byte 8) (truncate (+ (* b 255.0f0) 0.5f0))))
            (b3 (the (unsigned-byte 8) (truncate (+ (* a 255.0f0) 0.5f0)))))
        (values b0 b1 b2 b3))))

(defun shader-simd-p (shader)
  "Return T if compiled SHADER (program or keyword name) has an active SIMD packet CPU renderer."
  (let ((prog (find-shader shader)))
    (and prog (not (null (%shader-cpu-simd-sap-fn prog))))))

(defun render-to-sap (shader sap width height stride
                      &key (time 0.0f0) (scale 1.0f0) uniforms (downsample 1) (byte-offset 0) (format :bgra-premul))
  "Render compiled SHADER directly into a C memory buffer SAP (SB-SYS:SYSTEM-AREA-POINTER)
of WIDTH x HEIGHT pixels and row byte STRIDE using the pure-CL CPU fallback evaluator.
FORMAT may be :BGRA-PREMUL (premultiplied B,G,R,A bytes, default) or :RGBA (straight R,G,B,A bytes).
Optional integer DOWNSAMPLE (>= 1) evaluates 1 sample per NxN block for fast software previews.
BYTE-OFFSET starts the rectangle inside the caller-owned buffer without boxing a shifted SAP.
The caller must provide room for the offset, padded rows and final row of pixels. Returns SAP."
  (check-type byte-offset (integer 0 #.most-positive-fixnum))
  (let ((prog (find-shader shader))
        (premul-bgra-p (ecase format
                         (:bgra-premul t)
                         (:rgba nil))))
    (unless prog
      (error "Unknown shader ~S" shader))
    (unless (and (sb-sys:system-area-pointer-p sap)
                 (not (sb-sys:sap= sap (sb-sys:int-sap 0))))
      (error "RENDER-TO-SAP requires a non-null SB-SYS:SYSTEM-AREA-POINTER, got ~S" sap))
    (let* ((sap-fn (%shader-cpu-sap-fn prog))
           (simd-sap-fn (%shader-cpu-simd-sap-fn prog))
           (fn (shader-cpu-fn prog))
           (pw (the fixnum (truncate width)))
           (ph (the fixnum (truncate height)))
           (st (the fixnum (truncate stride)))
           (sf (max 0.25f0 (%f scale)))
           (wf (float (max 1 pw) 1.0f0))
           (hf (float (max 1 ph) 1.0f0))
           (tf (%f time))
           (ds (max 1 (truncate downsample)))
           (half-ds (* 0.5f0 (float ds 1.0f0)))
           (active-sap-fn (if (and *cpu-use-simd* simd-sap-fn (= ds 1))
                              simd-sap-fn
                              sap-fn)))
      (declare (type fixnum pw ph st ds)
               (type single-float sf wf hf tf half-ds)
               (type sb-sys:system-area-pointer sap)
               (type function fn))
      (when (and (plusp pw) (plusp ph))
        (when (< st (the fixnum (ash pw 2)))
          (error "Stride ~D is smaller than WIDTH*4 (~D)" st (ash pw 2)))
        (when active-sap-fn
          (return-from render-to-sap
            (%dispatch-cpu-sap-render (the function active-sap-fn)
                                      sap pw ph st byte-offset ds premul-bgra-p tf sf uniforms)))
        (if (= ds 1)
            (loop for py fixnum from 0 below ph do
              (let ((row-off (the fixnum (+ byte-offset (* py st))))
                    (yf (+ (float py 1.0f0) 0.5f0)))
                (declare (type fixnum row-off) (type single-float yf))
                (loop for px fixnum from 0 below pw do
                  (multiple-value-bind (r g b a)
                      (funcall fn (+ (float px 1.0f0) 0.5f0) yf wf hf tf sf uniforms)
                    (declare (type single-float r g b a))
                    (multiple-value-bind (b0 b1 b2 b3)
                        (%pack-pixel-bytes r g b a premul-bgra-p)
                      (let ((off (the fixnum (+ row-off (the fixnum (ash px 2))))))
                        (declare (type fixnum off))
                        (setf (sb-sys:sap-ref-8 sap off) b0
                              (sb-sys:sap-ref-8 sap (the fixnum (+ off 1))) b1
                              (sb-sys:sap-ref-8 sap (the fixnum (+ off 2))) b2
                              (sb-sys:sap-ref-8 sap (the fixnum (+ off 3))) b3)))))))
            (loop for by fixnum from 0 below ph by ds do
              (let ((yf (+ (float by 1.0f0) half-ds))
                    (y-end (min ph (the fixnum (+ by ds)))))
                (declare (type fixnum y-end) (type single-float yf))
                (loop for bx fixnum from 0 below pw by ds do
                  (let ((x-end (min pw (the fixnum (+ bx ds)))))
                    (declare (type fixnum x-end))
                    (multiple-value-bind (r g b a)
                        (funcall fn (+ (float bx 1.0f0) half-ds) yf wf hf tf sf uniforms)
                      (declare (type single-float r g b a))
                      (multiple-value-bind (b0 b1 b2 b3)
                          (%pack-pixel-bytes r g b a premul-bgra-p)
                        (loop for py fixnum from by below y-end do
                          (let ((row-off (the fixnum (+ byte-offset (* py st)))))
                            (declare (type fixnum row-off))
                            (loop for px fixnum from bx below x-end do
                              (let ((off (the fixnum (+ row-off (the fixnum (ash px 2))))))
                                (declare (type fixnum off))
                                (setf (sb-sys:sap-ref-8 sap off) b0
                                      (sb-sys:sap-ref-8 sap (the fixnum (+ off 1))) b1
                                      (sb-sys:sap-ref-8 sap (the fixnum (+ off 2))) b2
                                      (sb-sys:sap-ref-8 sap (the fixnum (+ off 3))) b3)))))))))))))
      sap)))

(defun render-to-octets (shader width height
                         &key (time 0.0f0) (scale 1.0f0) uniforms (downsample 1) (format :rgba))
  "Allocate and return a (SIMPLE-ARRAY (UNSIGNED-BYTE 8) (*)) of WIDTH * HEIGHT * 4 bytes
rendered from compiled SHADER by the pure-CL CPU fallback evaluator.
FORMAT may be :RGBA (straight R,G,B,A bytes, default) or :BGRA-PREMUL (premultiplied B,G,R,A bytes)."
  (let ((prog (find-shader shader)))
    (unless prog
      (error "Unknown shader ~S" shader))
    ;; Validate format even for zero-sized outputs
    (ecase format (:rgba t) (:bgra-premul t))
    (let* ((pw (max 0 (truncate width)))
           (ph (max 0 (truncate height)))
           (buf (make-array (* pw ph 4) :element-type '(unsigned-byte 8) :initial-element 0)))
      (when (and (plusp pw) (plusp ph))
        (sb-sys:with-pinned-objects (buf)
          (render-to-sap prog (sb-sys:vector-sap buf) pw ph (* pw 4)
                         :time time :scale scale :uniforms uniforms
                         :downsample downsample :format format)))
      buf)))
