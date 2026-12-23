;;;; glisp — Vertex (#version 300 es / 100) and Compute (#version 310 es) shader stages
;;;; Reuses glisp's typed IR, macro expander, user helpers, autodiff, and optimizer
;;;; to compile instanced vertex shaders and SSBO compute shaders from Common Lisp.

(in-package #:glisp)

;;; ---------------------------------------------------------------------------
;;; 1. Attribute, Varying & Compute Buffer Spec Docstrings & Parsers
;;; ---------------------------------------------------------------------------

(dolist (pair
         '((make-shader-attribute-spec  . "Construct a SHADER-ATTRIBUTE-SPEC descriptor.")
           (shader-attribute-spec-p     . "Return true if object is a SHADER-ATTRIBUTE-SPEC.")
           (shader-attribute-name       . "Return the keyword name of a SHADER-ATTRIBUTE-SPEC.")
           (shader-attribute-glsl-name  . "Return the GLSL identifier of a SHADER-ATTRIBUTE-SPEC.")
           (shader-attribute-type       . "Return the shader type (:float, :vec2, :vec3, :vec4) of a SHADER-ATTRIBUTE-SPEC.")
           (shader-attribute-location   . "Return the vertex attribute layout location of a SHADER-ATTRIBUTE-SPEC.")
           (shader-attribute-divisor    . "Return the instancing divisor (0=per-vertex, 1+=per-instance) of a SHADER-ATTRIBUTE-SPEC.")
           (make-shader-varying-spec    . "Construct a SHADER-VARYING-SPEC descriptor.")
           (shader-varying-spec-p       . "Return true if object is a SHADER-VARYING-SPEC.")
           (shader-varying-name         . "Return the keyword name of a SHADER-VARYING-SPEC.")
           (shader-varying-glsl-name    . "Return the GLSL identifier of a SHADER-VARYING-SPEC.")
           (shader-varying-type         . "Return the shader type of a SHADER-VARYING-SPEC.")
           (make-shader-buffer-spec     . "Construct a SHADER-BUFFER-SPEC descriptor.")
           (shader-buffer-spec-p        . "Return true if object is a SHADER-BUFFER-SPEC.")
           (shader-buffer-name          . "Return the keyword name of a SHADER-BUFFER-SPEC.")
           (shader-buffer-glsl-name     . "Return the GLSL identifier of a SHADER-BUFFER-SPEC.")
           (shader-buffer-element-type  . "Return the std430 array element type of a SHADER-BUFFER-SPEC.")
           (shader-buffer-binding       . "Return the std430 binding index of a SHADER-BUFFER-SPEC.")
           (shader-buffer-access        . "Return the access qualifier (:read-write, :readonly, :writeonly) of a SHADER-BUFFER-SPEC.")))
  (setf (documentation (car pair) 'function) (cdr pair)))

(defun %parse-attribute-spec (raw default-loc)
  (when (shader-attribute-spec-p raw)
    (return-from %parse-attribute-spec raw))
  (unless (and (consp raw) (>= (length raw) 2) (symbolp (first raw)) (keywordp (second raw)))
    (%compile-error raw "Invalid vertex attribute spec ~S (expected (name type &key location divisor))" raw))
  (let* ((name (%sym-key (first raw)))
         (ty (second raw))
         (plist (cddr raw))
         (loc (or (getf plist :location) default-loc))
         (div (or (getf plist :divisor) 0)))
    (unless (member ty '(:float :vec2 :vec3 :vec4))
      (%compile-error raw "Vertex attribute ~S type must be :FLOAT or :VEC2/:VEC3/:VEC4, got ~S" name ty))
    (unless (and (integerp loc) (>= loc 0) (< loc 16))
      (%compile-error raw "Vertex attribute ~S location must be 0..15, got ~S" name loc))
    (unless (and (integerp div) (>= div 0))
      (%compile-error raw "Vertex attribute ~S divisor must be >= 0, got ~S" name div))
    (make-shader-attribute-spec
     :name name
     :glsl-name (shader-glsl-identifier name :avoid-reserved t)
     :type ty
     :location loc
     :divisor div)))

(defun %parse-varying-spec (raw)
  (when (shader-varying-spec-p raw)
    (return-from %parse-varying-spec raw))
  (unless (and (consp raw) (= (length raw) 2) (symbolp (first raw)) (keywordp (second raw)))
    (%compile-error raw "Invalid varying spec ~S (expected (name type))" raw))
  (let* ((name (%sym-key (first raw)))
         (ty (second raw))
         (raw-id (shader-glsl-identifier name :avoid-reserved nil))
         (glsl-id (if (string= raw-id "v_uv")
                      "v_uv"
                      (shader-glsl-identifier name :avoid-reserved t))))
    (unless (member ty '(:float :vec2 :vec3 :vec4))
      (%compile-error raw "Varying ~S type must be :FLOAT or :VEC2/:VEC3/:VEC4, got ~S" name ty))
    (make-shader-varying-spec
     :name name
     :glsl-name glsl-id
     :type ty)))

(defun %parse-buffer-spec (raw default-binding)
  (when (shader-buffer-spec-p raw)
    (return-from %parse-buffer-spec raw))
  (unless (and (consp raw) (>= (length raw) 2) (symbolp (first raw)) (keywordp (second raw)))
    (%compile-error raw "Invalid compute buffer spec ~S (expected (name element-type &key binding access))" raw))
  (let* ((name (%sym-key (first raw)))
         (ty (second raw))
         (plist (cddr raw))
         (binding (or (getf plist :binding) default-binding))
         (access (or (getf plist :access) :read-write)))
    (unless (member ty '(:float :int :uint :vec2 :vec4 :ivec2 :ivec4 :uvec2 :uvec4 :mat4))
      (%compile-error raw "Compute SSBO ~S element type must be a std430-aligned type (:float :int :uint :vec2 :vec4 :ivec2 :ivec4 :uvec2 :uvec4 :mat4), got ~S"
                      name ty))
    (unless (and (integerp binding) (>= binding 0) (< binding 16))
      (%compile-error raw "Compute SSBO ~S binding must be 0..15, got ~S" name binding))
    (unless (member access '(:read-write :readonly :writeonly))
      (%compile-error raw "Compute SSBO ~S access must be :READ-WRITE, :READONLY, or :WRITEONLY, got ~S" name access))
    (make-shader-buffer-spec
     :name name
     :glsl-name (shader-glsl-identifier name :avoid-reserved t)
     :element-type ty
     :binding binding
     :access access)))

;;; ---------------------------------------------------------------------------
;;; 2. Vertex Shader Program Class, Registry & Compiler
;;; ---------------------------------------------------------------------------

(defclass vertex-shader-program ()
  ((name          :initarg :name          :initform nil :accessor vertex-shader-name)
   (title         :initarg :title         :initform ""  :accessor vertex-shader-title)
   (doc           :initarg :doc           :initform ""  :accessor vertex-shader-doc)
   (attributes    :initarg :attributes    :initform nil :accessor vertex-shader-attributes)
   (varyings      :initarg :varyings      :initform nil :accessor vertex-shader-varyings)
   (uniform-specs :initarg :uniform-specs :initform nil :accessor vertex-shader-uniform-specs)
   (glsl          :initarg :glsl          :initform ""  :accessor vertex-shader-glsl))
  (:documentation "Compiled glisp vertex shader program holding GLSL ES source, attribute layout, varying interface, and uniform metadata."))

(dolist (pair
         '((vertex-shader-name          . "Return or set the keyword name of a VERTEX-SHADER-PROGRAM.")
           (vertex-shader-title         . "Return or set the display title of a VERTEX-SHADER-PROGRAM.")
           (vertex-shader-doc           . "Return or set the documentation string of a VERTEX-SHADER-PROGRAM.")
           (vertex-shader-attributes    . "Return or set the list of SHADER-ATTRIBUTE-SPEC descriptors of a VERTEX-SHADER-PROGRAM.")
           (vertex-shader-varyings      . "Return or set the list of SHADER-VARYING-SPEC descriptors of a VERTEX-SHADER-PROGRAM.")
           (vertex-shader-uniform-specs . "Return or set the list of SHADER-UNIFORM-SPEC descriptors of a VERTEX-SHADER-PROGRAM.")
           (vertex-shader-glsl          . "Return or set the compiled GLSL ES vertex shader source string.")))
  (setf (documentation (car pair) 'function) (cdr pair)))

(defvar *vertex-shaders* (make-hash-table :test #'eq)
  "Registry mapping keyword names to compiled VERTEX-SHADER-PROGRAM instances.")

(defun %emit-glsl-helpers (ctx stream)
  (dolist (fn-ir (reverse (compile-ctx-fn-order ctx)))
    (format stream "~A ~A("
            (%type-glsl-name (ir-fn-compiled-return-type fn-ir))
            (ir-fn-compiled-glsl-name fn-ir))
    (loop for tail on (ir-fn-compiled-params fn-ir) do
      (destructuring-bind (pkey pglsl pty) (car tail)
        (declare (ignore pkey))
        (format stream "~A ~A~@[, ~]" (%type-glsl-name pty) pglsl (not (null (cdr tail))))))
    (format stream ") {~%")
    (if (eq (ir-fn-compiled-return-type fn-ir) :void)
        (%emit-glsl-stmt (ir-fn-compiled-body-ir fn-ir) ctx stream 2)
        (let ((res (%emit-glsl-expr (ir-fn-compiled-body-ir fn-ir) ctx stream 2)))
          (format stream "  return ~A;~%" res)))
    (format stream "}~%~%")))

(defun %emit-glsl-uniforms (uniform-specs stream)
  (format stream "uniform vec2 u_resolution;~%")
  (format stream "uniform float u_time;~%")
  (format stream "uniform float u_scale;~%")
  (format stream "uniform vec4 u_mouse;~%")
  (dolist (u uniform-specs)
    (if (shader-uniform-precision u)
        (format stream "uniform ~A ~A ~A;~%"
                (%precision-glsl-name (shader-uniform-precision u))
                (%type-glsl-name (shader-uniform-type u))
                (shader-uniform-glsl-name u))
        (format stream "uniform ~A ~A;~%"
                (%type-glsl-name (shader-uniform-type u))
                (shader-uniform-glsl-name u))))
  (format stream "~%"))

(defun compile-vertex-glsl (body-forms &key attributes varyings uniforms
                                         (version :es300) (precision :highp))
  "Compile Common Lisp vertex shader BODY-FORMS into GLSL ES (#version 300 es or #version 100).
BODY-FORMS must return a :VEC4 clip-space position (assigned to gl_Position) and may assign
to declared VARYINGS and POINT-SIZE (gl_PointSize). Built-in read-only inputs VERTEX-ID
(gl_VertexID) and INSTANCE-ID (gl_InstanceID) are available in :ES300.
Returns (VALUES GLSL-STRING ATTRIBUTE-SPECS VARYING-SPECS UNIFORM-SPECS)."
  (unless (member version '(:es300 :es100))
    (%compile-error version "Unsupported vertex GLSL version ~S (expected :ES300 or :ES100)" version))
  (unless (member precision '(:highp :mediump :lowp))
    (%compile-error precision "Unsupported vertex GLSL precision ~S" precision))
  (let* ((forms (%normalize-body-forms body-forms))
         (a-specs (loop for raw in attributes for idx from 0 collect (%parse-attribute-spec raw idx)))
         (v-specs (mapcar #'%parse-varying-spec varyings))
         (u-specs (mapcar #'%parse-uniform-spec uniforms))
         (ctx (make-compile-ctx :stage :vertex :uniforms u-specs :varyings v-specs
                                :version version :precision precision))
         (env (%make-base-env u-specs :include-frag-inputs nil)))
    ;; Built-in vertex variables
    (push (make-env-binding :key :point-size :glsl-name "gl_PointSize" :type :float :kind :builtin :writable-p t) env)
    (when (eq version :es300)
      (push (make-env-binding :key :vertex-id :glsl-name "gl_VertexID" :type :int :kind :builtin :writable-p nil) env)
      (push (make-env-binding :key :instance-id :glsl-name "gl_InstanceID" :type :int :kind :builtin :writable-p nil) env))
    (dolist (reserved '("u_resolution" "u_time" "u_scale" "u_mouse"))
      (setf (gethash reserved (compile-ctx-used-names ctx)) 1))
    (dolist (u u-specs)
      (setf (gethash (shader-uniform-glsl-name u) (compile-ctx-used-names ctx)) 1))
    (dolist (a a-specs)
      (setf (gethash (shader-attribute-glsl-name a) (compile-ctx-used-names ctx)) 1)
      (push (make-env-binding :key (shader-attribute-name a)
                              :glsl-name (shader-attribute-glsl-name a)
                              :type (shader-attribute-type a)
                              :kind :attribute
                              :writable-p nil)
            env))
    (dolist (v v-specs)
      (setf (gethash (shader-varying-glsl-name v) (compile-ctx-used-names ctx)) 1)
      (push (make-env-binding :key (shader-varying-name v)
                              :glsl-name (shader-varying-glsl-name v)
                              :type (shader-varying-type v)
                              :kind :varying
                              :writable-p t)
            env))
    (let ((root-ir (%analyze-body forms env ctx t forms)))
      (unless (eq (ir-node-type root-ir) :vec4)
        (%compile-error forms "Vertex shader body must return :VEC4 (gl_Position), got ~S"
                        (ir-node-type root-ir)))
      (setf root-ir (%optimize-ir root-ir ctx))
      (let* ((es100-p (eq version :es100))
             (prec (%precision-glsl-name precision))
             (glsl
               (with-output-to-string (s)
                 (if es100-p
                     (progn
                       (format s "#version 100~%")
                       (format s "precision ~A float;~%precision ~A int;~%~%" prec prec)
                       (dolist (a a-specs)
                         (format s "attribute ~A ~A;~%" (%type-glsl-name (shader-attribute-type a))
                                 (shader-attribute-glsl-name a)))
                       (dolist (v v-specs)
                         (format s "varying ~A ~A;~%" (%type-glsl-name (shader-varying-type v))
                                 (shader-varying-glsl-name v)))
                       (format s "~%"))
                     (progn
                       (format s "#version 300 es~%")
                       (format s "precision ~A float;~%precision ~A int;~%~%" prec prec)
                       (dolist (a a-specs)
                         (format s "layout(location = ~D) in ~A ~A;~%"
                                 (shader-attribute-location a)
                                 (%type-glsl-name (shader-attribute-type a))
                                 (shader-attribute-glsl-name a)))
                       (dolist (v v-specs)
                         (format s "out ~A ~A;~%" (%type-glsl-name (shader-varying-type v))
                                 (shader-varying-glsl-name v)))
                       (format s "~%")))
                 (%emit-glsl-uniforms u-specs s)
                 (%emit-glsl-helpers ctx s)
                 (format s "void main() {~%")
                 (let ((res (%emit-glsl-expr root-ir ctx s 2)))
                   (format s "  gl_Position = ~A;~%" res))
                 (format s "}~%"))))
        (values glsl a-specs v-specs u-specs)))))

(defmacro define-vertex-shader (name options &body body)
  "Compile and register a glisp vertex shader NAME in *VERTEX-SHADERS*."
  (let ((key (%sym-key name)))
    `(multiple-value-bind (glsl a-specs v-specs u-specs)
         (compile-vertex-glsl ',body
                              :attributes ',(getf options :attributes)
                              :varyings ',(getf options :varyings)
                              :uniforms ',(getf options :uniforms)
                              :version ,(or (getf options :version) :es300)
                              :precision ,(or (getf options :precision) :highp))
       (let ((prog (make-instance 'vertex-shader-program
                                  :name ',key
                                  :title ,(or (getf options :title) (string-capitalize (symbol-name key)))
                                  :doc ,(or (getf options :doc) "")
                                  :attributes a-specs
                                  :varyings v-specs
                                  :uniform-specs u-specs
                                  :glsl glsl)))
         (setf (gethash ',key *vertex-shaders*) prog)
         prog))))

(defun find-vertex-shader (name)
  "Look up a registered VERTEX-SHADER-PROGRAM by keyword/symbol NAME, or return NIL."
  (when name
    (if (typep name 'vertex-shader-program)
        name
        (gethash (%sym-key name) *vertex-shaders*))))

(defun list-vertex-shaders ()
  "Return a list of all registered VERTEX-SHADER-PROGRAM instances sorted by name."
  (let ((out nil))
    (maphash (lambda (k v) (declare (ignore k)) (push v out)) *vertex-shaders*)
    (sort out #'string< :key (lambda (p) (symbol-name (vertex-shader-name p))))))

(defun remove-vertex-shader (name)
  "Remove vertex shader NAME from *VERTEX-SHADERS*. Returns true if an entry was removed."
  (when name
    (remhash (%sym-key name) *vertex-shaders*)))

;;; ---------------------------------------------------------------------------
;;; 3. Compute Shader Program Class, Registry & Compiler (#version 310 es)
;;; ---------------------------------------------------------------------------

(defclass compute-shader-program ()
  ((name          :initarg :name          :initform nil :accessor compute-shader-name)
   (title         :initarg :title         :initform ""  :accessor compute-shader-title)
   (doc           :initarg :doc           :initform ""  :accessor compute-shader-doc)
   (local-size    :initarg :local-size    :initform '(64 1 1) :accessor compute-shader-local-size)
   (buffers       :initarg :buffers       :initform nil :accessor compute-shader-buffers)
   (uniform-specs :initarg :uniform-specs :initform nil :accessor compute-shader-uniform-specs)
   (glsl          :initarg :glsl          :initform ""  :accessor compute-shader-glsl))
  (:documentation "Compiled glisp GLES 3.10 compute shader program holding #version 310 es GLSL source, local workgroup size, std430 SSBO bindings, and uniform metadata."))

(dolist (pair
         '((compute-shader-name          . "Return or set the keyword name of a COMPUTE-SHADER-PROGRAM.")
           (compute-shader-title         . "Return or set the display title of a COMPUTE-SHADER-PROGRAM.")
           (compute-shader-doc           . "Return or set the documentation string of a COMPUTE-SHADER-PROGRAM.")
           (compute-shader-local-size    . "Return or set the 3-element (X Y Z) workgroup local size of a COMPUTE-SHADER-PROGRAM.")
           (compute-shader-buffers       . "Return or set the list of SHADER-BUFFER-SPEC std430 bindings of a COMPUTE-SHADER-PROGRAM.")
           (compute-shader-uniform-specs . "Return or set the list of SHADER-UNIFORM-SPEC descriptors of a COMPUTE-SHADER-PROGRAM.")
           (compute-shader-glsl          . "Return or set the compiled #version 310 es compute shader GLSL source string.")))
  (setf (documentation (car pair) 'function) (cdr pair)))

(defvar *compute-shaders* (make-hash-table :test #'eq)
  "Registry mapping keyword names to compiled COMPUTE-SHADER-PROGRAM instances.")

(defun compile-compute-glsl (body-forms &key (local-size '(64 1 1)) buffers uniforms (precision :highp))
  "Compile Common Lisp compute shader BODY-FORMS into GLSL ES 3.10 (#version 310 es).
LOCAL-SIZE is a 3-element list (X Y Z) of positive workgroup dimensions (default (64 1 1)).
BUFFERS is a list of (NAME ELEMENT-TYPE &key BINDING ACCESS) std430 SSBO declarations.
Provides GLOBAL-INVOCATION-ID, LOCAL-INVOCATION-ID, WORKGROUP-ID, NUM-WORKGROUPS (:uvec3),
LOCAL-INVOCATION-INDEX (:uint), BUF-REF, BUF-LEN, BARRIER, MEMORY-BARRIER-BUFFER, and atomics.
Returns (VALUES GLSL-STRING BUFFER-SPECS UNIFORM-SPECS)."
  (unless (and (listp local-size) (= (length local-size) 3)
               (every (lambda (n) (and (integerp n) (plusp n))) local-size))
    (%compile-error local-size "Compute :LOCAL-SIZE must be a list of 3 positive integers (X Y Z), got ~S" local-size))
  (unless (member precision '(:highp :mediump :lowp))
    (%compile-error precision "Unsupported compute GLSL precision ~S" precision))
  (let* ((forms (%normalize-body-forms body-forms))
         (b-specs (loop for raw in buffers for idx from 0 collect (%parse-buffer-spec raw idx)))
         (u-specs (mapcar #'%parse-uniform-spec uniforms))
         (ctx (make-compile-ctx :stage :compute :uniforms u-specs :buffers b-specs
                                :version :es310 :precision precision))
         (env (%make-base-env u-specs :include-frag-inputs nil)))
    ;; Built-in compute invocation inputs
    (dolist (spec '((:global-invocation-id   "gl_GlobalInvocationID"   :uvec3)
                    (:local-invocation-id    "gl_LocalInvocationID"    :uvec3)
                    (:workgroup-id           "gl_WorkGroupID"          :uvec3)
                    (:num-workgroups         "gl_NumWorkGroups"        :uvec3)
                    (:local-invocation-index "gl_LocalInvocationIndex" :uint)))
      (push (make-env-binding :key (first spec)
                              :glsl-name (second spec)
                              :type (third spec)
                              :kind :builtin
                              :writable-p nil)
            env))
    (dolist (reserved '("u_resolution" "u_time" "u_scale" "u_mouse"))
      (setf (gethash reserved (compile-ctx-used-names ctx)) 1))
    (dolist (u u-specs)
      (setf (gethash (shader-uniform-glsl-name u) (compile-ctx-used-names ctx)) 1))
    (dolist (b b-specs)
      (setf (gethash (shader-buffer-glsl-name b) (compile-ctx-used-names ctx)) 1))
    (let ((root-ir (%analyze-body forms env ctx nil forms)))
      (setf root-ir (%optimize-ir root-ir ctx))
      (let* ((prec (%precision-glsl-name precision))
             (glsl
               (with-output-to-string (s)
                 (format s "#version 310 es~%")
                 (format s "precision ~A float;~%precision ~A int;~%~%" prec prec)
                 (format s "layout(local_size_x = ~D, local_size_y = ~D, local_size_z = ~D) in;~%~%"
                         (first local-size) (second local-size) (third local-size))
                 (dolist (b b-specs)
                   (let ((qual (ecase (shader-buffer-access b)
                                 (:read-write "")
                                 (:readonly "readonly ")
                                 (:writeonly "writeonly "))))
                     (format s "layout(std430, binding = ~D) ~Abuffer _glisp_ssbo_~A { ~A ~A[]; };~%"
                             (shader-buffer-binding b)
                             qual
                             (shader-buffer-glsl-name b)
                             (%type-glsl-name (shader-buffer-element-type b))
                             (shader-buffer-glsl-name b))))
                 (when b-specs (format s "~%"))
                 (%emit-glsl-uniforms u-specs s)
                 (%emit-glsl-helpers ctx s)
                 (format s "void main() {~%")
                 (%emit-glsl-stmt root-ir ctx s 2)
                 (format s "}~%"))))
        (values glsl b-specs u-specs)))))

(defmacro define-compute-shader (name options &body body)
  "Compile and register a glisp GLES 3.10 compute shader NAME in *COMPUTE-SHADERS*."
  (let ((key (%sym-key name)))
    `(multiple-value-bind (glsl b-specs u-specs)
         (compile-compute-glsl ',body
                               :local-size ',(or (getf options :local-size) '(64 1 1))
                               :buffers ',(getf options :buffers)
                               :uniforms ',(getf options :uniforms)
                               :precision ,(or (getf options :precision) :highp))
       (let ((prog (make-instance 'compute-shader-program
                                  :name ',key
                                  :title ,(or (getf options :title) (string-capitalize (symbol-name key)))
                                  :doc ,(or (getf options :doc) "")
                                  :local-size ',(or (getf options :local-size) '(64 1 1))
                                  :buffers b-specs
                                  :uniform-specs u-specs
                                  :glsl glsl)))
         (setf (gethash ',key *compute-shaders*) prog)
         prog))))

(defun find-compute-shader (name)
  "Look up a registered COMPUTE-SHADER-PROGRAM by keyword/symbol NAME, or return NIL."
  (when name
    (if (typep name 'compute-shader-program)
        name
        (gethash (%sym-key name) *compute-shaders*))))

(defun list-compute-shaders ()
  "Return a list of all registered COMPUTE-SHADER-PROGRAM instances sorted by name."
  (let ((out nil))
    (maphash (lambda (k v) (declare (ignore k)) (push v out)) *compute-shaders*)
    (sort out #'string< :key (lambda (p) (symbol-name (compute-shader-name p))))))

(defun remove-compute-shader (name)
  "Remove compute shader NAME from *COMPUTE-SHADERS*. Returns true if an entry was removed."
  (when name
    (remhash (%sym-key name) *compute-shaders*)))
