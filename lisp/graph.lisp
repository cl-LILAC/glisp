;;;; Declarative multi-pass GPU render graph runner for glisp/egl.
;;;;
;;;; Compiles and manages multi-pass, ping-pong feedback, scaled-resolution,
;;;; float-FBO, MRT, and mipmap pipelines and executes the entire DAG inside
;;;; a single WITH-EGL-BATCH scope (one eglMakeCurrent per frame).

(in-package #:glisp.egl)

(defstruct (render-graph-pass (:conc-name rgp-))
  (name :pass :type keyword)
  (prog-id 0 :type fixnum)
  (width 1 :type fixnum)
  (height 1 :type fixnum)
  (ping-pong-p nil :type boolean)
  (mipmaps-p nil :type boolean)
  (attachments 1 :type fixnum)
  (targets nil :type list)       ; (target-a) or (target-a target-b)
  (active-idx 0 :type fixnum)    ; index of last-written target
  (default-uniforms nil :type list) ; default (glsl-name type val) from glisp shader specs
  (inputs nil :type list))       ; list of (uniform-glsl-name src-pass-key prev-p attachment-idx)

(defstruct (render-graph (:conc-name rg-) (:constructor %make-render-graph))
  "Compiled multi-pass GPU render graph holding shader programs, offscreen FBO
targets (including ping-pong pairs, float FBOs, MRT attachments, and mipmaps),
and pass wiring for batched single-eglMakeCurrent execution."
  (width 1 :type fixnum)
  (height 1 :type fixnum)
  (passes nil :type list)
  (pass-table (make-hash-table :test #'eq)))

(defun %rg-resolve-glsl (shader-spec version precision premultiply clamp)
  (cond
    ((stringp shader-spec) shader-spec)
    (t
     (let ((prog (glisp:find-shader shader-spec)))
       (unless prog
         (error "Unknown glisp shader ~S in render graph" shader-spec))
       (glisp:shader-glsl-for prog
                              :version version
                              :precision precision
                              :premultiply premultiply
                              :clamp clamp)))))

(defun %rg-parse-input (spec)
  ;; Accepted shapes:
  ;;   (:u-tex :pass-name)
  ;;   (:u-tex :pass-name :prev)
  ;;   (:u-tex :pass-name :attachment 1)
  ;;   (:u-tex :pass-name :prev :attachment 1)
  (let* ((uname (%normalize-uniform-name (first spec)))
         (src-pass (second spec))
         (rest (cddr spec))
         (prev-p (not (null (member :prev rest))))
         (att-pos (position :attachment rest))
         (att (if (and att-pos (< (1+ att-pos) (length rest)))
                  (nth (1+ att-pos) rest)
                  0)))
    (list uname src-pass prev-p att)))

(defun make-render-graph (width height pass-specs &key (version :auto) (precision :highp))
  "Compile and allocate a multi-pass GPU RENDER-GRAPH for base dimensions
WIDTH x HEIGHT from PASS-SPECS. Each pass spec is a plist supporting:
  :NAME        keyword pass identifier (required)
  :SHADER      registered glisp shader name/program or raw GLSL string (required)
  :SCALE       resolution multiplier relative to WIDTH/HEIGHT (default 1.0)
  :WIDTH / :HEIGHT  explicit pixel dimensions overriding :SCALE
  :FORMAT      FBO pixel format (:RGBA8 default, :RGBA16F, :RGBA32F, :R32F, :RG16F)
  :FILTER      texture filter (:LINEAR default or :NEAREST)
  :MIPMAPS     when true, enables hardware mipmap chain generation after each pass
  :ATTACHMENTS number of MRT color attachments 1..4 (default 1)
  :PING-PONG   when true, allocates two targets and swaps each step for feedback
  :PREMULTIPLY whether glisp shader output is premultiplied (default NIL for float/MRT, T otherwise)
  :INPUTS      list of (UNIFORM-NAME SRC-PASS [:PREV] [:ATTACHMENT N]) bindings.
Returns a RENDER-GRAPH instance; release GPU resources with DESTROY-RENDER-GRAPH."
  (let* ((eff-ver (if (eq version :auto)
                      (if (egl-gles3-p) :es300 :es100)
                      version))
         (graph (%make-render-graph :width width :height height))
         (created-passes nil))
    (handler-case
        (with-egl-batch ()
          (dolist (ps pass-specs)
            (let* ((name (or (getf ps :name) (error "Render graph pass missing :NAME: ~S" ps)))
                   (shader-spec (or (getf ps :shader) (error "Render graph pass ~S missing :SHADER" name)))
                   (scale (float (or (getf ps :scale) 1.0f0) 1.0f0))
                   (pw (max 1 (truncate (or (getf ps :width) (round (* width scale))))))
                   (ph (max 1 (truncate (or (getf ps :height) (round (* height scale))))))
                   (fmt (or (getf ps :format) :rgba8))
                   (flt (or (getf ps :filter) :linear))
                   (mips (not (null (getf ps :mipmaps))))
                   (att (or (getf ps :attachments) 1))
                   (pp (not (null (getf ps :ping-pong))))
                   (premul (if (member :premultiply ps)
                               (not (null (getf ps :premultiply)))
                               (and (eq fmt :rgba8) (= att 1))))
                   (clamp-p (if (member :clamp ps)
                                (not (null (getf ps :clamp)))
                                (and (eq fmt :rgba8) (= att 1))))
                   (glsl (%rg-resolve-glsl shader-spec eff-ver precision premul clamp-p))
                   (shader-prog (unless (stringp shader-spec) (glisp:find-shader shader-spec)))
                   (def-unifs (when shader-prog
                                (loop for spec in (glisp:shader-uniform-specs shader-prog)
                                      for ty = (glisp:shader-uniform-type spec)
                                      unless (eq ty :sampler2d)
                                      collect (list (glisp:shader-uniform-glsl-name spec)
                                                    ty
                                                    (glisp:shader-uniform-default spec)))))
                   (inputs (mapcar #'%rg-parse-input (getf ps :inputs))))
              (multiple-value-bind (prog-id err) (egl-compile glsl)
                (unless prog-id
                  (error "Failed compiling render graph pass ~S: ~A" name err))
                (let* ((t0 (egl-target-create pw ph :filter flt :format fmt
                                                    :mipmaps mips :attachments att))
                       (t1 (when (and t0 pp)
                             (egl-target-create pw ph :filter flt :format fmt
                                                      :mipmaps mips :attachments att))))
                  (when (or (null t0) (and pp (null t1)))
                    (when t0 (egl-target-destroy t0))
                    (when t1 (egl-target-destroy t1))
                    (egl-destroy-program prog-id)
                    (error "Failed allocating FBO target(s) for render graph pass ~S (~Dx~D ~S)"
                           name pw ph fmt))
                  (let ((pass (make-render-graph-pass
                               :name name
                               :prog-id prog-id
                               :width pw
                               :height ph
                               :ping-pong-p pp
                               :mipmaps-p mips
                               :attachments att
                               :targets (if pp (list t0 t1) (list t0))
                               :active-idx 0
                               :default-uniforms def-unifs
                               :inputs inputs)))
                    (push pass created-passes)
                    (setf (gethash name (rg-pass-table graph)) pass)))))))
      (error (e)
        ;; Roll back partial GPU allocations cleanly
        (setf (rg-passes graph) (nreverse created-passes))
        (destroy-render-graph graph)
        (error e)))
    (setf (rg-passes graph) (nreverse created-passes))
    graph))

(defun destroy-render-graph (graph)
  "Destroy all compiled GL programs and FBO targets owned by RENDER-GRAPH."
  (when graph
    (with-egl-batch ()
      (dolist (p (rg-passes graph))
        (when (plusp (rgp-prog-id p))
          (egl-destroy-program (rgp-prog-id p))
          (setf (rgp-prog-id p) 0))
        (dolist (tid (rgp-targets p))
          (when (and tid (plusp tid))
            (egl-target-destroy tid)))
        (setf (rgp-targets p) nil)))
    (setf (rg-passes graph) nil)
    (clrhash (rg-pass-table graph)))
  (values))

(defun %rg-find-pass (graph pass-name)
  (if pass-name
      (gethash pass-name (rg-pass-table graph))
      (car (last (rg-passes graph)))))

(defun render-graph-target (graph &optional pass-name)
  "Return the active FBO target ID of PASS-NAME in RENDER-GRAPH (defaults to the
final pass), suitable for zero-copy DMA-BUF export or readback."
  (let ((p (%rg-find-pass graph pass-name)))
    (when (and p (rgp-targets p))
      (nth (rgp-active-idx p) (rgp-targets p)))))

(defun render-graph-texture (graph &key pass (attachment 0))
  "Return the GL texture ID backing the active target of PASS (defaults to the
final pass; color ATTACHMENT 0..3, default 0) in RENDER-GRAPH."
  (let ((tid (render-graph-target graph pass)))
    (when tid
      (egl-target-texture tid :attachment attachment))))

(defun run-render-graph (graph time-sec &key (scale 1.0f0) uniforms (steps 1) (dt 0.0f0))
  "Execute all passes in RENDER-GRAPH inside a single WITH-EGL-BATCH scope
\(one eglMakeCurrent for the entire frame). Runs STEPS iterations (advancing
TIME-SEC by DT each step for multi-substep simulations), auto-swapping ping-pong
buffers and auto-generating mipmaps where configured.
UNIFORMS may be a flat normalized uniform list (passed to every pass) or an alist
of (PASS-NAME . UNIFORM-LIST) plus optional :ALL entry.
Returns the final pass's active FBO target ID on success, or NIL on failure."
  (when (and graph (rg-passes graph))
    (let* ((is-per-pass (and (consp uniforms)
                             (consp (first uniforms))
                             (keywordp (caar uniforms))
                             (gethash (caar uniforms) (rg-pass-table graph))))
           (global-unifs (if is-per-pass (cdr (assoc :all uniforms)) uniforms))
           (cur-time (float (or time-sec 0.0f0) 1.0f0))
           (dt-f (float (or dt 0.0f0) 1.0f0)))
      (with-egl-batch ()
        (dotimes (step (max 1 (truncate steps)))
          (let ((ran nil))
            (dolist (p (rg-passes graph))
              (let* ((write-idx (if (rgp-ping-pong-p p) (- 1 (rgp-active-idx p)) 0))
                     (dst-tid (nth write-idx (rgp-targets p)))
                     (pass-unifs (when is-per-pass (cdr (assoc (rgp-name p) uniforms))))
                     (bound-unifs nil))
                ;; Bind declared inter-pass texture inputs
                (dolist (inp (rgp-inputs p))
                  (destructuring-bind (uname src-name prev-p att) inp
                    (let ((src (gethash src-name (rg-pass-table graph))))
                      (when (and src (rgp-targets src))
                        (let* ((src-ran-p (not (null (member src-name ran :test #'eq))))
                               (read-idx (cond
                                           ((not (rgp-ping-pong-p src)) 0)
                                           ((eq src p) (rgp-active-idx src))
                                           ((and prev-p src-ran-p) (- 1 (rgp-active-idx src)))
                                           (t (rgp-active-idx src))))
                               (src-tid (nth read-idx (rgp-targets src)))
                               (tex (egl-target-texture src-tid :attachment att)))
                          (when tex
                            (push (list uname :sampler2d tex) bound-unifs)))))))
                ;; Merge default shader uniforms, global uniforms, per-pass uniforms, and graph inputs
                ;; (later uniforms in bound-unifs override earlier ones in glUniform* calls).
                (dolist (u (rgp-default-uniforms p)) (push u bound-unifs))
                (dolist (u global-unifs) (push u bound-unifs))
                (dolist (u pass-unifs) (push u bound-unifs))
                (setf bound-unifs (nreverse bound-unifs))
                (unless (egl-render-to-target (rgp-prog-id p) dst-tid cur-time scale
                                              :uniforms bound-unifs)
                  (return-from run-render-graph nil))
                (when (rgp-ping-pong-p p)
                  (setf (rgp-active-idx p) write-idx))
                (when (rgp-mipmaps-p p)
                  (egl-target-generate-mipmaps dst-tid))
                (push (rgp-name p) ran))))
          (incf cur-time dt-f)))
      (render-graph-target graph))))
