;;;; glisp — Compile-time forward-mode automatic differentiation pass
;;;; Differentiates typed shader IR expressions for (grad expr var),
;;;; (deriv expr var), and (sdf-normal expr p) into pure glisp IR that
;;;; compiles identically to GLSL ES 3.00 / ES 1.00, scalar SRA CPU,
;;;; AVX2+FMA SIMD, and ARM64 NEON with a single primal evaluation.

(in-package #:glisp)

;;; ---------------------------------------------------------------------------
;;; 1. IR Builders & Sparse-Zero Tangent Helpers
;;; ---------------------------------------------------------------------------

(defun %ad-lit (val)
  (make-ir-lit :type :float :value (float val 1.0f0)))

(defun %ad-zero-node (ty)
  "Construct a zero literal or zero vector/matrix constructor of shader type TY."
  (cond
    ((eq ty :float) (%ad-lit 0.0f0))
    ((or (%vector-type-p ty) (%matrix-type-p ty))
     (make-ir-ctor :type ty :target-type ty :args (list (%ad-lit 0.0f0))))
    (t (error "Autodiff cannot construct zero of non-float type ~S" ty))))

(defun %ad-basis-node (ty axis)
  "Construct unit basis vector/scalar of type TY along component AXIS (0..3)."
  (if (eq ty :float)
      (%ad-lit 1.0f0)
      (let ((n (%type-arity ty)))
        (make-ir-ctor :type ty :target-type ty
                      :args (loop for i below n
                                  collect (%ad-lit (if (= i axis) 1.0f0 0.0f0)))))))

(defun %ad-zero-tangents (dim)
  (make-list dim :initial-element nil))

(defun %ad-all-zero-p (tangents)
  (every #'null tangents))

(defun %ad-nz (node ty)
  "Convert sparse tangent NODE (possibly NIL) to a concrete IR node of type TY."
  (or node (%ad-zero-node ty)))

(defun %ad-bin (op ty l r)
  (make-ir-binary :type ty :op op :left l :right r))

(defun %ad-call (name glsl-name ty &rest args)
  (make-ir-call :type ty :kind :builtin :name name :glsl-name glsl-name :args args))

(defun %ad-add (ty a b)
  (cond
    ((null a) b)
    ((null b) a)
    (t (%ad-bin :add ty a b))))

(defun %ad-sub (ty a b)
  (cond
    ((null b) a)
    ((null a) (make-ir-unary :type ty :op :neg :arg b))
    (t (%ad-bin :sub ty a b))))

(defun %ad-neg (ty a)
  (when a (make-ir-unary :type ty :op :neg :arg a)))

(defun %ad-mul (ty a b)
  (when (and a b)
    (%ad-bin :mul ty a b)))

(defun %ad-div (ty a b)
  (when a
    (%ad-bin :div ty a b)))

(defun %ad-safe-denom (expr &optional (eps 1.0f-12))
  (let ((ty (ir-node-type expr)))
    (%ad-call :max "max" ty expr
              (if (eq ty :float)
                  (%ad-lit eps)
                  (make-ir-ctor :type ty :target-type ty :args (list (%ad-lit eps)))))))

(defun %ad-comp (expr idx)
  "Extract scalar component IDX (0..3) of vector/float EXPR."
  (if (eq (ir-node-type expr) :float)
      expr
      (let ((ch (char "xyzw" idx)))
        (make-ir-swizzle :type :float :expr expr
                         :components (string ch) :indices (list idx)))))

(defun %ad-select (ty cmp-op a b da db)
  "Emit component-wise derivative of min/max using CMP-OP (:lt or :gt)."
  (when (and (null da) (null db))
    (return-from %ad-select nil))
  (let ((da* (%ad-nz da ty))
        (db* (%ad-nz db ty)))
    (if (eq ty :float)
        (make-ir-if :type :float
                    :test (%ad-bin cmp-op :bool a b)
                    :then-branch da*
                    :else-branch db*)
        (let ((n (%type-arity ty)))
          (make-ir-ctor
           :type ty :target-type ty
           :args (loop for i below n
                       collect (make-ir-if :type :float
                                           :test (%ad-bin cmp-op :bool (%ad-comp a i) (%ad-comp b i))
                                           :then-branch (%ad-comp da* i)
                                           :else-branch (%ad-comp db* i))))))))

(defun %ad-clamp-deriv (ty x lo hi dx dlo dhi)
  (when (and (null dx) (null dlo) (null dhi))
    (return-from %ad-clamp-deriv nil))
  (let ((dx* (%ad-nz dx ty))
        (dlo* (%ad-nz dlo ty))
        (dhi* (%ad-nz dhi ty)))
    (flet ((scalar-sel (xv lov hiv dxv dlov dhiv)
             (make-ir-if :type :float
                         :test (%ad-bin :lt :bool xv lov)
                         :then-branch dlov
                         :else-branch (make-ir-if :type :float
                                                  :test (%ad-bin :gt :bool xv hiv)
                                                  :then-branch dhiv
                                                  :else-branch dxv))))
      (if (eq ty :float)
          (scalar-sel x lo hi dx* dlo* dhi*)
          (let ((n (%type-arity ty)))
            (make-ir-ctor
             :type ty :target-type ty
             :args (loop for i below n
                         collect (scalar-sel (%ad-comp x i)
                                             (if (eq (ir-node-type lo) :float) lo (%ad-comp lo i))
                                             (if (eq (ir-node-type hi) :float) hi (%ad-comp hi i))
                                             (%ad-comp dx* i)
                                             (if (eq (ir-node-type lo) :float) dlo* (%ad-comp dlo* i))
                                             (if (eq (ir-node-type hi) :float) dhi* (%ad-comp dhi* i))))))))))

(defun %ad-wrap-stmts (stmts final-ir)
  "Wrap an ordered list of (:BIND key glsl ty init) and (:STMT node) items around FINAL-IR."
  (if (null stmts)
      final-ir
      (let ((head (first stmts))
            (rest (rest stmts)))
        (ecase (first head)
          (:bind
           ;; Coalesce consecutive :bind entries into a single ir-let
           (let ((binds (list (rest head)))
                 (tail rest))
             (loop while (and tail (eq (first (first tail)) :bind)) do
               (push (rest (first tail)) binds)
               (setf tail (rest tail)))
             (let ((inner (%ad-wrap-stmts tail final-ir)))
               (make-ir-let :type (if inner (ir-node-type inner) :void)
                            :bindings (nreverse binds)
                            :body (if inner
                                      (if (ir-progn-p inner) (ir-progn-forms inner) (list inner))
                                      nil)))))
          (:stmt
           (let ((inner (%ad-wrap-stmts rest final-ir)))
             (if inner
                 (make-ir-progn
                  :type (ir-node-type inner)
                  :forms (cons (second head)
                               (if (ir-progn-p inner) (ir-progn-forms inner) (list inner))))
                 (second head))))))))

;;; ---------------------------------------------------------------------------
;;; 2. Forward-Mode Dual-Number IR Differentiator
;;; ---------------------------------------------------------------------------

(defun %differentiate-ir (expr-ir target-glsl target-ty ctx form)
  "Differentiate scalar :FLOAT expression EXPR-IR with respect to variable TARGET-GLSL
of type TARGET-TY (:float, :vec2, :vec3, or :vec4). Returns an optimized IR node of type TARGET-TY."
  (unless (eq (ir-node-type expr-ir) :float)
    (%compile-error form "GRAD/DERIV expects a :FLOAT expression, got ~S" (ir-node-type expr-ir)))
  (unless (member target-ty '(:float :vec2 :vec3 :vec4))
    (%compile-error form "GRAD/DERIV differentiation variable must be :FLOAT or :VEC2/:VEC3/:VEC4, got ~S" target-ty))
  ;; Inline acyclic user helper functions (like bench-map-scene / sd-torus) before differentiating
  (let* ((inlined (%inline-cpu-helpers expr-ir ctx :max-fn-nodes 2000 :max-total-nodes 12000))
         (mutated (%collect-mutated-vars inlined))
         (dim (%type-arity target-ty))
         (counter 0)
         (stmts nil)
         (var-primals (make-hash-table :test #'equal))
         (var-tangents (make-hash-table :test #'equal)))
    ;; Seed target variable with identity basis tangents
    (setf (gethash target-glsl var-tangents)
          (loop for k below dim collect (%ad-basis-node target-ty k)))

    (labels
        ((fresh-var (prefix ty)
           (let* ((name (format nil "_ad_~A_~D" prefix (incf counter)))
                  (key (%sym-key name)))
             (values key name (make-ir-var :type ty :key key :glsl-name name :kind :local))))

         (emit-bind (prefix ty init-ir)
           (multiple-value-bind (key name var-ir) (fresh-var prefix ty)
             (push (list :bind key name ty init-ir) stmts)
             var-ir))

         (emit-stmt (node)
           (push (list :stmt node) stmts))

         (share (node &optional (prefix "t"))
           (if (or (ir-lit-p node) (ir-var-p node))
               node
               (emit-bind prefix (ir-node-type node) node)))

         (share-tangents (tlist &optional (prefix "dt"))
           (loop for dt in tlist
                 collect (if (or (null dt) (ir-lit-p dt) (ir-var-p dt))
                             dt
                             (emit-bind prefix (ir-node-type dt) dt))))

         (broadcast-arg (node dlist target-type)
           (if (and (eq (ir-node-type node) :float) (not (eq target-type :float)))
               (values (make-ir-ctor :type target-type :target-type target-type :args (list node))
                       (mapcar (lambda (d)
                                 (when d (make-ir-ctor :type target-type :target-type target-type :args (list d))))
                               dlist))
               (values node dlist)))

         (diff-builtin (name res-ty args)
           ;; Differentiate all arguments first and share non-trivial primals
           (let ((ps nil) (ds nil))
             (dolist (a args)
               (multiple-value-bind (p d) (diff a)
                 (push (share p "a") ps)
                 (push (share-tangents d "da") ds)))
             (setf ps (nreverse ps) ds (nreverse ds))
             (let* ((a (first ps)) (da (first ds))
                    (b (second ps)) (db (second ds))
                    (c (third ps)) (dc (third ds)))
               (case name
                 ;; Piecewise-constant functions -> zero derivative
                 ((:floor :ceil :trunc :round :step :sign :dfdx :dfdy :fwidth)
                  (values (make-ir-call :type res-ty :kind :builtin :name name
                                        :glsl-name (string-downcase (symbol-name name)) :args ps)
                          (%ad-zero-tangents dim)))
                 (:fract
                  (values (%ad-call :fract "fract" res-ty a) da))
                 (:radians
                  (let ((k (%ad-lit (/ pi 180.0d0))))
                    (values (%ad-call :radians "radians" res-ty a)
                            (mapcar (lambda (d) (%ad-mul res-ty d k)) da))))
                 (:degrees
                  (let ((k (%ad-lit (/ 180.0d0 pi))))
                    (values (%ad-call :degrees "degrees" res-ty a)
                            (mapcar (lambda (d) (%ad-mul res-ty d k)) da))))
                 (:abs
                  (let ((p (%ad-call :abs "abs" res-ty a)))
                    (if (%ad-all-zero-p da)
                        (values p da)
                        (let ((sgn (share (%ad-call :sign "sign" res-ty a) "sgn")))
                          (values p (mapcar (lambda (d) (%ad-mul res-ty sgn d)) da))))))
                 (:sin
                  (let ((p (%ad-call :sin "sin" res-ty a)))
                    (if (%ad-all-zero-p da)
                        (values p da)
                        (let ((ca (share (%ad-call :cos "cos" res-ty a) "cos")))
                          (values p (mapcar (lambda (d) (%ad-mul res-ty ca d)) da))))))
                 (:cos
                  (let ((p (%ad-call :cos "cos" res-ty a)))
                    (if (%ad-all-zero-p da)
                        (values p da)
                        (let ((nsa (share (make-ir-unary :type res-ty :op :neg
                                                         :arg (%ad-call :sin "sin" res-ty a)) "nsin")))
                          (values p (mapcar (lambda (d) (%ad-mul res-ty nsa d)) da))))))
                 (:tan
                  (let ((p (%ad-call :tan "tan" res-ty a)))
                    (if (%ad-all-zero-p da)
                        (values p da)
                        (let* ((ca (share (%ad-call :cos "cos" res-ty a) "cos"))
                               (c2 (share (%ad-safe-denom (%ad-bin :mul res-ty ca ca)) "c2")))
                          (values p (mapcar (lambda (d) (%ad-div res-ty d c2)) da))))))
                 (:sinh
                  (let ((p (%ad-call :sinh "sinh" res-ty a)))
                    (if (%ad-all-zero-p da)
                        (values p da)
                        (let ((ch (share (%ad-call :cosh "cosh" res-ty a) "cosh")))
                          (values p (mapcar (lambda (d) (%ad-mul res-ty ch d)) da))))))
                 (:cosh
                  (let ((p (%ad-call :cosh "cosh" res-ty a)))
                    (if (%ad-all-zero-p da)
                        (values p da)
                        (let ((sh (share (%ad-call :sinh "sinh" res-ty a) "sinh")))
                          (values p (mapcar (lambda (d) (%ad-mul res-ty sh d)) da))))))
                 (:tanh
                  (let ((p (share (%ad-call :tanh "tanh" res-ty a) "th")))
                    (if (%ad-all-zero-p da)
                        (values p da)
                        (let* ((one (if (eq res-ty :float) (%ad-lit 1.0f0)
                                        (make-ir-ctor :type res-ty :target-type res-ty :args (list (%ad-lit 1.0f0)))))
                               (sech2 (share (%ad-bin :sub res-ty one (%ad-bin :mul res-ty p p)) "sech2")))
                          (values p (mapcar (lambda (d) (%ad-mul res-ty sech2 d)) da))))))
                 (:exp
                  (let ((p (share (%ad-call :exp "exp" res-ty a) "exp")))
                    (values p (mapcar (lambda (d) (%ad-mul res-ty p d)) da))))
                 (:exp2
                  (let ((p (share (%ad-call :exp2 "exp2" res-ty a) "exp2")))
                    (if (%ad-all-zero-p da)
                        (values p da)
                        (let ((k (share (%ad-bin :mul res-ty p (%ad-lit (log 2.0d0))) "e2k")))
                          (values p (mapcar (lambda (d) (%ad-mul res-ty k d)) da))))))
                 (:log
                  (let ((p (%ad-call :log "log" res-ty a)))
                    (if (%ad-all-zero-p da)
                        (values p da)
                        (let ((sa (share (%ad-safe-denom a) "sla")))
                          (values p (mapcar (lambda (d) (%ad-div res-ty d sa)) da))))))
                 (:log2
                  (let ((p (%ad-call :log2 "log2" res-ty a)))
                    (if (%ad-all-zero-p da)
                        (values p da)
                        (let ((den (share (%ad-bin :mul res-ty (%ad-safe-denom a) (%ad-lit (log 2.0d0))) "sl2")))
                          (values p (mapcar (lambda (d) (%ad-div res-ty d den)) da))))))
                 (:sqrt
                  (let ((p (share (%ad-call :sqrt "sqrt" res-ty a) "sq")))
                    (if (%ad-all-zero-p da)
                        (values p da)
                        (let ((den (share (%ad-bin :mul res-ty (%ad-lit 2.0f0) (%ad-safe-denom p)) "sq2")))
                          (values p (mapcar (lambda (d) (%ad-div res-ty d den)) da))))))
                 (:inversesqrt
                  (let ((p (share (%ad-call :inversesqrt "inversesqrt" res-ty a) "isq")))
                    (if (%ad-all-zero-p da)
                        (values p da)
                        (let ((k (share (%ad-bin :mul res-ty (%ad-lit -0.5f0)
                                                 (%ad-bin :mul res-ty p (%ad-bin :mul res-ty p p))) "isqk")))
                          (values p (mapcar (lambda (d) (%ad-mul res-ty k d)) da))))))
                 (:asin
                  (let ((p (%ad-call :asin "asin" res-ty a)))
                    (if (%ad-all-zero-p da)
                        (values p da)
                        (let* ((one (if (eq res-ty :float) (%ad-lit 1.0f0)
                                        (make-ir-ctor :type res-ty :target-type res-ty :args (list (%ad-lit 1.0f0)))))
                               (den (share (%ad-call :sqrt "sqrt" res-ty
                                                     (%ad-safe-denom (%ad-bin :sub res-ty one (%ad-bin :mul res-ty a a)))) "asind")))
                          (values p (mapcar (lambda (d) (%ad-div res-ty d den)) da))))))
                 (:acos
                  (let ((p (%ad-call :acos "acos" res-ty a)))
                    (if (%ad-all-zero-p da)
                        (values p da)
                        (let* ((one (if (eq res-ty :float) (%ad-lit 1.0f0)
                                        (make-ir-ctor :type res-ty :target-type res-ty :args (list (%ad-lit 1.0f0)))))
                               (den (share (%ad-call :sqrt "sqrt" res-ty
                                                     (%ad-safe-denom (%ad-bin :sub res-ty one (%ad-bin :mul res-ty a a)))) "acosd")))
                          (values p (mapcar (lambda (d) (%ad-neg res-ty (%ad-div res-ty d den))) da))))))
                 (:atan
                  (if (= (length ps) 1)
                      (let ((p (%ad-call :atan "atan" res-ty a)))
                        (if (%ad-all-zero-p da)
                            (values p da)
                            (let* ((one (if (eq res-ty :float) (%ad-lit 1.0f0)
                                            (make-ir-ctor :type res-ty :target-type res-ty :args (list (%ad-lit 1.0f0)))))
                                   (den (share (%ad-bin :add res-ty one (%ad-bin :mul res-ty a a)) "atd")))
                              (values p (mapcar (lambda (d) (%ad-div res-ty d den)) da)))))
                      (let ((p (%ad-call :atan "atan" res-ty a b)))
                        (if (and (%ad-all-zero-p da) (%ad-all-zero-p db))
                            (values p (%ad-zero-tangents dim))
                            (let ((den (share (%ad-safe-denom
                                               (%ad-bin :add res-ty (%ad-bin :mul res-ty a a)
                                                        (%ad-bin :mul res-ty b b))) "at2d")))
                              (values p
                                      (mapcar (lambda (dy dx)
                                                (%ad-div res-ty
                                                         (%ad-sub res-ty (%ad-mul res-ty b dy) (%ad-mul res-ty a dx))
                                                         den))
                                              da db)))))))
                 (:pow
                  (let ((p (share (%ad-call :pow "pow" res-ty a b) "pw")))
                    (cond
                      ((and (%ad-all-zero-p da) (%ad-all-zero-p db))
                       (values p (%ad-zero-tangents dim)))
                      ((%ad-all-zero-p db)
                       ;; Common case: constant exponent pow(a, b) -> b * pow(a, b-1) * da
                       (let* ((one (if (eq res-ty :float) (%ad-lit 1.0f0)
                                       (make-ir-ctor :type res-ty :target-type res-ty :args (list (%ad-lit 1.0f0)))))
                              (bm1 (%ad-bin :sub res-ty b one))
                              (k (share (%ad-bin :mul res-ty b (%ad-call :pow "pow" res-ty a bm1)) "pwk")))
                         (values p (mapcar (lambda (d) (%ad-mul res-ty k d)) da))))
                      (t
                       (let ((sa (share (%ad-safe-denom a) "pwa"))
                             (la (share (%ad-call :log "log" res-ty (%ad-safe-denom a)) "pwl")))
                         (values p
                                 (mapcar (lambda (xa xb)
                                           (%ad-mul res-ty p
                                                    (%ad-add res-ty
                                                             (%ad-div res-ty (%ad-mul res-ty b xa) sa)
                                                             (%ad-mul res-ty la xb))))
                                         da db)))))))
                 (:min
                  (multiple-value-bind (b* db*) (broadcast-arg b db res-ty)
                    (values (%ad-call :min "min" res-ty a b*)
                            (mapcar (lambda (xa xb) (%ad-select res-ty :lt a b* xa xb)) da db*))))
                 (:max
                  (multiple-value-bind (b* db*) (broadcast-arg b db res-ty)
                    (values (%ad-call :max "max" res-ty a b*)
                            (mapcar (lambda (xa xb) (%ad-select res-ty :gt a b* xa xb)) da db*))))
                 (:mod
                  (multiple-value-bind (b* db*) (broadcast-arg b db res-ty)
                    (let ((p (%ad-call :mod "mod" res-ty a b*)))
                      (if (%ad-all-zero-p db*)
                          (values p da)
                          (let ((q (share (%ad-call :floor "floor" res-ty (%ad-bin :div res-ty a (%ad-safe-denom b*))) "mq")))
                            (values p (mapcar (lambda (xa xb) (%ad-sub res-ty xa (%ad-mul res-ty q xb))) da db*)))))))
                 (:clamp
                  (values (%ad-call :clamp "clamp" res-ty a b c)
                          (mapcar (lambda (xa xb xc) (%ad-clamp-deriv res-ty a b c xa xb xc)) da db dc)))
                 (:mix
                  (multiple-value-bind (c* dc*) (broadcast-arg c dc res-ty)
                    (let ((p (%ad-call :mix "mix" res-ty a b c*)))
                      (if (and (%ad-all-zero-p da) (%ad-all-zero-p db) (%ad-all-zero-p dc*))
                          (values p (%ad-zero-tangents dim))
                          (let* ((one (if (eq res-ty :float) (%ad-lit 1.0f0)
                                          (make-ir-ctor :type res-ty :target-type res-ty :args (list (%ad-lit 1.0f0)))))
                                 (omc (share (%ad-bin :sub res-ty one c*) "omc"))
                                 (bma (unless (%ad-all-zero-p dc*) (share (%ad-bin :sub res-ty b a) "bma"))))
                            (values p
                                    (mapcar (lambda (xa xb xc)
                                              (%ad-add res-ty
                                                       (%ad-add res-ty (%ad-mul res-ty omc xa) (%ad-mul res-ty c* xb))
                                                       (%ad-mul res-ty bma xc)))
                                            da db dc*)))))))
                 (:smoothstep
                  (multiple-value-bind (a* da*) (broadcast-arg a da res-ty)
                    (multiple-value-bind (b* db*) (broadcast-arg b db res-ty)
                      (let ((p (%ad-call :smoothstep "smoothstep" res-ty a* b* c)))
                        (if (and (%ad-all-zero-p da*) (%ad-all-zero-p db*) (%ad-all-zero-p dc))
                            (values p (%ad-zero-tangents dim))
                            (let* ((zero (if (eq res-ty :float) (%ad-lit 0.0f0)
                                             (make-ir-ctor :type res-ty :target-type res-ty :args (list (%ad-lit 0.0f0)))))
                                   (one (if (eq res-ty :float) (%ad-lit 1.0f0)
                                            (make-ir-ctor :type res-ty :target-type res-ty :args (list (%ad-lit 1.0f0)))))
                                   (span (share (%ad-safe-denom (%ad-bin :sub res-ty b* a*)) "ssp"))
                                   (u (share (%ad-call :clamp "clamp" res-ty
                                                       (%ad-bin :div res-ty (%ad-bin :sub res-ty c a*) span)
                                                       zero one) "ssu"))
                                   (du-fac (share (%ad-bin :mul res-ty (%ad-lit 6.0f0)
                                                           (%ad-bin :mul res-ty u (%ad-bin :sub res-ty one u))) "ssdf")))
                              (values p
                                      (mapcar (lambda (de0 de1 dx)
                                                (let* ((num (%ad-sub res-ty (%ad-sub res-ty dx de0)
                                                                     (%ad-mul res-ty u (%ad-sub res-ty de1 de0))))
                                                       (du (%ad-div res-ty num span)))
                                                  (%ad-mul res-ty du-fac du)))
                                              da* db* dc))))))))
                 (:dot
                  (values (%ad-call :dot "dot" :float a b)
                          (mapcar (lambda (xa xb)
                                    (%ad-add :float
                                             (when xa (%ad-call :dot "dot" :float xa b))
                                             (when xb (%ad-call :dot "dot" :float a xb))))
                                  da db)))
                 (:length
                  (let ((len (share (%ad-call :length "length" :float a) "len")))
                    (if (%ad-all-zero-p da)
                        (values len (%ad-zero-tangents dim))
                        (let ((sden (share (%ad-safe-denom len) "slen")))
                          (values len
                                  (mapcar (lambda (xa)
                                            (when xa
                                              (%ad-div :float (%ad-call :dot "dot" :float a xa) sden)))
                                          da))))))
                 (:distance
                  (let* ((aty (ir-node-type a))
                         (diff-v (share (%ad-bin :sub aty a b) "dv"))
                         (dist (share (%ad-call :length "length" :float diff-v) "dist")))
                    (if (and (%ad-all-zero-p da) (%ad-all-zero-p db))
                        (values dist (%ad-zero-tangents dim))
                        (let ((sden (share (%ad-safe-denom dist) "sdist")))
                          (values dist
                                  (mapcar (lambda (xa xb)
                                            (let ((dd (%ad-sub aty xa xb)))
                                              (when dd
                                                (%ad-div :float (%ad-call :dot "dot" :float diff-v dd) sden))))
                                          da db))))))
                 (:normalize
                  (let* ((len (share (%ad-safe-denom (%ad-call :length "length" :float a)) "nlen"))
                         (nv (share (%ad-bin :div res-ty a len) "nv")))
                    (if (%ad-all-zero-p da)
                        (values nv da)
                        (values nv
                                (mapcar (lambda (xa)
                                          (when xa
                                            (let ((proj (%ad-bin :mul res-ty nv (%ad-call :dot "dot" :float nv xa))))
                                              (%ad-div res-ty (%ad-bin :sub res-ty xa proj) len))))
                                        da)))))
                 (:cross
                  (values (%ad-call :cross "cross" :vec3 a b)
                          (mapcar (lambda (xa xb)
                                    (%ad-add :vec3
                                             (when xa (%ad-call :cross "cross" :vec3 xa b))
                                             (when xb (%ad-call :cross "cross" :vec3 a xb))))
                                  da db)))
                 (:reflect
                  (let ((p (%ad-call :reflect "reflect" res-ty a b)))
                    (if (and (%ad-all-zero-p da) (%ad-all-zero-p db))
                        (values p (%ad-zero-tangents dim))
                        (let ((ni (share (%ad-call :dot "dot" :float b a) "rni")))
                          (values p
                                  (mapcar (lambda (di dn)
                                            (let* ((dni (%ad-add :float
                                                                 (when dn (%ad-call :dot "dot" :float dn a))
                                                                 (when di (%ad-call :dot "dot" :float b di))))
                                                   (t1 (%ad-mul res-ty (%ad-lit 2.0f0) (%ad-mul res-ty ni dn)))
                                                   (t2 (%ad-mul res-ty (%ad-lit 2.0f0) (%ad-mul res-ty dni b))))
                                              (%ad-sub res-ty di (%ad-add res-ty t1 t2))))
                                          da db))))))
                 (otherwise
                  (%compile-error form "Autodiff does not support builtin ~S inside GRAD/DERIV" name))))))

         (diff (node)
           (typecase node
             (ir-lit
              (values node (%ad-zero-tangents dim)))

             (ir-var
              (let* ((g (ir-var-glsl-name node))
                     (p (or (gethash g var-primals) node))
                     (d (or (gethash g var-tangents) (%ad-zero-tangents dim))))
                (values p d)))

             (ir-unary
              (multiple-value-bind (p d) (diff (ir-unary-arg node))
                (let ((ty (ir-node-type node)))
                  (ecase (ir-unary-op node)
                    (:neg (values (make-ir-unary :type ty :op :neg :arg p)
                                  (mapcar (lambda (x) (%ad-neg ty x)) d)))
                    (:not (values (make-ir-unary :type :bool :op :not :arg p)
                                  (%ad-zero-tangents dim)))))))

             (ir-binary
              (let ((op (ir-binary-op node))
                    (ty (ir-node-type node)))
                (multiple-value-bind (lp ld) (diff (ir-binary-left node))
                  (multiple-value-bind (rp rd) (diff (ir-binary-right node))
                    (case op
                      (:add
                       (values (%ad-bin :add ty lp rp)
                               (mapcar (lambda (a b)
                                         (cond
                                           ((and (null a) (null b)) nil)
                                           ((null a) (if (eq (ir-node-type b) ty) b (make-ir-ctor :type ty :target-type ty :args (list b))))
                                           ((null b) (if (eq (ir-node-type a) ty) a (make-ir-ctor :type ty :target-type ty :args (list a))))
                                           (t (%ad-bin :add ty a b))))
                                       ld rd)))
                      (:sub
                       (values (%ad-bin :sub ty lp rp)
                               (mapcar (lambda (a b)
                                         (cond
                                           ((and (null a) (null b)) nil)
                                           ((null b) (if (eq (ir-node-type a) ty) a (make-ir-ctor :type ty :target-type ty :args (list a))))
                                           ((null a)
                                            (let ((b* (if (eq (ir-node-type b) ty) b (make-ir-ctor :type ty :target-type ty :args (list b)))))
                                              (make-ir-unary :type ty :op :neg :arg b*)))
                                           (t (%ad-bin :sub ty a b))))
                                       ld rd)))
                      (:mul
                       (let* ((lps (share lp "ml"))
                              (rps (share rp "mr")))
                         (values (%ad-bin :mul ty lps rps)
                                 (mapcar (lambda (a b)
                                           (%ad-add ty (%ad-mul ty a rps) (%ad-mul ty lps b)))
                                         ld rd))))
                      (:div
                       (let* ((lps (share lp "dl"))
                              (rps (share rp "dr"))
                              (r2 (unless (and (%ad-all-zero-p ld) (%ad-all-zero-p rd))
                                    (share (%ad-safe-denom (%ad-bin :mul (ir-node-type rps) rps rps)) "dr2"))))
                         (values (%ad-bin :div ty lps rps)
                                 (mapcar (lambda (a b)
                                           (let ((num (%ad-sub ty (%ad-mul ty a rps) (%ad-mul ty lps b))))
                                             (when num (%ad-div ty num r2))))
                                         ld rd))))
                      (otherwise
                       ;; Comparisons & boolean ops have zero derivative
                       (values (%ad-bin op ty lp rp) (%ad-zero-tangents dim))))))))

             (ir-swizzle
              (multiple-value-bind (p d) (diff (ir-swizzle-expr node))
                (let ((comps (ir-swizzle-components node))
                      (idxs (ir-swizzle-indices node))
                      (ty (ir-node-type node)))
                  (let ((ps (share p "sw")))
                    (values (make-ir-swizzle :type ty :expr ps :components comps :indices idxs)
                            (mapcar (lambda (x)
                                      (when x
                                        (make-ir-swizzle :type ty :expr x :components comps :indices idxs)))
                                    d))))))

             (ir-ctor
              (let ((tt (ir-ctor-target-type node))
                    (args (ir-ctor-args node)))
                (let ((ps nil) (ds nil))
                  (dolist (a args)
                    (multiple-value-bind (p d) (diff a)
                      (push p ps)
                      (push d ds)))
                  (setf ps (nreverse ps) ds (nreverse ds))
                  (let ((primal (make-ir-ctor :type tt :target-type tt :args ps)))
                    (if (not (or (%float-gen-type-p tt) (%matrix-type-p tt)))
                        (values primal (%ad-zero-tangents dim))
                        (values primal
                                (loop for k below dim
                                      collect (let ((k-args (loop for a in args for ad in ds
                                                                  collect (nth k ad))))
                                                (if (every #'null k-args)
                                                    nil
                                                    (make-ir-ctor
                                                     :type tt :target-type tt
                                                     :args (loop for a in args for ka in k-args
                                                                 collect (%ad-nz ka (ir-node-type a)))))))))))))

             (ir-call
              (unless (eq (ir-call-kind node) :builtin)
                (%compile-error form "Autodiff could not inline user function ~S inside GRAD/DERIV"
                                (ir-call-name node)))
              (diff-builtin (ir-call-name node) (ir-node-type node) (ir-call-args node)))

             (ir-let
              (let ((saved-p nil) (saved-t nil))
                (dolist (b (ir-let-bindings node))
                  (let* ((glsl (second b))
                         (ty (third b))
                         (init-ir (fourth b))
                         (is-mut (gethash glsl mutated))
                         (diffable (or (%float-gen-type-p ty) (%matrix-type-p ty))))
                    (push (cons glsl (multiple-value-list (gethash glsl var-primals))) saved-p)
                    (push (cons glsl (multiple-value-list (gethash glsl var-tangents))) saved-t)
                    (multiple-value-bind (ip id) (diff init-ir)
                      (let ((pvar (emit-bind glsl ty ip)))
                        (setf (gethash glsl var-primals) pvar)
                        (cond
                          ((not diffable)
                           (setf (gethash glsl var-tangents) (%ad-zero-tangents dim)))
                          (is-mut
                           ;; Mutable local: allocate concrete mutable tangent locals for every axis
                           (setf (gethash glsl var-tangents)
                                 (loop for k below dim for dk in id
                                       collect (emit-bind (format nil "d~D_~A" k glsl) ty (%ad-nz dk ty)))))
                          (t
                           ;; Immutable local: sparse zero tangents stay NIL!
                           (setf (gethash glsl var-tangents)
                                 (loop for k below dim for dk in id
                                       collect (when dk
                                                 (emit-bind (format nil "d~D_~A" k glsl) ty dk))))))))))
                (multiple-value-bind (bp bd) (diff-seq (ir-let-body node))
                  ;; Restore shadowed lexical bindings
                  (dolist (e saved-p)
                    (if (second (cdr e))
                        (setf (gethash (car e) var-primals) (first (cdr e)))
                        (remhash (car e) var-primals)))
                  (dolist (e saved-t)
                    (if (second (cdr e))
                        (setf (gethash (car e) var-tangents) (first (cdr e)))
                        (remhash (car e) var-tangents)))
                  (values bp bd))))

             (ir-progn
              (diff-seq (ir-progn-forms node)))

             (ir-set
              (let ((target (ir-set-target node))
                    (val-ir (ir-set-value node)))
                (multiple-value-bind (vp vd) (diff val-ir)
                  (let* ((val-ty (ir-node-type val-ir))
                         (vps (share vp "sv"))
                         (vds (share-tangents vd "dsv")))
                    (etypecase target
                      (ir-var
                       (let* ((g (ir-var-glsl-name target))
                              (pvar (or (gethash g var-primals) target))
                              (tvars (gethash g var-tangents)))
                         (emit-stmt (make-ir-set :type val-ty :target pvar :value vps))
                         (when tvars
                           (loop for tvar in tvars for dk in vds
                                 when tvar do
                                   (emit-stmt (make-ir-set :type val-ty :target tvar :value (%ad-nz dk val-ty)))))
                         (values pvar tvars)))
                      (ir-swizzle
                       (let* ((base-var (ir-swizzle-expr target))
                              (g (ir-var-glsl-name base-var))
                              (pvar (or (gethash g var-primals) base-var))
                              (tvars (gethash g var-tangents))
                              (comps (ir-swizzle-components target))
                              (idxs (ir-swizzle-indices target)))
                         (emit-stmt (make-ir-set :type val-ty
                                                 :target (make-ir-swizzle :type val-ty :expr pvar
                                                                          :components comps :indices idxs)
                                                 :value vps))
                         (when tvars
                           (loop for tvar in tvars for dk in vds
                                 when tvar do
                                   (emit-stmt (make-ir-set :type val-ty
                                                           :target (make-ir-swizzle :type val-ty :expr tvar
                                                                                    :components comps :indices idxs)
                                                           :value (%ad-nz dk val-ty)))))
                         (values vps vds))))))))

             (ir-if
              (let ((ty (ir-node-type node)))
                (multiple-value-bind (tp ignored) (diff (ir-if-test node))
                  (declare (ignore ignored))
                  (let ((test-var (share tp "ifc")))
                    (if (eq ty :void)
                        (let ((saved stmts) (then-s nil) (else-s nil))
                          (setf stmts nil)
                          (diff (ir-if-then-branch node))
                          (setf then-s (nreverse stmts))
                          (when (ir-if-else-branch node)
                            (setf stmts nil)
                            (diff (ir-if-else-branch node))
                            (setf else-s (nreverse stmts)))
                          (setf stmts saved)
                          (emit-stmt (make-ir-if :type :void
                                                 :test test-var
                                                 :then-branch (%ad-wrap-stmts then-s nil)
                                                 :else-branch (when else-s (%ad-wrap-stmts else-s nil))))
                          (values nil (%ad-zero-tangents dim)))
                        (let ((saved stmts)
                              (res-p (emit-bind "ifp" ty (%ad-zero-node ty)))
                              (res-d (loop for k below dim
                                           collect (emit-bind (format nil "ifd~D" k) ty (%ad-zero-node ty)))))
                          (setf saved stmts)
                          (let ((then-ir nil) (else-ir nil))
                            (setf stmts nil)
                            (multiple-value-bind (br-p br-d) (diff (ir-if-then-branch node))
                              (emit-stmt (make-ir-set :type ty :target res-p :value br-p))
                              (loop for rv in res-d for dk in br-d do
                                (emit-stmt (make-ir-set :type ty :target rv :value (%ad-nz dk ty))))
                              (setf then-ir (%ad-wrap-stmts (nreverse stmts) nil)))
                            (setf stmts nil)
                            (multiple-value-bind (br-p br-d) (diff (ir-if-else-branch node))
                              (emit-stmt (make-ir-set :type ty :target res-p :value br-p))
                              (loop for rv in res-d for dk in br-d do
                                (emit-stmt (make-ir-set :type ty :target rv :value (%ad-nz dk ty))))
                              (setf else-ir (%ad-wrap-stmts (nreverse stmts) nil)))
                            (setf stmts saved)
                            (emit-stmt (make-ir-if :type :void
                                                   :test test-var
                                                   :then-branch then-ir
                                                   :else-branch else-ir))
                            (values res-p res-d))))))))

             (ir-for
              (let ((saved stmts) (body-ir nil))
                (setf stmts nil)
                (diff-seq (ir-for-body node))
                (let ((bwrapped (%ad-wrap-stmts (nreverse stmts) nil)))
                  (setf body-ir (cond
                                  ((null bwrapped) nil)
                                  ((ir-progn-p bwrapped) (ir-progn-forms bwrapped))
                                  (t (list bwrapped)))))
                (setf stmts saved)
                (emit-stmt (make-ir-for :type :void
                                        :var-key (ir-for-var-key node)
                                        :var-glsl (ir-for-var-glsl node)
                                        :start (ir-for-start node)
                                        :end (ir-for-end node)
                                        :step (ir-for-step node)
                                        :body body-ir))
                (values nil (%ad-zero-tangents dim))))

             ((or ir-break ir-continue)
              (emit-stmt node)
              (values nil (%ad-zero-tangents dim)))

             (t
              (%compile-error form "Autodiff does not support ~S inside GRAD/DERIV" (type-of node)))))

         (diff-seq (forms)
           (if (null forms)
               (values nil (%ad-zero-tangents dim))
               (loop for tail on forms do
                 (if (null (cdr tail))
                     (return (diff (car tail)))
                     (diff (car tail)))))))

      (multiple-value-bind (primal tangents) (diff inlined)
        (declare (ignore primal))
        (let* ((grad-expr
                 (if (= dim 1)
                     (%ad-nz (first tangents) :float)
                     (make-ir-ctor :type target-ty :target-type target-ty
                                   :args (mapcar (lambda (d) (%ad-nz d :float)) tangents))))
               (raw-ir (%ad-wrap-stmts (nreverse stmts) grad-expr)))
          (%optimize-ir raw-ir ctx))))))
