;;;; Typed IR optimizer, helper inliner, and uniform-invariant code motion for glisp.
;;;;
;;;; Shared passes (%OPTIMIZE-IR) improve both GLSL ES output and the native CPU
;;;; backend while preserving helper function boundaries and GLSL ABI compatibility.
;;;; CPU-specific passes (%PREPARE-CPU-IR) additionally inline acyclic helpers and
;;;; hoist frame-invariant (uniform-only) subexpressions with structural CSE out of
;;;; the per-pixel scanline loop.

(in-package #:glisp)

;;; ---------------------------------------------------------------------------
;;; 1. IR Purity, Mutation & Structure Helpers
;;; ---------------------------------------------------------------------------

(defun %ir-lit-zero-p (ir)
  (and (ir-lit-p ir)
       (numberp (ir-lit-value ir))
       (zerop (ir-lit-value ir))))

(defun %ir-lit-one-p (ir)
  (and (ir-lit-p ir)
       (numberp (ir-lit-value ir))
       (= (ir-lit-value ir) 1)))

(defun %ir-lit-neg-one-p (ir)
  (and (ir-lit-p ir)
       (numberp (ir-lit-value ir))
       (= (ir-lit-value ir) -1)))

(defun %ir-trivial-p (ir)
  "Return true if IR is cheap enough to duplicate without extra computation."
  (or (ir-lit-p ir) (ir-var-p ir)))

(defun %ir-contains-control-or-sampler-p (ir)
  "Return true if IR contains discard, break, continue, or sampler lookups."
  (etypecase ir
    ((or ir-lit ir-var ir-buf-len) nil)
    ((or ir-discard ir-break ir-continue ir-barrier ir-atomic) t)
    (ir-buf-ref (%ir-contains-control-or-sampler-p (ir-buf-ref-index-ir ir)))
    (ir-unary (%ir-contains-control-or-sampler-p (ir-unary-arg ir)))
    (ir-binary (or (%ir-contains-control-or-sampler-p (ir-binary-left ir))
                   (%ir-contains-control-or-sampler-p (ir-binary-right ir))))
    (ir-ctor (some #'%ir-contains-control-or-sampler-p (ir-ctor-args ir)))
    (ir-swizzle (%ir-contains-control-or-sampler-p (ir-swizzle-expr ir)))
    (ir-call
     (or (and (eq (ir-call-kind ir) :builtin)
              (member (ir-call-name ir) '(:sample :texel-fetch :texture-lod)))
         (some #'%ir-contains-control-or-sampler-p (ir-call-args ir))))
    (ir-let
     (or (some (lambda (b) (%ir-contains-control-or-sampler-p (fourth b))) (ir-let-bindings ir))
         (some #'%ir-contains-control-or-sampler-p (ir-let-body ir))))
    (ir-progn (some #'%ir-contains-control-or-sampler-p (ir-progn-forms ir)))
    (ir-set (or (%ir-contains-control-or-sampler-p (ir-set-target ir))
                (%ir-contains-control-or-sampler-p (ir-set-value ir))))
    (ir-if (or (%ir-contains-control-or-sampler-p (ir-if-test ir))
               (%ir-contains-control-or-sampler-p (ir-if-then-branch ir))
               (and (ir-if-else-branch ir)
                    (%ir-contains-control-or-sampler-p (ir-if-else-branch ir)))))
    (ir-for (some #'%ir-contains-control-or-sampler-p (ir-for-body ir)))
    (ir-while (or (%ir-contains-control-or-sampler-p (ir-while-test ir))
                  (some #'%ir-contains-control-or-sampler-p (ir-while-body ir))))))

(defun %ir-fn-pure-p (fn-key fn-table &optional visited)
  "Return true if user helper FN-KEY has no observable side effects (no discard or texture reads)."
  (when (member fn-key visited :test #'eq)
    (return-from %ir-fn-pure-p nil))
  (let ((fn-ir (and fn-table (gethash fn-key fn-table))))
    (unless fn-ir
      (return-from %ir-fn-pure-p nil))
    (labels ((walk (node)
               (etypecase node
                 ((or ir-lit ir-var ir-buf-len) t)
                 ((or ir-discard ir-barrier ir-atomic) nil)
                 (ir-buf-ref (walk (ir-buf-ref-index-ir node)))
                 ((or ir-break ir-continue) t)
                 (ir-unary (walk (ir-unary-arg node)))
                 (ir-binary (and (walk (ir-binary-left node))
                                 (walk (ir-binary-right node))))
                 (ir-ctor (every #'walk (ir-ctor-args node)))
                 (ir-swizzle (walk (ir-swizzle-expr node)))
                 (ir-call
                  (and (every #'walk (ir-call-args node))
                       (if (eq (ir-call-kind node) :user-fn)
                           (%ir-fn-pure-p (ir-call-name node) fn-table (cons fn-key visited))
                           (not (member (ir-call-name node) '(:sample :texel-fetch :texture-lod))))))
                 (ir-let
                  (and (every (lambda (b) (walk (fourth b))) (ir-let-bindings node))
                       (every #'walk (ir-let-body node))))
                 (ir-progn (every #'walk (ir-progn-forms node)))
                 (ir-set (and (walk (ir-set-target node)) (walk (ir-set-value node))))
                 (ir-if (and (walk (ir-if-test node))
                             (walk (ir-if-then-branch node))
                             (or (null (ir-if-else-branch node))
                                 (walk (ir-if-else-branch node)))))
                 (ir-for (every #'walk (ir-for-body node)))
                 (ir-while (and (walk (ir-while-test node))
                                (every #'walk (ir-while-body node)))))))
      (walk (ir-fn-compiled-body-ir fn-ir)))))

(defun %ir-expr-pure-p (ir &optional fn-table)
  "Return true if IR has no mutations, control jumps, discard, or sampler reads."
  (etypecase ir
    ((or ir-lit ir-var ir-buf-len) t)
    ((or ir-set ir-discard ir-break ir-continue ir-for ir-while ir-barrier ir-atomic) nil)
    (ir-buf-ref nil)
    (ir-unary (%ir-expr-pure-p (ir-unary-arg ir) fn-table))
    (ir-binary (and (%ir-expr-pure-p (ir-binary-left ir) fn-table)
                    (%ir-expr-pure-p (ir-binary-right ir) fn-table)))
    (ir-ctor (every (lambda (a) (%ir-expr-pure-p a fn-table)) (ir-ctor-args ir)))
    (ir-swizzle (%ir-expr-pure-p (ir-swizzle-expr ir) fn-table))
    (ir-call
     (and (every (lambda (a) (%ir-expr-pure-p a fn-table)) (ir-call-args ir))
          (if (eq (ir-call-kind ir) :user-fn)
              (%ir-fn-pure-p (ir-call-name ir) fn-table)
              (not (member (ir-call-name ir) '(:sample :texel-fetch :texture-lod))))))
    (ir-let
     (and (every (lambda (b) (%ir-expr-pure-p (fourth b) fn-table)) (ir-let-bindings ir))
          (every (lambda (f) (%ir-expr-pure-p f fn-table)) (ir-let-body ir))))
    (ir-progn (every (lambda (f) (%ir-expr-pure-p f fn-table)) (ir-progn-forms ir)))
    (ir-if
     (and (%ir-expr-pure-p (ir-if-test ir) fn-table)
          (%ir-expr-pure-p (ir-if-then-branch ir) fn-table)
          (or (null (ir-if-else-branch ir))
              (%ir-expr-pure-p (ir-if-else-branch ir) fn-table))))))

(defun %collect-mutated-vars (ir &optional (tbl (make-hash-table :test #'equal)))
  "Return hash table mapping every mutated variable GLSL name in IR to T."
  (labels ((mark-target (target)
             (etypecase target
               (ir-var (setf (gethash (ir-var-glsl-name target) tbl) t))
               (ir-buf-ref (walk (ir-buf-ref-index-ir target)))
               (ir-swizzle (mark-target (ir-swizzle-expr target)))))
           (walk (node)
             (when node
               (etypecase node
                 ((or ir-lit ir-var ir-break ir-continue ir-discard ir-buf-len ir-barrier) nil)
                 (ir-buf-ref (walk (ir-buf-ref-index-ir node)))
                 (ir-atomic (walk (ir-atomic-target-ir node)) (walk (ir-atomic-val-ir node)))
                 (ir-unary (walk (ir-unary-arg node)))
                 (ir-binary (walk (ir-binary-left node)) (walk (ir-binary-right node)))
                 (ir-ctor (mapc #'walk (ir-ctor-args node)))
                 (ir-swizzle (walk (ir-swizzle-expr node)))
                 (ir-call (mapc #'walk (ir-call-args node)))
                 (ir-let
                  (dolist (b (ir-let-bindings node)) (walk (fourth b)))
                  (mapc #'walk (ir-let-body node)))
                 (ir-progn (mapc #'walk (ir-progn-forms node)))
                 (ir-set (mark-target (ir-set-target node)) (walk (ir-set-value node)))
                 (ir-if (walk (ir-if-test node))
                        (walk (ir-if-then-branch node))
                        (walk (ir-if-else-branch node)))
                 (ir-for (mapc #'walk (ir-for-body node)))
                 (ir-while (walk (ir-while-test node)) (mapc #'walk (ir-while-body node)))))))
    (walk ir)
    tbl))

(defun %collect-referenced-vars (ir &optional (tbl (make-hash-table :test #'equal)))
  "Return hash table mapping every referenced variable GLSL name in IR to T."
  (labels ((walk (node)
             (when node
               (etypecase node
                 ((or ir-lit ir-break ir-continue ir-discard ir-buf-len ir-barrier) nil)
                 (ir-buf-ref (walk (ir-buf-ref-index-ir node)))
                 (ir-atomic (walk (ir-atomic-target-ir node)) (walk (ir-atomic-val-ir node)))
                 (ir-var (setf (gethash (ir-var-glsl-name node) tbl) t))
                 (ir-unary (walk (ir-unary-arg node)))
                 (ir-binary (walk (ir-binary-left node)) (walk (ir-binary-right node)))
                 (ir-ctor (mapc #'walk (ir-ctor-args node)))
                 (ir-swizzle (walk (ir-swizzle-expr node)))
                 (ir-call (mapc #'walk (ir-call-args node)))
                 (ir-let
                  (dolist (b (ir-let-bindings node)) (walk (fourth b)))
                  (mapc #'walk (ir-let-body node)))
                 (ir-progn (mapc #'walk (ir-progn-forms node)))
                 (ir-set (walk (ir-set-target node)) (walk (ir-set-value node)))
                 (ir-if (walk (ir-if-test node))
                        (walk (ir-if-then-branch node))
                        (walk (ir-if-else-branch node)))
                 (ir-for (mapc #'walk (ir-for-body node)))
                 (ir-while (walk (ir-while-test node)) (mapc #'walk (ir-while-body node)))))))
    (walk ir)
    tbl))

(defun %ir-node-count (ir)
  "Count total IR nodes in tree IR."
  (if (null ir)
      0
      (1+ (etypecase ir
            ((or ir-lit ir-var ir-break ir-continue ir-discard ir-buf-len ir-barrier) 0)
            (ir-buf-ref (%ir-node-count (ir-buf-ref-index-ir ir)))
            (ir-atomic (+ (%ir-node-count (ir-atomic-target-ir ir))
                          (%ir-node-count (ir-atomic-val-ir ir))))
            (ir-unary (%ir-node-count (ir-unary-arg ir)))
            (ir-binary (+ (%ir-node-count (ir-binary-left ir))
                          (%ir-node-count (ir-binary-right ir))))
            (ir-ctor (loop for a in (ir-ctor-args ir) sum (%ir-node-count a)))
            (ir-swizzle (%ir-node-count (ir-swizzle-expr ir)))
            (ir-call (loop for a in (ir-call-args ir) sum (%ir-node-count a)))
            (ir-let (+ (loop for b in (ir-let-bindings ir) sum (%ir-node-count (fourth b)))
                       (loop for f in (ir-let-body ir) sum (%ir-node-count f))))
            (ir-progn (loop for f in (ir-progn-forms ir) sum (%ir-node-count f)))
            (ir-set (+ (%ir-node-count (ir-set-target ir))
                       (%ir-node-count (ir-set-value ir))))
            (ir-if (+ (%ir-node-count (ir-if-test ir))
                      (%ir-node-count (ir-if-then-branch ir))
                      (%ir-node-count (ir-if-else-branch ir))))
            (ir-for (loop for f in (ir-for-body ir) sum (%ir-node-count f)))
            (ir-while (+ (%ir-node-count (ir-while-test ir))
                         (loop for f in (ir-while-body ir) sum (%ir-node-count f))))))))

;;; ---------------------------------------------------------------------------
;;; 2. Constant Folding, Algebraic Simplification & Swizzle/Ctor Reduction
;;; ---------------------------------------------------------------------------

(defun %fold-scalar-builtin (name res-ty args)
  "Fold pure scalar constant builtin calls; return a new IR-LIT or NIL."
  (unless (and (eq res-ty :float)
               (every (lambda (a) (and (ir-lit-p a) (eq (ir-node-type a) :float))) args))
    (return-from %fold-scalar-builtin nil))
  (let ((vals (mapcar (lambda (a) (float (ir-lit-value a) 1.0f0)) args)))
    (let ((res
            (case name
              (:abs (abs (first vals)))
              (:sign (%s-sign (first vals)))
              (:floor (the single-float (values (ffloor (first vals)))))
              (:ceil (the single-float (values (fceiling (first vals)))))
              (:fract (%s-fract (first vals)))
              (:trunc (the single-float (values (ftruncate (first vals)))))
              (:round (the single-float (values (fround (first vals)))))
              (:radians (* (first vals) #.(float (/ pi 180.0d0) 1.0f0)))
              (:degrees (* (first vals) #.(float (/ 180.0d0 pi) 1.0f0)))
              (:sin (float (sin (first vals)) 1.0f0))
              (:cos (float (cos (first vals)) 1.0f0))
              (:tan (float (tan (first vals)) 1.0f0))
              (:asin (float (asin (max -1.0f0 (min 1.0f0 (first vals)))) 1.0f0))
              (:acos (float (acos (max -1.0f0 (min 1.0f0 (first vals)))) 1.0f0))
              (:atan (if (= (length vals) 1)
                         (float (atan (first vals)) 1.0f0)
                         (let ((y (first vals)) (x (second vals)))
                           (if (and (= y 0.0f0) (= x 0.0f0)) 0.0f0 (float (atan y x) 1.0f0)))))
              (:exp (%s-exp (first vals)))
              (:log (%s-log (first vals)))
              (:exp2 (%s-exp2 (first vals)))
              (:log2 (%s-log2 (first vals)))
              (:sqrt (%s-sqrt (first vals)))
              (:inversesqrt (%s-inversesqrt (first vals)))
              (:min (min (first vals) (second vals)))
              (:max (max (first vals) (second vals)))
              (:mod (%s-mod (first vals) (second vals)))
              (:pow (%s-pow (first vals) (second vals)))
              (:step (%s-step (first vals) (second vals)))
              (:clamp (%s-clamp (first vals) (second vals) (third vals)))
              (:mix (%s-mix (first vals) (second vals) (third vals)))
              (:smoothstep (%s-smoothstep (first vals) (second vals) (third vals)))
              (otherwise nil))))
      (when res
        (make-ir-lit :type :float :value (float res 1.0f0))))))

(defun %strength-reduce-pow (base-ir exp-ir res-ty ctx)
  "Replace (pow x K) for small constant integer K (0, 1, 2, 4, 8, 16) with multiplies."
  (unless (and (eq res-ty :float)
               (ir-lit-p exp-ir)
               (eq (ir-node-type exp-ir) :float))
    (return-from %strength-reduce-pow nil))
  (let ((k (ir-lit-value exp-ir)))
    (cond
      ((and (= k 0.0f0) (%ir-expr-pure-p base-ir))
       (make-ir-lit :type :float :value 1.0f0))
      ((= k 1.0f0)
       base-ir)
      ((member k '(2.0f0 4.0f0 8.0f0 16.0f0) :test #'=)
       (let ((squarings (ecase (truncate k) (2 1) (4 2) (8 3) (16 4))))
         (if (and (= squarings 1) (%ir-trivial-p base-ir))
             (make-ir-binary :type :float :op :mul :left base-ir :right base-ir)
             (let* ((t0-name (if ctx (%fresh-temp-name ctx) (symbol-name (gensym "_P"))))
                    (t0-key (%sym-key t0-name))
                    (t0-var (make-ir-var :type :float :key t0-key :glsl-name t0-name :kind :local))
                    (bindings (list (list t0-key t0-name :float base-ir)))
                    (cur-var t0-var))
               (dotimes (i (1- squarings))
                 (let* ((tn-name (if ctx (%fresh-temp-name ctx) (symbol-name (gensym "_P"))))
                        (tn-key (%sym-key tn-name))
                        (tn-var (make-ir-var :type :float :key tn-key :glsl-name tn-name :kind :local)))
                   (push (list tn-key tn-name :float
                               (make-ir-binary :type :float :op :mul :left cur-var :right cur-var))
                         bindings)
                   (setf cur-var tn-var)))
               (make-ir-let :type :float
                            :bindings (nreverse bindings)
                            :body (list (make-ir-binary :type :float :op :mul
                                                        :left cur-var :right cur-var)))))))
      (t nil))))

(defun %reduce-swizzle-of-ctor (swiz fn-table)
  "Simplify swizzle applied to a pure vector constructor when no non-trivial arg is duplicated."
  (let ((ctor (ir-swizzle-expr swiz))
        (idxs (ir-swizzle-indices swiz))
        (res-ty (ir-node-type swiz)))
    (unless (and (ir-ctor-p ctor)
                 (%vector-type-p (ir-ctor-target-type ctor))
                 (every (lambda (a) (%ir-expr-pure-p a fn-table)) (ir-ctor-args ctor)))
      (return-from %reduce-swizzle-of-ctor nil))
    (let* ((args (ir-ctor-args ctor))
           (base (%type-scalar-base (ir-ctor-target-type ctor))))
      ;; Case 1: Single scalar splat (vecN s) with matching scalar type
      (when (and (= (length args) 1)
                 (eq (ir-node-type (first args)) base)
                 (= (length idxs) 1))
        (return-from %reduce-swizzle-of-ctor (first args)))
      ;; Case 2: Exact slice matching a whole sub-vector arg, e.g. (.rgb (vec4 col 1.0)) -> col
      (let ((offset 0))
        (dolist (a args)
          (let* ((at (ir-node-type a))
                 (ar (%type-arity at)))
            (when (and (eq (%type-scalar-base at) base)
                       (= (length idxs) ar)
                       (loop for idx in idxs for k from offset always (= idx k)))
              (return-from %reduce-swizzle-of-ctor a))
            (incf offset ar))))
      ;; Case 3: Single scalar extraction from all-scalar args
      (when (and (= (length idxs) 1)
                 (every (lambda (a) (eq (ir-node-type a) base)) args))
        (return-from %reduce-swizzle-of-ctor (nth (first idxs) args)))
      ;; Case 4: Multi-component swizzle from all-scalar args without duplicating non-trivial args
      (when (and (> (length idxs) 1)
                 (every (lambda (a) (eq (ir-node-type a) base)) args)
                 (let ((counts (make-array (length args) :initial-element 0)))
                   (dolist (idx idxs) (incf (aref counts idx)))
                   (loop for i below (length args)
                         always (or (<= (aref counts i) 1)
                                    (%ir-trivial-p (nth i args))))))
        (return-from %reduce-swizzle-of-ctor
          (make-ir-ctor :type res-ty
                        :target-type res-ty
                        :args (mapcar (lambda (idx) (nth idx args)) idxs))))
      nil)))

(defun %opt-fold-ir (ir &key ctx fn-table)
  "Run constant folding, algebraic identities, swizzle-of-ctor reduction, pow strength
reduction, and dead-binding/statement elimination on IR."
  (when (null ir) (return-from %opt-fold-ir nil))
  (etypecase ir
    ((or ir-lit ir-var ir-break ir-continue ir-discard)
     ir)
    (ir-unary
     (let ((op (ir-unary-op ir))
           (arg (%opt-fold-ir (ir-unary-arg ir) :ctx ctx :fn-table fn-table))
           (ty (ir-node-type ir)))
       (cond
         ((and (eq op :neg) (ir-lit-p arg) (numberp (ir-lit-value arg)))
          (make-ir-lit :type ty :value (- (ir-lit-value arg))))
         ((and (eq op :neg) (ir-unary-p arg) (eq (ir-unary-op arg) :neg))
          (ir-unary-arg arg))
         ((and (eq op :not) (ir-lit-p arg) (eq (ir-node-type arg) :bool))
          (make-ir-lit :type :bool :value (not (ir-lit-value arg))))
         ((and (eq op :not) (ir-unary-p arg) (eq (ir-unary-op arg) :not))
          (ir-unary-arg arg))
         (t
          (make-ir-unary :type ty :op op :arg arg)))))
    (ir-binary
     (let ((op (ir-binary-op ir))
           (l (%opt-fold-ir (ir-binary-left ir) :ctx ctx :fn-table fn-table))
           (r (%opt-fold-ir (ir-binary-right ir) :ctx ctx :fn-table fn-table))
           (ty (ir-node-type ir)))
       (cond
         ;; Both constant literals
         ((and (ir-lit-p l) (ir-lit-p r))
          (let ((lv (ir-lit-value l))
                (rv (ir-lit-value r)))
            (case op
              (:add (make-ir-lit :type ty :value (+ lv rv)))
              (:sub (make-ir-lit :type ty :value (- lv rv)))
              (:mul (make-ir-lit :type ty :value (* lv rv)))
              (:div (if (zerop rv)
                        (make-ir-binary :type ty :op op :left l :right r)
                        (make-ir-lit :type ty :value (if (eq ty :int) (truncate lv rv) (/ lv rv)))))
              (:eq  (make-ir-lit :type :bool :value (equalp lv rv)))
              (:neq (make-ir-lit :type :bool :value (not (equalp lv rv))))
              (:lt  (make-ir-lit :type :bool :value (< lv rv)))
              (:lte (make-ir-lit :type :bool :value (<= lv rv)))
              (:gt  (make-ir-lit :type :bool :value (> lv rv)))
              (:gte (make-ir-lit :type :bool :value (>= lv rv)))
              (:and (make-ir-lit :type :bool :value (and lv rv t)))
              (:or  (make-ir-lit :type :bool :value (or lv rv nil)))
              (otherwise (make-ir-binary :type ty :op op :left l :right r)))))
         ;; Boolean identities
         ((and (eq op :and) (ir-lit-p l))
          (if (ir-lit-value l) r (make-ir-lit :type :bool :value nil)))
         ((and (eq op :and) (ir-lit-p r) (ir-lit-value r))
          l)
         ((and (eq op :or) (ir-lit-p l))
          (if (ir-lit-value l) (make-ir-lit :type :bool :value t) r))
         ((and (eq op :or) (ir-lit-p r) (not (ir-lit-value r)))
          l)
         ;; Additive identities
         ((and (eq op :add) (%ir-lit-zero-p r) (eq (ir-node-type l) ty)) l)
         ((and (eq op :add) (%ir-lit-zero-p l) (eq (ir-node-type r) ty)) r)
         ((and (eq op :sub) (%ir-lit-zero-p r) (eq (ir-node-type l) ty)) l)
         ;; Multiplicative identities
         ((and (eq op :mul) (%ir-lit-one-p r) (eq (ir-node-type l) ty)) l)
         ((and (eq op :mul) (%ir-lit-one-p l) (eq (ir-node-type r) ty)) r)
         ((and (eq op :mul) (%ir-lit-neg-one-p r) (eq (ir-node-type l) ty))
          (make-ir-unary :type ty :op :neg :arg l))
         ((and (eq op :mul) (%ir-lit-neg-one-p l) (eq (ir-node-type r) ty))
          (make-ir-unary :type ty :op :neg :arg r))
         ;; Division identities & reciprocal constant multiplication
         ((and (eq op :div) (%ir-lit-one-p r) (eq (ir-node-type l) ty)) l)
         ((and (eq op :div)
               (ir-lit-p r)
               (eq (ir-node-type r) :float)
               (%float-gen-type-p ty)
               (not (zerop (ir-lit-value r))))
          (let ((inv (/ 1.0f0 (float (ir-lit-value r) 1.0f0))))
            (make-ir-binary :type ty :op :mul
                            :left l
                            :right (make-ir-lit :type :float :value inv))))
         (t
          (make-ir-binary :type ty :op op :left l :right r)))))
    (ir-ctor
     (make-ir-ctor :type (ir-node-type ir)
                   :target-type (ir-ctor-target-type ir)
                   :args (mapcar (lambda (a) (%opt-fold-ir a :ctx ctx :fn-table fn-table))
                                 (ir-ctor-args ir))))
    (ir-swizzle
     (let ((sw (make-ir-swizzle :type (ir-node-type ir)
                                :expr (%opt-fold-ir (ir-swizzle-expr ir) :ctx ctx :fn-table fn-table)
                                :components (ir-swizzle-components ir)
                                :indices (ir-swizzle-indices ir))))
       (or (%reduce-swizzle-of-ctor sw fn-table) sw)))
    (ir-call
     (let ((args (mapcar (lambda (a) (%opt-fold-ir a :ctx ctx :fn-table fn-table))
                         (ir-call-args ir)))
           (ty (ir-node-type ir)))
       (or (and (eq (ir-call-kind ir) :builtin)
                (%fold-scalar-builtin (ir-call-name ir) ty args))
           (and (eq (ir-call-kind ir) :builtin)
                (eq (ir-call-name ir) :pow)
                (= (length args) 2)
                (%strength-reduce-pow (first args) (second args) ty ctx))
           (make-ir-call :type ty
                         :kind (ir-call-kind ir)
                         :name (ir-call-name ir)
                         :glsl-name (ir-call-glsl-name ir)
                         :args args))))
    (ir-let
     (let* ((opt-bindings (mapcar (lambda (b)
                                    (if (fifth b)
                                        (list (first b) (second b) (third b)
                                              (%opt-fold-ir (fourth b) :ctx ctx :fn-table fn-table)
                                              (fifth b))
                                        (list (first b) (second b) (third b)
                                              (%opt-fold-ir (fourth b) :ctx ctx :fn-table fn-table))))
                                  (ir-let-bindings ir)))
            (opt-body (mapcar (lambda (f) (%opt-fold-ir f :ctx ctx :fn-table fn-table))
                              (ir-let-body ir)))
            ;; Drop pure unused bindings from last to first
            (live (make-hash-table :test #'equal))
            (kept nil))
       (dolist (f opt-body) (%collect-referenced-vars f live))
       (dolist (b (reverse opt-bindings))
         (let ((glsl (second b))
               (init (fourth b)))
           (if (or (gethash glsl live)
                   (not (%ir-expr-pure-p init fn-table)))
               (progn
                 (push b kept)
                 (%collect-referenced-vars init live))
               nil)))
       (cond
         ((null kept)
          (if (null (cdr opt-body))
              (first opt-body)
              (make-ir-progn :type (ir-node-type ir) :forms opt-body)))
         (t
          (make-ir-let :type (ir-node-type ir)
                       :bindings kept
                       :body opt-body)))))
    (ir-progn
     (let ((flat nil))
       (labels ((flatten (forms)
                  (dolist (f forms)
                    (if (ir-progn-p f)
                        (flatten (ir-progn-forms f))
                        (push f flat)))))
         (flatten (mapcar (lambda (f) (%opt-fold-ir f :ctx ctx :fn-table fn-table))
                          (ir-progn-forms ir))))
       (setf flat (nreverse flat))
       ;; Drop dead pure non-final expressions
       (let ((kept nil))
         (loop for tail on flat do
           (let ((f (car tail)))
             (when (or (null (cdr tail)) (not (%ir-expr-pure-p f fn-table)))
               (push f kept))))
         (setf kept (nreverse kept))
         (cond
           ((null kept) (make-ir-progn :type :void :forms nil))
           ((null (cdr kept)) (first kept))
           (t (make-ir-progn :type (ir-node-type ir) :forms kept))))))
    (ir-set
     (let ((tgt (ir-set-target ir)))
       (make-ir-set :type (ir-node-type ir)
                    :target (cond
                              ((ir-buf-ref-p tgt)
                               (make-ir-buf-ref :type (ir-node-type tgt)
                                                :buf-key (ir-buf-ref-buf-key tgt)
                                                :buf-glsl (ir-buf-ref-buf-glsl tgt)
                                                :index-ir (%opt-fold-ir (ir-buf-ref-index-ir tgt) :ctx ctx :fn-table fn-table)))
                              (t tgt))
                    :value (%opt-fold-ir (ir-set-value ir) :ctx ctx :fn-table fn-table))))
    (ir-buf-ref
     (make-ir-buf-ref :type (ir-node-type ir)
                      :buf-key (ir-buf-ref-buf-key ir)
                      :buf-glsl (ir-buf-ref-buf-glsl ir)
                      :index-ir (%opt-fold-ir (ir-buf-ref-index-ir ir) :ctx ctx :fn-table fn-table)))
    ((or ir-buf-len ir-barrier) ir)
    (ir-atomic
     (make-ir-atomic :type (ir-node-type ir)
                     :op (ir-atomic-op ir)
                     :glsl-name (ir-atomic-glsl-name ir)
                     :target-ir (%opt-fold-ir (ir-atomic-target-ir ir) :ctx ctx :fn-table fn-table)
                     :val-ir (%opt-fold-ir (ir-atomic-val-ir ir) :ctx ctx :fn-table fn-table)))
    (ir-if
     (let ((test (%opt-fold-ir (ir-if-test ir) :ctx ctx :fn-table fn-table))
           (then (%opt-fold-ir (ir-if-then-branch ir) :ctx ctx :fn-table fn-table))
           (else (and (ir-if-else-branch ir)
                      (%opt-fold-ir (ir-if-else-branch ir) :ctx ctx :fn-table fn-table))))
       (if (and (ir-lit-p test) (eq (ir-node-type test) :bool))
           (if (ir-lit-value test)
               then
               (or else (make-ir-progn :type :void :forms nil)))
           (make-ir-if :type (ir-node-type ir) :test test :then-branch then :else-branch else))))
    (ir-for
     (make-ir-for :type :void
                  :var-key (ir-for-var-key ir)
                  :var-glsl (ir-for-var-glsl ir)
                  :start (ir-for-start ir)
                  :end (ir-for-end ir)
                  :step (ir-for-step ir)
                  :body (mapcar (lambda (f) (%opt-fold-ir f :ctx ctx :fn-table fn-table))
                                (ir-for-body ir))))
    (ir-while
     (make-ir-while :type :void
                    :test (%opt-fold-ir (ir-while-test ir) :ctx ctx :fn-table fn-table)
                    :body (mapcar (lambda (f) (%opt-fold-ir f :ctx ctx :fn-table fn-table))
                                  (ir-while-body ir))))))

(defun %optimize-ir (root-ir ctx)
  "Optimize ROOT-IR and compiled helper functions in CTX in place for both GLSL and CPU."
  (let ((fn-table (compile-ctx-compiled-fns ctx)))
    (dolist (fn-ir (reverse (compile-ctx-fn-order ctx)))
      (setf (ir-fn-compiled-body-ir fn-ir)
            (%opt-fold-ir (ir-fn-compiled-body-ir fn-ir) :ctx ctx :fn-table fn-table)))
    (%opt-fold-ir root-ir :ctx ctx :fn-table fn-table)))

;;; ---------------------------------------------------------------------------
;;; 3. Alpha-Renaming & Selective Acyclic Helper Inlining (CPU IR Pass)
;;; ---------------------------------------------------------------------------

(defun %alpha-rename-ir (ir rename-map counter-cell)
  "Clone IR, renaming any local/param/loop variables via RENAME-MAP and allocating
fresh GLSL names for newly bound variables so inlined copies never collide."
  (labels ((fresh (base)
             (format nil "~A_in~D" base (incf (car counter-cell))))
           (walk (node rmap)
             (when (null node) (return-from walk nil))
             (etypecase node
               ((or ir-lit ir-break ir-continue ir-discard) node)
               (ir-var
                (let ((mapped (gethash (ir-var-glsl-name node) rmap)))
                  (if mapped
                      (make-ir-var :type (ir-node-type node)
                                   :key (ir-var-key node)
                                   :glsl-name mapped
                                   :kind :local)
                      node)))
               (ir-unary
                (make-ir-unary :type (ir-node-type node)
                               :op (ir-unary-op node)
                               :arg (walk (ir-unary-arg node) rmap)))
               (ir-binary
                (make-ir-binary :type (ir-node-type node)
                                :op (ir-binary-op node)
                                :left (walk (ir-binary-left node) rmap)
                                :right (walk (ir-binary-right node) rmap)))
               (ir-ctor
                (make-ir-ctor :type (ir-node-type node)
                              :target-type (ir-ctor-target-type node)
                              :args (mapcar (lambda (a) (walk a rmap)) (ir-ctor-args node))))
               (ir-swizzle
                (make-ir-swizzle :type (ir-node-type node)
                                 :expr (walk (ir-swizzle-expr node) rmap)
                                 :components (ir-swizzle-components node)
                                 :indices (ir-swizzle-indices node)))
               (ir-call
                (make-ir-call :type (ir-node-type node)
                              :kind (ir-call-kind node)
                              :name (ir-call-name node)
                              :glsl-name (ir-call-glsl-name node)
                              :args (mapcar (lambda (a) (walk a rmap)) (ir-call-args node))))
               (ir-let
                (let ((new-rmap (make-hash-table :test #'equal))
                      (new-bindings nil))
                  (maphash (lambda (k v) (setf (gethash k new-rmap) v)) rmap)
                  (dolist (b (ir-let-bindings node))
                    (let* ((vkey (first b))
                           (glsl (second b))
                           (ty (third b))
                           (init-ir (fourth b))
                           (opt-init (walk init-ir new-rmap))
                           (fresh-name (fresh glsl)))
                      (setf (gethash glsl new-rmap) fresh-name)
                      (push (list vkey fresh-name ty opt-init) new-bindings)))
                  (make-ir-let :type (ir-node-type node)
                               :bindings (nreverse new-bindings)
                               :body (mapcar (lambda (f) (walk f new-rmap)) (ir-let-body node)))))
               (ir-progn
                (make-ir-progn :type (ir-node-type node)
                               :forms (mapcar (lambda (f) (walk f rmap)) (ir-progn-forms node))))
               (ir-set
                (make-ir-set :type (ir-node-type node)
                             :target (walk (ir-set-target node) rmap)
                             :value (walk (ir-set-value node) rmap)))
               (ir-if
                (make-ir-if :type (ir-node-type node)
                            :test (walk (ir-if-test node) rmap)
                            :then-branch (walk (ir-if-then-branch node) rmap)
                            :else-branch (walk (ir-if-else-branch node) rmap)))
               (ir-for
                (let ((new-rmap (make-hash-table :test #'equal))
                      (fresh-v (fresh (ir-for-var-glsl node))))
                  (maphash (lambda (k v) (setf (gethash k new-rmap) v)) rmap)
                  (setf (gethash (ir-for-var-glsl node) new-rmap) fresh-v)
                  (make-ir-for :type :void
                               :var-key (ir-for-var-key node)
                               :var-glsl fresh-v
                               :start (ir-for-start node)
                               :end (ir-for-end node)
                               :step (ir-for-step node)
                               :body (mapcar (lambda (f) (walk f new-rmap)) (ir-for-body node)))))
               (ir-while
                (make-ir-while :type :void
                               :test (walk (ir-while-test node) rmap)
                               :body (mapcar (lambda (f) (walk f rmap)) (ir-while-body node)))))))
    (walk ir rename-map)))

(defun %inline-cpu-helpers (root-ir ctx &key (max-fn-nodes 90) (max-total-nodes 2400))
  "Selectively inline small acyclic user helper calls into ROOT-IR for CPU compilation.
Exposes cross-boundary constant folding, swizzle elimination, and uniform-invariant hoisting."
  (let* ((fn-table (compile-ctx-compiled-fns ctx))
         (counter (list 0))
         (budget (list (- max-total-nodes (%ir-node-count root-ir))))
         (fn-sizes (make-hash-table :test #'eq)))
    (maphash (lambda (k fn-ir)
               (setf (gethash k fn-sizes) (%ir-node-count (ir-fn-compiled-body-ir fn-ir))))
             fn-table)
    (labels ((inline-node (node depth)
               (when (null node) (return-from inline-node nil))
               (etypecase node
                 ((or ir-lit ir-var ir-break ir-continue ir-discard) node)
                 (ir-unary
                  (make-ir-unary :type (ir-node-type node)
                                 :op (ir-unary-op node)
                                 :arg (inline-node (ir-unary-arg node) depth)))
                 (ir-binary
                  (make-ir-binary :type (ir-node-type node)
                                  :op (ir-binary-op node)
                                  :left (inline-node (ir-binary-left node) depth)
                                  :right (inline-node (ir-binary-right node) depth)))
                 (ir-ctor
                  (make-ir-ctor :type (ir-node-type node)
                                :target-type (ir-ctor-target-type node)
                                :args (mapcar (lambda (a) (inline-node a depth)) (ir-ctor-args node))))
                 (ir-swizzle
                  (make-ir-swizzle :type (ir-node-type node)
                                   :expr (inline-node (ir-swizzle-expr node) depth)
                                   :components (ir-swizzle-components node)
                                   :indices (ir-swizzle-indices node)))
                 (ir-call
                  (let ((args (mapcar (lambda (a) (inline-node a depth)) (ir-call-args node))))
                    (if (and (eq (ir-call-kind node) :user-fn)
                             (< depth 8)
                             (let ((sz (gethash (ir-call-name node) fn-sizes most-positive-fixnum)))
                               (and (<= sz max-fn-nodes)
                                    (<= sz (car budget)))))
                        (let* ((fn-ir (gethash (ir-call-name node) fn-table))
                               (sz (gethash (ir-call-name node) fn-sizes 0))
                               (rmap (make-hash-table :test #'equal))
                               (bindings nil))
                          (decf (car budget) sz)
                          (loop for (pkey pglsl pty) in (ir-fn-compiled-params fn-ir)
                                for arg in args do
                                  (let ((fresh (format nil "~A_in~D" pglsl (incf (car counter)))))
                                    (setf (gethash pglsl rmap) fresh)
                                    (push (list pkey fresh pty arg) bindings)))
                          (let* ((renamed (%alpha-rename-ir (ir-fn-compiled-body-ir fn-ir) rmap counter))
                                 (inlined (inline-node renamed (1+ depth)))
                                 (body-list (if (ir-progn-p inlined) (ir-progn-forms inlined) (list inlined))))
                            (if (null bindings)
                                inlined
                                (make-ir-let :type (ir-node-type node)
                                             :bindings (nreverse bindings)
                                             :body body-list))))
                        (make-ir-call :type (ir-node-type node)
                                      :kind (ir-call-kind node)
                                      :name (ir-call-name node)
                                      :glsl-name (ir-call-glsl-name node)
                                      :args args))))
                 (ir-let
                  (make-ir-let :type (ir-node-type node)
                               :bindings (mapcar (lambda (b)
                                                   (list (first b) (second b) (third b)
                                                         (inline-node (fourth b) depth)))
                                                 (ir-let-bindings node))
                               :body (mapcar (lambda (f) (inline-node f depth)) (ir-let-body node))))
                 (ir-progn
                  (make-ir-progn :type (ir-node-type node)
                                 :forms (mapcar (lambda (f) (inline-node f depth)) (ir-progn-forms node))))
                 (ir-set
                  (make-ir-set :type (ir-node-type node)
                               :target (ir-set-target node)
                               :value (inline-node (ir-set-value node) depth)))
                 (ir-if
                  (make-ir-if :type (ir-node-type node)
                              :test (inline-node (ir-if-test node) depth)
                              :then-branch (inline-node (ir-if-then-branch node) depth)
                              :else-branch (inline-node (ir-if-else-branch node) depth)))
                 (ir-for
                  (make-ir-for :type :void
                               :var-key (ir-for-var-key node)
                               :var-glsl (ir-for-var-glsl node)
                               :start (ir-for-start node)
                               :end (ir-for-end node)
                               :step (ir-for-step node)
                               :body (mapcar (lambda (f) (inline-node f depth)) (ir-for-body node))))
                 (ir-while
                  (make-ir-while :type :void
                                 :test (inline-node (ir-while-test node) depth)
                                 :body (mapcar (lambda (f) (inline-node f depth)) (ir-while-body node)))))))
      (inline-node root-ir 0))))

;;; ---------------------------------------------------------------------------
;;; 4. Frame-Uniform-Invariant Code Motion with Structural CSE
;;; ---------------------------------------------------------------------------

(defun %ir-structural-key (ir &optional local-env)
  "Convert pure IR expression into a canonical S-expression key for CSE,
using De Bruijn indices for locally bound variables so identical inlined blocks match."
  (etypecase ir
    (ir-lit (list :lit (ir-node-type ir) (ir-lit-value ir)))
    (ir-var
     (let* ((g (ir-var-glsl-name ir))
            (pos (position g local-env :test #'string=)))
       (if pos (list :lvar pos) (list :var g))))
    (ir-unary (list :un (ir-unary-op ir) (%ir-structural-key (ir-unary-arg ir) local-env)))
    (ir-binary (list :bin (ir-binary-op ir) (ir-node-type ir)
                     (%ir-structural-key (ir-binary-left ir) local-env)
                     (%ir-structural-key (ir-binary-right ir) local-env)))
    (ir-ctor (list* :ctor (ir-ctor-target-type ir)
                    (mapcar (lambda (a) (%ir-structural-key a local-env)) (ir-ctor-args ir))))
    (ir-swizzle (list :swiz (ir-swizzle-components ir)
                      (%ir-structural-key (ir-swizzle-expr ir) local-env)))
    (ir-call (list* :call (ir-call-kind ir) (ir-call-name ir) (ir-node-type ir)
                    (mapcar (lambda (a) (%ir-structural-key a local-env)) (ir-call-args ir))))
    (ir-let
     (let ((cur-env local-env)
           (bkeys nil))
       (dolist (b (ir-let-bindings ir))
         (push (list (third b) (%ir-structural-key (fourth b) cur-env)) bkeys)
         (push (second b) cur-env))
       (list :let
             (nreverse bkeys)
             (mapcar (lambda (f) (%ir-structural-key f cur-env)) (ir-let-body ir)))))
    (ir-progn (list* :progn (mapcar (lambda (f) (%ir-structural-key f local-env))
                                    (ir-progn-forms ir))))
    (ir-if (list :if (ir-node-type ir)
                 (%ir-structural-key (ir-if-test ir) local-env)
                 (%ir-structural-key (ir-if-then-branch ir) local-env)
                 (and (ir-if-else-branch ir)
                      (%ir-structural-key (ir-if-else-branch ir) local-env))))))

(defun %hoist-uniform-invariants (root-ir uniform-specs fn-table)
  "Extract pure frame-invariant (uniform-only) subexpressions from ROOT-IR into a
top-level list of hoisted bindings (VKEY GLSL-NAME TYPE INIT-IR) with structural CSE.
Returns (VALUES HOISTED-BINDINGS REWRITTEN-ROOT-IR)."
  (let ((mutated (%collect-mutated-vars root-ir))
        (inv-vars (make-hash-table :test #'equal))
        (cse-table (make-hash-table :test #'equal))
        (hoisted nil)
        (counter 0))
    ;; Built-in and declared uniforms are frame-invariant (and immutable).
    (dolist (name '("u_resolution" "u_time" "u_scale" "u_mouse"))
      (setf (gethash name inv-vars) t))
    (dolist (u uniform-specs)
      (setf (gethash (shader-uniform-glsl-name u) inv-vars) t))

    (labels ((invariant-p (node local-inv)
               "Return true if NODE is pure and depends only on frame-invariant variables."
               (when (null node) (return-from invariant-p nil))
               (etypecase node
                 (ir-lit t)
                 (ir-var
                  (let ((g (ir-var-glsl-name node)))
                    (and (not (gethash g mutated))
                         (or (gethash g inv-vars)
                             (member g local-inv :test #'string=)))))
                 ((or ir-set ir-discard ir-break ir-continue ir-for ir-while) nil)
                 (ir-unary (invariant-p (ir-unary-arg node) local-inv))
                 (ir-binary (and (invariant-p (ir-binary-left node) local-inv)
                                 (invariant-p (ir-binary-right node) local-inv)))
                 (ir-ctor (every (lambda (a) (invariant-p a local-inv)) (ir-ctor-args node)))
                 (ir-swizzle (invariant-p (ir-swizzle-expr node) local-inv))
                 (ir-call
                  (and (every (lambda (a) (invariant-p a local-inv)) (ir-call-args node))
                       (if (eq (ir-call-kind node) :user-fn)
                           (%ir-fn-pure-p (ir-call-name node) fn-table)
                           (not (member (ir-call-name node) '(:sample :texel-fetch :texture-lod))))))
                 (ir-let
                  ;; Only pure lets whose own bindings are invariant
                  (let ((cur-local local-inv))
                    (dolist (b (ir-let-bindings node))
                      (unless (and (not (gethash (second b) mutated))
                                   (invariant-p (fourth b) cur-local))
                        (return-from invariant-p nil))
                      (push (second b) cur-local))
                    (every (lambda (f) (invariant-p f cur-local)) (ir-let-body node))))
                 (ir-progn (every (lambda (f) (invariant-p f local-inv)) (ir-progn-forms node)))
                 (ir-if (and (not (eq (ir-node-type node) :void))
                             (ir-if-else-branch node)
                             (invariant-p (ir-if-test node) local-inv)
                             (invariant-p (ir-if-then-branch node) local-inv)
                             (invariant-p (ir-if-else-branch node) local-inv)))))

             (worth-hoisting-p (node)
               (and (not (ir-lit-p node))
                    (not (ir-var-p node))
                    (not (eq (ir-node-type node) :void))
                    (not (eq (ir-node-type node) :sampler2d))
                    ;; Don't hoist trivial constant constructors like (vec2 1.0 0.0) that SRA already zeroes
                    (not (and (ir-ctor-p node)
                              (every #'%ir-trivial-p (ir-ctor-args node))))
                    ;; Don't hoist trivial swizzle of a var like (.rgb u-base)
                    (not (and (ir-swizzle-p node)
                              (ir-var-p (ir-swizzle-expr node))))))

             (intern-hoist (node)
               (let* ((key (%ir-structural-key node))
                      (existing (gethash key cse-table)))
                 (if existing
                     existing
                     (let* ((hglsl (format nil "_h~D" (incf counter)))
                            (hkey (%sym-key hglsl))
                            (ty (ir-node-type node))
                            (var (make-ir-var :type ty :key hkey :glsl-name hglsl :kind :local)))
                       (setf (gethash key cse-table) var
                             (gethash hglsl inv-vars) t)
                       (push (list hkey hglsl ty node) hoisted)
                       var))))

             (rewrite (node)
               (when (null node) (return-from rewrite nil))
               ;; Top-down maximal hoisting: if the whole pure expression is invariant & non-trivial, hoist it!
               (when (and (worth-hoisting-p node) (invariant-p node nil))
                 (return-from rewrite (intern-hoist node)))
               (etypecase node
                 ((or ir-lit ir-var ir-break ir-continue ir-discard) node)
                 (ir-unary
                  (make-ir-unary :type (ir-node-type node)
                                 :op (ir-unary-op node)
                                 :arg (rewrite (ir-unary-arg node))))
                 (ir-binary
                  (make-ir-binary :type (ir-node-type node)
                                  :op (ir-binary-op node)
                                  :left (rewrite (ir-binary-left node))
                                  :right (rewrite (ir-binary-right node))))
                 (ir-ctor
                  (make-ir-ctor :type (ir-node-type node)
                                :target-type (ir-ctor-target-type node)
                                :args (mapcar #'rewrite (ir-ctor-args node))))
                 (ir-swizzle
                  (make-ir-swizzle :type (ir-node-type node)
                                   :expr (rewrite (ir-swizzle-expr node))
                                   :components (ir-swizzle-components node)
                                   :indices (ir-swizzle-indices node)))
                 (ir-call
                  (make-ir-call :type (ir-node-type node)
                                :kind (ir-call-kind node)
                                :name (ir-call-name node)
                                :glsl-name (ir-call-glsl-name node)
                                :args (mapcar #'rewrite (ir-call-args node))))
                 (ir-let
                  (let ((kept-bindings nil))
                    (dolist (b (ir-let-bindings node))
                      (let ((vkey (first b))
                            (glsl (second b))
                            (ty (third b))
                            (init-ir (fourth b)))
                        (cond
                          ;; Immutable invariant binding -> hoist out of pixel loop directly!
                          ((and (not (gethash glsl mutated))
                                (not (eq ty :sampler2d))
                                (invariant-p init-ir nil))
                           (let ((rewritten-init
                                   (if (worth-hoisting-p init-ir)
                                       (intern-hoist init-ir)
                                       init-ir)))
                             (setf (gethash glsl inv-vars) t)
                             (push (list vkey glsl ty rewritten-init) hoisted)))
                          (t
                           (push (list vkey glsl ty (rewrite init-ir)) kept-bindings)))))
                    (let ((new-body (mapcar #'rewrite (ir-let-body node))))
                      (setf kept-bindings (nreverse kept-bindings))
                      (if (null kept-bindings)
                          (if (null (cdr new-body))
                              (first new-body)
                              (make-ir-progn :type (ir-node-type node) :forms new-body))
                          (make-ir-let :type (ir-node-type node)
                                       :bindings kept-bindings
                                       :body new-body)))))
                 (ir-progn
                  (make-ir-progn :type (ir-node-type node)
                                 :forms (mapcar #'rewrite (ir-progn-forms node))))
                 (ir-set
                  (make-ir-set :type (ir-node-type node)
                               :target (ir-set-target node)
                               :value (rewrite (ir-set-value node))))
                 (ir-if
                  (make-ir-if :type (ir-node-type node)
                              :test (rewrite (ir-if-test node))
                              :then-branch (rewrite (ir-if-then-branch node))
                              :else-branch (rewrite (ir-if-else-branch node))))
                 (ir-for
                  (make-ir-for :type :void
                               :var-key (ir-for-var-key node)
                               :var-glsl (ir-for-var-glsl node)
                               :start (ir-for-start node)
                               :end (ir-for-end node)
                               :step (ir-for-step node)
                               :body (mapcar #'rewrite (ir-for-body node))))
                 (ir-while
                  (make-ir-while :type :void
                                 :test (rewrite (ir-while-test node))
                                 :body (mapcar #'rewrite (ir-while-body node)))))))
      (let ((new-root (rewrite root-ir)))
        (values (nreverse hoisted) new-root)))))

(defun %prepare-cpu-ir (root-ir ctx uniform-specs)
  "Run CPU-targeted inlining, folding, and uniform-invariant hoisting on ROOT-IR.
Returns (VALUES HOISTED-BINDINGS PIXEL-ROOT-IR)."
  (let* ((fn-table (compile-ctx-compiled-fns ctx))
         (inlined (%inline-cpu-helpers root-ir ctx))
         (folded (%opt-fold-ir inlined :ctx ctx :fn-table fn-table)))
    (%hoist-uniform-invariants folded uniform-specs fn-table)))
