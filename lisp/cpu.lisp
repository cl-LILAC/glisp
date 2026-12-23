;;;; Zero-allocation unboxed SRA (Scalar Replacement of Aggregates) CPU backend for glisp.
;;;;
;;;; Lowers every vector (vec2..4, ivec2..4, bvec2..4) and matrix (mat2..4) in typed
;;;; shader IR into individual unboxed scalar SSA locals (single-float / fixnum / boolean).
;;;; Compiles both:
;;;;   1. A whole-buffer scanline renderer (%COMPILE-SHADER-CPU-SAP-FN) that unpacks
;;;;      uniforms and evaluates hoisted frame-invariant expressions once per frame, then
;;;;      runs an allocation-free unboxed pixel loop directly into a SAP.
;;;;   2. A single-pixel evaluator (%COMPILE-SHADER-CPU-FN) for SHADER-EVAL-CPU.

(in-package #:glisp)

;;; ---------------------------------------------------------------------------
;;; 1. Fast Inline Unboxed Scalar Math Primitives (Zero C-ABI floor/ceil/trunc)
;;; ---------------------------------------------------------------------------

(declaim (inline %sf-floor %sf-ceil %sf-trunc %sf-round %sf-fract %sf-mod
                 %sf-clamp %sf-sign %sf-step %sf-mix %sf-smoothstep
                 %sf-div %sf-sqrt %sf-inversesqrt %sf-sin %sf-cos %sf-tan
                 %sf-asin %sf-acos %sf-atan1 %sf-atan2 %sf-sinh %sf-cosh %sf-tanh
                 %sf-exp %sf-exp2 %sf-log %sf-log2 %sf-pow
                 %sf-radians %sf-degrees %si-div %si-mod %si-sign %si-clamp
                 %su-add %su-sub %su-mul %su-div %su-mod %su-clamp
                 %su-and %su-or %su-xor %su-not %su-shl %su-shr
                 %si-and %si-or %si-xor %si-not %si-shl %si-shr
                 %sf-bits-to-uint %su-bits-to-float %sf-bits-to-int %si-bits-to-float))

(defun %sf-floor (x)
  (declare (type single-float x) (optimize (speed 3) (safety 0)))
  ;; IEEE-754 single-float values with |x| >= 2^23 already have zero fractional bits.
  (if (< (abs x) 8388608.0f0)
      (let ((fi (float (the (signed-byte 32) (truncate x)) 1.0f0)))
        (if (< x fi) (- fi 1.0f0) fi))
      x))

(defun %sf-ceil (x)
  (declare (type single-float x) (optimize (speed 3) (safety 0)))
  (if (< (abs x) 8388608.0f0)
      (let ((fi (float (the (signed-byte 32) (truncate x)) 1.0f0)))
        (if (> x fi) (+ fi 1.0f0) fi))
      x))

(defun %sf-trunc (x)
  (declare (type single-float x) (optimize (speed 3) (safety 0)))
  (if (< (abs x) 8388608.0f0)
      (float (the (signed-byte 32) (truncate x)) 1.0f0)
      x))

(defun %sf-round (x)
  (declare (type single-float x) (optimize (speed 3) (safety 0)))
  (the single-float (values (fround x))))

(defun %sf-fract (x)
  (declare (type single-float x) (optimize (speed 3) (safety 0)))
  (- x (%sf-floor x)))

(defun %sf-mod (x y)
  (declare (type single-float x y) (optimize (speed 3) (safety 0)))
  (if (= y 0.0f0) 0.0f0 (- x (* y (%sf-floor (/ x y))))))

(defun %sf-clamp (x lo hi)
  (declare (type single-float x lo hi) (optimize (speed 3) (safety 0)))
  (max lo (min hi x)))

(defun %sf-sign (x)
  (declare (type single-float x) (optimize (speed 3) (safety 0)))
  (cond ((> x 0.0f0) 1.0f0) ((< x 0.0f0) -1.0f0) (t 0.0f0)))

(defun %sf-step (edge x)
  (declare (type single-float edge x) (optimize (speed 3) (safety 0)))
  (if (< x edge) 0.0f0 1.0f0))

(defun %sf-mix (a b f)
  (declare (type single-float a b f) (optimize (speed 3) (safety 0)))
  (+ (* a (- 1.0f0 f)) (* b f)))

(defun %sf-smoothstep (e0 e1 x)
  (declare (type single-float e0 e1 x) (optimize (speed 3) (safety 0)))
  (let* ((d (- e1 e0))
         (u (if (= d 0.0f0) 0.0f0 (/ (- x e0) d)))
         (c (max 0.0f0 (min 1.0f0 u))))
    (* c c (- 3.0f0 (* 2.0f0 c)))))

(defun %sf-div (a b)
  (declare (type single-float a b) (optimize (speed 3) (safety 0)))
  (if (= b 0.0f0) 0.0f0 (/ a b)))

(defun %sf-sqrt (x)
  (declare (type single-float x) (optimize (speed 3) (safety 0)))
  (the single-float (sqrt (the (single-float 0.0f0) (max 0.0f0 x)))))

(defun %sf-inversesqrt (x)
  (declare (type single-float x) (optimize (speed 3) (safety 0)))
  (/ 1.0f0 (the single-float (sqrt (the (single-float 1.0f-12) (max 1.0f-12 x))))))

(defun %sf-sin (x)
  (declare (type single-float x) (optimize (speed 3) (safety 0)))
  (the single-float (sin x)))

(defun %sf-cos (x)
  (declare (type single-float x) (optimize (speed 3) (safety 0)))
  (the single-float (cos x)))

(defun %sf-tan (x)
  (declare (type single-float x) (optimize (speed 3) (safety 0)))
  (the single-float (tan x)))

(defun %sf-asin (x)
  (declare (type single-float x) (optimize (speed 3) (safety 0)))
  (the single-float (asin (the (single-float -1.0f0 1.0f0) (max -1.0f0 (min 1.0f0 x))))))

(defun %sf-acos (x)
  (declare (type single-float x) (optimize (speed 3) (safety 0)))
  (the single-float (acos (the (single-float -1.0f0 1.0f0) (max -1.0f0 (min 1.0f0 x))))))

(defun %sf-atan1 (x)
  (declare (type single-float x) (optimize (speed 3) (safety 0)))
  (the single-float (atan x)))

(defun %sf-atan2 (y x)
  (declare (type single-float y x) (optimize (speed 3) (safety 0)))
  (if (and (= y 0.0f0) (= x 0.0f0)) 0.0f0 (the single-float (atan y x))))

(defun %sf-sinh (x)
  (declare (type single-float x) (optimize (speed 3) (safety 0)))
  (the single-float (sinh (the (single-float -40.0f0 40.0f0) (max -40.0f0 (min 40.0f0 x))))))

(defun %sf-cosh (x)
  (declare (type single-float x) (optimize (speed 3) (safety 0)))
  (the single-float (cosh (the (single-float -40.0f0 40.0f0) (max -40.0f0 (min 40.0f0 x))))))

(defun %sf-tanh (x)
  (declare (type single-float x) (optimize (speed 3) (safety 0)))
  (the single-float (tanh x)))

(defun %sf-exp (x)
  (declare (type single-float x) (optimize (speed 3) (safety 0)))
  (the single-float (exp (the (single-float -80.0f0 80.0f0) (max -80.0f0 (min 80.0f0 x))))))

(defun %sf-exp2 (x)
  (declare (type single-float x) (optimize (speed 3) (safety 0)))
  (the single-float (exp (* (the (single-float -80.0f0 80.0f0) (max -80.0f0 (min 80.0f0 x)))
                            #.(float (log 2.0d0) 1.0f0)))))

(defun %sf-log (x)
  (declare (type single-float x) (optimize (speed 3) (safety 0)))
  (the single-float (log (the (single-float 1.0f-12) (max 1.0f-12 x)))))

(defun %sf-log2 (x)
  (declare (type single-float x) (optimize (speed 3) (safety 0)))
  (* (the single-float (log (the (single-float 1.0f-12) (max 1.0f-12 x))))
     #.(float (/ 1.0d0 (log 2.0d0)) 1.0f0)))

(defun %sf-pow (x y)
  (declare (type single-float x y) (optimize (speed 3) (safety 0)))
  (cond
    ((> x 0.0f0) (the single-float (expt (the (single-float 0.0f0) x) y)))
    ((= x 0.0f0) (if (> y 0.0f0) 0.0f0 1.0f0))
    (t (the single-float (expt (the (single-float 0.0f0) (abs x)) y)))))

(defun %sf-radians (x)
  (declare (type single-float x) (optimize (speed 3) (safety 0)))
  (* x #.(float (/ pi 180.0d0) 1.0f0)))

(defun %sf-degrees (x)
  (declare (type single-float x) (optimize (speed 3) (safety 0)))
  (* x #.(float (/ 180.0d0 pi) 1.0f0)))

(defun %si-div (a b)
  (declare (type fixnum a b) (optimize (speed 3) (safety 0)))
  (if (zerop b) 0 (the fixnum (truncate a b))))

(defun %si-mod (a b)
  (declare (type fixnum a b) (optimize (speed 3) (safety 0)))
  (if (zerop b) 0 (the fixnum (rem a b))))

(defun %si-sign (x)
  (declare (type fixnum x) (optimize (speed 3) (safety 0)))
  (cond ((> x 0) 1) ((< x 0) -1) (t 0)))

(defun %si-clamp (x lo hi)
  (declare (type fixnum x lo hi) (optimize (speed 3) (safety 0)))
  (max lo (min hi x)))

(defun %su-add (a b)
  (declare (type (unsigned-byte 32) a b) (optimize (speed 3) (safety 0)))
  (ldb (byte 32 0) (+ a b)))

(defun %su-sub (a b)
  (declare (type (unsigned-byte 32) a b) (optimize (speed 3) (safety 0)))
  (ldb (byte 32 0) (- a b)))

(defun %su-mul (a b)
  (declare (type (unsigned-byte 32) a b) (optimize (speed 3) (safety 0)))
  (ldb (byte 32 0) (* a b)))

(defun %su-div (a b)
  (declare (type (unsigned-byte 32) a b) (optimize (speed 3) (safety 0)))
  (if (zerop b) 0 (the (unsigned-byte 32) (truncate a b))))

(defun %su-mod (a b)
  (declare (type (unsigned-byte 32) a b) (optimize (speed 3) (safety 0)))
  (if (zerop b) 0 (the (unsigned-byte 32) (rem a b))))

(defun %su-clamp (x lo hi)
  (declare (type (unsigned-byte 32) x lo hi) (optimize (speed 3) (safety 0)))
  (max lo (min hi x)))

(defun %su-and (a b)
  (declare (type (unsigned-byte 32) a b) (optimize (speed 3) (safety 0)))
  (the (unsigned-byte 32) (logand a b)))

(defun %su-or (a b)
  (declare (type (unsigned-byte 32) a b) (optimize (speed 3) (safety 0)))
  (the (unsigned-byte 32) (logior a b)))

(defun %su-xor (a b)
  (declare (type (unsigned-byte 32) a b) (optimize (speed 3) (safety 0)))
  (the (unsigned-byte 32) (logxor a b)))

(defun %su-not (a)
  (declare (type (unsigned-byte 32) a) (optimize (speed 3) (safety 0)))
  (ldb (byte 32 0) (lognot a)))

(defun %su-shl (a s)
  (declare (type (unsigned-byte 32) a) (type fixnum s) (optimize (speed 3) (safety 0)))
  (ldb (byte 32 0) (ash a (the (unsigned-byte 5) (logand s 31)))))

(defun %su-shr (a s)
  (declare (type (unsigned-byte 32) a) (type fixnum s) (optimize (speed 3) (safety 0)))
  (the (unsigned-byte 32) (ash a (- (the (unsigned-byte 5) (logand s 31))))))

(defun %si-and (a b)
  (declare (type fixnum a b) (optimize (speed 3) (safety 0)))
  (the fixnum (logand a b)))

(defun %si-or (a b)
  (declare (type fixnum a b) (optimize (speed 3) (safety 0)))
  (the fixnum (logior a b)))

(defun %si-xor (a b)
  (declare (type fixnum a b) (optimize (speed 3) (safety 0)))
  (the fixnum (logxor a b)))

(defun %si-not (a)
  (declare (type fixnum a) (optimize (speed 3) (safety 0)))
  (the fixnum (lognot a)))

(defun %si-shl (a s)
  (declare (type fixnum a s) (optimize (speed 3) (safety 0)))
  (the fixnum (ash a (the (unsigned-byte 5) (logand s 31)))))

(defun %si-shr (a s)
  (declare (type fixnum a s) (optimize (speed 3) (safety 0)))
  (the fixnum (ash a (- (the (unsigned-byte 5) (logand s 31))))))

(defun %sf-bits-to-uint (x)
  (declare (type single-float x) (optimize (speed 3) (safety 0)))
  (ldb (byte 32 0) (sb-kernel:single-float-bits x)))

(defun %su-bits-to-float (u)
  (declare (type (unsigned-byte 32) u) (optimize (speed 3) (safety 0)))
  (let ((signed (if (logbitp 31 u) (- u #x100000000) u)))
    (sb-kernel:make-single-float (the (signed-byte 32) signed))))

(defun %sf-bits-to-int (x)
  (declare (type single-float x) (optimize (speed 3) (safety 0)))
  (the fixnum (sb-kernel:single-float-bits x)))

(defun %si-bits-to-float (i)
  (declare (type fixnum i) (optimize (speed 3) (safety 0)))
  (sb-kernel:make-single-float (the (signed-byte 32) (sb-c::mask-signed-field 32 i))))

;;; ---------------------------------------------------------------------------
;;; 2. Zero-Allocation Uniform Lookup & Scalar Component Extractors
;;; ---------------------------------------------------------------------------

(defun %sra-lookup-uniform-cell (alist key glsl-name)
  "Find matching entry in UNIFORMS alist without allocating."
  (when alist
    (or (assoc key alist :test #'eq)
        (dolist (entry alist nil)
          (let ((k (car entry)))
            (when (or (and (symbolp k) (eq (%sym-key k) key))
                      (and (stringp k) (string-equal k glsl-name)))
              (return entry)))))))

(defun %sra-extract-float (cell idx default-val)
  (declare (type fixnum idx) (type single-float default-val))
  (if (null cell)
      default-val
      (let ((val (cdr cell)))
        (cond
          ((null val) default-val)
          ((typep val 'single-float) val)
          ((typep val '(simple-array single-float (*)))
           (if (< idx (length val)) (aref val idx) 0.0f0))
          ((vectorp val)
           (if (< idx (length val))
               (let ((e (aref val idx)))
                 (if (numberp e) (float e 1.0f0) 0.0f0))
               0.0f0))
          ((consp val)
           (let ((e (nth idx val)))
             (if (numberp e) (float e 1.0f0) 0.0f0)))
          ((realp val) (float val 1.0f0))
          (t default-val)))))

(defun %sra-extract-int (cell idx default-val)
  (declare (type fixnum idx default-val))
  (if (null cell)
      default-val
      (let ((val (cdr cell)))
        (cond
          ((null val) default-val)
          ((typep val 'fixnum) val)
          ((typep val '(simple-array fixnum (*)))
           (if (< idx (length val)) (aref val idx) 0))
          ((vectorp val)
           (if (< idx (length val))
               (let ((e (aref val idx)))
                 (cond ((integerp e) (the fixnum e))
                       ((realp e) (the fixnum (truncate e)))
                       (e 1) (t 0)))
               0))
          ((consp val)
           (let ((e (nth idx val)))
             (cond ((integerp e) (the fixnum e))
                   ((realp e) (the fixnum (truncate e)))
                   (e 1) (t 0))))
          ((realp val) (the fixnum (truncate val)))
          (t default-val)))))

(defun %sra-extract-uint (cell idx default-val)
  (declare (type fixnum idx) (type (unsigned-byte 32) default-val))
  (logand #xFFFFFFFF (%sra-extract-int cell idx default-val)))

(defun %sra-extract-bool (cell idx default-val)
  (declare (type fixnum idx))
  (if (null cell)
      (not (null default-val))
      (let ((val (cdr cell)))
        (cond
          ((vectorp val) (and (< idx (length val)) (not (null (aref val idx)))))
          ((consp val) (not (null (nth idx val))))
          (t (not (null val)))))))

(defun %sra-sample-4 (sampler u v)
  (declare (type single-float u v))
  (let ((res (cond
               ((shader-sampler-p sampler)
                (let ((fn (shader-sampler-fn sampler)))
                  (when (functionp fn) (funcall fn u v))))
               ((functionp sampler)
                (funcall sampler u v))
               (t nil))))
    (if (and (vectorp res) (>= (length res) 4))
        (values (float (aref res 0) 1.0f0)
                (float (aref res 1) 1.0f0)
                (float (aref res 2) 1.0f0)
                (float (aref res 3) 1.0f0))
        (values 0.0f0 0.0f0 0.0f0 1.0f0))))

(defun %sra-texel-fetch-4 (sampler ix iy)
  (declare (type fixnum ix iy))
  (let ((res (cond
               ((shader-sampler-p sampler)
                (let ((tfn (shader-sampler-texel-fn sampler))
                      (fn (shader-sampler-fn sampler)))
                  (cond
                    ((functionp tfn) (funcall tfn ix iy))
                    ((functionp fn)
                     (funcall fn
                              (/ (+ (float ix 1.0f0) 0.5f0)
                                 (float (max 1 (shader-sampler-width sampler)) 1.0f0))
                              (/ (+ (float iy 1.0f0) 0.5f0)
                                 (float (max 1 (shader-sampler-height sampler)) 1.0f0))))
                    (t nil))))
               ((functionp sampler)
                (funcall sampler (float ix 1.0f0) (float iy 1.0f0)))
               (t nil))))
    (if (and (vectorp res) (>= (length res) 4))
        (values (float (aref res 0) 1.0f0)
                (float (aref res 1) 1.0f0)
                (float (aref res 2) 1.0f0)
                (float (aref res 3) 1.0f0))
        (values 0.0f0 0.0f0 0.0f0 1.0f0))))

(defun %sra-tex-size-2 (sampler)
  (if (shader-sampler-p sampler)
      (values (the fixnum (shader-sampler-width sampler))
              (the fixnum (shader-sampler-height sampler)))
      (values 1 1)))

;;; ---------------------------------------------------------------------------
;;; 3. SRA Type & Scalar Register Helpers
;;; ---------------------------------------------------------------------------

(defun %sra-arity (ty)
  (cond
    ((eq ty :void) 0)
    ((eq ty :sampler2d) 1)
    (t (%type-arity ty))))

(defun %sra-cl-type (ty)
  (case (%type-scalar-base ty)
    (:float 'single-float)
    (:int 'fixnum)
    (:uint '(unsigned-byte 32))
    (otherwise 't)))

(defun %sra-zero-lit (ty)
  (case (%type-scalar-base ty)
    (:float 0.0f0)
    (:int 0)
    (:uint 0)
    (:bool nil)
    (otherwise nil)))

(defun %sra-fresh-syms (prefix ty)
  (let ((n (%sra-arity ty))
        (up (string-upcase prefix)))
    (if (= n 1)
        (list (gensym up))
        (loop for i below n collect (gensym (format nil "~A-~D-" up i))))))

(defun %sra-decls (syms ty)
  (let ((cl-ty (%sra-cl-type ty)))
    (unless (eq cl-ty 't)
      `((declare (type ,cl-ty ,@syms))))))

(defun %sra-coerce-scalar (form src-base dst-base)
  (cond
    ((eq src-base dst-base) form)
    ((eq dst-base :float)
     (ecase src-base
       (:int `(float (the fixnum ,form) 1.0f0))
       (:uint `(float (the (unsigned-byte 32) ,form) 1.0f0))
       (:bool `(if ,form 1.0f0 0.0f0))))
    ((eq dst-base :int)
     (ecase src-base
       (:float `(the fixnum (truncate (the single-float ,form))))
       (:uint `(the fixnum (sb-c::mask-signed-field 32 (the (unsigned-byte 32) ,form))))
       (:bool `(if ,form 1 0))))
    ((eq dst-base :uint)
     (ecase src-base
       (:float `(ldb (byte 32 0) (truncate (the single-float ,form))))
       (:int `(ldb (byte 32 0) (the fixnum ,form)))
       (:bool `(if ,form 1 0))))
    ((eq dst-base :bool)
     (ecase src-base
       (:float `(/= (the single-float ,form) 0.0f0))
       (:int `(not (zerop (the fixnum ,form))))
       (:uint `(not (zerop (the (unsigned-byte 32) ,form))))))
    (t form)))

(defun %sra-atomic-p (form)
  (or (symbolp form) (numberp form) (null form) (eq form t)))

(defun %sra-bind-vals (forms ty prefix cont)
  "Bind any non-atomic scalar expressions in FORMS to typed fresh locals before calling CONT."
  (if (every #'%sra-atomic-p forms)
      (funcall cont forms)
      (let ((bindings nil)
            (typed-syms nil)
            (out-syms nil)
            (cl-ty (%sra-cl-type ty)))
        (loop for f in forms for i from 0 do
          (if (%sra-atomic-p f)
              (push f out-syms)
              (let ((s (gensym (format nil "~A~D-" prefix i))))
                (push (list s f) bindings)
                (push s typed-syms)
                (push s out-syms))))
        `(let* ,(nreverse bindings)
           ,@(when (and typed-syms (not (eq cl-ty 't)))
               `((declare (type ,cl-ty ,@typed-syms))))
           ,(funcall cont (nreverse out-syms))))))

(defun %sra-broadcast (vals target-n)
  (if (= (length vals) target-n)
      vals
      (make-list target-n :initial-element (first vals))))

;;; ---------------------------------------------------------------------------
;;; 4. SRA Matrix & Builtin Scalar Expansion
;;; ---------------------------------------------------------------------------

(defun %sra-mat-vec-mul (m v dim)
  ;; Column-major m[c*dim + r] * v[c]
  (loop for r below dim
        collect `(+ ,@(loop for c below dim
                            collect `(* ,(nth (+ (* c dim) r) m) ,(nth c v))))))

(defun %sra-vec-mat-mul (v m dim)
  (loop for c below dim
        collect `(+ ,@(loop for r below dim
                            collect `(* ,(nth r v) ,(nth (+ (* c dim) r) m))))))

(defun %sra-mat-mat-mul (a b dim)
  (loop for c below dim append
    (loop for r below dim
          collect `(+ ,@(loop for k below dim
                              collect `(* ,(nth (+ (* k dim) r) a)
                                          ,(nth (+ (* c dim) k) b)))))))

(defun %sra-det3 (m00 m01 m02 m10 m11 m12 m20 m21 m22)
  `(+ (* ,m00 (- (* ,m11 ,m22) (* ,m12 ,m21)))
      (- (* ,m01 (- (* ,m10 ,m22) (* ,m12 ,m20))))
      (* ,m02 (- (* ,m10 ,m21) (* ,m11 ,m20)))))

(defun %sra-mat-inverse (m dim cont)
  "Emit zero-allocation closed-form scalar inverse for 2x2, 3x3, or 4x4 column-major matrix M."
  (ecase dim
    (2
     (destructuring-bind (m0 m1 m2 m3) m
       (let ((det (gensym "DET")) (inv (gensym "INV")))
         `(let* ((,det (- (* ,m0 ,m3) (* ,m2 ,m1)))
                 (,inv (if (< (abs ,det) 1.0f-12) 0.0f0 (/ 1.0f0 ,det))))
            (declare (type single-float ,det ,inv))
            ,(funcall cont (list `(* ,m3 ,inv) `(* (- ,m1) ,inv)
                                 `(* (- ,m2) ,inv) `(* ,m0 ,inv)))))))
    (3
     ;; Column-major: col0=(a d g), col1=(b e h), col2=(c f i)
     (destructuring-bind (a d g b e h c f i) m
       (let ((c00 (gensym "C00")) (c01 (gensym "C01")) (c02 (gensym "C02"))
             (c10 (gensym "C10")) (c11 (gensym "C11")) (c12 (gensym "C12"))
             (c20 (gensym "C20")) (c21 (gensym "C21")) (c22 (gensym "C22"))
             (det (gensym "DET")) (inv (gensym "INV")))
         `(let* ((,c00 (- (* ,e ,i) (* ,f ,h)))
                 (,c01 (- (* ,f ,g) (* ,d ,i)))
                 (,c02 (- (* ,d ,h) (* ,e ,g)))
                 (,c10 (- (* ,c ,h) (* ,b ,i)))
                 (,c11 (- (* ,a ,i) (* ,c ,g)))
                 (,c12 (- (* ,b ,g) (* ,a ,h)))
                 (,c20 (- (* ,b ,f) (* ,c ,e)))
                 (,c21 (- (* ,c ,d) (* ,a ,f)))
                 (,c22 (- (* ,a ,e) (* ,b ,d)))
                 (,det (+ (* ,a ,c00) (* ,b ,c01) (* ,c ,c02)))
                 (,inv (if (< (abs ,det) 1.0f-12) 0.0f0 (/ 1.0f0 ,det))))
            (declare (type single-float ,c00 ,c01 ,c02 ,c10 ,c11 ,c12 ,c20 ,c21 ,c22 ,det ,inv))
            ,(funcall cont (list `(* ,c00 ,inv) `(* ,c01 ,inv) `(* ,c02 ,inv)
                                 `(* ,c10 ,inv) `(* ,c11 ,inv) `(* ,c12 ,inv)
                                 `(* ,c20 ,inv) `(* ,c21 ,inv) `(* ,c22 ,inv)))))))
    (4
     ;; Standard 2x2 sub-determinant Laplace expansion (16 unboxed single-floats, 0 B consed)
     (flet ((at (r c) (nth (+ (* c 4) r) m)))
       (let ((s0 (gensym "S0")) (s1 (gensym "S1")) (s2 (gensym "S2"))
             (s3 (gensym "S3")) (s4 (gensym "S4")) (s5 (gensym "S5"))
             (c5 (gensym "C5")) (c4 (gensym "C4")) (c3 (gensym "C3"))
             (c2 (gensym "C2")) (c1 (gensym "C1")) (c0 (gensym "C0"))
             (det (gensym "DET")) (inv (gensym "INV")))
         `(let* ((,s0 (- (* ,(at 0 0) ,(at 1 1)) (* ,(at 1 0) ,(at 0 1))))
                 (,s1 (- (* ,(at 0 0) ,(at 1 2)) (* ,(at 1 0) ,(at 0 2))))
                 (,s2 (- (* ,(at 0 0) ,(at 1 3)) (* ,(at 1 0) ,(at 0 3))))
                 (,s3 (- (* ,(at 0 1) ,(at 1 2)) (* ,(at 1 1) ,(at 0 2))))
                 (,s4 (- (* ,(at 0 1) ,(at 1 3)) (* ,(at 1 1) ,(at 0 3))))
                 (,s5 (- (* ,(at 0 2) ,(at 1 3)) (* ,(at 1 2) ,(at 0 3))))
                 (,c5 (- (* ,(at 2 2) ,(at 3 3)) (* ,(at 3 2) ,(at 2 3))))
                 (,c4 (- (* ,(at 2 1) ,(at 3 3)) (* ,(at 3 1) ,(at 2 3))))
                 (,c3 (- (* ,(at 2 1) ,(at 3 2)) (* ,(at 3 1) ,(at 2 2))))
                 (,c2 (- (* ,(at 2 0) ,(at 3 3)) (* ,(at 3 0) ,(at 2 3))))
                 (,c1 (- (* ,(at 2 0) ,(at 3 2)) (* ,(at 3 0) ,(at 2 2))))
                 (,c0 (- (* ,(at 2 0) ,(at 3 1)) (* ,(at 3 0) ,(at 2 1))))
                 (,det (+ (* ,s0 ,c5) (- (* ,s1 ,c4)) (* ,s2 ,c3)
                          (* ,s3 ,c2) (- (* ,s4 ,c1)) (* ,s5 ,c0)))
                 (,inv (if (< (abs ,det) 1.0f-12) 0.0f0 (/ 1.0f0 ,det))))
            (declare (type single-float ,s0 ,s1 ,s2 ,s3 ,s4 ,s5
                           ,c5 ,c4 ,c3 ,c2 ,c1 ,c0 ,det ,inv))
            ,(funcall cont
                      (list
                       ;; col 0 (rows 0..3 of inv)
                       `(* (+ (* ,(at 1 1) ,c5) (- (* ,(at 1 2) ,c4)) (* ,(at 1 3) ,c3)) ,inv)
                       `(* (+ (- (* ,(at 1 0) ,c5)) (* ,(at 1 2) ,c2) (- (* ,(at 1 3) ,c1))) ,inv)
                       `(* (+ (* ,(at 1 0) ,c4) (- (* ,(at 1 1) ,c2)) (* ,(at 1 3) ,c0)) ,inv)
                       `(* (+ (- (* ,(at 1 0) ,c3)) (* ,(at 1 1) ,c1) (- (* ,(at 1 2) ,c0))) ,inv)
                       ;; col 1
                       `(* (+ (- (* ,(at 0 1) ,c5)) (* ,(at 0 2) ,c4) (- (* ,(at 0 3) ,c3))) ,inv)
                       `(* (+ (* ,(at 0 0) ,c5) (- (* ,(at 0 2) ,c2)) (* ,(at 0 3) ,c1)) ,inv)
                       `(* (+ (- (* ,(at 0 0) ,c4)) (* ,(at 0 1) ,c2) (- (* ,(at 0 3) ,c0))) ,inv)
                       `(* (+ (* ,(at 0 0) ,c3) (- (* ,(at 0 1) ,c1)) (* ,(at 0 2) ,c0)) ,inv)
                       ;; col 2
                       `(* (+ (* ,(at 3 1) ,s5) (- (* ,(at 3 2) ,s4)) (* ,(at 3 3) ,s3)) ,inv)
                       `(* (+ (- (* ,(at 3 0) ,s5)) (* ,(at 3 2) ,s2) (- (* ,(at 3 3) ,s1))) ,inv)
                       `(* (+ (* ,(at 3 0) ,s4) (- (* ,(at 3 1) ,s2)) (* ,(at 3 3) ,s0)) ,inv)
                       `(* (+ (- (* ,(at 3 0) ,s3)) (* ,(at 3 1) ,s1) (- (* ,(at 3 2) ,s0))) ,inv)
                       ;; col 3
                       `(* (+ (- (* ,(at 2 1) ,s5)) (* ,(at 2 2) ,s4) (- (* ,(at 2 3) ,s3))) ,inv)
                       `(* (+ (* ,(at 2 0) ,s5) (- (* ,(at 2 2) ,s2)) (* ,(at 2 3) ,s1)) ,inv)
                       `(* (+ (- (* ,(at 2 0) ,s4)) (* ,(at 2 1) ,s2) (- (* ,(at 2 3) ,s0))) ,inv)
                       `(* (+ (* ,(at 2 0) ,s3) (- (* ,(at 2 1) ,s1)) (* ,(at 2 2) ,s0)) ,inv)))))))))

(defun %sra-builtin-call (name res-ty arg-val-lists arg-types cont)
  "Lower a builtin IR-CALL on already-bound scalar arg lists into pure scalar Lisp forms."
  (let ((n (%sra-arity res-ty))
        (int-p (%int-gen-type-p res-ty))
        (uint-p (%uint-gen-type-p res-ty)))
    (flet ((map1 (fn)
             (funcall cont (mapcar (lambda (x) `(,fn ,x)) (first arg-val-lists))))
           (map2 (fn)
             (let ((a (%sra-broadcast (first arg-val-lists) n))
                   (b (%sra-broadcast (second arg-val-lists) n)))
               (funcall cont (mapcar (lambda (x y) `(,fn ,x ,y)) a b))))
           (map3 (fn)
             (let ((a (%sra-broadcast (first arg-val-lists) n))
                   (b (%sra-broadcast (second arg-val-lists) n))
                   (c (%sra-broadcast (third arg-val-lists) n)))
               (funcall cont (mapcar (lambda (x y z) `(,fn ,x ,y ,z)) a b c)))))
      (case name
        (:abs (map1 'abs))
        (:sign (map1 (if int-p '%si-sign '%sf-sign)))
        (:floor (map1 '%sf-floor))
        (:ceil (map1 '%sf-ceil))
        (:fract (map1 '%sf-fract))
        (:trunc (map1 '%sf-trunc))
        (:round (map1 '%sf-round))
        (:radians (map1 '%sf-radians))
        (:degrees (map1 '%sf-degrees))
        (:sin (map1 '%sf-sin))
        (:cos (map1 '%sf-cos))
        (:tan (map1 '%sf-tan))
        (:asin (map1 '%sf-asin))
        (:acos (map1 '%sf-acos))
        (:atan (if (= (length arg-val-lists) 1) (map1 '%sf-atan1) (map2 '%sf-atan2)))
        (:sinh (map1 '%sf-sinh))
        (:cosh (map1 '%sf-cosh))
        (:tanh (map1 '%sf-tanh))
        (:exp (map1 '%sf-exp))
        (:log (map1 '%sf-log))
        (:exp2 (map1 '%sf-exp2))
        (:log2 (map1 '%sf-log2))
        (:sqrt (map1 '%sf-sqrt))
        (:inversesqrt (map1 '%sf-inversesqrt))
        ((:dfdx :dfdy :fwidth)
         (funcall cont (make-list n :initial-element 0.0f0)))
        (:min (map2 'min))
        (:max (map2 'max))
        (:mod (map2 '%sf-mod))
        (:imod (map2 (if uint-p '%su-mod '%si-mod)))
        (:bit-and (map2 (if uint-p '%su-and '%si-and)))
        (:bit-or  (map2 (if uint-p '%su-or  '%si-or)))
        (:bit-xor (map2 (if uint-p '%su-xor '%si-xor)))
        (:bit-not (map1 (if uint-p '%su-not '%si-not)))
        (:shl     (map2 (if uint-p '%su-shl '%si-shl)))
        (:shr     (map2 (if uint-p '%su-shr '%si-shr)))
        (:float-bits-to-uint (map1 '%sf-bits-to-uint))
        (:uint-bits-to-float (map1 '%su-bits-to-float))
        (:float-bits-to-int  (map1 '%sf-bits-to-int))
        (:int-bits-to-float  (map1 '%si-bits-to-float))
        (:pow (map2 '%sf-pow))
        (:step (map2 '%sf-step))
        (:clamp (map3 (cond (uint-p '%su-clamp) (int-p '%si-clamp) (t '%sf-clamp))))
        (:mix (map3 '%sf-mix))
        (:smoothstep (map3 '%sf-smoothstep))
        (:dot
         (let ((a (first arg-val-lists))
               (b (second arg-val-lists)))
           (funcall cont (list (if (null (cdr a))
                                   `(* ,(first a) ,(first b))
                                   `(+ ,@(mapcar (lambda (x y) `(* ,x ,y)) a b)))))))
        (:length
         (let ((a (first arg-val-lists)))
           (funcall cont (list `(%sf-sqrt ,(if (null (cdr a))
                                               `(* ,(first a) ,(first a))
                                               `(+ ,@(mapcar (lambda (x) `(* ,x ,x)) a))))))))
        (:distance
         (let* ((a (first arg-val-lists))
                (b (second arg-val-lists))
                (ds (loop for i below (length a) collect (gensym "D"))))
           `(let ,(mapcar (lambda (d x y) `(,d (- ,x ,y))) ds a b)
              (declare (type single-float ,@ds))
              ,(funcall cont (list `(%sf-sqrt (+ ,@(mapcar (lambda (d) `(* ,d ,d)) ds))))))))
        (:normalize
         (let* ((a (first arg-val-lists))
                (len (gensym "NLEN"))
                (inv (gensym "NINV")))
           `(let* ((,len (%sf-sqrt ,(if (null (cdr a))
                                        `(* ,(first a) ,(first a))
                                        `(+ ,@(mapcar (lambda (x) `(* ,x ,x)) a)))))
                   (,inv (if (< ,len 1.0f-12) 0.0f0 (/ 1.0f0 ,len))))
              (declare (type single-float ,len ,inv))
              ,(funcall cont (mapcar (lambda (x) `(* ,x ,inv)) a)))))
        (:cross
         (destructuring-bind (a0 a1 a2) (first arg-val-lists)
           (destructuring-bind (b0 b1 b2) (second arg-val-lists)
             (funcall cont (list `(- (* ,a1 ,b2) (* ,a2 ,b1))
                                 `(- (* ,a2 ,b0) (* ,a0 ,b2))
                                 `(- (* ,a0 ,b1) (* ,a1 ,b0)))))))
        (:reflect
         (let* ((i (first arg-val-lists))
                (nv (second arg-val-lists))
                (d2 (gensym "RD2")))
           `(let ((,d2 (* 2.0f0 (+ ,@(mapcar (lambda (x y) `(* ,x ,y)) nv i)))))
              (declare (type single-float ,d2))
              ,(funcall cont (mapcar (lambda (iv nvi) `(- ,iv (* ,nvi ,d2))) i nv)))))
        (:refract
         (let* ((i (first arg-val-lists))
                (nv (second arg-val-lists))
                (eta (first (third arg-val-lists)))
                (ni (gensym "NI"))
                (k (gensym "K"))
                (sc (gensym "SC")))
           `(let* ((,ni (+ ,@(mapcar (lambda (x y) `(* ,x ,y)) nv i)))
                   (,k (- 1.0f0 (* ,eta ,eta (- 1.0f0 (* ,ni ,ni))))))
              (declare (type single-float ,ni ,k))
              (let ((,sc (if (< ,k 0.0f0) 0.0f0 (+ (* ,eta ,ni) (%sf-sqrt ,k)))))
                (declare (type single-float ,sc))
                ,(funcall cont (mapcar (lambda (iv nvi)
                                         `(if (< ,k 0.0f0) 0.0f0 (- (* ,iv ,eta) (* ,nvi ,sc))))
                                       i nv))))))
        (:faceforward
         (let* ((nv (first arg-val-lists))
                (i (second arg-val-lists))
                (nref (third arg-val-lists))
                (d (gensym "FFD")))
           `(let ((,d (+ ,@(mapcar (lambda (x y) `(* ,x ,y)) nref i))))
              (declare (type single-float ,d))
              ,(funcall cont (mapcar (lambda (nvi) `(if (< ,d 0.0f0) ,nvi (- ,nvi))) nv)))))
        (:any
         (funcall cont (list `(or ,@(first arg-val-lists)))))
        (:all
         (funcall cont (list `(and ,@(first arg-val-lists)))))
        (:transpose
         (let* ((m (first arg-val-lists))
                (dim (%matrix-dim (first arg-types))))
           (funcall cont
                    (loop for c below dim append
                      (loop for r below dim
                            collect (nth (+ (* r dim) c) m))))))
        (:determinant
         (let* ((m (first arg-val-lists))
                (dim (%matrix-dim (first arg-types))))
           (funcall cont
                    (list
                     (ecase dim
                       (2 `(- (* ,(nth 0 m) ,(nth 3 m)) (* ,(nth 2 m) ,(nth 1 m))))
                       (3 (%sra-det3 (nth 0 m) (nth 3 m) (nth 6 m)
                                     (nth 1 m) (nth 4 m) (nth 7 m)
                                     (nth 2 m) (nth 5 m) (nth 8 m)))
                       (4 (let ((c0 (%sra-det3 (nth 5 m) (nth 9 m) (nth 13 m)
                                               (nth 6 m) (nth 10 m) (nth 14 m)
                                               (nth 7 m) (nth 11 m) (nth 15 m)))
                                (c1 (%sra-det3 (nth 1 m) (nth 9 m) (nth 13 m)
                                               (nth 2 m) (nth 10 m) (nth 14 m)
                                               (nth 3 m) (nth 11 m) (nth 15 m)))
                                (c2 (%sra-det3 (nth 1 m) (nth 5 m) (nth 13 m)
                                               (nth 2 m) (nth 6 m) (nth 14 m)
                                               (nth 3 m) (nth 7 m) (nth 15 m)))
                                (c3 (%sra-det3 (nth 1 m) (nth 5 m) (nth 9 m)
                                               (nth 2 m) (nth 6 m) (nth 10 m)
                                               (nth 3 m) (nth 7 m) (nth 11 m))))
                            `(+ (* ,(nth 0 m) ,c0) (- (* ,(nth 4 m) ,c1))
                                (* ,(nth 8 m) ,c2) (- (* ,(nth 12 m) ,c3))))))))))
        (:inverse
         (%sra-mat-inverse (first arg-val-lists) (%matrix-dim (first arg-types)) cont))
        ((:sample :texture-lod)
         (let ((s (first (first arg-val-lists)))
               (uv (second arg-val-lists))
               (r0 (gensym "SR")) (r1 (gensym "SG")) (r2 (gensym "SB")) (r3 (gensym "SA")))
           `(multiple-value-bind (,r0 ,r1 ,r2 ,r3)
                (%sra-sample-4 ,s ,(first uv) ,(second uv))
              (declare (type single-float ,r0 ,r1 ,r2 ,r3))
              ,(funcall cont (list r0 r1 r2 r3)))))
        (:texel-fetch
         (let ((s (first (first arg-val-lists)))
               (iv (second arg-val-lists))
               (r0 (gensym "TR")) (r1 (gensym "TG")) (r2 (gensym "TB")) (r3 (gensym "TA")))
           `(multiple-value-bind (,r0 ,r1 ,r2 ,r3)
                (%sra-texel-fetch-4 ,s ,(first iv) ,(second iv))
              (declare (type single-float ,r0 ,r1 ,r2 ,r3))
              ,(funcall cont (list r0 r1 r2 r3)))))
        (:tex-size
         (let ((s (first (first arg-val-lists)))
               (w (gensym "TW")) (h (gensym "TH")))
           `(multiple-value-bind (,w ,h) (%sra-tex-size-2 ,s)
              (declare (type fixnum ,w ,h))
              ,(funcall cont (list w h)))))
        (otherwise
         (error "Unhandled SRA CPU shader builtin ~S" name))))))

;;; ---------------------------------------------------------------------------
;;; 5. CPS Scalarized IR Lowerer
;;; ---------------------------------------------------------------------------

(defun %sra-lower-list (irs var-map fn-map cont &optional acc)
  "Lower a list of IR expressions left-to-right, binding each to atomic scalar locals,
then invoke CONT with a list of their scalar value lists."
  (if (null irs)
      (funcall cont (nreverse acc))
      (let ((head (first irs))
            (tail (rest irs)))
        (%sra-lower head var-map fn-map
                    (lambda (vals)
                      (%sra-bind-vals vals (ir-node-type head) "A"
                                      (lambda (bound)
                                        (%sra-lower-list tail var-map fn-map cont
                                                         (cons bound acc)))))))))

(defun %sra-lower-stmt-seq (forms var-map fn-map final-cont)
  "Lower a sequence of IR forms; only the last form's values are passed to FINAL-CONT."
  (cond
    ((null forms)
     (funcall final-cont nil))
    ((null (cdr forms))
     (%sra-lower (car forms) var-map fn-map final-cont))
    (t
     (let ((first-form (car forms))
           (rest-forms (cdr forms)))
       (%sra-lower first-form var-map fn-map
                   (lambda (ignored)
                     (declare (ignore ignored))
                     (%sra-lower-stmt-seq rest-forms var-map fn-map final-cont)))))))

(defun %sra-lower-bindings (bindings var-map fn-map body-cont)
  "Lower a list of IR-LET bindings (VKEY GLSL-NAME TYPE INIT-IR [&optional PREC]) into nested typed LET*."
  (if (null bindings)
      (funcall body-cont var-map)
      (let* ((b (first bindings))
             (glsl-name (second b))
             (ty (third b))
             (init-ir (fourth b)))
        (%sra-lower init-ir var-map fn-map
                    (lambda (init-vals)
                      (let ((syms (%sra-fresh-syms glsl-name ty))
                            (next-vmap (make-hash-table :test #'equal)))
                        (maphash (lambda (k v) (setf (gethash k next-vmap) v)) var-map)
                        (setf (gethash glsl-name next-vmap) syms)
                        `(let ,(mapcar #'list syms init-vals)
                           ,@(%sra-decls syms ty)
                           (declare (ignorable ,@syms))
                           ,(%sra-lower-bindings (rest bindings) next-vmap fn-map body-cont))))))))

(defun %sra-lower (ir var-map fn-map cont)
  "Lower typed IR node into zero-allocation scalarized Common Lisp, passing its
list of scalar value expressions to CONT."
  (etypecase ir
    (ir-lit
     (funcall cont (list (ir-lit-value ir))))

    (ir-var
     (let ((syms (gethash (ir-var-glsl-name ir) var-map)))
       (unless syms
         (error "Internal SRA error: missing scalar binding for ~A" (ir-var-glsl-name ir)))
       (funcall cont syms)))

    (ir-unary
     (let ((op (ir-unary-op ir)))
       (%sra-lower (ir-unary-arg ir) var-map fn-map
                   (lambda (vals)
                     (ecase op
                       (:not (funcall cont (list `(not ,(first vals)))))
                       (:neg (funcall cont (mapcar (lambda (x) `(- ,x)) vals))))))))

    (ir-binary
     (let* ((op (ir-binary-op ir))
            (l-ir (ir-binary-left ir))
            (r-ir (ir-binary-right ir))
            (lt (ir-node-type l-ir))
            (rt (ir-node-type r-ir))
            (res-ty (ir-node-type ir)))
       (cond
         ;; Short-circuit boolean AND / OR
         ((eq op :and)
          (%sra-lower l-ir var-map fn-map
                      (lambda (lv)
                        (let ((res (gensym "AND")))
                          `(let ((,res ,(first lv)))
                             (when ,res
                               ,(%sra-lower r-ir var-map fn-map
                                            (lambda (rv) `(setf ,res ,(first rv)))))
                             ,(funcall cont (list res)))))))
         ((eq op :or)
          (%sra-lower l-ir var-map fn-map
                      (lambda (lv)
                        (let ((res (gensym "OR")))
                          `(let ((,res ,(first lv)))
                             (unless ,res
                               ,(%sra-lower r-ir var-map fn-map
                                            (lambda (rv) `(setf ,res ,(first rv)))))
                             ,(funcall cont (list res)))))))
         (t
          (%sra-lower l-ir var-map fn-map
                      (lambda (lv)
                        (%sra-bind-vals lv lt "L"
                                        (lambda (lb)
                                          (%sra-lower r-ir var-map fn-map
                                                      (lambda (rv)
                                                        (%sra-bind-vals rv rt "R"
                                                                        (lambda (rb)
                                                                          (let ((n (%sra-arity res-ty)))
                                                                            (case op
                                                                              (:eq
                                                                               (if (eq lt :bool)
                                                                                   (funcall cont (list `(eq ,(first lb) ,(first rb))))
                                                                                   (funcall cont
                                                                                            (list (if (null (cdr lb))
                                                                                                      `(= ,(first lb) ,(first rb))
                                                                                                      `(and ,@(mapcar (lambda (x y) `(= ,x ,y)) lb rb)))))))
                                                                              (:neq
                                                                               (if (eq lt :bool)
                                                                                   (funcall cont (list `(not (eq ,(first lb) ,(first rb)))))
                                                                                   (funcall cont
                                                                                            (list (if (null (cdr lb))
                                                                                                      `(/= ,(first lb) ,(first rb))
                                                                                                      `(or ,@(mapcar (lambda (x y) `(/= ,x ,y)) lb rb)))))))
                                                                              (:lt  (funcall cont (list `(< ,(first lb) ,(first rb)))))
                                                                              (:lte (funcall cont (list `(<= ,(first lb) ,(first rb)))))
                                                                              (:gt  (funcall cont (list `(> ,(first lb) ,(first rb)))))
                                                                              (:gte (funcall cont (list `(>= ,(first lb) ,(first rb)))))
                                                                              (:add
                                                                               (let ((a (%sra-broadcast lb n))
                                                                                     (b (%sra-broadcast rb n))
                                                                                     (fn (if (%uint-gen-type-p res-ty) '%su-add '+)))
                                                                                 (funcall cont (mapcar (lambda (x y) `(,fn ,x ,y)) a b))))
                                                                              (:sub
                                                                               (let ((a (%sra-broadcast lb n))
                                                                                     (b (%sra-broadcast rb n))
                                                                                     (fn (if (%uint-gen-type-p res-ty) '%su-sub '-)))
                                                                                 (funcall cont (mapcar (lambda (x y) `(,fn ,x ,y)) a b))))
                                                                              (:div
                                                                               (let ((a (%sra-broadcast lb n))
                                                                                     (b (%sra-broadcast rb n))
                                                                                     (fn (cond ((%uint-gen-type-p res-ty) '%su-div)
                                                                                               ((%int-gen-type-p res-ty) '%si-div)
                                                                                               (t '%sf-div))))
                                                                                 (funcall cont (mapcar (lambda (x y) `(,fn ,x ,y)) a b))))
                                                                              (:mul
                                                                               (cond
                                                                                 ((and (%matrix-type-p lt) (%vector-type-p rt))
                                                                                  (funcall cont (%sra-mat-vec-mul lb rb (%matrix-dim lt))))
                                                                                 ((and (%vector-type-p lt) (%matrix-type-p rt))
                                                                                  (funcall cont (%sra-vec-mat-mul lb rb (%matrix-dim rt))))
                                                                                 ((and (%matrix-type-p lt) (%matrix-type-p rt))
                                                                                  (funcall cont (%sra-mat-mat-mul lb rb (%matrix-dim lt))))
                                                                                 (t
                                                                                  (let ((a (%sra-broadcast lb n))
                                                                                        (b (%sra-broadcast rb n))
                                                                                        (fn (if (%uint-gen-type-p res-ty) '%su-mul '*)))
                                                                                    (funcall cont (mapcar (lambda (x y) `(,fn ,x ,y)) a b))))))))))))))))))))

    (ir-ctor
     (let* ((target-ty (ir-ctor-target-type ir))
            (dst-base (%type-scalar-base target-ty))
            (arg-irs (ir-ctor-args ir))
            (arg-types (mapcar #'ir-node-type arg-irs)))
       (%sra-lower-list arg-irs var-map fn-map
                        (lambda (arg-val-lists)
                          (cond
                            ;; Scalar conversion
                            ((%scalar-type-p target-ty)
                             (funcall cont (list (%sra-coerce-scalar (first (first arg-val-lists))
                                                                     (%type-scalar-base (first arg-types))
                                                                     dst-base))))
                            ;; Vector constructor
                            ((%vector-type-p target-ty)
                             (let ((need (%type-arity target-ty)))
                               (if (and (= (length arg-val-lists) 1)
                                        (%scalar-type-p (first arg-types)))
                                   (let ((s (%sra-coerce-scalar (first (first arg-val-lists))
                                                                (%type-scalar-base (first arg-types))
                                                                dst-base)))
                                     (funcall cont (make-list need :initial-element s)))
                                   (let ((flat nil))
                                     (loop for vs in arg-val-lists
                                           for at in arg-types do
                                             (let ((sb (%type-scalar-base at)))
                                               (dolist (v vs)
                                                 (push (%sra-coerce-scalar v sb dst-base) flat))))
                                     (funcall cont (subseq (nreverse flat) 0 need))))))
                            ;; Matrix constructor
                            ((%matrix-type-p target-ty)
                             (let ((dim (%matrix-dim target-ty)))
                               (cond
                                 ;; Diagonal scalar constructor
                                 ((and (= (length arg-val-lists) 1)
                                       (%scalar-type-p (first arg-types)))
                                  (let ((s (%sra-coerce-scalar (first (first arg-val-lists))
                                                               (%type-scalar-base (first arg-types))
                                                               :float)))
                                    (funcall cont
                                             (loop for c below dim append
                                               (loop for r below dim
                                                     collect (if (= c r) s 0.0f0))))))
                                 ;; Matrix resize constructor
                                 ((and (= (length arg-val-lists) 1)
                                       (%matrix-type-p (first arg-types)))
                                  (let* ((src (first arg-val-lists))
                                         (sdim (%matrix-dim (first arg-types))))
                                    (funcall cont
                                             (loop for c below dim append
                                               (loop for r below dim
                                                     collect (if (and (< c sdim) (< r sdim))
                                                                 (nth (+ (* c sdim) r) src)
                                                                 (if (= c r) 1.0f0 0.0f0)))))))
                                 (t
                                  (let ((flat nil))
                                    (loop for vs in arg-val-lists
                                          for at in arg-types do
                                            (let ((sb (%type-scalar-base at)))
                                              (dolist (v vs)
                                                (push (%sra-coerce-scalar v sb :float) flat))))
                                    (funcall cont (subseq (nreverse flat) 0 (* dim dim))))))))
                            (t (error "Unknown SRA constructor type ~S" target-ty)))))))

    (ir-swizzle
     (let ((expr (ir-swizzle-expr ir))
           (idxs (ir-swizzle-indices ir)))
       (%sra-lower expr var-map fn-map
                   (lambda (vals)
                     (%sra-bind-vals vals (ir-node-type expr) "SW"
                                     (lambda (bound)
                                       (funcall cont (mapcar (lambda (i) (nth i bound)) idxs))))))))

    (ir-call
     (let* ((arg-irs (ir-call-args ir))
            (arg-types (mapcar #'ir-node-type arg-irs))
            (res-ty (ir-node-type ir)))
       (%sra-lower-list arg-irs var-map fn-map
                        (lambda (arg-val-lists)
                          (if (eq (ir-call-kind ir) :user-fn)
                              (let* ((fn-sym (gethash (ir-call-name ir) fn-map))
                                     (flat-args (apply #'append arg-val-lists))
                                     (call-form `(,fn-sym ,@flat-args)))
                                (cond
                                  ((eq res-ty :void)
                                   `(progn ,call-form ,(funcall cont nil)))
                                  (t
                                   (let ((rsyms (%sra-fresh-syms "RET" res-ty)))
                                     `(multiple-value-bind ,rsyms ,call-form
                                        ,@(%sra-decls rsyms res-ty)
                                        ,(funcall cont rsyms))))))
                              (%sra-builtin-call (ir-call-name ir) res-ty arg-val-lists arg-types cont))))))

    (ir-let
     (%sra-lower-bindings (ir-let-bindings ir) var-map fn-map
                          (lambda (inner-vmap)
                            (%sra-lower-stmt-seq (ir-let-body ir) inner-vmap fn-map cont))))

    (ir-progn
     (%sra-lower-stmt-seq (ir-progn-forms ir) var-map fn-map cont))

    (ir-set
     (let ((target (ir-set-target ir))
           (val-ir (ir-set-value ir)))
       (%sra-lower val-ir var-map fn-map
                   (lambda (vals)
                     (let ((target-syms
                             (etypecase target
                               (ir-var (gethash (ir-var-glsl-name target) var-map))
                               (ir-swizzle
                                (let ((base-syms (gethash (ir-var-glsl-name (ir-swizzle-expr target)) var-map)))
                                  (mapcar (lambda (i) (nth i base-syms)) (ir-swizzle-indices target)))))))
                       ;; Use PSETF when setting multiple components so self-swizzles like (setf (.xy v) (.yx v)) work.
                       (let ((assign (if (null (cdr target-syms))
                                         `(setf ,(first target-syms) ,(first vals))
                                         `(psetf ,@(loop for s in target-syms
                                                         for v in vals
                                                         collect s collect v)))))
                         `(progn ,assign ,(funcall cont target-syms))))))))

    (ir-if
     (let ((ty (ir-node-type ir))
           (then-ir (ir-if-then-branch ir))
           (else-ir (ir-if-else-branch ir)))
       (%sra-lower (ir-if-test ir) var-map fn-map
                   (lambda (test-vals)
                     (let ((test (first test-vals)))
                       (if (eq ty :void)
                           `(progn
                              ,(if else-ir
                                   `(if ,test
                                        ,(%sra-lower then-ir var-map fn-map (lambda (_) (declare (ignore _)) nil))
                                        ,(%sra-lower else-ir var-map fn-map (lambda (_) (declare (ignore _)) nil)))
                                   `(when ,test
                                      ,(%sra-lower then-ir var-map fn-map (lambda (_) (declare (ignore _)) nil))))
                              ,(funcall cont nil))
                           (let ((rsyms (%sra-fresh-syms "IFR" ty))
                                 (zero (%sra-zero-lit ty)))
                             `(let ,(mapcar (lambda (s) (list s zero)) rsyms)
                                ,@(%sra-decls rsyms ty)
                                (if ,test
                                    ,(%sra-lower then-ir var-map fn-map
                                                 (lambda (tv)
                                                   (if (null (cdr rsyms))
                                                       `(setf ,(first rsyms) ,(first tv))
                                                       `(setf ,@(loop for s in rsyms for v in tv collect s collect v)))))
                                    ,(%sra-lower else-ir var-map fn-map
                                                 (lambda (ev)
                                                   (if (null (cdr rsyms))
                                                       `(setf ,(first rsyms) ,(first ev))
                                                       `(setf ,@(loop for s in rsyms for v in ev collect s collect v))))))
                                ,(funcall cont rsyms)))))))))

    (ir-for
     (let* ((sym (gensym (string-upcase (ir-for-var-glsl ir))))
            (brk (gensym "FOR-BRK"))
            (cnt (gensym "FOR-CNT"))
            (s (ir-for-start ir))
            (e (ir-for-end ir))
            (st (ir-for-step ir))
            (inner-vmap (make-hash-table :test #'equal)))
       (maphash (lambda (k v) (setf (gethash k inner-vmap) v)) var-map)
       (setf (gethash (ir-for-var-glsl ir) inner-vmap) (list sym))
       (let ((*cl-loop-break-stack* (cons brk *cl-loop-break-stack*))
             (*cl-loop-continue-stack* (cons cnt *cl-loop-continue-stack*)))
         (let ((body-code (%sra-lower-stmt-seq (ir-for-body ir) inner-vmap fn-map
                                               (lambda (_) (declare (ignore _)) nil))))
           `(progn
              (block ,brk
                ,(if (plusp st)
                     `(loop for ,sym fixnum from ,s below ,e by ,st
                            do (block ,cnt ,body-code))
                     `(loop for ,sym fixnum downfrom ,s above ,e by ,(- st)
                            do (block ,cnt ,body-code))))
              ,(funcall cont nil))))))

    (ir-while
     (let* ((brk (gensym "WHILE-BRK"))
            (cnt (gensym "WHILE-CNT"))
            (guard (gensym "WHILE-GUARD")))
       (let ((*cl-loop-break-stack* (cons brk *cl-loop-break-stack*))
             (*cl-loop-continue-stack* (cons cnt *cl-loop-continue-stack*)))
         (let ((test-and-body
                 (%sra-lower (ir-while-test ir) var-map fn-map
                             (lambda (tv)
                               `(if ,(first tv)
                                    (block ,cnt
                                      ,(%sra-lower-stmt-seq (ir-while-body ir) var-map fn-map
                                                            (lambda (_) (declare (ignore _)) nil)))
                                    (return-from ,brk nil))))))
           `(progn
              (block ,brk
                (loop for ,guard fixnum below 10000
                      do ,test-and-body))
              ,(funcall cont nil))))))

    (ir-break
     `(return-from ,(first *cl-loop-break-stack*) nil))

    (ir-continue
     `(return-from ,(first *cl-loop-continue-stack*) nil))

    (ir-discard
     '(return-from %glisp-shader-frag (values 0.0f0 0.0f0 0.0f0 0.0f0)))))

;;; ---------------------------------------------------------------------------
;;; 6. Helper Functions, Uniform Frame Setup & Pixel/Scanline Compilers
;;; ---------------------------------------------------------------------------

(defun %sra-collect-called-user-fns (ir &optional (tbl (make-hash-table :test #'eq)))
  (labels ((walk (node)
             (when node
               (etypecase node
                 ((or ir-lit ir-var ir-break ir-continue ir-discard) nil)
                 (ir-unary (walk (ir-unary-arg node)))
                 (ir-binary (walk (ir-binary-left node)) (walk (ir-binary-right node)))
                 (ir-ctor (mapc #'walk (ir-ctor-args node)))
                 (ir-swizzle (walk (ir-swizzle-expr node)))
                 (ir-call
                  (when (eq (ir-call-kind node) :user-fn)
                    (setf (gethash (ir-call-name node) tbl) t))
                  (mapc #'walk (ir-call-args node)))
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

(defun %sra-build-uniform-unpack-bindings (uniform-specs ualist-sym ref-vars base-vmap)
  "Generate zero-allocation scalar uniform unpack bindings for all referenced uniforms."
  (let ((bindings nil)
        (decls nil))
    ;; u_mouse (only unpacked if referenced)
    (when (gethash "u_mouse" ref-vars)
      (let ((cell (gensym "UMOUSE-CELL"))
            (msyms (%sra-fresh-syms "U-MOUSE" :vec4)))
        (setf (gethash "u_mouse" base-vmap) msyms)
        (push `(,cell (%sra-lookup-uniform-cell ,ualist-sym :u-mouse "u_mouse")) bindings)
        (loop for s in msyms for idx from 0 do
          (push `(,s (%sra-extract-float ,cell ,idx 0.0f0)) bindings)
          (push `(type single-float ,s) decls))))
    ;; Declared user uniforms (only unpacked if referenced)
    (dolist (u uniform-specs)
      (let ((glsl (shader-uniform-glsl-name u)))
        (when (gethash glsl ref-vars)
          (let* ((ty (shader-uniform-type u))
                 (def (shader-uniform-default u))
                 (cell (gensym (format nil "UCELL-~A-" (string-upcase glsl))))
                 (usyms (%sra-fresh-syms glsl ty))
                 (base (%type-scalar-base ty)))
            (setf (gethash glsl base-vmap) usyms)
            (push `(,cell (%sra-lookup-uniform-cell ,ualist-sym
                                                    ,(shader-uniform-name u)
                                                    ,glsl))
                  bindings)
            (cond
              ((eq ty :sampler2d)
               (push `(,(first usyms) (if ,cell (cdr ,cell) nil)) bindings))
              ((eq base :float)
               (loop for s in usyms for idx from 0 do
                 (let ((df (cond ((numberp def) (float def 1.0f0))
                                 ((and (arrayp def) (< idx (length def))) (float (aref def idx) 1.0f0))
                                 (t 0.0f0))))
                   (push `(,s (%sra-extract-float ,cell ,idx ,df)) bindings)
                   (push `(type single-float ,s) decls))))
              ((eq base :int)
               (loop for s in usyms for idx from 0 do
                 (let ((di (cond ((integerp def) def)
                                 ((and (arrayp def) (< idx (length def))) (truncate (aref def idx)))
                                 (t 0))))
                   (push `(,s (%sra-extract-int ,cell ,idx ,di)) bindings)
                   (push `(type fixnum ,s) decls))))
              ((eq base :uint)
               (loop for s in usyms for idx from 0 do
                 (let ((du (cond ((integerp def) (logand #xFFFFFFFF def))
                                 ((and (arrayp def) (< idx (length def))) (logand #xFFFFFFFF (truncate (aref def idx))))
                                 (t 0))))
                   (push `(,s (%sra-extract-uint ,cell ,idx ,du)) bindings)
                   (push `(type (unsigned-byte 32) ,s) decls))))
              ((eq base :bool)
               (loop for s in usyms for idx from 0 do
                 (let ((db (cond ((arrayp def) (and (< idx (length def)) (not (null (aref def idx)))))
                                 (t (not (null def))))))
                   (push `(,s (%sra-extract-bool ,cell ,idx ,db)) bindings)))))))))
    (values (nreverse bindings) (nreverse decls))))

(defun %sra-build-labels (ctx base-vmap called-fns)
  "Build scalarized LABELS definitions for any user helper functions still called after inlining."
  ;; Transitively include helpers called by remaining helpers
  (let ((fn-table (compile-ctx-compiled-fns ctx))
        (changed t))
    (loop while changed do
      (setf changed nil)
      (maphash (lambda (k v)
                 (declare (ignore v))
                 (let ((fn-ir (gethash k fn-table)))
                   (when fn-ir
                     (maphash (lambda (ck cv)
                                (declare (ignore cv))
                                (unless (gethash ck called-fns)
                                  (setf (gethash ck called-fns) t
                                        changed t)))
                              (%sra-collect-called-user-fns (ir-fn-compiled-body-ir fn-ir))))))
               called-fns)))
  (let ((fn-map (make-hash-table :test #'eq))
        (label-defs nil)
        (needed-fns nil))
    (dolist (fn-ir (reverse (compile-ctx-fn-order ctx)))
      (when (gethash (ir-fn-compiled-name fn-ir) called-fns)
        (push fn-ir needed-fns)
        (setf (gethash (ir-fn-compiled-name fn-ir) fn-map)
              (gensym (string-upcase (ir-fn-compiled-glsl-name fn-ir))))))
    (setf needed-fns (nreverse needed-fns))
    (dolist (fn-ir needed-fns)
      (let ((f-vmap (make-hash-table :test #'equal))
            (param-syms nil)
            (param-decls nil)
            (ret-ty (ir-fn-compiled-return-type fn-ir)))
        (maphash (lambda (k v) (setf (gethash k f-vmap) v)) base-vmap)
        (dolist (p (ir-fn-compiled-params fn-ir))
          (destructuring-bind (pkey pglsl pty) p
            (declare (ignore pkey))
            (let ((psyms (%sra-fresh-syms pglsl pty))
                  (cl-ty (%sra-cl-type pty)))
              (setf (gethash pglsl f-vmap) psyms)
              (dolist (s psyms)
                (push s param-syms)
                (unless (eq cl-ty 't)
                  (push `(type ,cl-ty ,s) param-decls))))))
        (let ((body-code
                (%sra-lower (ir-fn-compiled-body-ir fn-ir) f-vmap fn-map
                            (lambda (vals)
                              (if (eq ret-ty :void)
                                  nil
                                  `(values ,@vals))))))
          (push `(,(gethash (ir-fn-compiled-name fn-ir) fn-map) ,(nreverse param-syms)
                  ,@(when param-decls `((declare ,@(nreverse param-decls))))
                  ,body-code)
                label-defs))))
    (values fn-map (nreverse label-defs) needed-fns)))

(defun %sra-pack-pixel-u32 (r-sym g-sym b-sym a-sym premul-p)
  "Compute packed little-endian 32-bit pixel value from clamped single-floats R,G,B,A."
  (let ((b0 (gensym "B0")) (b1 (gensym "B1")) (b2 (gensym "B2")) (b3 (gensym "B3")))
    (if premul-p
        `(let ((,b0 (the (unsigned-byte 8) (truncate (+ (* ,b-sym ,a-sym 255.0f0) 0.5f0))))
               (,b1 (the (unsigned-byte 8) (truncate (+ (* ,g-sym ,a-sym 255.0f0) 0.5f0))))
               (,b2 (the (unsigned-byte 8) (truncate (+ (* ,r-sym ,a-sym 255.0f0) 0.5f0))))
               (,b3 (the (unsigned-byte 8) (truncate (+ (* ,a-sym 255.0f0) 0.5f0)))))
           (declare (type (unsigned-byte 8) ,b0 ,b1 ,b2 ,b3))
           (the (unsigned-byte 32)
                (logior ,b0 (ash ,b1 8) (ash ,b2 16) (ash ,b3 24))))
        `(let ((,b0 (the (unsigned-byte 8) (truncate (+ (* ,r-sym 255.0f0) 0.5f0))))
               (,b1 (the (unsigned-byte 8) (truncate (+ (* ,g-sym 255.0f0) 0.5f0))))
               (,b2 (the (unsigned-byte 8) (truncate (+ (* ,b-sym 255.0f0) 0.5f0))))
               (,b3 (the (unsigned-byte 8) (truncate (+ (* ,a-sym 255.0f0) 0.5f0)))))
           (declare (type (unsigned-byte 8) ,b0 ,b1 ,b2 ,b3))
           (the (unsigned-byte 32)
                (logior ,b0 (ash ,b1 8) (ash ,b2 16) (ash ,b3 24)))))))

(defun %sra-write-pixel-u32 (sap-sym off-sym pix-sym)
  #+little-endian
  `(setf (sb-sys:sap-ref-32 ,sap-sym ,off-sym) ,pix-sym)
  #-little-endian
  `(setf (sb-sys:sap-ref-8 ,sap-sym ,off-sym) (ldb (byte 8 0) ,pix-sym)
         (sb-sys:sap-ref-8 ,sap-sym (the fixnum (+ ,off-sym 1))) (ldb (byte 8 8) ,pix-sym)
         (sb-sys:sap-ref-8 ,sap-sym (the fixnum (+ ,off-sym 2))) (ldb (byte 8 16) ,pix-sym)
         (sb-sys:sap-ref-8 ,sap-sym (the fixnum (+ ,off-sym 3))) (ldb (byte 8 24) ,pix-sym)))

(defun %compile-shader-cpu-backends (root-ir ctx uniform-specs)
  "Compile typed shader IR into (VALUES PIXEL-FN SAP-FN) using SRA unboxed scalarization,
helper inlining, and uniform-invariant hoisting."
  (multiple-value-bind (hoisted-bindings pixel-ir)
      (%prepare-cpu-ir root-ir ctx uniform-specs)
    (let* ((ref-vars (make-hash-table :test #'equal))
           (called-fns (%sra-collect-called-user-fns pixel-ir))
           (mutated (%collect-mutated-vars pixel-ir)))
      ;; Collect all referenced variables across hoisted bindings, pixel IR, and remaining helpers
      (%collect-referenced-vars pixel-ir ref-vars)
      (dolist (hb hoisted-bindings)
        (%collect-referenced-vars (fourth hb) ref-vars)
        (%sra-collect-called-user-fns (fourth hb) called-fns))
      ;; Also inspect remaining helpers' referenced uniforms
      (let ((fn-table (compile-ctx-compiled-fns ctx))
            (changed t))
        (loop while changed do
          (setf changed nil)
          (maphash (lambda (k v)
                     (declare (ignore v))
                     (let ((fn-ir (gethash k fn-table)))
                       (when fn-ir
                         (%collect-referenced-vars (ir-fn-compiled-body-ir fn-ir) ref-vars)
                         (maphash (lambda (ck cv)
                                    (declare (ignore cv))
                                    (unless (gethash ck called-fns)
                                      (setf (gethash ck called-fns) t
                                            changed t)))
                                  (%sra-collect-called-user-fns (ir-fn-compiled-body-ir fn-ir))))))
                   called-fns)))

      (let* ((u-res-0 (gensym "URES-X"))
             (u-res-1 (gensym "URES-Y"))
             (inv-w (gensym "INV-W"))
             (inv-h (gensym "INV-H"))
             (u-time-sym (gensym "UTIME"))
             (u-scale-sym (gensym "USCALE"))
             (ualist-sym (gensym "UNIFORMS"))
             (base-vmap (make-hash-table :test #'equal)))
        (setf (gethash "u_resolution" base-vmap) (list u-res-0 u-res-1)
              (gethash "u_time" base-vmap) (list u-time-sym)
              (gethash "u_scale" base-vmap) (list u-scale-sym))
        (multiple-value-bind (unif-bindings unif-decls)
            (%sra-build-uniform-unpack-bindings uniform-specs ualist-sym ref-vars base-vmap)
          (multiple-value-bind (fn-map label-defs needed-fns)
              (%sra-build-labels ctx base-vmap called-fns)
            (let ((helpers-have-discard
                    (some (lambda (fn-ir) (%ir-contains-control-or-sampler-p (ir-fn-compiled-body-ir fn-ir)))
                          needed-fns))
                  (uv-mutated (gethash "uv" mutated))
                  (fc-mutated (gethash "frag_coord" mutated))
                  (mrt-outputs (compile-ctx-outputs ctx)))
              (labels
                  ((emit-pixel-eval (xf-sym yf-sym uvx-sym uvy-sym frame-vmap result-cont)
                     (let ((pvmap (make-hash-table :test #'equal)))
                       (maphash (lambda (k v) (setf (gethash k pvmap) v)) frame-vmap)
                       (let* ((uv0 (if uv-mutated (gensym "UV-X") uvx-sym))
                              (uv1 (if uv-mutated (gensym "UV-Y") uvy-sym))
                              (fc0 (if fc-mutated (gensym "FC-X") xf-sym))
                              (fc1 (if fc-mutated (gensym "FC-Y") yf-sym))
                              (out-bindings nil)
                              (first-out-syms nil))
                         (setf (gethash "uv" pvmap) (list uv0 uv1)
                               (gethash "frag_coord" pvmap) (list fc0 fc1))
                         (dolist (o mrt-outputs)
                           (let* ((oglsl (second o))
                                  (osyms (%sra-fresh-syms oglsl :vec4)))
                             (unless first-out-syms (setf first-out-syms osyms))
                             (setf (gethash oglsl pvmap) osyms)
                             (dolist (s osyms)
                               (push `(,s 0.0f0) out-bindings))))
                         (setf out-bindings (nreverse out-bindings))
                         (let* ((body-form
                                  (if mrt-outputs
                                      (%sra-lower pixel-ir pvmap fn-map
                                                  (lambda (ignored)
                                                    (declare (ignore ignored))
                                                    (destructuring-bind (r g b a) first-out-syms
                                                      `(values (%sf-clamp ,r 0.0f0 1.0f0)
                                                               (%sf-clamp ,g 0.0f0 1.0f0)
                                                               (%sf-clamp ,b 0.0f0 1.0f0)
                                                               (%sf-clamp ,a 0.0f0 1.0f0)))))
                                      (%sra-lower pixel-ir pvmap fn-map
                                                  (lambda (vals)
                                                    (destructuring-bind (r g b a) vals
                                                      `(values (%sf-clamp ,r 0.0f0 1.0f0)
                                                               (%sf-clamp ,g 0.0f0 1.0f0)
                                                               (%sf-clamp ,b 0.0f0 1.0f0)
                                                               (%sf-clamp ,a 0.0f0 1.0f0)))))))
                                (mut-bindings
                                  (append (when uv-mutated `((,uv0 ,uvx-sym) (,uv1 ,uvy-sym)))
                                          (when fc-mutated `((,fc0 ,xf-sym) (,fc1 ,yf-sym)))
                                          out-bindings))
                                (wrapped
                                  (if mut-bindings
                                      `(let ,mut-bindings
                                         (declare (type single-float ,@(mapcar #'first mut-bindings)))
                                         ,body-form)
                                      body-form))
                                (with-helpers
                                  (if (and label-defs helpers-have-discard)
                                      `(labels ,label-defs ,wrapped)
                                      wrapped)))
                           (funcall result-cont `(block %glisp-shader-frag ,with-helpers))))))

                   (wrap-frame-header (body-fn)
                     (let ((inner
                             (%sra-lower-bindings
                              hoisted-bindings base-vmap fn-map
                              (lambda (frame-vmap)
                                (funcall body-fn frame-vmap)))))
                       (if (and label-defs (not helpers-have-discard))
                           `(labels ,label-defs ,inner)
                           inner))))

                ;; 1. Single-pixel evaluator (shader-cpu-fn)
                (let* ((x-sym (gensym "X")) (y-sym (gensym "Y"))
                       (w-sym (gensym "W")) (h-sym (gensym "H"))
                       (t-sym (gensym "TIME")) (s-sym (gensym "SCALE"))
                       (xf (gensym "XF")) (yf (gensym "YF"))
                       (uvx (gensym "UVX")) (uvy (gensym "UVY"))
                       (pixel-lambda
                         `(lambda (,x-sym ,y-sym ,w-sym ,h-sym ,t-sym ,s-sym ,ualist-sym)
                            (declare (optimize (speed 3) (safety 0)))
                            (let* ((,u-res-0 (max 1.0f0 (%f ,w-sym)))
                                   (,u-res-1 (max 1.0f0 (%f ,h-sym)))
                                   (,inv-w (/ 1.0f0 ,u-res-0))
                                   (,inv-h (/ 1.0f0 ,u-res-1))
                                   (,xf (%f ,x-sym))
                                   (,yf (%f ,y-sym))
                                   (,uvx (* ,xf ,inv-w))
                                   (,uvy (* ,yf ,inv-h))
                                   (,u-time-sym (%f ,t-sym))
                                   (,u-scale-sym (max 0.25f0 (%f ,s-sym)))
                                   ,@unif-bindings)
                              (declare (type single-float ,u-res-0 ,u-res-1 ,inv-w ,inv-h
                                             ,xf ,yf ,uvx ,uvy ,u-time-sym ,u-scale-sym)
                                       ,@unif-decls
                                       (ignorable ,u-res-0 ,u-res-1 ,inv-w ,inv-h
                                                  ,xf ,yf ,uvx ,uvy ,u-time-sym ,u-scale-sym
                                                  ,@(mapcar #'first unif-bindings)))
                              ,(wrap-frame-header
                                (lambda (frame-vmap)
                                  (emit-pixel-eval xf yf uvx uvy frame-vmap #'identity))))))

                       ;; 2. Stripe-aware whole-buffer scanline renderer (shader-cpu-sap-fn)
                       (sap-sym (gensym "SAP"))
                       (pw-sym (gensym "PW")) (ph-sym (gensym "PH"))
                       (y0-sym (gensym "Y0")) (y1-sym (gensym "Y1"))
                       (st-sym (gensym "STRIDE")) (bo-sym (gensym "BYTE-OFF"))
                       (ds-sym (gensym "DS")) (pm-sym (gensym "PREMUL"))
                       (py-sym (gensym "PY")) (px-sym (gensym "PX"))
                       (by-sym (gensym "BY")) (bx-sym (gensym "BX"))
                       (y-end (gensym "Y-END")) (x-end (gensym "X-END"))
                       (row-off (gensym "ROW-OFF")) (off-sym (gensym "OFF"))
                       (half-ds (gensym "HALF-DS"))
                       (rr (gensym "R")) (gg (gensym "G")) (bb (gensym "B")) (aa (gensym "A"))
                       (pix (gensym "PIX"))
                       (eval-px-fn (gensym "EVAL-PX"))
                       (sap-lambda
                         `(lambda (,sap-sym ,pw-sym ,ph-sym ,y0-sym ,y1-sym ,st-sym ,bo-sym ,ds-sym ,pm-sym
                                   ,t-sym ,s-sym ,ualist-sym)
                            (declare (type sb-sys:system-area-pointer ,sap-sym)
                                     (type fixnum ,pw-sym ,ph-sym ,y0-sym ,y1-sym ,st-sym ,bo-sym ,ds-sym)
                                     (type single-float ,t-sym ,s-sym)
                                     (optimize (speed 3) (safety 0)))
                            (let* ((,u-res-0 (float (max 1 ,pw-sym) 1.0f0))
                                   (,u-res-1 (float (max 1 ,ph-sym) 1.0f0))
                                   (,inv-w (/ 1.0f0 ,u-res-0))
                                   (,inv-h (/ 1.0f0 ,u-res-1))
                                   (,u-time-sym ,t-sym)
                                   (,u-scale-sym ,s-sym)
                                   (,half-ds (* 0.5f0 (float ,ds-sym 1.0f0)))
                                   ,@unif-bindings)
                              (declare (type single-float ,u-res-0 ,u-res-1 ,inv-w ,inv-h
                                             ,u-time-sym ,u-scale-sym ,half-ds)
                                       ,@unif-decls
                                       (ignorable ,u-res-0 ,u-res-1 ,inv-w ,inv-h
                                                  ,u-time-sym ,u-scale-sym ,half-ds
                                                  ,@(mapcar #'first unif-bindings)))
                              ,(wrap-frame-header
                                (lambda (frame-vmap)
                                  (flet ((make-scanline-loop (premul-const)
                                           `(if (= ,ds-sym 1)
                                                (loop for ,py-sym fixnum from ,y0-sym below ,y1-sym do
                                                  (let* ((,row-off (the fixnum (+ ,bo-sym (the fixnum (* ,py-sym ,st-sym)))))
                                                         (,yf (+ (float ,py-sym 1.0f0) 0.5f0))
                                                         (,uvy (* ,yf ,inv-h)))
                                                    (declare (type fixnum ,row-off)
                                                             (type single-float ,yf ,uvy))
                                                    (loop for ,px-sym fixnum from 0 below ,pw-sym do
                                                      (let* ((,xf (+ (float ,px-sym 1.0f0) 0.5f0))
                                                             (,uvx (* ,xf ,inv-w))
                                                             (,off-sym (the fixnum (+ ,row-off (the fixnum (ash ,px-sym 2))))))
                                                        (declare (type single-float ,xf ,uvx)
                                                                 (type fixnum ,off-sym))
                                                        (multiple-value-bind (,rr ,gg ,bb ,aa)
                                                            (,eval-px-fn ,xf ,yf ,uvx ,uvy)
                                                          (declare (type single-float ,rr ,gg ,bb ,aa))
                                                          (let ((,pix ,(%sra-pack-pixel-u32 rr gg bb aa premul-const)))
                                                            (declare (type (unsigned-byte 32) ,pix))
                                                            ,(%sra-write-pixel-u32 sap-sym off-sym pix)))))))
                                                (loop for ,by-sym fixnum from ,y0-sym below ,y1-sym by ,ds-sym do
                                                  (let* ((,yf (+ (float ,by-sym 1.0f0) ,half-ds))
                                                         (,uvy (* ,yf ,inv-h))
                                                         (,y-end (min ,y1-sym (the fixnum (+ ,by-sym ,ds-sym)))))
                                                    (declare (type fixnum ,y-end)
                                                             (type single-float ,yf ,uvy))
                                                    (loop for ,bx-sym fixnum from 0 below ,pw-sym by ,ds-sym do
                                                      (let* ((,xf (+ (float ,bx-sym 1.0f0) ,half-ds))
                                                             (,uvx (* ,xf ,inv-w))
                                                             (,x-end (min ,pw-sym (the fixnum (+ ,bx-sym ,ds-sym)))))
                                                        (declare (type fixnum ,x-end)
                                                                 (type single-float ,xf ,uvx))
                                                        (multiple-value-bind (,rr ,gg ,bb ,aa)
                                                            (,eval-px-fn ,xf ,yf ,uvx ,uvy)
                                                          (declare (type single-float ,rr ,gg ,bb ,aa))
                                                          (let ((,pix ,(%sra-pack-pixel-u32 rr gg bb aa premul-const)))
                                                            (declare (type (unsigned-byte 32) ,pix))
                                                            (loop for ,py-sym fixnum from ,by-sym below ,y-end do
                                                              (let ((,row-off (the fixnum (+ ,bo-sym (the fixnum (* ,py-sym ,st-sym))))))
                                                                (declare (type fixnum ,row-off))
                                                                (loop for ,px-sym fixnum from ,bx-sym below ,x-end do
                                                                  (let ((,off-sym (the fixnum (+ ,row-off (the fixnum (ash ,px-sym 2))))))
                                                                    (declare (type fixnum ,off-sym))
                                                                    ,(%sra-write-pixel-u32 sap-sym off-sym pix))))))))))))))
                                    `(flet ((,eval-px-fn (,xf ,yf ,uvx ,uvy)
                                              (declare (type single-float ,xf ,yf ,uvx ,uvy)
                                                       (ignorable ,xf ,yf ,uvx ,uvy))
                                              ,(emit-pixel-eval xf yf uvx uvy frame-vmap #'identity)))
                                       (if ,pm-sym
                                           ,(make-scanline-loop t)
                                           ,(make-scanline-loop nil))))))
                              ,sap-sym))))
                  (let ((simd-sap-fn
                          (when *cpu-simd-compiler-hook*
                            (funcall (the function *cpu-simd-compiler-hook*)
                                     hoisted-bindings pixel-ir ctx uniform-specs
                                     ref-vars called-fns))))
                    (handler-bind ((style-warning #'muffle-warning)
                                   (sb-ext:compiler-note #'muffle-warning))
                      (values (compile nil pixel-lambda)
                              (compile nil sap-lambda)
                              simd-sap-fn))))))))))))
