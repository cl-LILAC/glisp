;;;; glisp — x86-64 AVX2+FMA 8-wide SoA SIMD packet CPU shader backend
;;;; Compiles vectorized shader IR into unboxed 256-bit YMM register scanline
;;;; kernels using SBCL's built-in sb-simd contrib and 0-cycle bitcast VOPs,
;;;; with fast minimax SIMD transcendentals (vsin/vcos/vexp/vlog/vpow/vatan)
;;;; and ISPC-style masked control flow with warp early-out.

(in-package #:glisp)

#+glisp-sb-simd
(progn

;;; ---------------------------------------------------------------------------
;;; 1. 0-Cycle AVX2 Register Reinterpretation VOPs (YMM <-> YMM, 0 instructions)
;;; ---------------------------------------------------------------------------

(eval-when (:compile-toplevel :load-toplevel :execute)
  (sb-c:defknown %v8-f32->s32 (sb-simd-avx2:f32.8) sb-simd-avx2:s32.8
      (sb-c:movable sb-c:flushable sb-c:always-translatable)
    :overwrite-fndb-silently t)
  (sb-c:defknown %v8-s32->f32 (sb-simd-avx2:s32.8) sb-simd-avx2:f32.8
      (sb-c:movable sb-c:flushable sb-c:always-translatable)
    :overwrite-fndb-silently t)
  (sb-c:defknown %v8-f32->u32 (sb-simd-avx2:f32.8) sb-simd-avx2:u32.8
      (sb-c:movable sb-c:flushable sb-c:always-translatable)
    :overwrite-fndb-silently t)
  (sb-c:defknown %v8-u32->f32 (sb-simd-avx2:u32.8) sb-simd-avx2:f32.8
      (sb-c:movable sb-c:flushable sb-c:always-translatable)
    :overwrite-fndb-silently t)
  (sb-c:defknown %v8-s32->u32 (sb-simd-avx2:s32.8) sb-simd-avx2:u32.8
      (sb-c:movable sb-c:flushable sb-c:always-translatable)
    :overwrite-fndb-silently t)
  (sb-c:defknown %v8-u32->s32 (sb-simd-avx2:u32.8) sb-simd-avx2:s32.8
      (sb-c:movable sb-c:flushable sb-c:always-translatable)
    :overwrite-fndb-silently t)
  (sb-c:defknown %v8-s32->u8 (sb-simd-avx2:s32.8) sb-simd-avx2:u8.32
      (sb-c:movable sb-c:flushable sb-c:always-translatable)
    :overwrite-fndb-silently t)

  (macrolet ((def-v8-bitcast (name arg-sc arg-ptype res-sc res-ptype)
               `(sb-c:define-vop (,name)
                  (:translate ,name)
                  (:policy :fast-safe)
                  (:args (x :scs (,arg-sc) :target r))
                  (:arg-types ,arg-ptype)
                  (:results (r :scs (,res-sc)))
                  (:result-types ,res-ptype)
                  (:generator 0
                    (unless (sb-c:location= r x)
                      (sb-assem:inst sb-x86-64-asm::vmovdqa r x))))))
    (def-v8-bitcast %v8-f32->s32 sb-vm::single-avx2-reg sb-kernel:simd-pack-256-single
                    sb-vm::int-avx2-reg sb-vm::simd-pack-256-sb32)
    (def-v8-bitcast %v8-s32->f32 sb-vm::int-avx2-reg sb-vm::simd-pack-256-sb32
                    sb-vm::single-avx2-reg sb-kernel:simd-pack-256-single)
    (def-v8-bitcast %v8-f32->u32 sb-vm::single-avx2-reg sb-kernel:simd-pack-256-single
                    sb-vm::int-avx2-reg sb-vm::simd-pack-256-ub32)
    (def-v8-bitcast %v8-u32->f32 sb-vm::int-avx2-reg sb-vm::simd-pack-256-ub32
                    sb-vm::single-avx2-reg sb-kernel:simd-pack-256-single)
    (def-v8-bitcast %v8-s32->u32 sb-vm::int-avx2-reg sb-vm::simd-pack-256-sb32
                    sb-vm::int-avx2-reg sb-vm::simd-pack-256-ub32)
    (def-v8-bitcast %v8-u32->s32 sb-vm::int-avx2-reg sb-vm::simd-pack-256-ub32
                    sb-vm::int-avx2-reg sb-vm::simd-pack-256-sb32)
    (def-v8-bitcast %v8-s32->u8 sb-vm::int-avx2-reg sb-vm::simd-pack-256-sb32
                    sb-vm::int-avx2-reg sb-vm::simd-pack-256-ub8)))

(defun %x86-64-fma-available-p ()
  "Return T when the current x86-64 CPU supports AVX2 + FMA."
  (sb-simd:instruction-set-case
    (:fma t)
    (:x86-64 nil)))

;;; ---------------------------------------------------------------------------
;;; 2. 8-Wide AVX2+FMA Inline Primitives & High-Accuracy Transcendentals
;;; ---------------------------------------------------------------------------

(declaim (sb-ext:muffle-conditions sb-ext:compiler-note))

(declaim (inline %v8-abs %v8-neg %v8-div %v8-sign %v8-fract %v8-mod
                 %v8-clamp %v8-mix %v8-step %v8-smoothstep
                 %v8-sqrt %v8-inversesqrt %v8-radians %v8-degrees
                 %v8-sin %v8-cos %v8-tan %v8-exp2 %v8-exp %v8-log %v8-log2 %v8-pow
                 %v8-sinh %v8-cosh %v8-tanh %v8-atan1 %v8-atan2 %v8-asin %v8-acos))

(defun %v8-abs (x)
  (declare (type sb-simd-avx2:f32.8 x) (optimize (speed 3) (safety 0)))
  (sb-simd-avx2:f32.8-andc1 (sb-simd-avx2:f32.8 -0.0f0) x))

(defun %v8-neg (x)
  (declare (type sb-simd-avx2:f32.8 x) (optimize (speed 3) (safety 0)))
  (sb-simd-avx2:f32.8-xor x (sb-simd-avx2:f32.8 -0.0f0)))

(defun %v8-div (a b)
  (declare (type sb-simd-avx2:f32.8 a b) (optimize (speed 3) (safety 0)))
  (let* ((small (sb-simd-avx2:f32.8< (%v8-abs b) (sb-simd-avx2:f32.8 1.0f-12)))
         (safe-b (sb-simd-avx2:f32.8-if small (sb-simd-avx2:f32.8 1.0f0) b)))
    (sb-simd-avx2:f32.8-if small (sb-simd-avx2:f32.8 0.0f0) (sb-simd-avx2:f32.8/ a safe-b))))

(defun %v8-sign (x)
  (declare (type sb-simd-avx2:f32.8 x) (optimize (speed 3) (safety 0)))
  (let ((zero (sb-simd-avx2:f32.8 0.0f0)))
    (sb-simd-avx2:f32.8-if
     (sb-simd-avx2:f32.8> x zero)
     (sb-simd-avx2:f32.8 1.0f0)
     (sb-simd-avx2:f32.8-if (sb-simd-avx2:f32.8< x zero)
                            (sb-simd-avx2:f32.8 -1.0f0)
                            zero))))

(defun %v8-fract (x)
  (declare (type sb-simd-avx2:f32.8 x) (optimize (speed 3) (safety 0)))
  (sb-simd-avx2:f32.8- x (sb-simd-avx2:f32.8-floor x)))

(defun %v8-mod (x y)
  (declare (type sb-simd-avx2:f32.8 x y) (optimize (speed 3) (safety 0)))
  (let* ((small (sb-simd-avx2:f32.8< (%v8-abs y) (sb-simd-avx2:f32.8 1.0f-12)))
         (safe-y (sb-simd-avx2:f32.8-if small (sb-simd-avx2:f32.8 1.0f0) y)))
    (sb-simd-avx2:f32.8-if
     small
     (sb-simd-avx2:f32.8 0.0f0)
     (sb-simd-fma:f32.8-fnmadd safe-y (sb-simd-avx2:f32.8-floor (sb-simd-avx2:f32.8/ x safe-y)) x))))

(defun %v8-clamp (x lo hi)
  (declare (type sb-simd-avx2:f32.8 x lo hi) (optimize (speed 3) (safety 0)))
  (sb-simd-avx2:f32.8-min hi (sb-simd-avx2:f32.8-max lo x)))

(defun %v8-mix (a b u)
  (declare (type sb-simd-avx2:f32.8 a b u) (optimize (speed 3) (safety 0)))
  (sb-simd-fma:f32.8-fmadd (sb-simd-avx2:f32.8- b a) u a))

(defun %v8-step (edge x)
  (declare (type sb-simd-avx2:f32.8 edge x) (optimize (speed 3) (safety 0)))
  (sb-simd-avx2:f32.8-if (sb-simd-avx2:f32.8< x edge)
                         (sb-simd-avx2:f32.8 0.0f0)
                         (sb-simd-avx2:f32.8 1.0f0)))

(defun %v8-smoothstep (e0 e1 x)
  (declare (type sb-simd-avx2:f32.8 e0 e1 x) (optimize (speed 3) (safety 0)))
  (let* ((d (sb-simd-avx2:f32.8- e1 e0))
         (small (sb-simd-avx2:f32.8< (%v8-abs d) (sb-simd-avx2:f32.8 1.0f-12)))
         (safe-d (sb-simd-avx2:f32.8-if small (sb-simd-avx2:f32.8 1.0f0) d))
         (u (%v8-clamp (sb-simd-avx2:f32.8-if small
                                              (sb-simd-avx2:f32.8 0.0f0)
                                              (sb-simd-avx2:f32.8/ (sb-simd-avx2:f32.8- x e0) safe-d))
                       (sb-simd-avx2:f32.8 0.0f0)
                       (sb-simd-avx2:f32.8 1.0f0)))
         (u2 (sb-simd-avx2:f32.8* u u)))
    (sb-simd-avx2:f32.8* u2 (sb-simd-fma:f32.8-fnmadd (sb-simd-avx2:f32.8 2.0f0) u (sb-simd-avx2:f32.8 3.0f0)))))

(defun %v8-sqrt (x)
  (declare (type sb-simd-avx2:f32.8 x) (optimize (speed 3) (safety 0)))
  (sb-simd-avx2:f32.8-sqrt (sb-simd-avx2:f32.8-max (sb-simd-avx2:f32.8 0.0f0) x)))

(defun %v8-inversesqrt (x)
  (declare (type sb-simd-avx2:f32.8 x) (optimize (speed 3) (safety 0)))
  ;; rsqrtss/vrsqrtps + 1 Newton-Raphson refinement -> ~23-bit IEEE precision, 3x faster than sqrt+div
  (let* ((xc (sb-simd-avx2:f32.8-max (sb-simd-avx2:f32.8 1.0f-12) x))
         (y (sb-simd-avx2:f32.8-rsqrt xc))
         (half-x (sb-simd-avx2:f32.8* (sb-simd-avx2:f32.8 0.5f0) xc)))
    (sb-simd-avx2:f32.8* y
                         (sb-simd-fma:f32.8-fnmadd half-x
                                                   (sb-simd-avx2:f32.8* y y)
                                                   (sb-simd-avx2:f32.8 1.5f0)))))

(defun %v8-radians (x)
  (declare (type sb-simd-avx2:f32.8 x) (optimize (speed 3) (safety 0)))
  (sb-simd-avx2:f32.8* x (sb-simd-avx2:f32.8 0.017453292519943295f0)))

(defun %v8-degrees (x)
  (declare (type sb-simd-avx2:f32.8 x) (optimize (speed 3) (safety 0)))
  (sb-simd-avx2:f32.8* x (sb-simd-avx2:f32.8 57.29577951308232f0)))

(defun %v8-sin (x)
  "8-wide AVX2+FMA sin(x): 3-term Cody-Waite pi/2 reduction + Cephes degree-7/8 minimax (< 5e-8 err)."
  (declare (type sb-simd-avx2:f32.8 x) (optimize (speed 3) (safety 0)))
  (let* ((y (sb-simd-avx2:f32.8-round (sb-simd-avx2:f32.8* x (sb-simd-avx2:f32.8 0.6366197723675814f0))))
         (q (sb-simd-avx2:s32.8-from-f32.8 y))
         ;; Extended-precision Cody-Waite split: p1 + p2 + p3 == pi/2 to 72 bits
         (r (sb-simd-fma:f32.8-fnmadd y (sb-simd-avx2:f32.8 1.5708008f0) x))
         (r (sb-simd-fma:f32.8-fnmadd y (sb-simd-avx2:f32.8 -4.4703484f-6) r))
         (r (sb-simd-fma:f32.8-fnmadd y (sb-simd-avx2:f32.8 1.5893255f-8) r))
         (r2 (sb-simd-avx2:f32.8* r r))
         ;; sin(r) on [-pi/4, pi/4]
         (sp (sb-simd-fma:f32.8-fmadd r2 (sb-simd-avx2:f32.8 2.6019031f-6) (sb-simd-avx2:f32.8 -1.9807418f-4)))
         (sp (sb-simd-fma:f32.8-fmadd r2 sp (sb-simd-avx2:f32.8 8.3330255f-3)))
         (sp (sb-simd-fma:f32.8-fmadd r2 sp (sb-simd-avx2:f32.8 -1.6666657f-1)))
         (sp (sb-simd-fma:f32.8-fmadd (sb-simd-avx2:f32.8* r r2) sp r))
         ;; cos(r) on [-pi/4, pi/4]
         (cp (sb-simd-fma:f32.8-fmadd r2 (sb-simd-avx2:f32.8 2.4433157f-5) (sb-simd-avx2:f32.8 -1.3887316f-3)))
         (cp (sb-simd-fma:f32.8-fmadd r2 cp (sb-simd-avx2:f32.8 4.1666646f-2)))
         (cp (sb-simd-fma:f32.8-fmadd r2 cp (sb-simd-avx2:f32.8 -0.5f0)))
         (cp (sb-simd-fma:f32.8-fmadd r2 cp (sb-simd-avx2:f32.8 1.0f0)))
         ;; bit 0 of q -> select cos_p vs sin_p (shifted to bit 31 for VBLENDVPS)
         (use-cos (%v8-s32->u32 (sb-simd-avx2:s32.8-shiftl q 31)))
         ;; bit 1 of q -> flip sign bit (shifted to bit 31 and masked to sign bit)
         (neg-bits (%v8-u32->f32
                    (sb-simd-avx2:u32.8-and (%v8-s32->u32 (sb-simd-avx2:s32.8-shiftl q 30))
                                            (sb-simd-avx2:u32.8 #x80000000)))))
    (sb-simd-avx2:f32.8-xor (sb-simd-avx2:f32.8-if use-cos cp sp) neg-bits)))

(defun %v8-cos (x)
  "8-wide AVX2+FMA cos(x): 3-term Cody-Waite pi/2 reduction + quadrant shift q+1."
  (declare (type sb-simd-avx2:f32.8 x) (optimize (speed 3) (safety 0)))
  (let* ((y (sb-simd-avx2:f32.8-round (sb-simd-avx2:f32.8* x (sb-simd-avx2:f32.8 0.6366197723675814f0))))
         (q (sb-simd-avx2:s32.8+ (sb-simd-avx2:s32.8-from-f32.8 y) (sb-simd-avx2:s32.8 1)))
         (r (sb-simd-fma:f32.8-fnmadd y (sb-simd-avx2:f32.8 1.5708008f0) x))
         (r (sb-simd-fma:f32.8-fnmadd y (sb-simd-avx2:f32.8 -4.4703484f-6) r))
         (r (sb-simd-fma:f32.8-fnmadd y (sb-simd-avx2:f32.8 1.5893255f-8) r))
         (r2 (sb-simd-avx2:f32.8* r r))
         (sp (sb-simd-fma:f32.8-fmadd r2 (sb-simd-avx2:f32.8 2.6019031f-6) (sb-simd-avx2:f32.8 -1.9807418f-4)))
         (sp (sb-simd-fma:f32.8-fmadd r2 sp (sb-simd-avx2:f32.8 8.3330255f-3)))
         (sp (sb-simd-fma:f32.8-fmadd r2 sp (sb-simd-avx2:f32.8 -1.6666657f-1)))
         (sp (sb-simd-fma:f32.8-fmadd (sb-simd-avx2:f32.8* r r2) sp r))
         (cp (sb-simd-fma:f32.8-fmadd r2 (sb-simd-avx2:f32.8 2.4433157f-5) (sb-simd-avx2:f32.8 -1.3887316f-3)))
         (cp (sb-simd-fma:f32.8-fmadd r2 cp (sb-simd-avx2:f32.8 4.1666646f-2)))
         (cp (sb-simd-fma:f32.8-fmadd r2 cp (sb-simd-avx2:f32.8 -0.5f0)))
         (cp (sb-simd-fma:f32.8-fmadd r2 cp (sb-simd-avx2:f32.8 1.0f0)))
         (use-cos (%v8-s32->u32 (sb-simd-avx2:s32.8-shiftl q 31)))
         (neg-bits (%v8-u32->f32
                    (sb-simd-avx2:u32.8-and (%v8-s32->u32 (sb-simd-avx2:s32.8-shiftl q 30))
                                            (sb-simd-avx2:u32.8 #x80000000)))))
    (sb-simd-avx2:f32.8-xor (sb-simd-avx2:f32.8-if use-cos cp sp) neg-bits)))

(defun %v8-tan (x)
  (declare (type sb-simd-avx2:f32.8 x) (optimize (speed 3) (safety 0)))
  (%v8-div (%v8-sin x) (%v8-cos x)))

(defun %v8-exp2 (x)
  "8-wide AVX2+FMA 2^x: range reduction + degree-5 minimax + IEEE-754 exponent shift."
  (declare (type sb-simd-avx2:f32.8 x) (optimize (speed 3) (safety 0)))
  (let* ((xc (%v8-clamp x (sb-simd-avx2:f32.8 -126.0f0) (sb-simd-avx2:f32.8 127.0f0)))
         (k (sb-simd-avx2:f32.8-round xc))
         (f (sb-simd-avx2:f32.8- xc k))
         (p (sb-simd-fma:f32.8-fmadd f (sb-simd-avx2:f32.8 1.3333558f-3) (sb-simd-avx2:f32.8 9.6181291f-3)))
         (p (sb-simd-fma:f32.8-fmadd f p (sb-simd-avx2:f32.8 5.5504109f-2)))
         (p (sb-simd-fma:f32.8-fmadd f p (sb-simd-avx2:f32.8 2.4022651f-1)))
         (p (sb-simd-fma:f32.8-fmadd f p (sb-simd-avx2:f32.8 6.9314718f-1)))
         (p (sb-simd-fma:f32.8-fmadd f p (sb-simd-avx2:f32.8 1.0f0)))
         (ki (sb-simd-avx2:s32.8-from-f32.8 k))
         (scale (%v8-s32->f32 (sb-simd-avx2:s32.8-shiftl (sb-simd-avx2:s32.8+ ki (sb-simd-avx2:s32.8 127)) 23))))
    (sb-simd-avx2:f32.8-if (sb-simd-avx2:f32.8< x (sb-simd-avx2:f32.8 -126.0f0))
                           (sb-simd-avx2:f32.8 0.0f0)
                           (sb-simd-avx2:f32.8* p scale))))

(defun %v8-exp (x)
  "8-wide AVX2+FMA exp(x) with Cody-Waite ln(2) split and IEEE-754 exponent shift."
  (declare (type sb-simd-avx2:f32.8 x) (optimize (speed 3) (safety 0)))
  (let* ((xc (%v8-clamp x (sb-simd-avx2:f32.8 -87.3f0) (sb-simd-avx2:f32.8 88.0f0)))
         (k (sb-simd-avx2:f32.8-round (sb-simd-avx2:f32.8* xc (sb-simd-avx2:f32.8 1.4426950408889634f0))))
         (r (sb-simd-fma:f32.8-fnmadd k (sb-simd-avx2:f32.8 0.693359375f0) xc))
         (r (sb-simd-fma:f32.8-fnmadd k (sb-simd-avx2:f32.8 -2.1219444f-4) r))
         ;; exp(r) on [-ln2/2, ln2/2]
         (p (sb-simd-fma:f32.8-fmadd r (sb-simd-avx2:f32.8 1.3888889f-3) (sb-simd-avx2:f32.8 8.3333334f-3)))
         (p (sb-simd-fma:f32.8-fmadd r p (sb-simd-avx2:f32.8 4.1666668f-2)))
         (p (sb-simd-fma:f32.8-fmadd r p (sb-simd-avx2:f32.8 1.6666667f-1)))
         (p (sb-simd-fma:f32.8-fmadd r p (sb-simd-avx2:f32.8 0.5f0)))
         (p (sb-simd-fma:f32.8-fmadd r p (sb-simd-avx2:f32.8 1.0f0)))
         (p (sb-simd-fma:f32.8-fmadd r p (sb-simd-avx2:f32.8 1.0f0)))
         (ki (sb-simd-avx2:s32.8-from-f32.8 k))
         (scale (%v8-s32->f32 (sb-simd-avx2:s32.8-shiftl (sb-simd-avx2:s32.8+ ki (sb-simd-avx2:s32.8 127)) 23))))
    (sb-simd-avx2:f32.8-if (sb-simd-avx2:f32.8< x (sb-simd-avx2:f32.8 -87.3f0))
                           (sb-simd-avx2:f32.8 0.0f0)
                           (sb-simd-avx2:f32.8* p scale))))

(defun %v8-log (x)
  "8-wide AVX2+FMA natural log(x) via IEEE-754 mantissa/exponent split and atanh series."
  (declare (type sb-simd-avx2:f32.8 x) (optimize (speed 3) (safety 0)))
  (let* ((xc (sb-simd-avx2:f32.8-max (sb-simd-avx2:f32.8 1.0f-30) x))
         (bits (%v8-f32->s32 xc))
         (e (sb-simd-avx2:f32.8-from-s32.8
             (sb-simd-avx2:s32.8- (sb-simd-avx2:s32.8-shiftr bits 23) (sb-simd-avx2:s32.8 127))))
         (m (%v8-s32->f32
             (sb-simd-avx2:s32.8-or (sb-simd-avx2:s32.8-and bits (sb-simd-avx2:s32.8 #x007FFFFF))
                                    (sb-simd-avx2:s32.8 #x3F800000))))
         (big (sb-simd-avx2:f32.8>= m (sb-simd-avx2:f32.8 1.41421356f0)))
         (m (sb-simd-avx2:f32.8-if big (sb-simd-avx2:f32.8* m (sb-simd-avx2:f32.8 0.5f0)) m))
         (e (sb-simd-avx2:f32.8-if big (sb-simd-avx2:f32.8+ e (sb-simd-avx2:f32.8 1.0f0)) e))
         (u (sb-simd-avx2:f32.8/ (sb-simd-avx2:f32.8- m (sb-simd-avx2:f32.8 1.0f0))
                                 (sb-simd-avx2:f32.8+ m (sb-simd-avx2:f32.8 1.0f0))))
         (u2 (sb-simd-avx2:f32.8* u u))
         (p (sb-simd-fma:f32.8-fmadd u2 (sb-simd-avx2:f32.8 0.11111111f0) (sb-simd-avx2:f32.8 0.14285715f0)))
         (p (sb-simd-fma:f32.8-fmadd u2 p (sb-simd-avx2:f32.8 0.2f0)))
         (p (sb-simd-fma:f32.8-fmadd u2 p (sb-simd-avx2:f32.8 0.33333334f0)))
         (p (sb-simd-fma:f32.8-fmadd u2 p (sb-simd-avx2:f32.8 1.0f0)))
         (ln-m (sb-simd-avx2:f32.8* (sb-simd-avx2:f32.8* (sb-simd-avx2:f32.8 2.0f0) u) p)))
    (sb-simd-fma:f32.8-fmadd e (sb-simd-avx2:f32.8 0.69314718f0) ln-m)))

(defun %v8-log2 (x)
  (declare (type sb-simd-avx2:f32.8 x) (optimize (speed 3) (safety 0)))
  (sb-simd-avx2:f32.8* (%v8-log x) (sb-simd-avx2:f32.8 1.4426950408889634f0)))

(defun %v8-pow (a b)
  (declare (type sb-simd-avx2:f32.8 a b) (optimize (speed 3) (safety 0)))
  (sb-simd-avx2:f32.8-if (sb-simd-avx2:f32.8<= a (sb-simd-avx2:f32.8 0.0f0))
                         (sb-simd-avx2:f32.8 0.0f0)
                         (%v8-exp (sb-simd-avx2:f32.8* b (%v8-log a)))))

(defun %v8-sinh (x)
  (declare (type sb-simd-avx2:f32.8 x) (optimize (speed 3) (safety 0)))
  (let ((ep (%v8-exp x))
        (em (%v8-exp (%v8-neg x))))
    (sb-simd-avx2:f32.8* (sb-simd-avx2:f32.8 0.5f0) (sb-simd-avx2:f32.8- ep em))))

(defun %v8-cosh (x)
  (declare (type sb-simd-avx2:f32.8 x) (optimize (speed 3) (safety 0)))
  (let ((ep (%v8-exp x))
        (em (%v8-exp (%v8-neg x))))
    (sb-simd-avx2:f32.8* (sb-simd-avx2:f32.8 0.5f0) (sb-simd-avx2:f32.8+ ep em))))

(defun %v8-tanh (x)
  (declare (type sb-simd-avx2:f32.8 x) (optimize (speed 3) (safety 0)))
  (let* ((e2 (%v8-exp (sb-simd-avx2:f32.8* (sb-simd-avx2:f32.8 2.0f0) (%v8-clamp x (sb-simd-avx2:f32.8 -10.0f0) (sb-simd-avx2:f32.8 10.0f0)))))
         (one (sb-simd-avx2:f32.8 1.0f0)))
    (sb-simd-avx2:f32.8/ (sb-simd-avx2:f32.8- e2 one) (sb-simd-avx2:f32.8+ e2 one))))

(defun %v8-atan1 (x)
  (declare (type sb-simd-avx2:f32.8 x) (optimize (speed 3) (safety 0)))
  (let* ((sign (sb-simd-avx2:f32.8-and x (sb-simd-avx2:f32.8 -0.0f0)))
         (ax (%v8-abs x))
         (big (sb-simd-avx2:f32.8> ax (sb-simd-avx2:f32.8 1.0f0)))
         (z (sb-simd-avx2:f32.8-if big (sb-simd-avx2:f32.8/ (sb-simd-avx2:f32.8 1.0f0) (sb-simd-avx2:f32.8-max ax (sb-simd-avx2:f32.8 1.0f0))) ax))
         (z2 (sb-simd-avx2:f32.8* z z))
         (p (sb-simd-fma:f32.8-fmadd z2 (sb-simd-avx2:f32.8 -0.01172120f0) (sb-simd-avx2:f32.8 0.05265332f0)))
         (p (sb-simd-fma:f32.8-fmadd z2 p (sb-simd-avx2:f32.8 -0.11643287f0)))
         (p (sb-simd-fma:f32.8-fmadd z2 p (sb-simd-avx2:f32.8 0.19354346f0)))
         (p (sb-simd-fma:f32.8-fmadd z2 p (sb-simd-avx2:f32.8 -0.33262347f0)))
         (p (sb-simd-fma:f32.8-fmadd z2 p (sb-simd-avx2:f32.8 0.99997726f0)))
         (p (sb-simd-avx2:f32.8* z p))
         (r (sb-simd-avx2:f32.8-if big (sb-simd-avx2:f32.8- (sb-simd-avx2:f32.8 1.57079632679f0) p) p)))
    (sb-simd-avx2:f32.8-xor r sign)))

(defun %v8-atan2 (y x)
  (declare (type sb-simd-avx2:f32.8 y x) (optimize (speed 3) (safety 0)))
  (let* ((zero (sb-simd-avx2:f32.8 0.0f0))
         (pi-v (sb-simd-avx2:f32.8 3.14159265359f0))
         (pio2 (sb-simd-avx2:f32.8 1.57079632679f0))
         (x-zero (sb-simd-avx2:f32.8< (%v8-abs x) (sb-simd-avx2:f32.8 1.0f-12)))
         (safe-x (sb-simd-avx2:f32.8-if x-zero (sb-simd-avx2:f32.8 1.0f0) x))
         (a (%v8-atan1 (sb-simd-avx2:f32.8/ y safe-x)))
         (a-neg-x (sb-simd-avx2:f32.8-if (sb-simd-avx2:f32.8>= y zero)
                                         (sb-simd-avx2:f32.8+ a pi-v)
                                         (sb-simd-avx2:f32.8- a pi-v)))
         (a-norm (sb-simd-avx2:f32.8-if (sb-simd-avx2:f32.8< x zero) a-neg-x a))
         (a-xz (sb-simd-avx2:f32.8-if (sb-simd-avx2:f32.8> y zero)
                                      pio2
                                      (sb-simd-avx2:f32.8-if (sb-simd-avx2:f32.8< y zero)
                                                             (%v8-neg pio2)
                                                             zero))))
    (sb-simd-avx2:f32.8-if x-zero a-xz a-norm)))

(defun %v8-asin (x)
  (declare (type sb-simd-avx2:f32.8 x) (optimize (speed 3) (safety 0)))
  (let* ((xc (%v8-clamp x (sb-simd-avx2:f32.8 -1.0f0) (sb-simd-avx2:f32.8 1.0f0)))
         (d (%v8-sqrt (sb-simd-fma:f32.8-fnmadd xc xc (sb-simd-avx2:f32.8 1.0f0)))))
    (%v8-atan2 xc d)))

(defun %v8-acos (x)
  (declare (type sb-simd-avx2:f32.8 x) (optimize (speed 3) (safety 0)))
  (sb-simd-avx2:f32.8- (sb-simd-avx2:f32.8 1.57079632679f0) (%v8-asin x)))

(declaim (sb-ext:unmuffle-conditions sb-ext:compiler-note))

;;; ---------------------------------------------------------------------------
;;; 3. Vectorizability Analysis
;;; ---------------------------------------------------------------------------

(defun %v8-bool-gen-p (ty)
  (eq (%type-scalar-base ty) :bool))

(defparameter *simd8-supported-builtins*
  '(:abs :sign :floor :ceil :fract :trunc :round :radians :degrees
    :sin :cos :tan :asin :acos :atan :sinh :cosh :tanh
    :exp :log :exp2 :log2 :sqrt :inversesqrt
    :dfdx :dfdy :fwidth
    :min :max :mod :pow :step :clamp :mix :smoothstep
    :dot :length :distance :normalize :cross :reflect :refract :faceforward
    :any :all :transpose :determinant :inverse))

(defun %simd8-supported-value-type-p (ty)
  (or (%float-gen-type-p ty)
      (%matrix-type-p ty)
      (%v8-bool-gen-p ty)
      (eq ty :void)))

(defun %simd8-vectorizable-p (hoisted-bindings pixel-ir uniform-specs ref-vars called-fns)
  "Return T if the shader IR can be compiled to an 8-wide AVX2+FMA SoA SIMD kernel."
  (when (or (not (%x86-64-fma-available-p))
            (plusp (hash-table-count called-fns)))
    (return-from %simd8-vectorizable-p nil))
  ;; Reject referenced integer/uint/sampler uniforms
  (dolist (u uniform-specs)
    (when (gethash (shader-uniform-glsl-name u) ref-vars)
      (unless (%simd8-supported-value-type-p (shader-uniform-type u))
        (return-from %simd8-vectorizable-p nil))))
  ;; Hoisted bindings must produce SIMD-splattable types
  (dolist (hb hoisted-bindings)
    (unless (%simd8-supported-value-type-p (third hb))
      (return-from %simd8-vectorizable-p nil)))
  ;; Walk pixel-ir allowing uniform :int for-loop counters (and int literals / float(i))
  (let ((loop-int-vars (make-hash-table :test #'equal)))
    (labels ((int-expr-p (node)
               (and (eq (ir-node-type node) :int)
                    (typecase node
                      (ir-lit t)
                      (ir-var (gethash (ir-var-glsl-name node) loop-int-vars))
                      (ir-unary (and (eq (ir-unary-op node) :neg) (int-expr-p (ir-unary-arg node))))
                      (ir-binary (and (member (ir-binary-op node) '(:add :sub :mul))
                                      (int-expr-p (ir-binary-left node))
                                      (int-expr-p (ir-binary-right node))))
                      (t nil))))
             (walk (node)
               (when (null node) (return-from walk t))
               (typecase node
                 (ir-lit
                  (or (%simd8-supported-value-type-p (ir-node-type node))
                      (eq (ir-node-type node) :int)))
                 (ir-var
                  (or (%simd8-supported-value-type-p (ir-node-type node))
                      (and (eq (ir-node-type node) :int)
                           (gethash (ir-var-glsl-name node) loop-int-vars))))
                 (ir-break t)
                 ((or ir-continue ir-discard ir-while) nil)
                 (ir-unary
                  (and (%simd8-supported-value-type-p (ir-node-type node))
                       (walk (ir-unary-arg node))))
                 (ir-binary
                  (let ((lt (ir-node-type (ir-binary-left node)))
                        (rt (ir-node-type (ir-binary-right node))))
                    (cond
                      ((and (eq lt :int) (eq rt :int))
                       (and (member (ir-binary-op node) '(:add :sub :mul :lt :lte :gt :gte :eq :neq))
                            (int-expr-p (ir-binary-left node))
                            (int-expr-p (ir-binary-right node))))
                      (t
                       (and (%simd8-supported-value-type-p (ir-node-type node))
                            (%simd8-supported-value-type-p lt)
                            (%simd8-supported-value-type-p rt)
                            (walk (ir-binary-left node))
                            (walk (ir-binary-right node)))))))
                 (ir-ctor
                  (and (%simd8-supported-value-type-p (ir-node-type node))
                       (every (lambda (a)
                                (or (and (eq (ir-node-type a) :int) (int-expr-p a))
                                    (and (%simd8-supported-value-type-p (ir-node-type a))
                                         (walk a))))
                              (ir-ctor-args node))))
                 (ir-swizzle
                  (and (%simd8-supported-value-type-p (ir-node-type node))
                       (walk (ir-swizzle-expr node))))
                 (ir-call
                  (and (eq (ir-call-kind node) :builtin)
                       (member (ir-call-name node) *simd8-supported-builtins*)
                       (%simd8-supported-value-type-p (ir-node-type node))
                       (every (lambda (a)
                                (and (%simd8-supported-value-type-p (ir-node-type a))
                                     (walk a)))
                              (ir-call-args node))))
                 (ir-let
                  (and (every (lambda (b)
                                (and (%simd8-supported-value-type-p (third b))
                                     (walk (fourth b))))
                              (ir-let-bindings node))
                       (every #'walk (ir-let-body node))))
                 (ir-progn
                  (every #'walk (ir-progn-forms node)))
                 (ir-set
                  (and (%simd8-supported-value-type-p (ir-node-type (ir-set-target node)))
                       (walk (ir-set-target node))
                       (walk (ir-set-value node))))
                 (ir-if
                  (and (%simd8-supported-value-type-p (ir-node-type node))
                       (walk (ir-if-test node))
                       (walk (ir-if-then-branch node))
                       (walk (ir-if-else-branch node))))
                 (ir-for
                  (let ((v (ir-for-var-glsl node)))
                    (setf (gethash v loop-int-vars) t)
                    (prog1 (every #'walk (ir-for-body node))
                      (remhash v loop-int-vars))))
                 (t nil))))
      (walk pixel-ir))))

;;; ---------------------------------------------------------------------------
;;; 4. ISPC-Style 8-Wide SoA Packet Lowerer
;;; ---------------------------------------------------------------------------

(defun %v8-cl-type (shader-type)
  (if (%v8-bool-gen-p shader-type)
      'sb-simd-avx2:u32.8
      'sb-simd-avx2:f32.8))

(defun %v8-fresh-syms (prefix shader-type)
  (let ((n (%sra-arity shader-type)))
    (if (= n 1)
        (list (gensym (format nil "V8-~A-" (string-upcase prefix))))
        (loop for i below n
              collect (gensym (format nil "V8-~A-~D-" (string-upcase prefix) i))))))

(defun %v8-atom-p (form)
  (symbolp form))

(defun %v8-bind-vals (vals shader-type prefix cont)
  (let ((cl-ty (%v8-cl-type shader-type))
        (bindings nil)
        (decls nil)
        (out nil))
    (loop for v in vals for idx from 0 do
      (if (%v8-atom-p v)
          (push v out)
          (let ((s (gensym (format nil "V8~A~D-" prefix idx))))
            (push `(,s ,v) bindings)
            (push `(type ,cl-ty ,s) decls)
            (push s out))))
    (setf out (nreverse out))
    (if bindings
        `(let ,(nreverse bindings)
           (declare ,@(nreverse decls))
           ,(funcall cont out))
        (funcall cont out))))

(defun %v8-eff-mask (branch-mask loop-active)
  (cond
    ((and branch-mask loop-active) `(sb-simd-avx2:u32.8-and ,branch-mask ,loop-active))
    (branch-mask branch-mask)
    (loop-active loop-active)
    (t nil)))

(defun %v8-ir-has-break-p (forms)
  (labels ((walk (node)
             (when node
               (typecase node
                 (ir-break t)
                 (ir-for nil) ; inner loop handles its own break
                 (ir-let (some #'walk (ir-let-body node)))
                 (ir-progn (some #'walk (ir-progn-forms node)))
                 (ir-if (or (walk (ir-if-then-branch node))
                            (walk (ir-if-else-branch node))))
                 (t nil)))))
    (some #'walk forms)))

(defun %v8-lower-int-uniform (node var-map)
  "Lower a uniform integer expression (for-loop counter arithmetic) to a scalar fixnum form."
  (etypecase node
    (ir-lit (the fixnum (truncate (ir-lit-value node))))
    (ir-var
     (let ((entry (gethash (ir-var-glsl-name node) var-map)))
       (if (and (consp entry) (eq (car entry) :uniform-int))
           (cdr entry)
           (error "SIMD8 expected uniform-int variable ~S" (ir-var-glsl-name node)))))
    (ir-unary
     `(the fixnum (- ,(%v8-lower-int-uniform (ir-unary-arg node) var-map))))
    (ir-binary
     (let ((l (%v8-lower-int-uniform (ir-binary-left node) var-map))
           (r (%v8-lower-int-uniform (ir-binary-right node) var-map))
           (cl-op (ecase (ir-binary-op node) (:add '+) (:sub '-) (:mul '*))))
       `(the fixnum (,cl-op ,l ,r))))))

(defun %v8-mat-vec-mul (m v dim)
  (loop for r below dim
        collect (let ((acc `(sb-simd-avx2:f32.8* ,(nth r m) ,(nth 0 v))))
                  (loop for c from 1 below dim do
                    (setf acc `(sb-simd-fma:f32.8-fmadd ,(nth (+ (* c dim) r) m) ,(nth c v) ,acc)))
                  acc)))

(defun %v8-vec-mat-mul (v m dim)
  (loop for c below dim
        collect (let ((acc `(sb-simd-avx2:f32.8* ,(nth 0 v) ,(nth (* c dim) m))))
                  (loop for r from 1 below dim do
                    (setf acc `(sb-simd-fma:f32.8-fmadd ,(nth r v) ,(nth (+ (* c dim) r) m) ,acc)))
                  acc)))

(defun %v8-mat-mat-mul (a b dim)
  (loop for c below dim append
    (loop for r below dim
          collect (let ((acc `(sb-simd-avx2:f32.8* ,(nth r a) ,(nth (* c dim) b))))
                    (loop for k from 1 below dim do
                      (setf acc `(sb-simd-fma:f32.8-fmadd ,(nth (+ (* k dim) r) a)
                                                          ,(nth (+ (* c dim) k) b)
                                                          ,acc)))
                    acc))))

(defun %v8-dot-expr (a b)
  (let ((acc `(sb-simd-avx2:f32.8* ,(first a) ,(first b))))
    (loop for x in (rest a) for y in (rest b) do
      (setf acc `(sb-simd-avx2:f32.8+ ,acc (sb-simd-avx2:f32.8* ,x ,y))))
    acc))

(defun %v8-det3 (m00 m01 m02 m10 m11 m12 m20 m21 m22)
  `(sb-simd-avx2:f32.8+
    (sb-simd-avx2:f32.8-
     (sb-simd-avx2:f32.8* ,m00 (sb-simd-avx2:f32.8- (sb-simd-avx2:f32.8* ,m11 ,m22)
                                                    (sb-simd-avx2:f32.8* ,m12 ,m21)))
     (sb-simd-avx2:f32.8* ,m01 (sb-simd-avx2:f32.8- (sb-simd-avx2:f32.8* ,m10 ,m22)
                                                    (sb-simd-avx2:f32.8* ,m12 ,m20))))
    (sb-simd-avx2:f32.8* ,m02 (sb-simd-avx2:f32.8- (sb-simd-avx2:f32.8* ,m10 ,m21)
                                                   (sb-simd-avx2:f32.8* ,m11 ,m20)))))

(defun %v8-mat-inverse (m dim cont)
  (ecase dim
    (2
     (destructuring-bind (m0 m1 m2 m3) m
       (let ((det (gensym "V8DET")) (inv (gensym "V8INV")))
         `(let* ((,det (sb-simd-avx2:f32.8- (sb-simd-avx2:f32.8* ,m0 ,m3)
                                            (sb-simd-avx2:f32.8* ,m2 ,m1)))
                 (,inv (%v8-div (sb-simd-avx2:f32.8 1.0f0) ,det)))
            (declare (type sb-simd-avx2:f32.8 ,det ,inv))
            ,(funcall cont (list `(sb-simd-avx2:f32.8* ,m3 ,inv)
                                 `(sb-simd-avx2:f32.8* (%v8-neg ,m1) ,inv)
                                 `(sb-simd-avx2:f32.8* (%v8-neg ,m2) ,inv)
                                 `(sb-simd-avx2:f32.8* ,m0 ,inv)))))))
    (3
     (destructuring-bind (a d g b e h c f i) m
       (let ((c00 (gensym "VC00")) (c01 (gensym "VC01")) (c02 (gensym "VC02"))
             (c10 (gensym "VC10")) (c11 (gensym "VC11")) (c12 (gensym "VC12"))
             (c20 (gensym "VC20")) (c21 (gensym "VC21")) (c22 (gensym "VC22"))
             (det (gensym "VDET")) (inv (gensym "VINV")))
         `(let* ((,c00 (sb-simd-avx2:f32.8- (sb-simd-avx2:f32.8* ,e ,i) (sb-simd-avx2:f32.8* ,f ,h)))
                 (,c01 (sb-simd-avx2:f32.8- (sb-simd-avx2:f32.8* ,f ,g) (sb-simd-avx2:f32.8* ,d ,i)))
                 (,c02 (sb-simd-avx2:f32.8- (sb-simd-avx2:f32.8* ,d ,h) (sb-simd-avx2:f32.8* ,e ,g)))
                 (,c10 (sb-simd-avx2:f32.8- (sb-simd-avx2:f32.8* ,c ,h) (sb-simd-avx2:f32.8* ,b ,i)))
                 (,c11 (sb-simd-avx2:f32.8- (sb-simd-avx2:f32.8* ,a ,i) (sb-simd-avx2:f32.8* ,c ,g)))
                 (,c12 (sb-simd-avx2:f32.8- (sb-simd-avx2:f32.8* ,b ,g) (sb-simd-avx2:f32.8* ,a ,h)))
                 (,c20 (sb-simd-avx2:f32.8- (sb-simd-avx2:f32.8* ,b ,f) (sb-simd-avx2:f32.8* ,c ,e)))
                 (,c21 (sb-simd-avx2:f32.8- (sb-simd-avx2:f32.8* ,c ,d) (sb-simd-avx2:f32.8* ,a ,f)))
                 (,c22 (sb-simd-avx2:f32.8- (sb-simd-avx2:f32.8* ,a ,e) (sb-simd-avx2:f32.8* ,b ,d)))
                 (,det (sb-simd-fma:f32.8-fmadd ,c ,c02
                                                (sb-simd-fma:f32.8-fmadd ,b ,c01
                                                                         (sb-simd-avx2:f32.8* ,a ,c00))))
                 (,inv (%v8-div (sb-simd-avx2:f32.8 1.0f0) ,det)))
            (declare (type sb-simd-avx2:f32.8 ,c00 ,c01 ,c02 ,c10 ,c11 ,c12 ,c20 ,c21 ,c22 ,det ,inv))
            ,(funcall cont (list `(sb-simd-avx2:f32.8* ,c00 ,inv) `(sb-simd-avx2:f32.8* ,c01 ,inv) `(sb-simd-avx2:f32.8* ,c02 ,inv)
                                 `(sb-simd-avx2:f32.8* ,c10 ,inv) `(sb-simd-avx2:f32.8* ,c11 ,inv) `(sb-simd-avx2:f32.8* ,c12 ,inv)
                                 `(sb-simd-avx2:f32.8* ,c20 ,inv) `(sb-simd-avx2:f32.8* ,c21 ,inv) `(sb-simd-avx2:f32.8* ,c22 ,inv)))))))
    (4
     (flet ((at (r c) (nth (+ (* c 4) r) m))
            (sub2 (x y z w) `(sb-simd-avx2:f32.8- (sb-simd-avx2:f32.8* ,x ,y) (sb-simd-avx2:f32.8* ,z ,w))))
       (let ((s0 (gensym "VS0")) (s1 (gensym "VS1")) (s2 (gensym "VS2"))
             (s3 (gensym "VS3")) (s4 (gensym "VS4")) (s5 (gensym "VS5"))
             (c5 (gensym "VC5")) (c4 (gensym "VC4")) (c3 (gensym "VC3"))
             (c2 (gensym "VC2")) (c1 (gensym "VC1")) (c0 (gensym "VC0"))
             (det (gensym "VDET")) (inv (gensym "VINV")))
         (flet ((lin3 (a1 b1 a2 b2 a3 b3)
                  `(sb-simd-fma:f32.8-fmadd ,a3 ,b3
                                            (sb-simd-fma:f32.8-fmadd ,a2 ,b2
                                                                     (sb-simd-avx2:f32.8* ,a1 ,b1)))))
           `(let* ((,s0 ,(sub2 (at 0 0) (at 1 1) (at 1 0) (at 0 1)))
                   (,s1 ,(sub2 (at 0 0) (at 1 2) (at 1 0) (at 0 2)))
                   (,s2 ,(sub2 (at 0 0) (at 1 3) (at 1 0) (at 0 3)))
                   (,s3 ,(sub2 (at 0 1) (at 1 2) (at 1 1) (at 0 2)))
                   (,s4 ,(sub2 (at 0 1) (at 1 3) (at 1 1) (at 0 3)))
                   (,s5 ,(sub2 (at 0 2) (at 1 3) (at 1 2) (at 0 3)))
                   (,c5 ,(sub2 (at 2 2) (at 3 3) (at 3 2) (at 2 3)))
                   (,c4 ,(sub2 (at 2 1) (at 3 3) (at 3 1) (at 2 3)))
                   (,c3 ,(sub2 (at 2 1) (at 3 2) (at 3 1) (at 2 2)))
                   (,c2 ,(sub2 (at 2 0) (at 3 3) (at 3 0) (at 2 3)))
                   (,c1 ,(sub2 (at 2 0) (at 3 2) (at 3 0) (at 2 2)))
                   (,c0 ,(sub2 (at 2 0) (at 3 1) (at 3 0) (at 2 1)))
                   (,det (sb-simd-avx2:f32.8+
                          ,(lin3 s0 c5 `(%v8-neg ,s1) c4 s2 c3)
                          ,(lin3 s3 c2 `(%v8-neg ,s4) c1 s5 c0)))
                   (,inv (%v8-div (sb-simd-avx2:f32.8 1.0f0) ,det)))
              (declare (type sb-simd-avx2:f32.8 ,s0 ,s1 ,s2 ,s3 ,s4 ,s5 ,c5 ,c4 ,c3 ,c2 ,c1 ,c0 ,det ,inv))
              ,(funcall cont
                        (list
                         `(sb-simd-avx2:f32.8* ,(lin3 (at 1 1) c5 `(%v8-neg ,(at 1 2)) c4 (at 1 3) c3) ,inv)
                         `(sb-simd-avx2:f32.8* ,(lin3 `(%v8-neg ,(at 1 0)) c5 (at 1 2) c2 `(%v8-neg ,(at 1 3)) c1) ,inv)
                         `(sb-simd-avx2:f32.8* ,(lin3 (at 1 0) c4 `(%v8-neg ,(at 1 1)) c2 (at 1 3) c0) ,inv)
                         `(sb-simd-avx2:f32.8* ,(lin3 `(%v8-neg ,(at 1 0)) c3 (at 1 1) c1 `(%v8-neg ,(at 1 2)) c0) ,inv)
                         `(sb-simd-avx2:f32.8* ,(lin3 `(%v8-neg ,(at 0 1)) c5 (at 0 2) c4 `(%v8-neg ,(at 0 3)) c3) ,inv)
                         `(sb-simd-avx2:f32.8* ,(lin3 (at 0 0) c5 `(%v8-neg ,(at 0 2)) c2 (at 0 3) c1) ,inv)
                         `(sb-simd-avx2:f32.8* ,(lin3 `(%v8-neg ,(at 0 0)) c4 (at 0 1) c2 `(%v8-neg ,(at 0 3)) c0) ,inv)
                         `(sb-simd-avx2:f32.8* ,(lin3 (at 0 0) c3 `(%v8-neg ,(at 0 1)) c1 (at 0 2) c0) ,inv)
                         `(sb-simd-avx2:f32.8* ,(lin3 (at 3 1) s5 `(%v8-neg ,(at 3 2)) s4 (at 3 3) s3) ,inv)
                         `(sb-simd-avx2:f32.8* ,(lin3 `(%v8-neg ,(at 3 0)) s5 (at 3 2) s2 `(%v8-neg ,(at 3 3)) s1) ,inv)
                         `(sb-simd-avx2:f32.8* ,(lin3 (at 3 0) s4 `(%v8-neg ,(at 3 1)) s2 (at 3 3) s0) ,inv)
                         `(sb-simd-avx2:f32.8* ,(lin3 `(%v8-neg ,(at 3 0)) s3 (at 3 1) s1 `(%v8-neg ,(at 3 2)) s0) ,inv)
                         `(sb-simd-avx2:f32.8* ,(lin3 `(%v8-neg ,(at 2 1)) s5 (at 2 2) s4 `(%v8-neg ,(at 2 3)) s3) ,inv)
                         `(sb-simd-avx2:f32.8* ,(lin3 (at 2 0) s5 `(%v8-neg ,(at 2 2)) s2 (at 2 3) s1) ,inv)
                         `(sb-simd-avx2:f32.8* ,(lin3 `(%v8-neg ,(at 2 0)) s4 (at 2 1) s2 `(%v8-neg ,(at 2 3)) s0) ,inv)
                         `(sb-simd-avx2:f32.8* ,(lin3 (at 2 0) s3 `(%v8-neg ,(at 2 1)) s1 (at 2 2) s0) ,inv))))))))))

(defun %v8-builtin-call (name res-ty arg-val-lists arg-types cont)
  (let ((n (%sra-arity res-ty)))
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
        (:abs (map1 '%v8-abs))
        (:sign (map1 '%v8-sign))
        (:floor (map1 'sb-simd-avx2:f32.8-floor))
        (:ceil (map1 'sb-simd-avx2:f32.8-ceiling))
        (:fract (map1 '%v8-fract))
        (:trunc (map1 'sb-simd-avx2:f32.8-truncate))
        (:round (map1 'sb-simd-avx2:f32.8-round))
        (:radians (map1 '%v8-radians))
        (:degrees (map1 '%v8-degrees))
        (:sin (map1 '%v8-sin))
        (:cos (map1 '%v8-cos))
        (:tan (map1 '%v8-tan))
        (:asin (map1 '%v8-asin))
        (:acos (map1 '%v8-acos))
        (:atan (if (= (length arg-val-lists) 1) (map1 '%v8-atan1) (map2 '%v8-atan2)))
        (:sinh (map1 '%v8-sinh))
        (:cosh (map1 '%v8-cosh))
        (:tanh (map1 '%v8-tanh))
        (:exp (map1 '%v8-exp))
        (:log (map1 '%v8-log))
        (:exp2 (map1 '%v8-exp2))
        (:log2 (map1 '%v8-log2))
        (:sqrt (map1 '%v8-sqrt))
        (:inversesqrt (map1 '%v8-inversesqrt))
        ((:dfdx :dfdy :fwidth)
         (funcall cont (make-list n :initial-element '(sb-simd-avx2:f32.8 0.0f0))))
        (:min (map2 'sb-simd-avx2:f32.8-min))
        (:max (map2 'sb-simd-avx2:f32.8-max))
        (:mod (map2 '%v8-mod))
        (:pow (map2 '%v8-pow))
        (:step (map2 '%v8-step))
        (:clamp (map3 '%v8-clamp))
        (:mix (map3 '%v8-mix))
        (:smoothstep (map3 '%v8-smoothstep))
        (:dot
         (funcall cont (list (%v8-dot-expr (first arg-val-lists) (second arg-val-lists)))))
        (:length
         (let ((a (first arg-val-lists)))
           (funcall cont (list `(%v8-sqrt ,(%v8-dot-expr a a))))))
        (:distance
         (let* ((a (first arg-val-lists))
                (b (second arg-val-lists))
                (ds (loop for i below (length a) collect (gensym "V8D"))))
           `(let ,(mapcar (lambda (d x y) `(,d (sb-simd-avx2:f32.8- ,x ,y))) ds a b)
              (declare (type sb-simd-avx2:f32.8 ,@ds))
              ,(funcall cont (list `(%v8-sqrt ,(%v8-dot-expr ds ds)))))))
        (:normalize
         (let* ((a (first arg-val-lists))
                (len2 (gensym "V8LEN2"))
                (inv (gensym "V8NINV")))
           `(let* ((,len2 ,(%v8-dot-expr a a))
                   (,inv (sb-simd-avx2:f32.8-if
                          (sb-simd-avx2:f32.8< ,len2 (sb-simd-avx2:f32.8 1.0f-24))
                          (sb-simd-avx2:f32.8 0.0f0)
                          (%v8-inversesqrt ,len2))))
              (declare (type sb-simd-avx2:f32.8 ,len2 ,inv))
              ,(funcall cont (mapcar (lambda (x) `(sb-simd-avx2:f32.8* ,x ,inv)) a)))))
        (:cross
         (destructuring-bind (a0 a1 a2) (first arg-val-lists)
           (destructuring-bind (b0 b1 b2) (second arg-val-lists)
             (funcall cont (list `(sb-simd-avx2:f32.8- (sb-simd-avx2:f32.8* ,a1 ,b2)
                                                       (sb-simd-avx2:f32.8* ,a2 ,b1))
                                 `(sb-simd-avx2:f32.8- (sb-simd-avx2:f32.8* ,a2 ,b0)
                                                       (sb-simd-avx2:f32.8* ,a0 ,b2))
                                 `(sb-simd-avx2:f32.8- (sb-simd-avx2:f32.8* ,a0 ,b1)
                                                       (sb-simd-avx2:f32.8* ,a1 ,b0)))))))
        (:reflect
         (let* ((i (first arg-val-lists))
                (nv (second arg-val-lists))
                (d2 (gensym "V8RD2")))
           `(let ((,d2 (sb-simd-avx2:f32.8* (sb-simd-avx2:f32.8 2.0f0) ,(%v8-dot-expr nv i))))
              (declare (type sb-simd-avx2:f32.8 ,d2))
              ,(funcall cont (mapcar (lambda (iv nvi) `(sb-simd-fma:f32.8-fnmadd ,nvi ,d2 ,iv)) i nv)))))
        (:refract
         (let* ((i (first arg-val-lists))
                (nv (second arg-val-lists))
                (eta (first (third arg-val-lists)))
                (ni (gensym "V8NI"))
                (k (gensym "V8K"))
                (sc (gensym "V8SC"))
                (tir (gensym "V8TIR")))
           `(let* ((,ni ,(%v8-dot-expr nv i))
                   (,k (sb-simd-fma:f32.8-fnmadd
                        (sb-simd-avx2:f32.8* ,eta ,eta)
                        (sb-simd-fma:f32.8-fnmadd ,ni ,ni (sb-simd-avx2:f32.8 1.0f0))
                        (sb-simd-avx2:f32.8 1.0f0)))
                   (,tir (sb-simd-avx2:f32.8< ,k (sb-simd-avx2:f32.8 0.0f0)))
                   (,sc (sb-simd-fma:f32.8-fmadd ,eta ,ni (%v8-sqrt ,k))))
              (declare (type sb-simd-avx2:f32.8 ,ni ,k ,sc)
                       (type sb-simd-avx2:u32.8 ,tir))
              ,(funcall cont (mapcar (lambda (iv nvi)
                                       `(sb-simd-avx2:f32.8-if
                                         ,tir
                                         (sb-simd-avx2:f32.8 0.0f0)
                                         (sb-simd-fma:f32.8-fnmadd ,nvi ,sc (sb-simd-avx2:f32.8* ,iv ,eta))))
                                     i nv)))))
        (:faceforward
         (let* ((nv (first arg-val-lists))
                (i (second arg-val-lists))
                (nref (third arg-val-lists))
                (m (gensym "V8FFM")))
           `(let ((,m (sb-simd-avx2:f32.8< ,(%v8-dot-expr nref i) (sb-simd-avx2:f32.8 0.0f0))))
              (declare (type sb-simd-avx2:u32.8 ,m))
              ,(funcall cont (mapcar (lambda (nvi) `(sb-simd-avx2:f32.8-if ,m ,nvi (%v8-neg ,nvi))) nv)))))
        (:any
         (let ((acc (first (first arg-val-lists))))
           (dolist (m (rest (first arg-val-lists)))
             (setf acc `(sb-simd-avx2:u32.8-or ,acc ,m)))
           (funcall cont (list acc))))
        (:all
         (let ((acc (first (first arg-val-lists))))
           (dolist (m (rest (first arg-val-lists)))
             (setf acc `(sb-simd-avx2:u32.8-and ,acc ,m)))
           (funcall cont (list acc))))
        (:transpose
         (let* ((m (first arg-val-lists))
                (dim (%matrix-dim (first arg-types))))
           (funcall cont
                    (loop for c below dim append
                      (loop for r below dim collect (nth (+ (* r dim) c) m))))))
        (:determinant
         (let* ((m (first arg-val-lists))
                (dim (%matrix-dim (first arg-types))))
           (funcall cont
                    (list
                     (ecase dim
                       (2 `(sb-simd-avx2:f32.8- (sb-simd-avx2:f32.8* ,(nth 0 m) ,(nth 3 m))
                                                (sb-simd-avx2:f32.8* ,(nth 2 m) ,(nth 1 m))))
                       (3 (%v8-det3 (nth 0 m) (nth 3 m) (nth 6 m)
                                    (nth 1 m) (nth 4 m) (nth 7 m)
                                    (nth 2 m) (nth 5 m) (nth 8 m)))
                       (4 (let ((c0 (%v8-det3 (nth 5 m) (nth 9 m) (nth 13 m)
                                              (nth 6 m) (nth 10 m) (nth 14 m)
                                              (nth 7 m) (nth 11 m) (nth 15 m)))
                                (c1 (%v8-det3 (nth 1 m) (nth 9 m) (nth 13 m)
                                              (nth 2 m) (nth 10 m) (nth 14 m)
                                              (nth 3 m) (nth 11 m) (nth 15 m)))
                                (c2 (%v8-det3 (nth 1 m) (nth 5 m) (nth 13 m)
                                              (nth 2 m) (nth 6 m) (nth 14 m)
                                              (nth 3 m) (nth 7 m) (nth 15 m)))
                                (c3 (%v8-det3 (nth 1 m) (nth 5 m) (nth 9 m)
                                              (nth 2 m) (nth 6 m) (nth 10 m)
                                              (nth 3 m) (nth 7 m) (nth 11 m))))
                            `(sb-simd-avx2:f32.8+
                              (sb-simd-avx2:f32.8- (sb-simd-avx2:f32.8* ,(nth 0 m) ,c0)
                                                   (sb-simd-avx2:f32.8* ,(nth 4 m) ,c1))
                              (sb-simd-avx2:f32.8- (sb-simd-avx2:f32.8* ,(nth 8 m) ,c2)
                                                   (sb-simd-avx2:f32.8* ,(nth 12 m) ,c3))))))))))
        (:inverse
         (%v8-mat-inverse (first arg-val-lists) (%matrix-dim (first arg-types)) cont))
        (otherwise
         (error "Unhandled SIMD8 builtin ~S" name))))))

(defun %v8-lower-list (irs var-map branch-mask loop-active cont &optional acc)
  (if (null irs)
      (funcall cont (nreverse acc))
      (let ((head (first irs))
            (tail (rest irs)))
        (%v8-lower head var-map branch-mask loop-active
                   (lambda (vals)
                     (%v8-bind-vals vals (ir-node-type head) "A"
                                    (lambda (bound)
                                      (%v8-lower-list tail var-map branch-mask loop-active cont
                                                      (cons bound acc)))))))))

(defun %v8-lower-stmt-seq (forms var-map branch-mask loop-active final-cont)
  (cond
    ((null forms) (funcall final-cont nil))
    ((null (rest forms))
     (%v8-lower (first forms) var-map branch-mask loop-active final-cont))
    (t
     (%v8-lower (first forms) var-map branch-mask loop-active
                (lambda (ignored)
                  (declare (ignore ignored))
                  (%v8-lower-stmt-seq (rest forms) var-map branch-mask loop-active final-cont))))))

(defun %v8-lower-bindings (bindings var-map branch-mask loop-active body-fn)
  (if (null bindings)
      (funcall body-fn var-map)
      (destructuring-bind (key glsl ty init-ir &optional prec) (first bindings)
        (declare (ignore key prec))
        (%v8-lower init-ir var-map branch-mask loop-active
                   (lambda (vals)
                     (let* ((syms (%v8-fresh-syms glsl ty))
                            (cl-ty (%v8-cl-type ty))
                            (next-vmap (make-hash-table :test #'equal)))
                       (maphash (lambda (k v) (setf (gethash k next-vmap) v)) var-map)
                       (setf (gethash glsl next-vmap) syms)
                       `(let ,(mapcar #'list syms vals)
                          (declare (type ,cl-ty ,@syms)
                                   (ignorable ,@syms))
                          ,(%v8-lower-bindings (rest bindings) next-vmap branch-mask loop-active body-fn))))))))

(defun %v8-lower (ir var-map branch-mask loop-active cont)
  "CPS lowerer turning typed shader IR into 8-wide unboxed AVX2+FMA Lisp forms."
  (etypecase ir
    (ir-lit
     (let ((ty (ir-node-type ir))
           (val (ir-lit-value ir)))
       (cond
         ((eq ty :float) (funcall cont (list `(sb-simd-avx2:f32.8 ,(float val 1.0f0)))))
         ((eq ty :bool)  (funcall cont (list `(sb-simd-avx2:u32.8 ,(if val #xFFFFFFFF 0)))))
         ((eq ty :int)   (funcall cont (list `(sb-simd-avx2:f32.8 ,(float val 1.0f0)))))
         (t (error "SIMD8 unsupported literal type ~S" ty)))))

    (ir-var
     (let* ((name (ir-var-glsl-name ir))
            (entry (gethash name var-map)))
       (cond
         ((and (consp entry) (eq (car entry) :uniform-int))
          (funcall cont (list `(sb-simd-avx2:f32.8 (float ,(cdr entry) 1.0f0)))))
         ((consp entry)
          (funcall cont entry))
         (t
          (error "SIMD8 unbound IR variable ~S" name)))))

    (ir-unary
     (let ((op (ir-unary-op ir)))
       (%v8-lower (ir-unary-arg ir) var-map branch-mask loop-active
                  (lambda (vals)
                    (ecase op
                      (:neg (funcall cont (mapcar (lambda (v) `(%v8-neg ,v)) vals)))
                      (:not (funcall cont (mapcar (lambda (v) `(sb-simd-avx2:u32.8-not ,v)) vals))))))))

    (ir-binary
     (let* ((op (ir-binary-op ir))
            (left (ir-binary-left ir))
            (right (ir-binary-right ir))
            (lt (ir-node-type left))
            (rt (ir-node-type right))
            (res-ty (ir-node-type ir)))
       (cond
         ;; Uniform integer comparison (e.g. (< i 4))
         ((and (eq lt :int) (eq rt :int))
          (let ((l (%v8-lower-int-uniform left var-map))
                (r (%v8-lower-int-uniform right var-map))
                (cl-op (ecase op (:lt '<) (:lte '<=) (:gt '>) (:gte '>=) (:eq '=) (:neq '/=))))
            (funcall cont (list `(if (,cl-op ,l ,r)
                                     (sb-simd-avx2:u32.8 #xFFFFFFFF)
                                     (sb-simd-avx2:u32.8 0))))))
         ((member op '(:and :or))
          (%v8-lower left var-map branch-mask loop-active
                     (lambda (lvals)
                       (%v8-bind-vals lvals lt "BL"
                                      (lambda (lb)
                                        (%v8-lower right var-map branch-mask loop-active
                                                   (lambda (rvals)
                                                     (let ((fn (if (eq op :and)
                                                                   'sb-simd-avx2:u32.8-and
                                                                   'sb-simd-avx2:u32.8-or)))
                                                       (funcall cont (list `(,fn ,(first lb) ,(first rvals))))))))))))
         (t
          (%v8-lower left var-map branch-mask loop-active
                     (lambda (lvals)
                       (%v8-bind-vals
                        lvals lt "L"
                        (lambda (lb)
                          (%v8-lower
                           right var-map branch-mask loop-active
                           (lambda (rvals)
                             (%v8-bind-vals
                              rvals rt "R"
                              (lambda (rb)
                                (cond
                                  ((member op '(:lt :lte :gt :gte))
                                   (let ((cmp (ecase op
                                                (:lt  'sb-simd-avx2:f32.8<)
                                                (:lte 'sb-simd-avx2:f32.8<=)
                                                (:gt  'sb-simd-avx2:f32.8>)
                                                (:gte 'sb-simd-avx2:f32.8>=))))
                                     (funcall cont (list `(,cmp ,(first lb) ,(first rb))))))
                                  ((member op '(:eq :neq))
                                   (let* ((bool-p (%v8-bool-gen-p lt))
                                          (eq-fn (if bool-p 'sb-simd-avx2:u32.8= 'sb-simd-avx2:f32.8=))
                                          (parts (mapcar (lambda (x y) `(,eq-fn ,x ,y)) lb rb))
                                          (all-eq (reduce (lambda (a b) `(sb-simd-avx2:u32.8-and ,a ,b)) parts)))
                                     (funcall cont (list (if (eq op :eq) all-eq `(sb-simd-avx2:u32.8-not ,all-eq))))))
                                  ;; Matrix * vector / vector * matrix / matrix * matrix
                                  ((and (eq op :mul) (%matrix-type-p lt) (%vector-type-p rt))
                                   (funcall cont (%v8-mat-vec-mul lb rb (%matrix-dim lt))))
                                  ((and (eq op :mul) (%vector-type-p lt) (%matrix-type-p rt))
                                   (funcall cont (%v8-vec-mat-mul lb rb (%matrix-dim rt))))
                                  ((and (eq op :mul) (%matrix-type-p lt) (%matrix-type-p rt))
                                   (funcall cont (%v8-mat-mat-mul lb rb (%matrix-dim lt))))
                                  ;; Component-wise float arithmetic
                                  (t
                                   (let* ((n (%sra-arity res-ty))
                                          (la (%sra-broadcast lb n))
                                          (ra (%sra-broadcast rb n))
                                          (fn (ecase op
                                                (:add 'sb-simd-avx2:f32.8+)
                                                (:sub 'sb-simd-avx2:f32.8-)
                                                (:mul 'sb-simd-avx2:f32.8*)
                                                (:div '%v8-div))))
                                     (funcall cont (mapcar (lambda (x y) `(,fn ,x ,y)) la ra)))))))))))))))))

    (ir-ctor
     (let* ((tt (ir-ctor-target-type ir))
            (args (ir-ctor-args ir))
            (need (%sra-arity tt)))
       (cond
         ;; Float conversion from uniform-int (e.g. (float i))
         ((and (eq tt :float) (= (length args) 1) (eq (ir-node-type (first args)) :int))
          (let ((iexpr (%v8-lower-int-uniform (first args) var-map)))
            (funcall cont (list `(sb-simd-avx2:f32.8 (float ,iexpr 1.0f0))))))
         (t
          (%v8-lower-list
           args var-map branch-mask loop-active
           (lambda (arg-val-lists)
             (cond
               ((%scalar-type-p tt)
                (let* ((v (first (first arg-val-lists)))
                       (at (ir-node-type (first args))))
                  (funcall cont
                           (list (ecase tt
                                   (:float (if (%v8-bool-gen-p at)
                                               `(sb-simd-avx2:f32.8-if ,v (sb-simd-avx2:f32.8 1.0f0) (sb-simd-avx2:f32.8 0.0f0))
                                               v))
                                   (:bool (if (%v8-bool-gen-p at)
                                              v
                                              `(sb-simd-avx2:f32.8/= ,v (sb-simd-avx2:f32.8 0.0f0)))))))))
               ((%vector-type-p tt)
                (let* ((flat (apply #'append arg-val-lists))
                       (raw (if (and (= (length flat) 1) (> need 1))
                                (make-list need :initial-element (first flat))
                                flat)))
                  (if (%v8-bool-gen-p tt)
                      (funcall cont (mapcar (lambda (x a)
                                              (if (%v8-bool-gen-p (ir-node-type a))
                                                  x
                                                  `(sb-simd-avx2:f32.8/= ,x (sb-simd-avx2:f32.8 0.0f0))))
                                            raw
                                            (if (= (length args) need) args (make-list need :initial-element (first args)))))
                      (funcall cont raw))))
               ((%matrix-type-p tt)
                (let ((dim (%matrix-dim tt)))
                  (cond
                    ((and (= (length args) 1) (%scalar-type-p (ir-node-type (first args))))
                     (let ((s (first (first arg-val-lists))))
                       (funcall cont
                                (loop for c below dim append
                                  (loop for r below dim
                                        collect (if (= r c) s '(sb-simd-avx2:f32.8 0.0f0)))))))
                    ((and (= (length args) 1) (%matrix-type-p (ir-node-type (first args))))
                     (let* ((src (first arg-val-lists))
                            (sdim (%matrix-dim (ir-node-type (first args)))))
                       (funcall cont
                                (loop for c below dim append
                                  (loop for r below dim
                                        collect (if (and (< r sdim) (< c sdim))
                                                    (nth (+ (* c sdim) r) src)
                                                    (if (= r c) '(sb-simd-avx2:f32.8 1.0f0) '(sb-simd-avx2:f32.8 0.0f0))))))))
                    (t
                     (funcall cont (apply #'append arg-val-lists))))))
               (t (error "SIMD8 unsupported constructor ~S" tt)))))))))

    (ir-swizzle
     (%v8-lower (ir-swizzle-expr ir) var-map branch-mask loop-active
                (lambda (vals)
                  (%v8-bind-vals vals (ir-node-type (ir-swizzle-expr ir)) "SW"
                                 (lambda (bound)
                                   (let ((idxs (ir-swizzle-indices ir)))
                                     (funcall cont (mapcar (lambda (i) (nth i bound)) idxs))))))))

    (ir-call
     (let ((args (ir-call-args ir)))
       (%v8-lower-list args var-map branch-mask loop-active
                       (lambda (arg-val-lists)
                         (%v8-builtin-call (ir-call-name ir) (ir-node-type ir)
                                           arg-val-lists (mapcar #'ir-node-type args) cont)))))

    (ir-let
     (%v8-lower-bindings (ir-let-bindings ir) var-map branch-mask loop-active
                         (lambda (next-vmap)
                           (%v8-lower-stmt-seq (ir-let-body ir) next-vmap branch-mask loop-active cont))))

    (ir-progn
     (%v8-lower-stmt-seq (ir-progn-forms ir) var-map branch-mask loop-active cont))

    (ir-set
     (let* ((target (ir-set-target ir))
            (val-ir (ir-set-value ir))
            (val-ty (ir-node-type val-ir))
            (bool-p (%v8-bool-gen-p val-ty))
            (if-fn (if bool-p 'sb-simd-avx2:u32.8-if 'sb-simd-avx2:f32.8-if))
            (eff (%v8-eff-mask branch-mask loop-active)))
       (%v8-lower
        val-ir var-map branch-mask loop-active
        (lambda (rvals)
          (%v8-bind-vals
           rvals val-ty "SV"
           (lambda (rb)
             (let* ((t-syms (etypecase target
                              (ir-var (gethash (ir-var-glsl-name target) var-map))
                              (ir-swizzle
                               (let ((base (gethash (ir-var-glsl-name (ir-swizzle-expr target)) var-map))
                                     (idxs (ir-swizzle-indices target)))
                                 (mapcar (lambda (i) (nth i base)) idxs)))))
                    (assign-form
                      (if eff
                          (let ((msym (gensym "V8M")))
                            `(let ((,msym ,eff))
                               (declare (type sb-simd-avx2:u32.8 ,msym))
                               (psetf ,@(loop for ts in t-syms for rv in rb
                                              append (list ts `(,if-fn ,msym ,rv ,ts))))))
                          `(psetf ,@(loop for ts in t-syms for rv in rb
                                          append (list ts rv))))))
               `(progn
                  ,assign-form
                  ,(funcall cont rb)))))))))

    (ir-if
     (let* ((res-ty (ir-node-type ir))
            (then-ir (ir-if-then-branch ir))
            (else-ir (ir-if-else-branch ir))
            (cond-sym (gensym "V8C")))
       (%v8-lower
        (ir-if-test ir) var-map branch-mask loop-active
        (lambda (cvals)
          (if (eq res-ty :void)
              ;; Statement-position IF: masked execution with warp-skip when mask is all 0!
              (let* ((tm (gensym "V8TM"))
                     (em (gensym "V8EM"))
                     (t-expr (if branch-mask `(sb-simd-avx2:u32.8-and ,branch-mask ,cond-sym) cond-sym))
                     (e-expr (if branch-mask `(sb-simd-avx2:u32.8-andc1 ,cond-sym ,branch-mask)
                                 `(sb-simd-avx2:u32.8-not ,cond-sym)))
                     (t-check (if loop-active `(sb-simd-avx2:u32.8-and ,tm ,loop-active) tm))
                     (e-check (if loop-active `(sb-simd-avx2:u32.8-and ,em ,loop-active) em)))
                `(let ((,cond-sym ,(first cvals)))
                   (declare (type sb-simd-avx2:u32.8 ,cond-sym))
                   (let ((,tm ,t-expr))
                     (declare (type sb-simd-avx2:u32.8 ,tm))
                     (unless (zerop (sb-simd-avx2:u32.8-movemask ,t-check))
                       ,(%v8-lower then-ir var-map tm loop-active (lambda (ig) (declare (ignore ig)) nil))))
                   ,@(when else-ir
                       `((let ((,em ,e-expr))
                           (declare (type sb-simd-avx2:u32.8 ,em))
                           (unless (zerop (sb-simd-avx2:u32.8-movemask ,e-check))
                             ,(%v8-lower else-ir var-map em loop-active (lambda (ig) (declare (ignore ig)) nil))))))
                   ,(funcall cont nil)))
              ;; Expression-position IF: evaluate both under masks & blend!
              (let* ((tm (gensym "V8TM"))
                     (em (gensym "V8EM"))
                     (t-expr (if branch-mask `(sb-simd-avx2:u32.8-and ,branch-mask ,cond-sym) cond-sym))
                     (e-expr (if branch-mask `(sb-simd-avx2:u32.8-andc1 ,cond-sym ,branch-mask)
                                 `(sb-simd-avx2:u32.8-not ,cond-sym)))
                     (if-fn (if (%v8-bool-gen-p res-ty) 'sb-simd-avx2:u32.8-if 'sb-simd-avx2:f32.8-if)))
                `(let* ((,cond-sym ,(first cvals))
                        (,tm ,t-expr)
                        (,em ,e-expr))
                   (declare (type sb-simd-avx2:u32.8 ,cond-sym ,tm ,em)
                            (ignorable ,tm ,em))
                   ,(%v8-lower
                     then-ir var-map tm loop-active
                     (lambda (tvals)
                       (%v8-bind-vals
                        tvals res-ty "IT"
                        (lambda (tb)
                          (%v8-lower
                           else-ir var-map em loop-active
                           (lambda (evals)
                             (%v8-bind-vals
                              evals res-ty "IE"
                              (lambda (eb)
                                (funcall cont
                                         (mapcar (lambda (tv ev) `(,if-fn ,cond-sym ,tv ,ev))
                                                 tb eb)))))))))))))))))

    (ir-for
     (let* ((i-sym (gensym (format nil "V8I-~A-" (string-upcase (ir-for-var-glsl ir)))))
            (start (the fixnum (ir-for-start ir)))
            (end (the fixnum (ir-for-end ir)))
            (step (the fixnum (ir-for-step ir)))
            (body (ir-for-body ir))
            (has-break (%v8-ir-has-break-p body))
            (inner-vmap (make-hash-table :test #'equal)))
       (maphash (lambda (k v) (setf (gethash k inner-vmap) v)) var-map)
       (setf (gethash (ir-for-var-glsl ir) inner-vmap) (cons :uniform-int i-sym))
       (let ((loop-form
               (if has-break
                   (let ((la (gensym "V8LOOP-ACT"))
                         (init-mask (or (%v8-eff-mask branch-mask loop-active)
                                        '(sb-simd-avx2:u32.8 #xFFFFFFFF))))
                     `(let ((,la ,init-mask))
                        (declare (type sb-simd-avx2:u32.8 ,la))
                        (loop for ,i-sym fixnum ,@(if (plusp step)
                                                      `(from ,start below ,end by ,step)
                                                      `(downfrom ,start above ,end by ,(- step)))
                              do (when (zerop (sb-simd-avx2:u32.8-movemask ,la))
                                   (return))
                                 ,(%v8-lower-stmt-seq body inner-vmap nil la
                                                      (lambda (ig) (declare (ignore ig)) nil)))))
                   `(loop for ,i-sym fixnum ,@(if (plusp step)
                                                  `(from ,start below ,end by ,step)
                                                  `(downfrom ,start above ,end by ,(- step)))
                          do ,(%v8-lower-stmt-seq body inner-vmap branch-mask loop-active
                                                  (lambda (ig) (declare (ignore ig)) nil))))))
         `(progn
            ,loop-form
            ,(funcall cont nil)))))

    (ir-break
     (unless loop-active
       (error "SIMD8 IR-BREAK outside breakable loop"))
     (let ((eff (%v8-eff-mask branch-mask loop-active)))
       `(progn
          (setf ,loop-active (sb-simd-avx2:u32.8-andc1 ,eff ,loop-active))
          ,(funcall cont nil))))))

;;; ---------------------------------------------------------------------------
;;; 5. 8-Pixel-at-Once Packed Store (32 bytes / 1 VMOVDQU) & Kernel Compiler
;;; ---------------------------------------------------------------------------

(defun %v8-store-8-pixels (sap-sym off-sym r-sym g-sym b-sym a-sym premul-p)
  "Pack 8 clamped f32.8 R,G,B,A pixels into 32 bytes and write with a single VMOVDQU."
  (let ((c0 (gensym "V8C0")) (c1 (gensym "V8C1")) (c2 (gensym "V8C2")) (c3 (gensym "V8C3"))
        (pix (gensym "V8PIX"))
        (scale '(sb-simd-avx2:f32.8 255.0f0))
        (half  '(sb-simd-avx2:f32.8 0.5f0)))
    (flet ((to-u8 (val-expr)
             `(sb-simd-avx2:s32.8-from-f32.8
               (sb-simd-avx2:f32.8-truncate
                (sb-simd-fma:f32.8-fmadd ,val-expr ,scale ,half)))))
      (if premul-p
          `(let* ((,c0 ,(to-u8 `(sb-simd-avx2:f32.8* ,b-sym ,a-sym)))
                  (,c1 ,(to-u8 `(sb-simd-avx2:f32.8* ,g-sym ,a-sym)))
                  (,c2 ,(to-u8 `(sb-simd-avx2:f32.8* ,r-sym ,a-sym)))
                  (,c3 ,(to-u8 a-sym))
                  (,pix (sb-simd-avx2:s32.8-or
                         (sb-simd-avx2:s32.8-or ,c0 (sb-simd-avx2:s32.8-shiftl ,c1 8))
                         (sb-simd-avx2:s32.8-or (sb-simd-avx2:s32.8-shiftl ,c2 16)
                                                (sb-simd-avx2:s32.8-shiftl ,c3 24)))))
             (declare (type sb-simd-avx2:s32.8 ,c0 ,c1 ,c2 ,c3 ,pix))
             (setf (sb-simd-avx2:u8.32-sap-ref ,sap-sym ,off-sym) (%v8-s32->u8 ,pix)))
          `(let* ((,c0 ,(to-u8 r-sym))
                  (,c1 ,(to-u8 g-sym))
                  (,c2 ,(to-u8 b-sym))
                  (,c3 ,(to-u8 a-sym))
                  (,pix (sb-simd-avx2:s32.8-or
                         (sb-simd-avx2:s32.8-or ,c0 (sb-simd-avx2:s32.8-shiftl ,c1 8))
                         (sb-simd-avx2:s32.8-or (sb-simd-avx2:s32.8-shiftl ,c2 16)
                                                (sb-simd-avx2:s32.8-shiftl ,c3 24)))))
             (declare (type sb-simd-avx2:s32.8 ,c0 ,c1 ,c2 ,c3 ,pix))
             (setf (sb-simd-avx2:u8.32-sap-ref ,sap-sym ,off-sym) (%v8-s32->u8 ,pix)))))))

(defun %simd8-compile-sap-fn (hoisted-bindings pixel-ir ctx uniform-specs ref-vars called-fns)
  "Compile an 8-wide AVX2+FMA stripe scanline renderer when vectorizable, else return NIL."
  (unless (%simd8-vectorizable-p hoisted-bindings pixel-ir uniform-specs ref-vars called-fns)
    (return-from %simd8-compile-sap-fn nil))
  (let* ((u-res-0 (gensym "URES-X")) (u-res-1 (gensym "URES-Y"))
         (inv-w (gensym "INV-W")) (inv-h (gensym "INV-H"))
         (u-time-sym (gensym "UTIME")) (u-scale-sym (gensym "USCALE"))
         (ualist-sym (gensym "UNIFORMS"))
         (base-vmap (make-hash-table :test #'equal))
         (mutated (%collect-mutated-vars pixel-ir))
         (uv-mutated (gethash "uv" mutated))
         (fc-mutated (gethash "frag_coord" mutated))
         (mrt-outputs (compile-ctx-outputs ctx))
         (empty-fn-map (make-hash-table :test #'eq)))
    (setf (gethash "u_resolution" base-vmap) (list u-res-0 u-res-1)
          (gethash "u_time" base-vmap) (list u-time-sym)
          (gethash "u_scale" base-vmap) (list u-scale-sym))
    (multiple-value-bind (unif-bindings unif-decls)
        (%sra-build-uniform-unpack-bindings uniform-specs ualist-sym ref-vars base-vmap)
      (let* ((sap-sym (gensym "SAP"))
             (pw-sym (gensym "PW")) (ph-sym (gensym "PH"))
             (y0-sym (gensym "Y0")) (y1-sym (gensym "Y1"))
             (st-sym (gensym "STRIDE")) (bo-sym (gensym "BYTE-OFF"))
             (ds-sym (gensym "DS")) (pm-sym (gensym "PREMUL"))
             (t-sym (gensym "TIME")) (s-sym (gensym "SCALE"))
             (py-sym (gensym "PY")) (px-sym (gensym "PX"))
             (pw8-sym (gensym "PW8"))
             (row-off (gensym "ROW-OFF")) (off-sym (gensym "OFF"))
             (xf-s (gensym "XF")) (yf-s (gensym "YF"))
             (uvx-s (gensym "UVX")) (uvy-s (gensym "UVY"))
             (rr-s (gensym "R")) (gg-s (gensym "G")) (bb-s (gensym "B")) (aa-s (gensym "A"))
             (pix-s (gensym "PIX"))
             ;; SIMD loop variables
             (v-xf (gensym "VXF")) (v-yf (gensym "VYF"))
             (v-uvx (gensym "VUVX")) (v-uvy (gensym "VUVY"))
             (v-xf0 (gensym "VXF0")) (v-step-x (gensym "VSTEPX"))
             (v-inv-w (gensym "VINVW"))
             (vr (gensym "VR")) (vg (gensym "VG")) (vb (gensym "VB")) (va (gensym "VA")))
        (labels
            ((build-frame-splats (scalar-frame-vmap)
               ;; Splat every scalar uniform/hoisted frame variable once per stripe!
               (let ((splat-bindings nil)
                     (splat-decls nil)
                     (v8-frame-vmap (make-hash-table :test #'equal)))
                 (maphash
                  (lambda (name s-syms)
                    (when (gethash name ref-vars)
                      (let* ((is-bool
                               (or (let ((u (find name uniform-specs :key #'shader-uniform-glsl-name :test #'string=)))
                                     (and u (%v8-bool-gen-p (shader-uniform-type u))))
                                   (let ((hb (find name hoisted-bindings :key #'second :test #'string=)))
                                     (and hb (%v8-bool-gen-p (third hb))))))
                             (v-syms (loop for s in s-syms
                                           collect (gensym (format nil "VS-~A-" (symbol-name s))))))
                        (setf (gethash name v8-frame-vmap) v-syms)
                        (loop for vs in v-syms for ss in s-syms do
                          (if is-bool
                              (progn
                                (push `(,vs (if ,ss (sb-simd-avx2:u32.8 #xFFFFFFFF) (sb-simd-avx2:u32.8 0)))
                                      splat-bindings)
                                (push `(type sb-simd-avx2:u32.8 ,vs) splat-decls))
                              (progn
                                (push `(,vs (sb-simd-avx2:f32.8 ,ss)) splat-bindings)
                                (push `(type sb-simd-avx2:f32.8 ,vs) splat-decls)))))))
                  scalar-frame-vmap)
                 (values (nreverse splat-bindings) (nreverse splat-decls) v8-frame-vmap)))

             (emit-v8-packet (v8-frame-vmap premul-const)
               (let ((pvmap (make-hash-table :test #'equal)))
                 (maphash (lambda (k v) (setf (gethash k pvmap) v)) v8-frame-vmap)
                 (let* ((uv0 (if uv-mutated (gensym "VUV-X") v-uvx))
                        (uv1 (if uv-mutated (gensym "VUV-Y") v-uvy))
                        (fc0 (if fc-mutated (gensym "VFC-X") v-xf))
                        (fc1 (if fc-mutated (gensym "VFC-Y") v-yf))
                        (out-bindings nil)
                        (first-out-syms nil))
                   (setf (gethash "uv" pvmap) (list uv0 uv1)
                         (gethash "frag_coord" pvmap) (list fc0 fc1))
                   (dolist (o mrt-outputs)
                     (let* ((oglsl (second o))
                            (osyms (%v8-fresh-syms oglsl :vec4)))
                       (unless first-out-syms (setf first-out-syms osyms))
                       (setf (gethash oglsl pvmap) osyms)
                       (dolist (s osyms)
                         (push `(,s (sb-simd-avx2:f32.8 0.0f0)) out-bindings))))
                   (setf out-bindings (nreverse out-bindings))
                   (flet ((finish-rgba (r g b a)
                            `(let ((,vr (%v8-clamp ,r (sb-simd-avx2:f32.8 0.0f0) (sb-simd-avx2:f32.8 1.0f0)))
                                   (,vg (%v8-clamp ,g (sb-simd-avx2:f32.8 0.0f0) (sb-simd-avx2:f32.8 1.0f0)))
                                   (,vb (%v8-clamp ,b (sb-simd-avx2:f32.8 0.0f0) (sb-simd-avx2:f32.8 1.0f0)))
                                   (,va (%v8-clamp ,a (sb-simd-avx2:f32.8 0.0f0) (sb-simd-avx2:f32.8 1.0f0))))
                               (declare (type sb-simd-avx2:f32.8 ,vr ,vg ,vb ,va))
                               ,(%v8-store-8-pixels sap-sym off-sym vr vg vb va premul-const))))
                     (let* ((body-form
                              (if mrt-outputs
                                  (%v8-lower pixel-ir pvmap nil nil
                                             (lambda (ig)
                                               (declare (ignore ig))
                                               (destructuring-bind (r g b a) first-out-syms
                                                 (finish-rgba r g b a))))
                                  (%v8-lower pixel-ir pvmap nil nil
                                             (lambda (vals)
                                               (destructuring-bind (r g b a) vals
                                                 (finish-rgba r g b a))))))
                            (mut-bindings
                              (append (when uv-mutated `((,uv0 ,v-uvx) (,uv1 ,v-uvy)))
                                      (when fc-mutated `((,fc0 ,v-xf) (,fc1 ,v-yf)))
                                      out-bindings)))
                       (if mut-bindings
                           `(let ,mut-bindings
                              (declare (type sb-simd-avx2:f32.8 ,@(mapcar #'first mut-bindings)))
                              ,body-form)
                           body-form))))))

             (emit-scalar-tail (scalar-frame-vmap premul-const)
               (let ((pvmap (make-hash-table :test #'equal)))
                 (maphash (lambda (k v) (setf (gethash k pvmap) v)) scalar-frame-vmap)
                 (let* ((uv0 (if uv-mutated (gensym "SUV-X") uvx-s))
                        (uv1 (if uv-mutated (gensym "SUV-Y") uvy-s))
                        (fc0 (if fc-mutated (gensym "SFC-X") xf-s))
                        (fc1 (if fc-mutated (gensym "SFC-Y") yf-s))
                        (out-bindings nil)
                        (first-out-syms nil))
                   (setf (gethash "uv" pvmap) (list uv0 uv1)
                         (gethash "frag_coord" pvmap) (list fc0 fc1))
                   (dolist (o mrt-outputs)
                     (let* ((oglsl (second o))
                            (osyms (%sra-fresh-syms oglsl :vec4)))
                       (unless first-out-syms (setf first-out-syms osyms))
                       (setf (gethash oglsl pvmap) osyms)
                       (dolist (s osyms) (push `(,s 0.0f0) out-bindings))))
                   (setf out-bindings (nreverse out-bindings))
                   (flet ((finish-s (r g b a)
                            `(let ((,rr-s (%sf-clamp ,r 0.0f0 1.0f0))
                                   (,gg-s (%sf-clamp ,g 0.0f0 1.0f0))
                                   (,bb-s (%sf-clamp ,b 0.0f0 1.0f0))
                                   (,aa-s (%sf-clamp ,a 0.0f0 1.0f0)))
                               (declare (type single-float ,rr-s ,gg-s ,bb-s ,aa-s))
                               (let ((,pix-s ,(%sra-pack-pixel-u32 rr-s gg-s bb-s aa-s premul-const)))
                                 (declare (type (unsigned-byte 32) ,pix-s))
                                 ,(%sra-write-pixel-u32 sap-sym off-sym pix-s)))))
                     (let* ((body-form
                              (if mrt-outputs
                                  (%sra-lower pixel-ir pvmap empty-fn-map
                                              (lambda (ig)
                                                (declare (ignore ig))
                                                (destructuring-bind (r g b a) first-out-syms
                                                  (finish-s r g b a))))
                                  (%sra-lower pixel-ir pvmap empty-fn-map
                                              (lambda (vals)
                                                (destructuring-bind (r g b a) vals
                                                  (finish-s r g b a))))))
                            (mut-bindings
                              (append (when uv-mutated `((,uv0 ,uvx-s) (,uv1 ,uvy-s)))
                                      (when fc-mutated `((,fc0 ,xf-s) (,fc1 ,yf-s)))
                                      out-bindings)))
                       (if mut-bindings
                           `(let ,mut-bindings
                              (declare (type single-float ,@(mapcar #'first mut-bindings)))
                              ,body-form)
                           body-form)))))))

          (let ((sap-lambda
                  `(lambda (,sap-sym ,pw-sym ,ph-sym ,y0-sym ,y1-sym ,st-sym ,bo-sym ,ds-sym ,pm-sym
                            ,t-sym ,s-sym ,ualist-sym)
                     (declare (type sb-sys:system-area-pointer ,sap-sym)
                              (type fixnum ,pw-sym ,ph-sym ,y0-sym ,y1-sym ,st-sym ,bo-sym ,ds-sym)
                              (type single-float ,t-sym ,s-sym)
                              (ignore ,ds-sym)
                              (optimize (speed 3) (safety 0)))
                     (let* ((,u-res-0 (float (max 1 ,pw-sym) 1.0f0))
                            (,u-res-1 (float (max 1 ,ph-sym) 1.0f0))
                            (,inv-w (/ 1.0f0 ,u-res-0))
                            (,inv-h (/ 1.0f0 ,u-res-1))
                            (,u-time-sym ,t-sym)
                            (,u-scale-sym ,s-sym)
                            (,pw8-sym (the fixnum (logand ,pw-sym -8)))
                            ,@unif-bindings)
                       (declare (type single-float ,u-res-0 ,u-res-1 ,inv-w ,inv-h ,u-time-sym ,u-scale-sym)
                                (type fixnum ,pw8-sym)
                                ,@unif-decls
                                (ignorable ,u-res-0 ,u-res-1 ,inv-w ,inv-h ,u-time-sym ,u-scale-sym
                                           ,@(mapcar #'first unif-bindings)))
                       ,(%sra-lower-bindings
                         hoisted-bindings base-vmap empty-fn-map
                         (lambda (scalar-frame-vmap)
                           (multiple-value-bind (splat-bindings splat-decls v8-frame-vmap)
                               (build-frame-splats scalar-frame-vmap)
                             (flet ((make-scanline (premul-const)
                                      `(loop for ,py-sym fixnum from ,y0-sym below ,y1-sym do
                                         (let* ((,row-off (the fixnum (+ ,bo-sym (the fixnum (* ,py-sym ,st-sym)))))
                                                (,yf-s (+ (float ,py-sym 1.0f0) 0.5f0))
                                                (,uvy-s (* ,yf-s ,inv-h))
                                                (,v-yf (sb-simd-avx2:f32.8 ,yf-s))
                                                (,v-uvy (sb-simd-avx2:f32.8 ,uvy-s))
                                                (,v-xf ,v-xf0))
                                           (declare (type fixnum ,row-off)
                                                    (type single-float ,yf-s ,uvy-s)
                                                    (type sb-simd-avx2:f32.8 ,v-yf ,v-uvy ,v-xf)
                                                    (ignorable ,yf-s ,uvy-s ,v-yf ,v-uvy ,v-xf))
                                           ;; 8-wide AVX2+FMA packet loop
                                           (loop for ,px-sym fixnum from 0 below ,pw8-sym by 8 do
                                             (let ((,off-sym (the fixnum (+ ,row-off (the fixnum (ash ,px-sym 2)))))
                                                   (,v-uvx (sb-simd-avx2:f32.8* ,v-xf ,v-inv-w)))
                                               (declare (type fixnum ,off-sym)
                                                        (type sb-simd-avx2:f32.8 ,v-uvx)
                                                        (ignorable ,v-uvx))
                                               ,(emit-v8-packet v8-frame-vmap premul-const)
                                               (setf ,v-xf (sb-simd-avx2:f32.8+ ,v-xf ,v-step-x))))
                                           ;; Scalar SRA tail loop for remaining (width mod 8) pixels
                                           (loop for ,px-sym fixnum from ,pw8-sym below ,pw-sym do
                                             (let* ((,xf-s (+ (float ,px-sym 1.0f0) 0.5f0))
                                                    (,uvx-s (* ,xf-s ,inv-w))
                                                    (,off-sym (the fixnum (+ ,row-off (the fixnum (ash ,px-sym 2))))))
                                               (declare (type single-float ,xf-s ,uvx-s)
                                                        (type fixnum ,off-sym)
                                                        (ignorable ,xf-s ,uvx-s))
                                               ,(emit-scalar-tail scalar-frame-vmap premul-const)))))))
                               `(let* ((,v-xf0 (sb-simd-avx2:make-f32.8 0.5f0 1.5f0 2.5f0 3.5f0
                                                                       4.5f0 5.5f0 6.5f0 7.5f0))
                                       (,v-inv-w (sb-simd-avx2:f32.8 ,inv-w))
                                       (,v-step-x (sb-simd-avx2:f32.8 8.0f0))
                                       ,@splat-bindings)
                                  (declare (type sb-simd-avx2:f32.8 ,v-xf0 ,v-inv-w ,v-step-x)
                                           ,@splat-decls
                                           (ignorable ,v-xf0 ,v-inv-w ,v-step-x
                                                      ,@(mapcar #'first splat-bindings)))
                                  (if ,pm-sym
                                      ,(make-scanline t)
                                      ,(make-scanline nil)))))))
                       ,sap-sym))))
            (handler-bind ((style-warning #'muffle-warning)
                           (sb-ext:compiler-note #'muffle-warning))
              (compile nil sap-lambda))))))))

;; Register AVX2+FMA backend hook on x86-64 hosts with FMA
(when (%x86-64-fma-available-p)
  (setf *cpu-simd-compiler-hook* #'%simd8-compile-sap-fn))

) ; #+glisp-sb-simd
