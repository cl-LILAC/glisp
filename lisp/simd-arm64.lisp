;;;; glisp — ARM64 NEON 4-wide SoA SIMD packet CPU shader backend (MNT Reform / aarch64)
;;;; Compiles vectorized shader IR into unboxed 128-bit NEON V0..V31 scanline
;;;; kernels using SBCL's sb-simd-neon contrib and 0-cycle ARM64 bitcast VOPs,
;;;; with fast minimax SIMD transcendentals (v4-sin/v4-cos/v4-exp/v4-log/v4-atan),
;;;; ISPC-style masked control flow with UMAXV warp early-out, and 4-pixel-at-once
;;;; 16-byte STR stores.

(in-package #:glisp)

#+(and arm64 glisp-sb-simd-neon)
(progn

;;; ---------------------------------------------------------------------------
;;; 1. 0-Cycle ARM64 NEON Register Reinterpretation VOPs (Q-reg <-> Q-reg)
;;; ---------------------------------------------------------------------------

(eval-when (:compile-toplevel :load-toplevel :execute)
  (sb-c:defknown %v4-f32->s32 (sb-simd-neon:f32.4) sb-simd-neon:s32.4
      (sb-c:movable sb-c:flushable sb-c:always-translatable)
    :overwrite-fndb-silently t)
  (sb-c:defknown %v4-s32->f32 (sb-simd-neon:s32.4) sb-simd-neon:f32.4
      (sb-c:movable sb-c:flushable sb-c:always-translatable)
    :overwrite-fndb-silently t)
  (sb-c:defknown %v4-f32->u32 (sb-simd-neon:f32.4) sb-simd-neon:u32.4
      (sb-c:movable sb-c:flushable sb-c:always-translatable)
    :overwrite-fndb-silently t)
  (sb-c:defknown %v4-u32->f32 (sb-simd-neon:u32.4) sb-simd-neon:f32.4
      (sb-c:movable sb-c:flushable sb-c:always-translatable)
    :overwrite-fndb-silently t)
  (sb-c:defknown %v4-s32->u32 (sb-simd-neon:s32.4) sb-simd-neon:u32.4
      (sb-c:movable sb-c:flushable sb-c:always-translatable)
    :overwrite-fndb-silently t)
  (sb-c:defknown %v4-u32->s32 (sb-simd-neon:u32.4) sb-simd-neon:s32.4
      (sb-c:movable sb-c:flushable sb-c:always-translatable)
    :overwrite-fndb-silently t)
  (sb-c:defknown %v4-s32->u8 (sb-simd-neon:s32.4) sb-simd-neon:u8.16
      (sb-c:movable sb-c:flushable sb-c:always-translatable)
    :overwrite-fndb-silently t)

  (macrolet ((def-v4-bitcast (name arg-sc arg-ptype res-sc res-ptype)
               `(sb-c:define-vop (,name)
                  (:translate ,name)
                  (:policy :fast-safe)
                  (:args (x :scs (,arg-sc) :target r))
                  (:arg-types ,arg-ptype)
                  (:results (r :scs (,res-sc)))
                  (:result-types ,res-ptype)
                  (:generator 0
                    (unless (sb-c:location= r x)
                      (sb-assem:inst sb-arm64-asm::mov r x :16b))))))
    (def-v4-bitcast %v4-f32->s32 sb-vm::single-neon-reg sb-kernel:simd-pack-single
                    sb-vm::int-neon-reg sb-vm::simd-pack-sb32)
    (def-v4-bitcast %v4-s32->f32 sb-vm::int-neon-reg sb-vm::simd-pack-sb32
                    sb-vm::single-neon-reg sb-kernel:simd-pack-single)
    (def-v4-bitcast %v4-f32->u32 sb-vm::single-neon-reg sb-kernel:simd-pack-single
                    sb-vm::int-neon-reg sb-vm::simd-pack-ub32)
    (def-v4-bitcast %v4-u32->f32 sb-vm::int-neon-reg sb-vm::simd-pack-ub32
                    sb-vm::single-neon-reg sb-kernel:simd-pack-single)
    (def-v4-bitcast %v4-s32->u32 sb-vm::int-neon-reg sb-vm::simd-pack-sb32
                    sb-vm::int-neon-reg sb-vm::simd-pack-ub32)
    (def-v4-bitcast %v4-u32->s32 sb-vm::int-neon-reg sb-vm::simd-pack-ub32
                    sb-vm::int-neon-reg sb-vm::simd-pack-sb32)
    (def-v4-bitcast %v4-s32->u8 sb-vm::int-neon-reg sb-vm::simd-pack-sb32
                    sb-vm::int-neon-reg sb-vm::simd-pack-ub8)))

(defun %arm64-neon-available-p ()
  "Return T when the current ARM64 CPU supports NEON via sb-simd-neon."
  (sb-simd:instruction-set-case
    (:neon t)
    (:arm64 nil)))

;;; ---------------------------------------------------------------------------
;;; 2. 4-Wide ARM64 NEON Inline Primitives & High-Accuracy Transcendentals
;;; ---------------------------------------------------------------------------

(declaim (sb-ext:muffle-conditions sb-ext:compiler-note))

(declaim (inline %v4-fmadd %v4-fnmadd %v4-round %v4-floor %v4-ceil %v4-trunc
                 %v4-div %v4-sign %v4-fract %v4-mod %v4-clamp %v4-mix
                 %v4-step %v4-smoothstep %v4-sqrt %v4-inversesqrt
                 %v4-radians %v4-degrees %v4-sin %v4-cos %v4-tan
                 %v4-exp2 %v4-exp %v4-log %v4-log2 %v4-pow
                 %v4-sinh %v4-cosh %v4-tanh %v4-atan1 %v4-atan2 %v4-asin %v4-acos
                 %v4-mask-any-p))

(defun %v4-mask-any-p (m)
  (declare (type sb-simd-neon:u32.4 m) (optimize (speed 3) (safety 0)))
  (not (zerop (sb-simd-neon:u32.4-horizontal-max m))))

(defun %v4-fmadd (a b c)
  (declare (type sb-simd-neon:f32.4 a b c) (optimize (speed 3) (safety 0)))
  (sb-simd-neon:f32.4+ (sb-simd-neon:f32.4* a b) c))

(defun %v4-fnmadd (a b c)
  (declare (type sb-simd-neon:f32.4 a b c) (optimize (speed 3) (safety 0)))
  (sb-simd-neon:f32.4- c (sb-simd-neon:f32.4* a b)))

(defun %v4-round (x)
  "IEEE-754 4-wide round-to-nearest-even via FCVTNS.4S + SCVTF.4S (guarded at 2^23)."
  (declare (type sb-simd-neon:f32.4 x) (optimize (speed 3) (safety 0)))
  (let* ((small (sb-simd-neon:f32.4< (sb-simd-neon:f32.4-abs x) (sb-simd-neon:f32.4 8388608.0f0)))
         (safe-x (sb-simd-neon:f32.4-if small x (sb-simd-neon:f32.4 0.0f0)))
         (r (sb-simd-neon:f32.4-from-s32.4 (sb-simd-neon:s32.4-from-f32.4 safe-x))))
    (sb-simd-neon:f32.4-if small r x)))

(defun %v4-floor (x)
  (declare (type sb-simd-neon:f32.4 x) (optimize (speed 3) (safety 0)))
  (let ((r (%v4-round x)))
    (sb-simd-neon:f32.4-if (sb-simd-neon:f32.4> r x)
                           (sb-simd-neon:f32.4- r (sb-simd-neon:f32.4 1.0f0))
                           r)))

(defun %v4-ceil (x)
  (declare (type sb-simd-neon:f32.4 x) (optimize (speed 3) (safety 0)))
  (let ((r (%v4-round x)))
    (sb-simd-neon:f32.4-if (sb-simd-neon:f32.4< r x)
                           (sb-simd-neon:f32.4+ r (sb-simd-neon:f32.4 1.0f0))
                           r)))

(defun %v4-trunc (x)
  (declare (type sb-simd-neon:f32.4 x) (optimize (speed 3) (safety 0)))
  (let* ((r (%v4-round x))
         (zero (sb-simd-neon:f32.4 0.0f0))
         (one (sb-simd-neon:f32.4 1.0f0))
         (pos-r (sb-simd-neon:f32.4-if (sb-simd-neon:f32.4> r x) (sb-simd-neon:f32.4- r one) r))
         (neg-r (sb-simd-neon:f32.4-if (sb-simd-neon:f32.4< r x) (sb-simd-neon:f32.4+ r one) r)))
    (sb-simd-neon:f32.4-if (sb-simd-neon:f32.4>= x zero) pos-r neg-r)))

(defun %v4-div (a b)
  (declare (type sb-simd-neon:f32.4 a b) (optimize (speed 3) (safety 0)))
  (let* ((small (sb-simd-neon:f32.4< (sb-simd-neon:f32.4-abs b) (sb-simd-neon:f32.4 1.0f-12)))
         (safe-b (sb-simd-neon:f32.4-if small (sb-simd-neon:f32.4 1.0f0) b)))
    (sb-simd-neon:f32.4-if small (sb-simd-neon:f32.4 0.0f0) (sb-simd-neon:f32.4/ a safe-b))))

(defun %v4-sign (x)
  (declare (type sb-simd-neon:f32.4 x) (optimize (speed 3) (safety 0)))
  (let ((zero (sb-simd-neon:f32.4 0.0f0)))
    (sb-simd-neon:f32.4-if
     (sb-simd-neon:f32.4> x zero)
     (sb-simd-neon:f32.4 1.0f0)
     (sb-simd-neon:f32.4-if (sb-simd-neon:f32.4< x zero)
                            (sb-simd-neon:f32.4 -1.0f0)
                            zero))))

(defun %v4-fract (x)
  (declare (type sb-simd-neon:f32.4 x) (optimize (speed 3) (safety 0)))
  (sb-simd-neon:f32.4- x (%v4-floor x)))

(defun %v4-mod (x y)
  (declare (type sb-simd-neon:f32.4 x y) (optimize (speed 3) (safety 0)))
  (let* ((small (sb-simd-neon:f32.4< (sb-simd-neon:f32.4-abs y) (sb-simd-neon:f32.4 1.0f-12)))
         (safe-y (sb-simd-neon:f32.4-if small (sb-simd-neon:f32.4 1.0f0) y)))
    (sb-simd-neon:f32.4-if
     small
     (sb-simd-neon:f32.4 0.0f0)
     (%v4-fnmadd safe-y (%v4-floor (sb-simd-neon:f32.4/ x safe-y)) x))))

(defun %v4-clamp (x lo hi)
  (declare (type sb-simd-neon:f32.4 x lo hi) (optimize (speed 3) (safety 0)))
  (sb-simd-neon:f32.4-min hi (sb-simd-neon:f32.4-max lo x)))

(defun %v4-mix (a b u)
  (declare (type sb-simd-neon:f32.4 a b u) (optimize (speed 3) (safety 0)))
  (%v4-fmadd (sb-simd-neon:f32.4- b a) u a))

(defun %v4-step (edge x)
  (declare (type sb-simd-neon:f32.4 edge x) (optimize (speed 3) (safety 0)))
  (sb-simd-neon:f32.4-if (sb-simd-neon:f32.4< x edge)
                         (sb-simd-neon:f32.4 0.0f0)
                         (sb-simd-neon:f32.4 1.0f0)))

(defun %v4-smoothstep (e0 e1 x)
  (declare (type sb-simd-neon:f32.4 e0 e1 x) (optimize (speed 3) (safety 0)))
  (let* ((d (sb-simd-neon:f32.4- e1 e0))
         (small (sb-simd-neon:f32.4< (sb-simd-neon:f32.4-abs d) (sb-simd-neon:f32.4 1.0f-12)))
         (safe-d (sb-simd-neon:f32.4-if small (sb-simd-neon:f32.4 1.0f0) d))
         (u (%v4-clamp (sb-simd-neon:f32.4-if small
                                              (sb-simd-neon:f32.4 0.0f0)
                                              (sb-simd-neon:f32.4/ (sb-simd-neon:f32.4- x e0) safe-d))
                       (sb-simd-neon:f32.4 0.0f0)
                       (sb-simd-neon:f32.4 1.0f0)))
         (u2 (sb-simd-neon:f32.4* u u)))
    (sb-simd-neon:f32.4* u2 (%v4-fnmadd (sb-simd-neon:f32.4 2.0f0) u (sb-simd-neon:f32.4 3.0f0)))))

(defun %v4-sqrt (x)
  (declare (type sb-simd-neon:f32.4 x) (optimize (speed 3) (safety 0)))
  (sb-simd-neon:f32.4-sqrt (sb-simd-neon:f32.4-max (sb-simd-neon:f32.4 0.0f0) x)))

(defun %v4-inversesqrt (x)
  (declare (type sb-simd-neon:f32.4 x) (optimize (speed 3) (safety 0)))
  (sb-simd-neon:f32.4/ (sb-simd-neon:f32.4 1.0f0)
                       (sb-simd-neon:f32.4-sqrt (sb-simd-neon:f32.4-max (sb-simd-neon:f32.4 1.0f-12) x))))

(defun %v4-radians (x)
  (declare (type sb-simd-neon:f32.4 x) (optimize (speed 3) (safety 0)))
  (sb-simd-neon:f32.4* x (sb-simd-neon:f32.4 0.017453292519943295f0)))

(defun %v4-degrees (x)
  (declare (type sb-simd-neon:f32.4 x) (optimize (speed 3) (safety 0)))
  (sb-simd-neon:f32.4* x (sb-simd-neon:f32.4 57.29577951308232f0)))

(defun %v4-sin (x)
  "4-wide ARM64 NEON sin(x): 3-term Cody-Waite pi/2 reduction + Cephes minimax (< 6e-8 err)."
  (declare (type sb-simd-neon:f32.4 x) (optimize (speed 3) (safety 0)))
  (let* ((q (sb-simd-neon:s32.4-from-f32.4 (sb-simd-neon:f32.4* x (sb-simd-neon:f32.4 0.6366197723675814f0))))
         (y (sb-simd-neon:f32.4-from-s32.4 q))
         (r (%v4-fnmadd y (sb-simd-neon:f32.4 1.5708008f0) x))
         (r (%v4-fnmadd y (sb-simd-neon:f32.4 -4.4703484f-6) r))
         (r (%v4-fnmadd y (sb-simd-neon:f32.4 1.5893255f-8) r))
         (r2 (sb-simd-neon:f32.4* r r))
         (sp (%v4-fmadd r2 (sb-simd-neon:f32.4 2.6019031f-6) (sb-simd-neon:f32.4 -1.9807418f-4)))
         (sp (%v4-fmadd r2 sp (sb-simd-neon:f32.4 8.3330255f-3)))
         (sp (%v4-fmadd r2 sp (sb-simd-neon:f32.4 -1.6666657f-1)))
         (sp (%v4-fmadd (sb-simd-neon:f32.4* r r2) sp r))
         (cp (%v4-fmadd r2 (sb-simd-neon:f32.4 2.4433157f-5) (sb-simd-neon:f32.4 -1.3887316f-3)))
         (cp (%v4-fmadd r2 cp (sb-simd-neon:f32.4 4.1666646f-2)))
         (cp (%v4-fmadd r2 cp (sb-simd-neon:f32.4 -0.5f0)))
         (cp (%v4-fmadd r2 cp (sb-simd-neon:f32.4 1.0f0)))
         ;; NEON BSL selects per-bit, so expand bit 0 to all 32 bits via arithmetic right shift!
         (use-cos (%v4-s32->u32 (sb-simd-neon:s32.4-shiftr (sb-simd-neon:s32.4-shiftl q 31) 31)))
         (neg-bits (%v4-u32->f32
                    (sb-simd-neon:u32.4-and (%v4-s32->u32 (sb-simd-neon:s32.4-shiftl q 30))
                                            (sb-simd-neon:u32.4 #x80000000)))))
    (sb-simd-neon:f32.4-xor (sb-simd-neon:f32.4-if use-cos cp sp) neg-bits)))

(defun %v4-cos (x)
  "4-wide ARM64 NEON cos(x): 3-term Cody-Waite pi/2 reduction + quadrant shift q+1."
  (declare (type sb-simd-neon:f32.4 x) (optimize (speed 3) (safety 0)))
  (let* ((q0 (sb-simd-neon:s32.4-from-f32.4 (sb-simd-neon:f32.4* x (sb-simd-neon:f32.4 0.6366197723675814f0))))
         (y (sb-simd-neon:f32.4-from-s32.4 q0))
         (q (sb-simd-neon:s32.4+ q0 (sb-simd-neon:s32.4 1)))
         (r (%v4-fnmadd y (sb-simd-neon:f32.4 1.5708008f0) x))
         (r (%v4-fnmadd y (sb-simd-neon:f32.4 -4.4703484f-6) r))
         (r (%v4-fnmadd y (sb-simd-neon:f32.4 1.5893255f-8) r))
         (r2 (sb-simd-neon:f32.4* r r))
         (sp (%v4-fmadd r2 (sb-simd-neon:f32.4 2.6019031f-6) (sb-simd-neon:f32.4 -1.9807418f-4)))
         (sp (%v4-fmadd r2 sp (sb-simd-neon:f32.4 8.3330255f-3)))
         (sp (%v4-fmadd r2 sp (sb-simd-neon:f32.4 -1.6666657f-1)))
         (sp (%v4-fmadd (sb-simd-neon:f32.4* r r2) sp r))
         (cp (%v4-fmadd r2 (sb-simd-neon:f32.4 2.4433157f-5) (sb-simd-neon:f32.4 -1.3887316f-3)))
         (cp (%v4-fmadd r2 cp (sb-simd-neon:f32.4 4.1666646f-2)))
         (cp (%v4-fmadd r2 cp (sb-simd-neon:f32.4 -0.5f0)))
         (cp (%v4-fmadd r2 cp (sb-simd-neon:f32.4 1.0f0)))
         (use-cos (%v4-s32->u32 (sb-simd-neon:s32.4-shiftr (sb-simd-neon:s32.4-shiftl q 31) 31)))
         (neg-bits (%v4-u32->f32
                    (sb-simd-neon:u32.4-and (%v4-s32->u32 (sb-simd-neon:s32.4-shiftl q 30))
                                            (sb-simd-neon:u32.4 #x80000000)))))
    (sb-simd-neon:f32.4-xor (sb-simd-neon:f32.4-if use-cos cp sp) neg-bits)))

(defun %v4-tan (x)
  (declare (type sb-simd-neon:f32.4 x) (optimize (speed 3) (safety 0)))
  (%v4-div (%v4-sin x) (%v4-cos x)))

(defun %v4-exp2 (x)
  (declare (type sb-simd-neon:f32.4 x) (optimize (speed 3) (safety 0)))
  (let* ((xc (%v4-clamp x (sb-simd-neon:f32.4 -126.0f0) (sb-simd-neon:f32.4 127.0f0)))
         (ki (sb-simd-neon:s32.4-from-f32.4 xc))
         (k (sb-simd-neon:f32.4-from-s32.4 ki))
         (f (sb-simd-neon:f32.4- xc k))
         (p (%v4-fmadd f (sb-simd-neon:f32.4 1.3333558f-3) (sb-simd-neon:f32.4 9.6181291f-3)))
         (p (%v4-fmadd f p (sb-simd-neon:f32.4 5.5504109f-2)))
         (p (%v4-fmadd f p (sb-simd-neon:f32.4 2.4022651f-1)))
         (p (%v4-fmadd f p (sb-simd-neon:f32.4 6.9314718f-1)))
         (p (%v4-fmadd f p (sb-simd-neon:f32.4 1.0f0)))
         (scale (%v4-s32->f32 (sb-simd-neon:s32.4-shiftl (sb-simd-neon:s32.4+ ki (sb-simd-neon:s32.4 127)) 23))))
    (sb-simd-neon:f32.4-if (sb-simd-neon:f32.4< x (sb-simd-neon:f32.4 -126.0f0))
                           (sb-simd-neon:f32.4 0.0f0)
                           (sb-simd-neon:f32.4* p scale))))

(defun %v4-exp (x)
  (declare (type sb-simd-neon:f32.4 x) (optimize (speed 3) (safety 0)))
  (let* ((xc (%v4-clamp x (sb-simd-neon:f32.4 -87.3f0) (sb-simd-neon:f32.4 88.0f0)))
         (ki (sb-simd-neon:s32.4-from-f32.4 (sb-simd-neon:f32.4* xc (sb-simd-neon:f32.4 1.4426950408889634f0))))
         (k (sb-simd-neon:f32.4-from-s32.4 ki))
         (r (%v4-fnmadd k (sb-simd-neon:f32.4 0.693359375f0) xc))
         (r (%v4-fnmadd k (sb-simd-neon:f32.4 -2.1219444f-4) r))
         (p (%v4-fmadd r (sb-simd-neon:f32.4 1.3888889f-3) (sb-simd-neon:f32.4 8.3333334f-3)))
         (p (%v4-fmadd r p (sb-simd-neon:f32.4 4.1666668f-2)))
         (p (%v4-fmadd r p (sb-simd-neon:f32.4 1.6666667f-1)))
         (p (%v4-fmadd r p (sb-simd-neon:f32.4 0.5f0)))
         (p (%v4-fmadd r p (sb-simd-neon:f32.4 1.0f0)))
         (p (%v4-fmadd r p (sb-simd-neon:f32.4 1.0f0)))
         (scale (%v4-s32->f32 (sb-simd-neon:s32.4-shiftl (sb-simd-neon:s32.4+ ki (sb-simd-neon:s32.4 127)) 23))))
    (sb-simd-neon:f32.4-if (sb-simd-neon:f32.4< x (sb-simd-neon:f32.4 -87.3f0))
                           (sb-simd-neon:f32.4 0.0f0)
                           (sb-simd-neon:f32.4* p scale))))

(defun %v4-log (x)
  (declare (type sb-simd-neon:f32.4 x) (optimize (speed 3) (safety 0)))
  (let* ((xc (sb-simd-neon:f32.4-max (sb-simd-neon:f32.4 1.0f-30) x))
         (bits (%v4-f32->s32 xc))
         (e (sb-simd-neon:f32.4-from-s32.4
             (sb-simd-neon:s32.4- (sb-simd-neon:s32.4-shiftr bits 23) (sb-simd-neon:s32.4 127))))
         (m (%v4-s32->f32
             (sb-simd-neon:s32.4-or (sb-simd-neon:s32.4-and bits (sb-simd-neon:s32.4 #x007FFFFF))
                                    (sb-simd-neon:s32.4 #x3F800000))))
         (big (sb-simd-neon:f32.4>= m (sb-simd-neon:f32.4 1.41421356f0)))
         (m (sb-simd-neon:f32.4-if big (sb-simd-neon:f32.4* m (sb-simd-neon:f32.4 0.5f0)) m))
         (e (sb-simd-neon:f32.4-if big (sb-simd-neon:f32.4+ e (sb-simd-neon:f32.4 1.0f0)) e))
         (u (sb-simd-neon:f32.4/ (sb-simd-neon:f32.4- m (sb-simd-neon:f32.4 1.0f0))
                                 (sb-simd-neon:f32.4+ m (sb-simd-neon:f32.4 1.0f0))))
         (u2 (sb-simd-neon:f32.4* u u))
         (p (%v4-fmadd u2 (sb-simd-neon:f32.4 0.11111111f0) (sb-simd-neon:f32.4 0.14285715f0)))
         (p (%v4-fmadd u2 p (sb-simd-neon:f32.4 0.2f0)))
         (p (%v4-fmadd u2 p (sb-simd-neon:f32.4 0.33333334f0)))
         (p (%v4-fmadd u2 p (sb-simd-neon:f32.4 1.0f0)))
         (ln-m (sb-simd-neon:f32.4* (sb-simd-neon:f32.4* (sb-simd-neon:f32.4 2.0f0) u) p)))
    (%v4-fmadd e (sb-simd-neon:f32.4 0.69314718f0) ln-m)))

(defun %v4-log2 (x)
  (declare (type sb-simd-neon:f32.4 x) (optimize (speed 3) (safety 0)))
  (sb-simd-neon:f32.4* (%v4-log x) (sb-simd-neon:f32.4 1.4426950408889634f0)))

(defun %v4-pow (a b)
  (declare (type sb-simd-neon:f32.4 a b) (optimize (speed 3) (safety 0)))
  (sb-simd-neon:f32.4-if (sb-simd-neon:f32.4<= a (sb-simd-neon:f32.4 0.0f0))
                         (sb-simd-neon:f32.4 0.0f0)
                         (%v4-exp (sb-simd-neon:f32.4* b (%v4-log a)))))

(defun %v4-sinh (x)
  (declare (type sb-simd-neon:f32.4 x) (optimize (speed 3) (safety 0)))
  (let ((ep (%v4-exp x))
        (em (%v4-exp (sb-simd-neon:f32.4-neg x))))
    (sb-simd-neon:f32.4* (sb-simd-neon:f32.4 0.5f0) (sb-simd-neon:f32.4- ep em))))

(defun %v4-cosh (x)
  (declare (type sb-simd-neon:f32.4 x) (optimize (speed 3) (safety 0)))
  (let ((ep (%v4-exp x))
        (em (%v4-exp (sb-simd-neon:f32.4-neg x))))
    (sb-simd-neon:f32.4* (sb-simd-neon:f32.4 0.5f0) (sb-simd-neon:f32.4+ ep em))))

(defun %v4-tanh (x)
  (declare (type sb-simd-neon:f32.4 x) (optimize (speed 3) (safety 0)))
  (let* ((e2 (%v4-exp (sb-simd-neon:f32.4* (sb-simd-neon:f32.4 2.0f0)
                                           (%v4-clamp x (sb-simd-neon:f32.4 -10.0f0) (sb-simd-neon:f32.4 10.0f0)))))
         (one (sb-simd-neon:f32.4 1.0f0)))
    (sb-simd-neon:f32.4/ (sb-simd-neon:f32.4- e2 one) (sb-simd-neon:f32.4+ e2 one))))

(defun %v4-atan1 (x)
  (declare (type sb-simd-neon:f32.4 x) (optimize (speed 3) (safety 0)))
  (let* ((sign (sb-simd-neon:f32.4-and x (sb-simd-neon:f32.4 -0.0f0)))
         (ax (sb-simd-neon:f32.4-abs x))
         (big (sb-simd-neon:f32.4> ax (sb-simd-neon:f32.4 1.0f0)))
         (z (sb-simd-neon:f32.4-if big (sb-simd-neon:f32.4/ (sb-simd-neon:f32.4 1.0f0) (sb-simd-neon:f32.4-max ax (sb-simd-neon:f32.4 1.0f0))) ax))
         (z2 (sb-simd-neon:f32.4* z z))
         (p (%v4-fmadd z2 (sb-simd-neon:f32.4 -0.01172120f0) (sb-simd-neon:f32.4 0.05265332f0)))
         (p (%v4-fmadd z2 p (sb-simd-neon:f32.4 -0.11643287f0)))
         (p (%v4-fmadd z2 p (sb-simd-neon:f32.4 0.19354346f0)))
         (p (%v4-fmadd z2 p (sb-simd-neon:f32.4 -0.33262347f0)))
         (p (%v4-fmadd z2 p (sb-simd-neon:f32.4 0.99997726f0)))
         (p (sb-simd-neon:f32.4* z p))
         (r (sb-simd-neon:f32.4-if big (sb-simd-neon:f32.4- (sb-simd-neon:f32.4 1.57079632679f0) p) p)))
    (sb-simd-neon:f32.4-xor r sign)))

(defun %v4-atan2 (y x)
  (declare (type sb-simd-neon:f32.4 y x) (optimize (speed 3) (safety 0)))
  (let* ((zero (sb-simd-neon:f32.4 0.0f0))
         (pi-v (sb-simd-neon:f32.4 3.14159265359f0))
         (pio2 (sb-simd-neon:f32.4 1.57079632679f0))
         (x-zero (sb-simd-neon:f32.4< (sb-simd-neon:f32.4-abs x) (sb-simd-neon:f32.4 1.0f-12)))
         (safe-x (sb-simd-neon:f32.4-if x-zero (sb-simd-neon:f32.4 1.0f0) x))
         (a (%v4-atan1 (sb-simd-neon:f32.4/ y safe-x)))
         (a-neg-x (sb-simd-neon:f32.4-if (sb-simd-neon:f32.4>= y zero)
                                         (sb-simd-neon:f32.4+ a pi-v)
                                         (sb-simd-neon:f32.4- a pi-v)))
         (a-norm (sb-simd-neon:f32.4-if (sb-simd-neon:f32.4< x zero) a-neg-x a))
         (a-xz (sb-simd-neon:f32.4-if (sb-simd-neon:f32.4> y zero)
                                      pio2
                                      (sb-simd-neon:f32.4-if (sb-simd-neon:f32.4< y zero)
                                                             (sb-simd-neon:f32.4-neg pio2)
                                                             zero))))
    (sb-simd-neon:f32.4-if x-zero a-xz a-norm)))

(defun %v4-asin (x)
  (declare (type sb-simd-neon:f32.4 x) (optimize (speed 3) (safety 0)))
  (let* ((xc (%v4-clamp x (sb-simd-neon:f32.4 -1.0f0) (sb-simd-neon:f32.4 1.0f0)))
         (d (%v4-sqrt (%v4-fnmadd xc xc (sb-simd-neon:f32.4 1.0f0)))))
    (%v4-atan2 xc d)))

(defun %v4-acos (x)
  (declare (type sb-simd-neon:f32.4 x) (optimize (speed 3) (safety 0)))
  (sb-simd-neon:f32.4- (sb-simd-neon:f32.4 1.57079632679f0) (%v4-asin x)))

(declaim (sb-ext:unmuffle-conditions sb-ext:compiler-note))

;;; ---------------------------------------------------------------------------
;;; 3. Vectorizability Analysis & 4-Wide SoA Packet Lowerer (ARM64 NEON)
;;; ---------------------------------------------------------------------------

(defun %v4-bool-gen-p (ty)
  (eq (%type-scalar-base ty) :bool))

(defparameter *simd4-supported-builtins*
  '(:abs :sign :floor :ceil :fract :trunc :round :radians :degrees
    :sin :cos :tan :asin :acos :atan :sinh :cosh :tanh
    :exp :log :exp2 :log2 :sqrt :inversesqrt
    :dfdx :dfdy :fwidth
    :min :max :mod :pow :step :clamp :mix :smoothstep
    :dot :length :distance :normalize :cross :reflect :refract :faceforward
    :any :all :transpose :determinant :inverse))

(defun %simd4-supported-value-type-p (ty)
  (or (%float-gen-type-p ty)
      (%matrix-type-p ty)
      (%v4-bool-gen-p ty)
      (eq ty :void)))

(defun %simd4-vectorizable-p (hoisted-bindings pixel-ir uniform-specs ref-vars called-fns)
  "Return T if the shader IR can be compiled to a 4-wide ARM64 NEON SoA kernel."
  (when (or (not (%arm64-neon-available-p))
            (plusp (hash-table-count called-fns)))
    (return-from %simd4-vectorizable-p nil))
  (dolist (u uniform-specs)
    (when (gethash (shader-uniform-glsl-name u) ref-vars)
      (unless (%simd4-supported-value-type-p (shader-uniform-type u))
        (return-from %simd4-vectorizable-p nil))))
  (dolist (hb hoisted-bindings)
    (unless (%simd4-supported-value-type-p (third hb))
      (return-from %simd4-vectorizable-p nil)))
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
                 (ir-lit (or (%simd4-supported-value-type-p (ir-node-type node))
                             (eq (ir-node-type node) :int)))
                 (ir-var (or (%simd4-supported-value-type-p (ir-node-type node))
                             (and (eq (ir-node-type node) :int)
                                  (gethash (ir-var-glsl-name node) loop-int-vars))))
                 (ir-break t)
                 ((or ir-continue ir-discard ir-while) nil)
                 (ir-unary (and (%simd4-supported-value-type-p (ir-node-type node))
                                (walk (ir-unary-arg node))))
                 (ir-binary
                  (let ((lt (ir-node-type (ir-binary-left node)))
                        (rt (ir-node-type (ir-binary-right node))))
                    (if (and (eq lt :int) (eq rt :int))
                        (and (member (ir-binary-op node) '(:add :sub :mul :lt :lte :gt :gte :eq :neq))
                             (int-expr-p (ir-binary-left node))
                             (int-expr-p (ir-binary-right node)))
                        (and (%simd4-supported-value-type-p (ir-node-type node))
                             (%simd4-supported-value-type-p lt)
                             (%simd4-supported-value-type-p rt)
                             (walk (ir-binary-left node))
                             (walk (ir-binary-right node))))))
                 (ir-ctor
                  (and (%simd4-supported-value-type-p (ir-node-type node))
                       (every (lambda (a)
                                (or (and (eq (ir-node-type a) :int) (int-expr-p a))
                                    (and (%simd4-supported-value-type-p (ir-node-type a))
                                         (walk a))))
                              (ir-ctor-args node))))
                 (ir-swizzle (and (%simd4-supported-value-type-p (ir-node-type node))
                                  (walk (ir-swizzle-expr node))))
                 (ir-call
                  (and (eq (ir-call-kind node) :builtin)
                       (member (ir-call-name node) *simd4-supported-builtins*)
                       (%simd4-supported-value-type-p (ir-node-type node))
                       (every (lambda (a)
                                (and (%simd4-supported-value-type-p (ir-node-type a))
                                     (walk a)))
                              (ir-call-args node))))
                 (ir-let
                  (and (every (lambda (b)
                                (and (%simd4-supported-value-type-p (third b))
                                     (walk (fourth b))))
                              (ir-let-bindings node))
                       (every #'walk (ir-let-body node))))
                 (ir-progn (every #'walk (ir-progn-forms node)))
                 (ir-set (and (%simd4-supported-value-type-p (ir-node-type (ir-set-target node)))
                              (walk (ir-set-target node))
                              (walk (ir-set-value node))))
                 (ir-if (and (%simd4-supported-value-type-p (ir-node-type node))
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

(defun %v4-cl-type (shader-type)
  (if (%v4-bool-gen-p shader-type) 'sb-simd-neon:u32.4 'sb-simd-neon:f32.4))

(defun %v4-fresh-syms (prefix shader-type)
  (let ((n (%sra-arity shader-type)))
    (if (= n 1)
        (list (gensym (format nil "V4-~A-" (string-upcase prefix))))
        (loop for i below n
              collect (gensym (format nil "V4-~A-~D-" (string-upcase prefix) i))))))

(defun %v4-bind-vals (vals shader-type prefix cont)
  (let ((cl-ty (%v4-cl-type shader-type))
        (bindings nil)
        (decls nil)
        (out nil))
    (loop for v in vals for idx from 0 do
      (if (symbolp v)
          (push v out)
          (let ((s (gensym (format nil "V4~A~D-" prefix idx))))
            (push `(,s ,v) bindings)
            (push `(type ,cl-ty ,s) decls)
            (push s out))))
    (setf out (nreverse out))
    (if bindings
        `(let ,(nreverse bindings)
           (declare ,@(nreverse decls))
           ,(funcall cont out))
        (funcall cont out))))

(defun %v4-eff-mask (branch-mask loop-active)
  (cond
    ((and branch-mask loop-active) `(sb-simd-neon:u32.4-and ,branch-mask ,loop-active))
    (branch-mask branch-mask)
    (loop-active loop-active)
    (t nil)))

(defun %v4-ir-has-break-p (forms)
  (labels ((walk (node)
             (when node
               (typecase node
                 (ir-break t)
                 (ir-for nil)
                 (ir-let (some #'walk (ir-let-body node)))
                 (ir-progn (some #'walk (ir-progn-forms node)))
                 (ir-if (or (walk (ir-if-then-branch node))
                            (walk (ir-if-else-branch node))))
                 (t nil)))))
    (some #'walk forms)))

(defun %v4-lower-int-uniform (node var-map)
  (etypecase node
    (ir-lit (the fixnum (truncate (ir-lit-value node))))
    (ir-var
     (let ((entry (gethash (ir-var-glsl-name node) var-map)))
       (if (and (consp entry) (eq (car entry) :uniform-int))
           (cdr entry)
           (error "SIMD4 expected uniform-int variable ~S" (ir-var-glsl-name node)))))
    (ir-unary `(the fixnum (- ,(%v4-lower-int-uniform (ir-unary-arg node) var-map))))
    (ir-binary
     (let ((l (%v4-lower-int-uniform (ir-binary-left node) var-map))
           (r (%v4-lower-int-uniform (ir-binary-right node) var-map))
           (cl-op (ecase (ir-binary-op node) (:add '+) (:sub '-) (:mul '*))))
       `(the fixnum (,cl-op ,l ,r))))))

(defun %v4-dot-expr (a b)
  (let ((acc `(sb-simd-neon:f32.4* ,(first a) ,(first b))))
    (loop for x in (rest a) for y in (rest b) do
      (setf acc `(sb-simd-neon:f32.4+ ,acc (sb-simd-neon:f32.4* ,x ,y))))
    acc))

(defun %v4-mat-vec-mul (m v dim)
  (loop for r below dim
        collect (let ((acc `(sb-simd-neon:f32.4* ,(nth r m) ,(nth 0 v))))
                  (loop for c from 1 below dim do
                    (setf acc `(sb-simd-neon:f32.4+ ,acc (sb-simd-neon:f32.4* ,(nth (+ (* c dim) r) m) ,(nth c v)))))
                  acc)))

(defun %v4-vec-mat-mul (v m dim)
  (loop for c below dim
        collect (let ((acc `(sb-simd-neon:f32.4* ,(nth 0 v) ,(nth (* c dim) m))))
                  (loop for r from 1 below dim do
                    (setf acc `(sb-simd-neon:f32.4+ ,acc (sb-simd-neon:f32.4* ,(nth r v) ,(nth (+ (* c dim) r) m)))))
                  acc)))

(defun %v4-mat-mat-mul (a b dim)
  (loop for c below dim append
    (loop for r below dim
          collect (let ((acc `(sb-simd-neon:f32.4* ,(nth r a) ,(nth (* c dim) b))))
                    (loop for k from 1 below dim do
                      (setf acc `(sb-simd-neon:f32.4+ ,acc (sb-simd-neon:f32.4* ,(nth (+ (* k dim) r) a)
                                                                                ,(nth (+ (* c dim) k) b)))))
                    acc))))

(defun %v4-det3 (m00 m01 m02 m10 m11 m12 m20 m21 m22)
  `(sb-simd-neon:f32.4+
    (sb-simd-neon:f32.4-
     (sb-simd-neon:f32.4* ,m00 (sb-simd-neon:f32.4- (sb-simd-neon:f32.4* ,m11 ,m22)
                                                    (sb-simd-neon:f32.4* ,m12 ,m21)))
     (sb-simd-neon:f32.4* ,m01 (sb-simd-neon:f32.4- (sb-simd-neon:f32.4* ,m10 ,m22)
                                                    (sb-simd-neon:f32.4* ,m12 ,m20))))
    (sb-simd-neon:f32.4* ,m02 (sb-simd-neon:f32.4- (sb-simd-neon:f32.4* ,m10 ,m21)
                                                   (sb-simd-neon:f32.4* ,m11 ,m20)))))

(defun %v4-mat-inverse (m dim cont)
  (ecase dim
    (2
     (destructuring-bind (m0 m1 m2 m3) m
       (let ((det (gensym "V4DET")) (inv (gensym "V4INV")))
         `(let* ((,det (sb-simd-neon:f32.4- (sb-simd-neon:f32.4* ,m0 ,m3) (sb-simd-neon:f32.4* ,m2 ,m1)))
                 (,inv (%v4-div (sb-simd-neon:f32.4 1.0f0) ,det)))
            (declare (type sb-simd-neon:f32.4 ,det ,inv))
            ,(funcall cont (list `(sb-simd-neon:f32.4* ,m3 ,inv)
                                 `(sb-simd-neon:f32.4* (sb-simd-neon:f32.4-neg ,m1) ,inv)
                                 `(sb-simd-neon:f32.4* (sb-simd-neon:f32.4-neg ,m2) ,inv)
                                 `(sb-simd-neon:f32.4* ,m0 ,inv)))))))
    (3
     (destructuring-bind (a d g b e h c f i) m
       (let ((c00 (gensym "VC00")) (c01 (gensym "VC01")) (c02 (gensym "VC02"))
             (c10 (gensym "VC10")) (c11 (gensym "VC11")) (c12 (gensym "VC12"))
             (c20 (gensym "VC20")) (c21 (gensym "VC21")) (c22 (gensym "VC22"))
             (det (gensym "VDET")) (inv (gensym "VINV")))
         `(let* ((,c00 (sb-simd-neon:f32.4- (sb-simd-neon:f32.4* ,e ,i) (sb-simd-neon:f32.4* ,f ,h)))
                 (,c01 (sb-simd-neon:f32.4- (sb-simd-neon:f32.4* ,f ,g) (sb-simd-neon:f32.4* ,d ,i)))
                 (,c02 (sb-simd-neon:f32.4- (sb-simd-neon:f32.4* ,d ,h) (sb-simd-neon:f32.4* ,e ,g)))
                 (,c10 (sb-simd-neon:f32.4- (sb-simd-neon:f32.4* ,c ,h) (sb-simd-neon:f32.4* ,b ,i)))
                 (,c11 (sb-simd-neon:f32.4- (sb-simd-neon:f32.4* ,a ,i) (sb-simd-neon:f32.4* ,c ,g)))
                 (,c12 (sb-simd-neon:f32.4- (sb-simd-neon:f32.4* ,b ,g) (sb-simd-neon:f32.4* ,a ,h)))
                 (,c20 (sb-simd-neon:f32.4- (sb-simd-neon:f32.4* ,b ,f) (sb-simd-neon:f32.4* ,c ,e)))
                 (,c21 (sb-simd-neon:f32.4- (sb-simd-neon:f32.4* ,c ,d) (sb-simd-neon:f32.4* ,a ,f)))
                 (,c22 (sb-simd-neon:f32.4- (sb-simd-neon:f32.4* ,a ,e) (sb-simd-neon:f32.4* ,b ,d)))
                 (,det (%v4-fmadd ,c ,c02 (%v4-fmadd ,b ,c01 (sb-simd-neon:f32.4* ,a ,c00))))
                 (,inv (%v4-div (sb-simd-neon:f32.4 1.0f0) ,det)))
            (declare (type sb-simd-neon:f32.4 ,c00 ,c01 ,c02 ,c10 ,c11 ,c12 ,c20 ,c21 ,c22 ,det ,inv))
            ,(funcall cont (list `(sb-simd-neon:f32.4* ,c00 ,inv) `(sb-simd-neon:f32.4* ,c01 ,inv) `(sb-simd-neon:f32.4* ,c02 ,inv)
                                 `(sb-simd-neon:f32.4* ,c10 ,inv) `(sb-simd-neon:f32.4* ,c11 ,inv) `(sb-simd-neon:f32.4* ,c12 ,inv)
                                 `(sb-simd-neon:f32.4* ,c20 ,inv) `(sb-simd-neon:f32.4* ,c21 ,inv) `(sb-simd-neon:f32.4* ,c22 ,inv)))))))
    (4
     (flet ((at (r c) (nth (+ (* c 4) r) m))
            (sub2 (x y z w) `(sb-simd-neon:f32.4- (sb-simd-neon:f32.4* ,x ,y) (sb-simd-neon:f32.4* ,z ,w))))
       (let ((s0 (gensym "VS0")) (s1 (gensym "VS1")) (s2 (gensym "VS2"))
             (s3 (gensym "VS3")) (s4 (gensym "VS4")) (s5 (gensym "VS5"))
             (c5 (gensym "VC5")) (c4 (gensym "VC4")) (c3 (gensym "VC3"))
             (c2 (gensym "VC2")) (c1 (gensym "VC1")) (c0 (gensym "VC0"))
             (det (gensym "VDET")) (inv (gensym "VINV")))
         (flet ((lin3 (a1 b1 a2 b2 a3 b3)
                  `(%v4-fmadd ,a3 ,b3 (%v4-fmadd ,a2 ,b2 (sb-simd-neon:f32.4* ,a1 ,b1)))))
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
                   (,det (sb-simd-neon:f32.4+
                          ,(lin3 s0 c5 `(sb-simd-neon:f32.4-neg ,s1) c4 s2 c3)
                          ,(lin3 s3 c2 `(sb-simd-neon:f32.4-neg ,s4) c1 s5 c0)))
                   (,inv (%v4-div (sb-simd-neon:f32.4 1.0f0) ,det)))
              (declare (type sb-simd-neon:f32.4 ,s0 ,s1 ,s2 ,s3 ,s4 ,s5 ,c5 ,c4 ,c3 ,c2 ,c1 ,c0 ,det ,inv))
              ,(funcall cont
                        (list
                         `(sb-simd-neon:f32.4* ,(lin3 (at 1 1) c5 `(sb-simd-neon:f32.4-neg ,(at 1 2)) c4 (at 1 3) c3) ,inv)
                         `(sb-simd-neon:f32.4* ,(lin3 `(sb-simd-neon:f32.4-neg ,(at 1 0)) c5 (at 1 2) c2 `(sb-simd-neon:f32.4-neg ,(at 1 3)) c1) ,inv)
                         `(sb-simd-neon:f32.4* ,(lin3 (at 1 0) c4 `(sb-simd-neon:f32.4-neg ,(at 1 1)) c2 (at 1 3) c0) ,inv)
                         `(sb-simd-neon:f32.4* ,(lin3 `(sb-simd-neon:f32.4-neg ,(at 1 0)) c3 (at 1 1) c1 `(sb-simd-neon:f32.4-neg ,(at 1 2)) c0) ,inv)
                         `(sb-simd-neon:f32.4* ,(lin3 `(sb-simd-neon:f32.4-neg ,(at 0 1)) c5 (at 0 2) c4 `(sb-simd-neon:f32.4-neg ,(at 0 3)) c3) ,inv)
                         `(sb-simd-neon:f32.4* ,(lin3 (at 0 0) c5 `(sb-simd-neon:f32.4-neg ,(at 0 2)) c2 (at 0 3) c1) ,inv)
                         `(sb-simd-neon:f32.4* ,(lin3 `(sb-simd-neon:f32.4-neg ,(at 0 0)) c4 (at 0 1) c2 `(sb-simd-neon:f32.4-neg ,(at 0 3)) c0) ,inv)
                         `(sb-simd-neon:f32.4* ,(lin3 (at 0 0) c3 `(sb-simd-neon:f32.4-neg ,(at 0 1)) c1 (at 0 2) c0) ,inv)
                         `(sb-simd-neon:f32.4* ,(lin3 (at 3 1) s5 `(sb-simd-neon:f32.4-neg ,(at 3 2)) s4 (at 3 3) s3) ,inv)
                         `(sb-simd-neon:f32.4* ,(lin3 `(sb-simd-neon:f32.4-neg ,(at 3 0)) s5 (at 3 2) s2 `(sb-simd-neon:f32.4-neg ,(at 3 3)) s1) ,inv)
                         `(sb-simd-neon:f32.4* ,(lin3 (at 3 0) s4 `(sb-simd-neon:f32.4-neg ,(at 3 1)) s2 (at 3 3) s0) ,inv)
                         `(sb-simd-neon:f32.4* ,(lin3 `(sb-simd-neon:f32.4-neg ,(at 3 0)) s3 (at 3 1) s1 `(sb-simd-neon:f32.4-neg ,(at 3 2)) s0) ,inv)
                         `(sb-simd-neon:f32.4* ,(lin3 `(sb-simd-neon:f32.4-neg ,(at 2 1)) s5 (at 2 2) s4 `(sb-simd-neon:f32.4-neg ,(at 2 3)) s3) ,inv)
                         `(sb-simd-neon:f32.4* ,(lin3 (at 2 0) s5 `(sb-simd-neon:f32.4-neg ,(at 2 2)) s2 (at 2 3) s1) ,inv)
                         `(sb-simd-neon:f32.4* ,(lin3 `(sb-simd-neon:f32.4-neg ,(at 2 0)) s4 (at 2 1) s2 `(sb-simd-neon:f32.4-neg ,(at 2 3)) s0) ,inv)
                         `(sb-simd-neon:f32.4* ,(lin3 (at 2 0) s3 `(sb-simd-neon:f32.4-neg ,(at 2 1)) s1 (at 2 2) s0) ,inv))))))))))

(defun %v4-builtin-call (name res-ty arg-val-lists arg-types cont)
  (let ((n (%sra-arity res-ty)))
    (flet ((map1 (fn) (funcall cont (mapcar (lambda (x) `(,fn ,x)) (first arg-val-lists))))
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
        (:abs (map1 'sb-simd-neon:f32.4-abs))
        (:sign (map1 '%v4-sign))
        (:floor (map1 '%v4-floor))
        (:ceil (map1 '%v4-ceil))
        (:fract (map1 '%v4-fract))
        (:trunc (map1 '%v4-trunc))
        (:round (map1 '%v4-round))
        (:radians (map1 '%v4-radians))
        (:degrees (map1 '%v4-degrees))
        (:sin (map1 '%v4-sin))
        (:cos (map1 '%v4-cos))
        (:tan (map1 '%v4-tan))
        (:asin (map1 '%v4-asin))
        (:acos (map1 '%v4-acos))
        (:atan (if (= (length arg-val-lists) 1) (map1 '%v4-atan1) (map2 '%v4-atan2)))
        (:sinh (map1 '%v4-sinh))
        (:cosh (map1 '%v4-cosh))
        (:tanh (map1 '%v4-tanh))
        (:exp (map1 '%v4-exp))
        (:log (map1 '%v4-log))
        (:exp2 (map1 '%v4-exp2))
        (:log2 (map1 '%v4-log2))
        (:sqrt (map1 '%v4-sqrt))
        (:inversesqrt (map1 '%v4-inversesqrt))
        ((:dfdx :dfdy :fwidth)
         (funcall cont (make-list n :initial-element '(sb-simd-neon:f32.4 0.0f0))))
        (:min (map2 'sb-simd-neon:f32.4-min))
        (:max (map2 'sb-simd-neon:f32.4-max))
        (:mod (map2 '%v4-mod))
        (:pow (map2 '%v4-pow))
        (:step (map2 '%v4-step))
        (:clamp (map3 '%v4-clamp))
        (:mix (map3 '%v4-mix))
        (:smoothstep (map3 '%v4-smoothstep))
        (:dot (funcall cont (list (%v4-dot-expr (first arg-val-lists) (second arg-val-lists)))))
        (:length (let ((a (first arg-val-lists)))
                   (funcall cont (list `(%v4-sqrt ,(%v4-dot-expr a a))))))
        (:distance
         (let* ((a (first arg-val-lists))
                (b (second arg-val-lists))
                (ds (loop for i below (length a) collect (gensym "V4D"))))
           `(let ,(mapcar (lambda (d x y) `(,d (sb-simd-neon:f32.4- ,x ,y))) ds a b)
              (declare (type sb-simd-neon:f32.4 ,@ds))
              ,(funcall cont (list `(%v4-sqrt ,(%v4-dot-expr ds ds)))))))
        (:normalize
         (let* ((a (first arg-val-lists))
                (len2 (gensym "V4LEN2"))
                (inv (gensym "V4NINV")))
           `(let* ((,len2 ,(%v4-dot-expr a a))
                   (,inv (sb-simd-neon:f32.4-if
                          (sb-simd-neon:f32.4< ,len2 (sb-simd-neon:f32.4 1.0f-24))
                          (sb-simd-neon:f32.4 0.0f0)
                          (%v4-inversesqrt ,len2))))
              (declare (type sb-simd-neon:f32.4 ,len2 ,inv))
              ,(funcall cont (mapcar (lambda (x) `(sb-simd-neon:f32.4* ,x ,inv)) a)))))
        (:cross
         (destructuring-bind (a0 a1 a2) (first arg-val-lists)
           (destructuring-bind (b0 b1 b2) (second arg-val-lists)
             (funcall cont (list `(sb-simd-neon:f32.4- (sb-simd-neon:f32.4* ,a1 ,b2) (sb-simd-neon:f32.4* ,a2 ,b1))
                                 `(sb-simd-neon:f32.4- (sb-simd-neon:f32.4* ,a2 ,b0) (sb-simd-neon:f32.4* ,a0 ,b2))
                                 `(sb-simd-neon:f32.4- (sb-simd-neon:f32.4* ,a0 ,b1) (sb-simd-neon:f32.4* ,a1 ,b0)))))))
        (:reflect
         (let* ((i (first arg-val-lists))
                (nv (second arg-val-lists))
                (d2 (gensym "V4RD2")))
           `(let ((,d2 (sb-simd-neon:f32.4* (sb-simd-neon:f32.4 2.0f0) ,(%v4-dot-expr nv i))))
              (declare (type sb-simd-neon:f32.4 ,d2))
              ,(funcall cont (mapcar (lambda (iv nvi) `(%v4-fnmadd ,nvi ,d2 ,iv)) i nv)))))
        (:refract
         (let* ((i (first arg-val-lists))
                (nv (second arg-val-lists))
                (eta (first (third arg-val-lists)))
                (ni (gensym "V4NI")) (k (gensym "V4K")) (sc (gensym "V4SC")) (tir (gensym "V4TIR")))
           `(let* ((,ni ,(%v4-dot-expr nv i))
                   (,k (%v4-fnmadd (sb-simd-neon:f32.4* ,eta ,eta)
                                   (%v4-fnmadd ,ni ,ni (sb-simd-neon:f32.4 1.0f0))
                                   (sb-simd-neon:f32.4 1.0f0)))
                   (,tir (sb-simd-neon:f32.4< ,k (sb-simd-neon:f32.4 0.0f0)))
                   (,sc (%v4-fmadd ,eta ,ni (%v4-sqrt ,k))))
              (declare (type sb-simd-neon:f32.4 ,ni ,k ,sc)
                       (type sb-simd-neon:u32.4 ,tir))
              ,(funcall cont (mapcar (lambda (iv nvi)
                                       `(sb-simd-neon:f32.4-if ,tir (sb-simd-neon:f32.4 0.0f0)
                                                               (%v4-fnmadd ,nvi ,sc (sb-simd-neon:f32.4* ,iv ,eta))))
                                     i nv)))))
        (:faceforward
         (let* ((nv (first arg-val-lists))
                (i (second arg-val-lists))
                (nref (third arg-val-lists))
                (m (gensym "V4FFM")))
           `(let ((,m (sb-simd-neon:f32.4< ,(%v4-dot-expr nref i) (sb-simd-neon:f32.4 0.0f0))))
              (declare (type sb-simd-neon:u32.4 ,m))
              ,(funcall cont (mapcar (lambda (nvi) `(sb-simd-neon:f32.4-if ,m ,nvi (sb-simd-neon:f32.4-neg ,nvi))) nv)))))
        (:any
         (let ((acc (first (first arg-val-lists))))
           (dolist (m (rest (first arg-val-lists)))
             (setf acc `(sb-simd-neon:u32.4-or ,acc ,m)))
           (funcall cont (list acc))))
        (:all
         (let ((acc (first (first arg-val-lists))))
           (dolist (m (rest (first arg-val-lists)))
             (setf acc `(sb-simd-neon:u32.4-and ,acc ,m)))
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
                       (2 `(sb-simd-neon:f32.4- (sb-simd-neon:f32.4* ,(nth 0 m) ,(nth 3 m))
                                                (sb-simd-neon:f32.4* ,(nth 2 m) ,(nth 1 m))))
                       (3 (%v4-det3 (nth 0 m) (nth 3 m) (nth 6 m)
                                    (nth 1 m) (nth 4 m) (nth 7 m)
                                    (nth 2 m) (nth 5 m) (nth 8 m)))
                       (4 (let ((c0 (%v4-det3 (nth 5 m) (nth 9 m) (nth 13 m) (nth 6 m) (nth 10 m) (nth 14 m) (nth 7 m) (nth 11 m) (nth 15 m)))
                                (c1 (%v4-det3 (nth 1 m) (nth 9 m) (nth 13 m) (nth 2 m) (nth 10 m) (nth 14 m) (nth 3 m) (nth 11 m) (nth 15 m)))
                                (c2 (%v4-det3 (nth 1 m) (nth 5 m) (nth 13 m) (nth 2 m) (nth 6 m) (nth 14 m) (nth 3 m) (nth 7 m) (nth 15 m)))
                                (c3 (%v4-det3 (nth 1 m) (nth 5 m) (nth 9 m)  (nth 2 m) (nth 6 m) (nth 10 m) (nth 3 m) (nth 7 m) (nth 11 m))))
                            `(sb-simd-neon:f32.4+
                              (sb-simd-neon:f32.4- (sb-simd-neon:f32.4* ,(nth 0 m) ,c0) (sb-simd-neon:f32.4* ,(nth 4 m) ,c1))
                              (sb-simd-neon:f32.4- (sb-simd-neon:f32.4* ,(nth 8 m) ,c2) (sb-simd-neon:f32.4* ,(nth 12 m) ,c3))))))))))
        (:inverse (%v4-mat-inverse (first arg-val-lists) (%matrix-dim (first arg-types)) cont))
        (otherwise (error "Unhandled SIMD4 builtin ~S" name))))))

(defun %v4-lower-list (irs var-map branch-mask loop-active cont &optional acc)
  (if (null irs)
      (funcall cont (nreverse acc))
      (let ((head (first irs)) (tail (rest irs)))
        (%v4-lower head var-map branch-mask loop-active
                   (lambda (vals)
                     (%v4-bind-vals vals (ir-node-type head) "A"
                                    (lambda (bound)
                                      (%v4-lower-list tail var-map branch-mask loop-active cont
                                                      (cons bound acc)))))))))

(defun %v4-lower-stmt-seq (forms var-map branch-mask loop-active final-cont)
  (cond
    ((null forms) (funcall final-cont nil))
    ((null (rest forms)) (%v4-lower (first forms) var-map branch-mask loop-active final-cont))
    (t (%v4-lower (first forms) var-map branch-mask loop-active
                  (lambda (ig)
                    (declare (ignore ig))
                    (%v4-lower-stmt-seq (rest forms) var-map branch-mask loop-active final-cont))))))

(defun %v4-lower-bindings (bindings var-map branch-mask loop-active body-fn)
  (if (null bindings)
      (funcall body-fn var-map)
      (destructuring-bind (key glsl ty init-ir &optional prec) (first bindings)
        (declare (ignore key prec))
        (%v4-lower init-ir var-map branch-mask loop-active
                   (lambda (vals)
                     (let* ((syms (%v4-fresh-syms glsl ty))
                            (cl-ty (%v4-cl-type ty))
                            (next-vmap (make-hash-table :test #'equal)))
                       (maphash (lambda (k v) (setf (gethash k next-vmap) v)) var-map)
                       (setf (gethash glsl next-vmap) syms)
                       `(let ,(mapcar #'list syms vals)
                          (declare (type ,cl-ty ,@syms) (ignorable ,@syms))
                          ,(%v4-lower-bindings (rest bindings) next-vmap branch-mask loop-active body-fn))))))))

(defun %v4-lower (ir var-map branch-mask loop-active cont)
  (etypecase ir
    (ir-lit
     (let ((ty (ir-node-type ir)) (val (ir-lit-value ir)))
       (cond
         ((eq ty :float) (funcall cont (list `(sb-simd-neon:f32.4 ,(float val 1.0f0)))))
         ((eq ty :bool)  (funcall cont (list `(sb-simd-neon:u32.4 ,(if val #xFFFFFFFF 0)))))
         ((eq ty :int)   (funcall cont (list `(sb-simd-neon:f32.4 ,(float val 1.0f0)))))
         (t (error "SIMD4 unsupported literal type ~S" ty)))))

    (ir-var
     (let* ((name (ir-var-glsl-name ir))
            (entry (gethash name var-map)))
       (cond
         ((and (consp entry) (eq (car entry) :uniform-int))
          (funcall cont (list `(sb-simd-neon:f32.4 (float ,(cdr entry) 1.0f0)))))
         ((consp entry) (funcall cont entry))
         (t (error "SIMD4 unbound IR variable ~S" name)))))

    (ir-unary
     (let ((op (ir-unary-op ir)))
       (%v4-lower (ir-unary-arg ir) var-map branch-mask loop-active
                  (lambda (vals)
                    (ecase op
                      (:neg (funcall cont (mapcar (lambda (v) `(sb-simd-neon:f32.4-neg ,v)) vals)))
                      (:not (funcall cont (mapcar (lambda (v) `(sb-simd-neon:u32.4-not ,v)) vals))))))))

    (ir-binary
     (let* ((op (ir-binary-op ir))
            (left (ir-binary-left ir)) (right (ir-binary-right ir))
            (lt (ir-node-type left)) (rt (ir-node-type right))
            (res-ty (ir-node-type ir)))
       (cond
         ((and (eq lt :int) (eq rt :int))
          (let ((l (%v4-lower-int-uniform left var-map))
                (r (%v4-lower-int-uniform right var-map))
                (cl-op (ecase op (:lt '<) (:lte '<=) (:gt '>) (:gte '>=) (:eq '=) (:neq '/=))))
            (funcall cont (list `(if (,cl-op ,l ,r)
                                     (sb-simd-neon:u32.4 #xFFFFFFFF)
                                     (sb-simd-neon:u32.4 0))))))
         ((member op '(:and :or))
          (%v4-lower left var-map branch-mask loop-active
                     (lambda (lvals)
                       (%v4-bind-vals lvals lt "BL"
                                      (lambda (lb)
                                        (%v4-lower right var-map branch-mask loop-active
                                                   (lambda (rvals)
                                                     (let ((fn (if (eq op :and) 'sb-simd-neon:u32.4-and 'sb-simd-neon:u32.4-or)))
                                                       (funcall cont (list `(,fn ,(first lb) ,(first rvals))))))))))))
         (t
          (%v4-lower left var-map branch-mask loop-active
                     (lambda (lvals)
                       (%v4-bind-vals
                        lvals lt "L"
                        (lambda (lb)
                          (%v4-lower
                           right var-map branch-mask loop-active
                           (lambda (rvals)
                             (%v4-bind-vals
                              rvals rt "R"
                              (lambda (rb)
                                (cond
                                  ((member op '(:lt :lte :gt :gte))
                                   (let ((cmp (ecase op
                                                (:lt  'sb-simd-neon:f32.4<)
                                                (:lte 'sb-simd-neon:f32.4<=)
                                                (:gt  'sb-simd-neon:f32.4>)
                                                (:gte 'sb-simd-neon:f32.4>=))))
                                     (funcall cont (list `(,cmp ,(first lb) ,(first rb))))))
                                  ((member op '(:eq :neq))
                                   (let* ((bool-p (%v4-bool-gen-p lt))
                                          (eq-fn (if bool-p 'sb-simd-neon:u32.4= 'sb-simd-neon:f32.4=))
                                          (parts (mapcar (lambda (x y) `(,eq-fn ,x ,y)) lb rb))
                                          (all-eq (reduce (lambda (a b) `(sb-simd-neon:u32.4-and ,a ,b)) parts)))
                                     (funcall cont (list (if (eq op :eq) all-eq `(sb-simd-neon:u32.4-not ,all-eq))))))
                                  ((and (eq op :mul) (%matrix-type-p lt) (%vector-type-p rt))
                                   (funcall cont (%v4-mat-vec-mul lb rb (%matrix-dim lt))))
                                  ((and (eq op :mul) (%vector-type-p lt) (%matrix-type-p rt))
                                   (funcall cont (%v4-vec-mat-mul lb rb (%matrix-dim rt))))
                                  ((and (eq op :mul) (%matrix-type-p lt) (%matrix-type-p rt))
                                   (funcall cont (%v4-mat-mat-mul lb rb (%matrix-dim lt))))
                                  (t
                                   (let* ((n (%sra-arity res-ty))
                                          (la (%sra-broadcast lb n))
                                          (ra (%sra-broadcast rb n))
                                          (fn (ecase op
                                                (:add 'sb-simd-neon:f32.4+)
                                                (:sub 'sb-simd-neon:f32.4-)
                                                (:mul 'sb-simd-neon:f32.4*)
                                                (:div '%v4-div))))
                                     (funcall cont (mapcar (lambda (x y) `(,fn ,x ,y)) la ra)))))))))))))))))

    (ir-ctor
     (let* ((tt (ir-ctor-target-type ir)) (args (ir-ctor-args ir)) (need (%sra-arity tt)))
       (cond
         ((and (eq tt :float) (= (length args) 1) (eq (ir-node-type (first args)) :int))
          (funcall cont (list `(sb-simd-neon:f32.4 (float ,(%v4-lower-int-uniform (first args) var-map) 1.0f0)))))
         (t
          (%v4-lower-list
           args var-map branch-mask loop-active
           (lambda (arg-val-lists)
             (cond
               ((%scalar-type-p tt)
                (let* ((v (first (first arg-val-lists))) (at (ir-node-type (first args))))
                  (funcall cont
                           (list (ecase tt
                                   (:float (if (%v4-bool-gen-p at)
                                               `(sb-simd-neon:f32.4-if ,v (sb-simd-neon:f32.4 1.0f0) (sb-simd-neon:f32.4 0.0f0))
                                               v))
                                   (:bool (if (%v4-bool-gen-p at) v `(sb-simd-neon:f32.4/= ,v (sb-simd-neon:f32.4 0.0f0)))))))))
               ((%vector-type-p tt)
                (let* ((flat (apply #'append arg-val-lists))
                       (raw (if (and (= (length flat) 1) (> need 1))
                                (make-list need :initial-element (first flat))
                                flat)))
                  (if (%v4-bool-gen-p tt)
                      (funcall cont (mapcar (lambda (x a)
                                              (if (%v4-bool-gen-p (ir-node-type a)) x `(sb-simd-neon:f32.4/= ,x (sb-simd-neon:f32.4 0.0f0))))
                                            raw (if (= (length args) need) args (make-list need :initial-element (first args)))))
                      (funcall cont raw))))
               ((%matrix-type-p tt)
                (let ((dim (%matrix-dim tt)))
                  (cond
                    ((and (= (length args) 1) (%scalar-type-p (ir-node-type (first args))))
                     (let ((s (first (first arg-val-lists))))
                       (funcall cont (loop for c below dim append
                                       (loop for r below dim collect (if (= r c) s '(sb-simd-neon:f32.4 0.0f0)))))))
                    ((and (= (length args) 1) (%matrix-type-p (ir-node-type (first args))))
                     (let* ((src (first arg-val-lists)) (sdim (%matrix-dim (ir-node-type (first args)))))
                       (funcall cont (loop for c below dim append
                                       (loop for r below dim
                                             collect (if (and (< r sdim) (< c sdim))
                                                         (nth (+ (* c sdim) r) src)
                                                         (if (= r c) '(sb-simd-neon:f32.4 1.0f0) '(sb-simd-neon:f32.4 0.0f0))))))))
                    (t (funcall cont (apply #'append arg-val-lists))))))
               (t (error "SIMD4 unsupported constructor ~S" tt)))))))))

    (ir-swizzle
     (%v4-lower (ir-swizzle-expr ir) var-map branch-mask loop-active
                (lambda (vals)
                  (%v4-bind-vals vals (ir-node-type (ir-swizzle-expr ir)) "SW"
                                 (lambda (bound)
                                   (funcall cont (mapcar (lambda (i) (nth i bound)) (ir-swizzle-indices ir))))))))

    (ir-call
     (let ((args (ir-call-args ir)))
       (%v4-lower-list args var-map branch-mask loop-active
                       (lambda (arg-val-lists)
                         (%v4-builtin-call (ir-call-name ir) (ir-node-type ir)
                                           arg-val-lists (mapcar #'ir-node-type args) cont)))))

    (ir-let
     (%v4-lower-bindings (ir-let-bindings ir) var-map branch-mask loop-active
                         (lambda (next-vmap)
                           (%v4-lower-stmt-seq (ir-let-body ir) next-vmap branch-mask loop-active cont))))

    (ir-progn (%v4-lower-stmt-seq (ir-progn-forms ir) var-map branch-mask loop-active cont))

    (ir-set
     (let* ((target (ir-set-target ir)) (val-ir (ir-set-value ir))
            (val-ty (ir-node-type val-ir))
            (if-fn (if (%v4-bool-gen-p val-ty) 'sb-simd-neon:u32.4-if 'sb-simd-neon:f32.4-if))
            (eff (%v4-eff-mask branch-mask loop-active)))
       (%v4-lower
        val-ir var-map branch-mask loop-active
        (lambda (rvals)
          (%v4-bind-vals
           rvals val-ty "SV"
           (lambda (rb)
             (let* ((t-syms (etypecase target
                              (ir-var (gethash (ir-var-glsl-name target) var-map))
                              (ir-swizzle
                               (let ((base (gethash (ir-var-glsl-name (ir-swizzle-expr target)) var-map)))
                                 (mapcar (lambda (i) (nth i base)) (ir-swizzle-indices target))))))
                    (assign-form
                      (if eff
                          (let ((msym (gensym "V4M")))
                            `(let ((,msym ,eff))
                               (declare (type sb-simd-neon:u32.4 ,msym))
                               (psetf ,@(loop for ts in t-syms for rv in rb
                                              append (list ts `(,if-fn ,msym ,rv ,ts))))))
                          `(psetf ,@(loop for ts in t-syms for rv in rb
                                          append (list ts rv))))))
               `(progn ,assign-form ,(funcall cont rb)))))))))

    (ir-if
     (let* ((res-ty (ir-node-type ir))
            (then-ir (ir-if-then-branch ir)) (else-ir (ir-if-else-branch ir))
            (cond-sym (gensym "V4C")))
       (%v4-lower
        (ir-if-test ir) var-map branch-mask loop-active
        (lambda (cvals)
          (if (eq res-ty :void)
              (let* ((tm (gensym "V4TM")) (em (gensym "V4EM"))
                     (t-expr (if branch-mask `(sb-simd-neon:u32.4-and ,branch-mask ,cond-sym) cond-sym))
                     (e-expr (if branch-mask `(sb-simd-neon:u32.4-andc1 ,cond-sym ,branch-mask)
                                 `(sb-simd-neon:u32.4-not ,cond-sym)))
                     (t-check (if loop-active `(sb-simd-neon:u32.4-and ,tm ,loop-active) tm))
                     (e-check (if loop-active `(sb-simd-neon:u32.4-and ,em ,loop-active) em)))
                `(let ((,cond-sym ,(first cvals)))
                   (declare (type sb-simd-neon:u32.4 ,cond-sym))
                   (let ((,tm ,t-expr))
                     (declare (type sb-simd-neon:u32.4 ,tm))
                     (when (%v4-mask-any-p ,t-check)
                       ,(%v4-lower then-ir var-map tm loop-active (lambda (ig) (declare (ignore ig)) nil))))
                   ,@(when else-ir
                       `((let ((,em ,e-expr))
                           (declare (type sb-simd-neon:u32.4 ,em))
                           (when (%v4-mask-any-p ,e-check)
                             ,(%v4-lower else-ir var-map em loop-active (lambda (ig) (declare (ignore ig)) nil))))))
                   ,(funcall cont nil)))
              (let* ((tm (gensym "V4TM")) (em (gensym "V4EM"))
                     (t-expr (if branch-mask `(sb-simd-neon:u32.4-and ,branch-mask ,cond-sym) cond-sym))
                     (e-expr (if branch-mask `(sb-simd-neon:u32.4-andc1 ,cond-sym ,branch-mask)
                                 `(sb-simd-neon:u32.4-not ,cond-sym)))
                     (if-fn (if (%v4-bool-gen-p res-ty) 'sb-simd-neon:u32.4-if 'sb-simd-neon:f32.4-if)))
                `(let* ((,cond-sym ,(first cvals)) (,tm ,t-expr) (,em ,e-expr))
                   (declare (type sb-simd-neon:u32.4 ,cond-sym ,tm ,em) (ignorable ,tm ,em))
                   ,(%v4-lower
                     then-ir var-map tm loop-active
                     (lambda (tvals)
                       (%v4-bind-vals
                        tvals res-ty "IT"
                        (lambda (tb)
                          (%v4-lower
                           else-ir var-map em loop-active
                           (lambda (evals)
                             (%v4-bind-vals
                              evals res-ty "IE"
                              (lambda (eb)
                                (funcall cont
                                         (mapcar (lambda (tv ev) `(,if-fn ,cond-sym ,tv ,ev)) tb eb)))))))))))))))))

    (ir-for
     (let* ((i-sym (gensym (format nil "V4I-~A-" (string-upcase (ir-for-var-glsl ir)))))
            (start (the fixnum (ir-for-start ir))) (end (the fixnum (ir-for-end ir)))
            (step (the fixnum (ir-for-step ir))) (body (ir-for-body ir))
            (has-break (%v4-ir-has-break-p body))
            (inner-vmap (make-hash-table :test #'equal)))
       (maphash (lambda (k v) (setf (gethash k inner-vmap) v)) var-map)
       (setf (gethash (ir-for-var-glsl ir) inner-vmap) (cons :uniform-int i-sym))
       (let ((loop-form
               (if has-break
                   (let ((la (gensym "V4LOOP-ACT"))
                         (init-mask (or (%v4-eff-mask branch-mask loop-active)
                                        '(sb-simd-neon:u32.4 #xFFFFFFFF))))
                     `(let ((,la ,init-mask))
                        (declare (type sb-simd-neon:u32.4 ,la))
                        (loop for ,i-sym fixnum ,@(if (plusp step)
                                                      `(from ,start below ,end by ,step)
                                                      `(downfrom ,start above ,end by ,(- step)))
                              do (unless (%v4-mask-any-p ,la) (return))
                                 ,(%v4-lower-stmt-seq body inner-vmap nil la
                                                      (lambda (ig) (declare (ignore ig)) nil)))))
                   `(loop for ,i-sym fixnum ,@(if (plusp step)
                                                  `(from ,start below ,end by ,step)
                                                  `(downfrom ,start above ,end by ,(- step)))
                          do ,(%v4-lower-stmt-seq body inner-vmap branch-mask loop-active
                                                  (lambda (ig) (declare (ignore ig)) nil))))))
         `(progn ,loop-form ,(funcall cont nil)))))

    (ir-break
     (unless loop-active
       (error "SIMD4 IR-BREAK outside breakable loop"))
     (let ((eff (%v4-eff-mask branch-mask loop-active)))
       `(progn
          (setf ,loop-active (sb-simd-neon:u32.4-andc1 ,eff ,loop-active))
          ,(funcall cont nil))))))

;;; ---------------------------------------------------------------------------
;;; 4. 4-Pixel-at-Once Packed Store (16 bytes / 1 STR Qn) & Kernel Compiler
;;; ---------------------------------------------------------------------------

(defun %v4-store-4-pixels (sap-sym off-sym r-sym g-sym b-sym a-sym premul-p)
  (let ((c0 (gensym "V4C0")) (c1 (gensym "V4C1")) (c2 (gensym "V4C2")) (c3 (gensym "V4C3"))
        (pix (gensym "V4PIX"))
        (scale '(sb-simd-neon:f32.4 255.0f0))
        (half  '(sb-simd-neon:f32.4 0.5f0)))
    (flet ((to-u8 (val-expr)
             `(sb-simd-neon:s32.4-from-f32.4
               (%v4-trunc (%v4-fmadd ,val-expr ,scale ,half)))))
      (if premul-p
          `(let* ((,c0 ,(to-u8 `(sb-simd-neon:f32.4* ,b-sym ,a-sym)))
                  (,c1 ,(to-u8 `(sb-simd-neon:f32.4* ,g-sym ,a-sym)))
                  (,c2 ,(to-u8 `(sb-simd-neon:f32.4* ,r-sym ,a-sym)))
                  (,c3 ,(to-u8 a-sym))
                  (,pix (sb-simd-neon:s32.4-or
                         (sb-simd-neon:s32.4-or ,c0 (sb-simd-neon:s32.4-shiftl ,c1 8))
                         (sb-simd-neon:s32.4-or (sb-simd-neon:s32.4-shiftl ,c2 16)
                                                (sb-simd-neon:s32.4-shiftl ,c3 24)))))
             (declare (type sb-simd-neon:s32.4 ,c0 ,c1 ,c2 ,c3 ,pix))
             (setf (sb-simd-neon:u8.16-sap-ref ,sap-sym ,off-sym) (%v4-s32->u8 ,pix)))
          `(let* ((,c0 ,(to-u8 r-sym))
                  (,c1 ,(to-u8 g-sym))
                  (,c2 ,(to-u8 b-sym))
                  (,c3 ,(to-u8 a-sym))
                  (,pix (sb-simd-neon:s32.4-or
                         (sb-simd-neon:s32.4-or ,c0 (sb-simd-neon:s32.4-shiftl ,c1 8))
                         (sb-simd-neon:s32.4-or (sb-simd-neon:s32.4-shiftl ,c2 16)
                                                (sb-simd-neon:s32.4-shiftl ,c3 24)))))
             (declare (type sb-simd-neon:s32.4 ,c0 ,c1 ,c2 ,c3 ,pix))
             (setf (sb-simd-neon:u8.16-sap-ref ,sap-sym ,off-sym) (%v4-s32->u8 ,pix)))))))

(defun %simd4-compile-sap-fn (hoisted-bindings pixel-ir ctx uniform-specs ref-vars called-fns)
  "Compile a 4-wide ARM64 NEON stripe scanline renderer when vectorizable, else return NIL."
  (unless (%simd4-vectorizable-p hoisted-bindings pixel-ir uniform-specs ref-vars called-fns)
    (return-from %simd4-compile-sap-fn nil))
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
             (pw4-sym (gensym "PW4"))
             (row-off (gensym "ROW-OFF")) (off-sym (gensym "OFF"))
             (xf-s (gensym "XF")) (yf-s (gensym "YF"))
             (uvx-s (gensym "UVX")) (uvy-s (gensym "UVY"))
             (rr-s (gensym "R")) (gg-s (gensym "G")) (bb-s (gensym "B")) (aa-s (gensym "A"))
             (pix-s (gensym "PIX"))
             (v-xf (gensym "VXF")) (v-yf (gensym "VYF"))
             (v-uvx (gensym "VUVX")) (v-uvy (gensym "VUVY"))
             (v-xf0 (gensym "VXF0")) (v-step-x (gensym "VSTEPX")) (v-inv-w (gensym "VINVW"))
             (vr (gensym "VR")) (vg (gensym "VG")) (vb (gensym "VB")) (va (gensym "VA")))
        (labels
            ((build-frame-splats (scalar-frame-vmap)
               (let ((splat-bindings nil) (splat-decls nil)
                     (v4-frame-vmap (make-hash-table :test #'equal)))
                 (maphash
                  (lambda (name s-syms)
                    (when (gethash name ref-vars)
                      (let* ((is-bool
                               (or (let ((u (find name uniform-specs :key #'shader-uniform-glsl-name :test #'string=)))
                                     (and u (%v4-bool-gen-p (shader-uniform-type u))))
                                   (let ((hb (find name hoisted-bindings :key #'second :test #'string=)))
                                     (and hb (%v4-bool-gen-p (third hb))))))
                             (v-syms (loop for s in s-syms collect (gensym (format nil "VS-~A-" (symbol-name s))))))
                        (setf (gethash name v4-frame-vmap) v-syms)
                        (loop for vs in v-syms for ss in s-syms do
                          (if is-bool
                              (progn
                                (push `(,vs (if ,ss (sb-simd-neon:u32.4 #xFFFFFFFF) (sb-simd-neon:u32.4 0))) splat-bindings)
                                (push `(type sb-simd-neon:u32.4 ,vs) splat-decls))
                              (progn
                                (push `(,vs (sb-simd-neon:f32.4 ,ss)) splat-bindings)
                                (push `(type sb-simd-neon:f32.4 ,vs) splat-decls)))))))
                  scalar-frame-vmap)
                 (values (nreverse splat-bindings) (nreverse splat-decls) v4-frame-vmap)))

             (emit-v4-packet (v4-frame-vmap premul-const)
               (let ((pvmap (make-hash-table :test #'equal)))
                 (maphash (lambda (k v) (setf (gethash k pvmap) v)) v4-frame-vmap)
                 (let* ((uv0 (if uv-mutated (gensym "VUV-X") v-uvx))
                        (uv1 (if uv-mutated (gensym "VUV-Y") v-uvy))
                        (fc0 (if fc-mutated (gensym "VFC-X") v-xf))
                        (fc1 (if fc-mutated (gensym "VFC-Y") v-yf))
                        (out-bindings nil) (first-out-syms nil))
                   (setf (gethash "uv" pvmap) (list uv0 uv1)
                         (gethash "frag_coord" pvmap) (list fc0 fc1))
                   (dolist (o mrt-outputs)
                     (let* ((oglsl (second o)) (osyms (%v4-fresh-syms oglsl :vec4)))
                       (unless first-out-syms (setf first-out-syms osyms))
                       (setf (gethash oglsl pvmap) osyms)
                       (dolist (s osyms) (push `(,s (sb-simd-neon:f32.4 0.0f0)) out-bindings))))
                   (setf out-bindings (nreverse out-bindings))
                   (flet ((finish-rgba (r g b a)
                            `(let ((,vr (%v4-clamp ,r (sb-simd-neon:f32.4 0.0f0) (sb-simd-neon:f32.4 1.0f0)))
                                   (,vg (%v4-clamp ,g (sb-simd-neon:f32.4 0.0f0) (sb-simd-neon:f32.4 1.0f0)))
                                   (,vb (%v4-clamp ,b (sb-simd-neon:f32.4 0.0f0) (sb-simd-neon:f32.4 1.0f0)))
                                   (,va (%v4-clamp ,a (sb-simd-neon:f32.4 0.0f0) (sb-simd-neon:f32.4 1.0f0))))
                               (declare (type sb-simd-neon:f32.4 ,vr ,vg ,vb ,va))
                               ,(%v4-store-4-pixels sap-sym off-sym vr vg vb va premul-const))))
                     (let* ((body-form
                              (if mrt-outputs
                                  (%v4-lower pixel-ir pvmap nil nil
                                             (lambda (ig)
                                               (declare (ignore ig))
                                               (destructuring-bind (r g b a) first-out-syms (finish-rgba r g b a))))
                                  (%v4-lower pixel-ir pvmap nil nil
                                             (lambda (vals)
                                               (destructuring-bind (r g b a) vals (finish-rgba r g b a))))))
                            (mut-bindings
                              (append (when uv-mutated `((,uv0 ,v-uvx) (,uv1 ,v-uvy)))
                                      (when fc-mutated `((,fc0 ,v-xf) (,fc1 ,v-yf)))
                                      out-bindings)))
                       (if mut-bindings
                           `(let ,mut-bindings
                              (declare (type sb-simd-neon:f32.4 ,@(mapcar #'first mut-bindings)))
                              ,body-form)
                           body-form))))))

             (emit-scalar-tail (scalar-frame-vmap premul-const)
               (let ((pvmap (make-hash-table :test #'equal)))
                 (maphash (lambda (k v) (setf (gethash k pvmap) v)) scalar-frame-vmap)
                 (let* ((uv0 (if uv-mutated (gensym "SUV-X") uvx-s))
                        (uv1 (if uv-mutated (gensym "SUV-Y") uvy-s))
                        (fc0 (if fc-mutated (gensym "SFC-X") xf-s))
                        (fc1 (if fc-mutated (gensym "SFC-Y") yf-s))
                        (out-bindings nil) (first-out-syms nil))
                   (setf (gethash "uv" pvmap) (list uv0 uv1)
                         (gethash "frag_coord" pvmap) (list fc0 fc1))
                   (dolist (o mrt-outputs)
                     (let* ((oglsl (second o)) (osyms (%sra-fresh-syms oglsl :vec4)))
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
                                              (lambda (ig) (declare (ignore ig))
                                                (destructuring-bind (r g b a) first-out-syms (finish-s r g b a))))
                                  (%sra-lower pixel-ir pvmap empty-fn-map
                                              (lambda (vals)
                                                (destructuring-bind (r g b a) vals (finish-s r g b a))))))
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
                            (,pw4-sym (the fixnum (logand ,pw-sym -4)))
                            ,@unif-bindings)
                       (declare (type single-float ,u-res-0 ,u-res-1 ,inv-w ,inv-h ,u-time-sym ,u-scale-sym)
                                (type fixnum ,pw4-sym)
                                ,@unif-decls
                                (ignorable ,u-res-0 ,u-res-1 ,inv-w ,inv-h ,u-time-sym ,u-scale-sym
                                           ,@(mapcar #'first unif-bindings)))
                       ,(%sra-lower-bindings
                         hoisted-bindings base-vmap empty-fn-map
                         (lambda (scalar-frame-vmap)
                           (multiple-value-bind (splat-bindings splat-decls v4-frame-vmap)
                               (build-frame-splats scalar-frame-vmap)
                             (flet ((make-scanline (premul-const)
                                      `(loop for ,py-sym fixnum from ,y0-sym below ,y1-sym do
                                         (let* ((,row-off (the fixnum (+ ,bo-sym (the fixnum (* ,py-sym ,st-sym)))))
                                                (,yf-s (+ (float ,py-sym 1.0f0) 0.5f0))
                                                (,uvy-s (* ,yf-s ,inv-h))
                                                (,v-yf (sb-simd-neon:f32.4 ,yf-s))
                                                (,v-uvy (sb-simd-neon:f32.4 ,uvy-s))
                                                (,v-xf ,v-xf0))
                                           (declare (type fixnum ,row-off)
                                                    (type single-float ,yf-s ,uvy-s)
                                                    (type sb-simd-neon:f32.4 ,v-yf ,v-uvy ,v-xf)
                                                    (ignorable ,yf-s ,uvy-s ,v-yf ,v-uvy ,v-xf))
                                           ;; 4-wide ARM64 NEON packet loop
                                           (loop for ,px-sym fixnum from 0 below ,pw4-sym by 4 do
                                             (let ((,off-sym (the fixnum (+ ,row-off (the fixnum (ash ,px-sym 2)))))
                                                   (,v-uvx (sb-simd-neon:f32.4* ,v-xf ,v-inv-w)))
                                               (declare (type fixnum ,off-sym)
                                                        (type sb-simd-neon:f32.4 ,v-uvx)
                                                        (ignorable ,v-uvx))
                                               ,(emit-v4-packet v4-frame-vmap premul-const)
                                               (setf ,v-xf (sb-simd-neon:f32.4+ ,v-xf ,v-step-x))))
                                           ;; Scalar SRA tail loop for remaining (width mod 4) pixels
                                           (loop for ,px-sym fixnum from ,pw4-sym below ,pw-sym do
                                             (let* ((,xf-s (+ (float ,px-sym 1.0f0) 0.5f0))
                                                    (,uvx-s (* ,xf-s ,inv-w))
                                                    (,off-sym (the fixnum (+ ,row-off (the fixnum (ash ,px-sym 2))))))
                                               (declare (type single-float ,xf-s ,uvx-s)
                                                        (type fixnum ,off-sym)
                                                        (ignorable ,xf-s ,uvx-s))
                                               ,(emit-scalar-tail scalar-frame-vmap premul-const)))))))
                               `(let* ((,v-xf0 (sb-simd-neon:make-f32.4 0.5f0 1.5f0 2.5f0 3.5f0))
                                       (,v-inv-w (sb-simd-neon:f32.4 ,inv-w))
                                       (,v-step-x (sb-simd-neon:f32.4 4.0f0))
                                       ,@splat-bindings)
                                  (declare (type sb-simd-neon:f32.4 ,v-xf0 ,v-inv-w ,v-step-x)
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

;; Register ARM64 NEON backend hook on aarch64 hosts with NEON
(when (%arm64-neon-available-p)
  (setf *cpu-simd-compiler-hook* #'%simd4-compile-sap-fn))

) ; #+(and arm64 glisp-sb-simd-neon)
