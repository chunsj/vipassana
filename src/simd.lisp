;;;; src/simd.lisp -- SIMD kernels for the matrix products, on SBCL (x86-64) only.
;;;;
;;;; SBCL 2.2.6 and later ship the contrib SB-SIMD.  When it can be loaded, the feature
;;;; :VIPASSANA-SSE2 is set and %SIMD-MM-NN, %SIMD-MM-NT and %SIMD-MM-TN are defined with two
;;;; double-floats per instruction (SB-SIMD-SSE2:F64.2; every x86-64 CPU has SSE2).  The packages
;;;; for AVX2 and FMA, which give four per instruction and a fused multiply-add, set the feature
;;;; :VIPASSANA-AVX2, and src/simd-avx2.lisp defines the kernels for them; the CPU is asked when the
;;;; library is loaded (DETECT-SIMD-LEVEL), because such a kernel stops a CPU without them.  Anywhere
;;;; else (another Lisp, another CPU, an SBCL without the contrib) the features are not set, the
;;;; kernels do not exist, and the scalar loops in array-ops.lisp run instead.
;;;;
;;;; The SSE2 kernels give the same numbers as the scalar loops for finite inputs.  The AVX2 ones use
;;;; fused multiply-add, which rounds once instead of twice, so they agree with the others to rounding
;;;; only.  *USE-SIMD* chooses the kernels, for tests and comparisons.

(in-package #:vipassana)

(eval-when (:compile-toplevel :load-toplevel :execute)
  (when (and (member :sbcl *features*) (member :x86-64 *features*))
    (handler-case (progn (require :sb-simd)
                         (when (find-package "SB-SIMD-SSE2")
                           (pushnew :vipassana-sse2 *features*))
                         ;; the AVX2 kernels also use SB-SIMD-AVX2::F64.4-PERMUTE4X64, which is not exported
                         (when (and (find-package "SB-SIMD-AVX2") (find-package "SB-SIMD-FMA")
                                    (let ((s (find-symbol "F64.4-PERMUTE4X64" "SB-SIMD-AVX2")))
                                      (and s (fboundp s))))
                           (pushnew :vipassana-avx2 *features*)))
      (error () nil))))

(defvar *use-simd* t
  "T (or :AVX2) to use the best SIMD kernels this machine has, :SSE2 to use the SSE2 kernels even where
AVX2 and FMA are there, NIL for the scalar loops.")

(defvar *simd-best* nil
  "The best kernel level of this machine: :AVX2, :SSE2 or NIL.  Set by DETECT-SIMD-LEVEL.")

(defun detect-simd-level ()
  "Ask the CPU what it has, set *SIMD-BEST* to :AVX2, :SSE2 or NIL and return it.  The library does
this when it is loaded; call it again if a saved image runs on another machine."
  (setf *simd-best*
        (cond #+vipassana-avx2
              ((ignore-errors
                (and (sb-simd-internals:instruction-set-available-p (sb-simd-internals:find-instruction-set :avx2))
                     (sb-simd-internals:instruction-set-available-p (sb-simd-internals:find-instruction-set :fma))))
               :avx2)
              #+vipassana-sse2
              (t :sse2)
              (t nil))))

(detect-simd-level)

(defun simd-available-p ()
  "The best kernel level of this machine, :AVX2 or :SSE2, or NIL when only the scalar loops exist."
  *simd-best*)

(declaim (inline %simd-level))
(defun %simd-level ()
  "The kernel level in use now: :AVX2, :SSE2 or NIL, from *USE-SIMD* and what the machine has."
  (let ((u *use-simd*))
    (cond ((null u) nil)
          ((eq u :sse2) (and *simd-best* :sse2))
          (t *simd-best*))))

#+vipassana-sse2
(progn

(defmacro %with-f64.2-accumulators (names inits &body body)
  "Bind each of NAMES to the F64.2 in the matching INITS, declared as such so that they stay in registers."
  `(let ,(mapcar #'list names inits)
     (declare (type sb-simd-sse2:f64.2 ,@names))
     ,@body))

(defmacro %acc+ (acc a b)
  "ACC += A * B on F64.2 values (multiply, round, add, round: the same as the scalar code)."
  `(setf ,acc (sb-simd-sse2:f64.2+ ,acc (sb-simd-sse2:f64.2* ,a ,b))))

(defun %simd-mm-nn (a b y r k c)
  "Y (R by C) += A (R by K) B (K by C), all row-major.  Tiles of 2 rows by 8 columns are summed over
the whole inner dimension in registers, in the order of the scalar loop (y + a0 b0 + a1 b1 + ...), so
that for finite numbers the result is the same as the scalar kernel's."
  (declare (type %dvec a b y) (type %dim r k c) (optimize (speed 3) (safety 0) (debug 0)))
  (let ((r2 (* 2 (the %dim (floor r 2)))) (c8 (* 8 (the %dim (floor c 8)))) (c2 (* 2 (the %dim (floor c 2)))))
    (declare (type %dim r2 c8 c2))
    ;; two rows at a time
    (loop :for i :of-type %dim :from 0 :below r2 :by 2
          :do (let ((yo0 (* i c)) (yo1 (* (+ i 1) c)) (ao0 (* i k)) (ao1 (* (+ i 1) k)))
                (declare (type %dim yo0 yo1 ao0 ao1))
                (loop :for j :of-type %dim :from 0 :below c8 :by 8
                      :do (%with-f64.2-accumulators
                              (y00 y01 y02 y03 y10 y11 y12 y13)
                              ((sb-simd-sse2:f64.2-aref y (+ yo0 j)) (sb-simd-sse2:f64.2-aref y (+ yo0 j 2))
                               (sb-simd-sse2:f64.2-aref y (+ yo0 j 4)) (sb-simd-sse2:f64.2-aref y (+ yo0 j 6))
                               (sb-simd-sse2:f64.2-aref y (+ yo1 j)) (sb-simd-sse2:f64.2-aref y (+ yo1 j 2))
                               (sb-simd-sse2:f64.2-aref y (+ yo1 j 4)) (sb-simd-sse2:f64.2-aref y (+ yo1 j 6)))
                            (dotimes (l k)
                              (let* ((bo (+ (the %dim (* l c)) j))
                                     (a0 (sb-simd-sse2:f64.2-broadcast (aref a (+ ao0 l))))
                                     (a1 (sb-simd-sse2:f64.2-broadcast (aref a (+ ao1 l))))
                                     (b0 (sb-simd-sse2:f64.2-aref b bo)) (b1 (sb-simd-sse2:f64.2-aref b (+ bo 2)))
                                     (b2 (sb-simd-sse2:f64.2-aref b (+ bo 4))) (b3 (sb-simd-sse2:f64.2-aref b (+ bo 6))))
                                (declare (type sb-simd-sse2:f64.2 a0 a1 b0 b1 b2 b3))
                                (setf y00 (sb-simd-sse2:f64.2+ y00 (sb-simd-sse2:f64.2* a0 b0))
                                      y01 (sb-simd-sse2:f64.2+ y01 (sb-simd-sse2:f64.2* a0 b1))
                                      y02 (sb-simd-sse2:f64.2+ y02 (sb-simd-sse2:f64.2* a0 b2))
                                      y03 (sb-simd-sse2:f64.2+ y03 (sb-simd-sse2:f64.2* a0 b3))
                                      y10 (sb-simd-sse2:f64.2+ y10 (sb-simd-sse2:f64.2* a1 b0))
                                      y11 (sb-simd-sse2:f64.2+ y11 (sb-simd-sse2:f64.2* a1 b1))
                                      y12 (sb-simd-sse2:f64.2+ y12 (sb-simd-sse2:f64.2* a1 b2))
                                      y13 (sb-simd-sse2:f64.2+ y13 (sb-simd-sse2:f64.2* a1 b3)))))
                            (setf (sb-simd-sse2:f64.2-aref y (+ yo0 j)) y00
                                  (sb-simd-sse2:f64.2-aref y (+ yo0 j 2)) y01
                                  (sb-simd-sse2:f64.2-aref y (+ yo0 j 4)) y02
                                  (sb-simd-sse2:f64.2-aref y (+ yo0 j 6)) y03
                                  (sb-simd-sse2:f64.2-aref y (+ yo1 j)) y10
                                  (sb-simd-sse2:f64.2-aref y (+ yo1 j 2)) y11
                                  (sb-simd-sse2:f64.2-aref y (+ yo1 j 4)) y12
                                  (sb-simd-sse2:f64.2-aref y (+ yo1 j 6)) y13)))
                ;; the remaining columns of both rows, two at a time, then one at a time
                (loop :for j :of-type %dim :from c8 :below c2 :by 2
                      :do (%with-f64.2-accumulators
                              (y0 y1)
                              ((sb-simd-sse2:f64.2-aref y (+ yo0 j)) (sb-simd-sse2:f64.2-aref y (+ yo1 j)))
                            (dotimes (l k)
                              (let ((bv (sb-simd-sse2:f64.2-aref b (+ (the %dim (* l c)) j))))
                                (setf y0 (sb-simd-sse2:f64.2+ y0 (sb-simd-sse2:f64.2* (sb-simd-sse2:f64.2-broadcast (aref a (+ ao0 l))) bv))
                                      y1 (sb-simd-sse2:f64.2+ y1 (sb-simd-sse2:f64.2* (sb-simd-sse2:f64.2-broadcast (aref a (+ ao1 l))) bv)))))
                            (setf (sb-simd-sse2:f64.2-aref y (+ yo0 j)) y0
                                  (sb-simd-sse2:f64.2-aref y (+ yo1 j)) y1)))
                (when (< c2 c)
                  (let ((s0 (aref y (+ yo0 c2))) (s1 (aref y (+ yo1 c2))))
                    (declare (type double-float s0 s1))
                    (dotimes (l k)
                      (let ((bv (aref b (+ (the %dim (* l c)) c2))))
                        (setf s0 (+ s0 (* (aref a (+ ao0 l)) bv)) s1 (+ s1 (* (aref a (+ ao1 l)) bv)))))
                    (setf (aref y (+ yo0 c2)) s0 (aref y (+ yo1 c2)) s1)))))
    ;; a last single row
    (when (< r2 r)
      (let ((yo (* r2 c)) (ao (* r2 k)))
        (declare (type %dim yo ao))
        (loop :for j :of-type %dim :from 0 :below c2 :by 2
              :do (%with-f64.2-accumulators (y0) ((sb-simd-sse2:f64.2-aref y (+ yo j)))
                    (dotimes (l k)
                      (setf y0 (sb-simd-sse2:f64.2+ y0 (sb-simd-sse2:f64.2* (sb-simd-sse2:f64.2-broadcast (aref a (+ ao l)))
                                                                              (sb-simd-sse2:f64.2-aref b (+ (the %dim (* l c)) j))))))
                    (setf (sb-simd-sse2:f64.2-aref y (+ yo j)) y0)))
        (when (< c2 c)
          (let ((s0 (aref y (+ yo c2))))
            (declare (type double-float s0))
            (dotimes (l k) (setf s0 (+ s0 (* (aref a (+ ao l)) (aref b (+ (the %dim (* l c)) c2))))))
            (setf (aref y (+ yo c2)) s0)))))
    nil))

(defun %simd-mm-nt (g b adj r k c)
  "ADJ (R by K) += G (R by C) B' where B is K by C: row dot products.  Each dot product keeps the
scalar kernel's two partial sums (even and odd columns, an odd last column going to the even one), so
the results are the same; tiles of 2 rows of G by 4 rows of B are formed together to save loads."
  (declare (type %dvec g b adj) (type %dim r k c) (optimize (speed 3) (safety 0) (debug 0)))
  (let ((cv (* 2 (the %dim (floor c 2)))) (r2 (* 2 (the %dim (floor r 2)))) (k4 (* 4 (the %dim (floor k 4)))))
    (declare (type %dim cv r2 k4))
    (macrolet ((fin (acc ii ll)
                 ;; add the dot product held in ACC (and an odd last column) to ADJ[ii, ll]
                 `(multiple-value-bind (s0 s1) (sb-simd-sse2:f64.2-values ,acc)
                    (declare (type double-float s0 s1))
                    (when (< cv c)
                      (incf s0 (* (aref g (+ (the %dim (* ,ii c)) cv)) (aref b (+ (the %dim (* ,ll c)) cv)))))
                    (incf (aref adj (+ (the %dim (* ,ii k)) ,ll)) (+ s0 s1))))
               (single (ii ll)
                 `(let ((go (* ,ii c)) (bo (* ,ll c)) (acc (sb-simd-sse2:f64.2-broadcast 0d0)))
                    (declare (type %dim go bo) (type sb-simd-sse2:f64.2 acc))
                    (loop :for j :of-type %dim :from 0 :below cv :by 2
                          :do (%acc+ acc (sb-simd-sse2:f64.2-aref g (+ go j)) (sb-simd-sse2:f64.2-aref b (+ bo j))))
                    (fin acc ,ii ,ll))))
      ;; tiles
      (loop :for i :of-type %dim :from 0 :below r2 :by 2
            :do (let ((go0 (* i c)) (go1 (* (+ i 1) c)))
                  (declare (type %dim go0 go1))
                  (loop :for l :of-type %dim :from 0 :below k4 :by 4
                        :do (let ((bo0 (* l c)) (bo1 (* (+ l 1) c)) (bo2 (* (+ l 2) c)) (bo3 (* (+ l 3) c))
                                  (a00 (sb-simd-sse2:f64.2-broadcast 0d0)) (a01 (sb-simd-sse2:f64.2-broadcast 0d0))
                                  (a02 (sb-simd-sse2:f64.2-broadcast 0d0)) (a03 (sb-simd-sse2:f64.2-broadcast 0d0))
                                  (a10 (sb-simd-sse2:f64.2-broadcast 0d0)) (a11 (sb-simd-sse2:f64.2-broadcast 0d0))
                                  (a12 (sb-simd-sse2:f64.2-broadcast 0d0)) (a13 (sb-simd-sse2:f64.2-broadcast 0d0)))
                              (declare (type %dim bo0 bo1 bo2 bo3)
                                       (type sb-simd-sse2:f64.2 a00 a01 a02 a03 a10 a11 a12 a13))
                              (loop :for j :of-type %dim :from 0 :below cv :by 2
                                    :do (let ((g0 (sb-simd-sse2:f64.2-aref g (+ go0 j)))
                                              (g1 (sb-simd-sse2:f64.2-aref g (+ go1 j)))
                                              (b0 (sb-simd-sse2:f64.2-aref b (+ bo0 j)))
                                              (b1 (sb-simd-sse2:f64.2-aref b (+ bo1 j)))
                                              (b2 (sb-simd-sse2:f64.2-aref b (+ bo2 j)))
                                              (b3 (sb-simd-sse2:f64.2-aref b (+ bo3 j))))
                                          (declare (type sb-simd-sse2:f64.2 g0 g1 b0 b1 b2 b3))
                                          (%acc+ a00 g0 b0) (%acc+ a01 g0 b1) (%acc+ a02 g0 b2) (%acc+ a03 g0 b3)
                                          (%acc+ a10 g1 b0) (%acc+ a11 g1 b1) (%acc+ a12 g1 b2) (%acc+ a13 g1 b3)))
                              (fin a00 i l) (fin a01 i (+ l 1)) (fin a02 i (+ l 2)) (fin a03 i (+ l 3))
                              (fin a10 (+ i 1) l) (fin a11 (+ i 1) (+ l 1)) (fin a12 (+ i 1) (+ l 2)) (fin a13 (+ i 1) (+ l 3))))
                  ;; the remaining rows of B for these two rows of G
                  (loop :for l :of-type %dim :from k4 :below k
                        :do (single i l) (single (+ i 1) l))))
      ;; a last row of G
      (loop :for i :of-type %dim :from r2 :below r
            :do (dotimes (l k) (single i l))))
    nil))

(defun %simd-mm-tn (a g adj r k c)
  "ADJ (K by C) += A' G where A is R by K and G is R by C.  Tiles of 2 rows of ADJ by 8 columns are
summed over all R rows of A and G in registers, in increasing order of the row, which is the order of
the scalar loop.  Unlike the scalar kernel this does not skip zeros of A, so the two differ only when
G has non-finite entries."
  (declare (type %dvec a g adj) (type %dim r k c) (optimize (speed 3) (safety 0) (debug 0)))
  (let ((k2 (* 2 (the %dim (floor k 2)))) (c8 (* 8 (the %dim (floor c 8)))) (c2 (* 2 (the %dim (floor c 2)))))
    (declare (type %dim k2 c8 c2))
    ;; two rows of ADJ at a time
    (loop :for l :of-type %dim :from 0 :below k2 :by 2
          :do (let ((o0 (* l c)) (o1 (* (+ l 1) c)))
                (declare (type %dim o0 o1))
                (loop :for j :of-type %dim :from 0 :below c8 :by 8
                      :do (%with-f64.2-accumulators
                              (s00 s01 s02 s03 s10 s11 s12 s13)
                              ((sb-simd-sse2:f64.2-aref adj (+ o0 j)) (sb-simd-sse2:f64.2-aref adj (+ o0 j 2))
                               (sb-simd-sse2:f64.2-aref adj (+ o0 j 4)) (sb-simd-sse2:f64.2-aref adj (+ o0 j 6))
                               (sb-simd-sse2:f64.2-aref adj (+ o1 j)) (sb-simd-sse2:f64.2-aref adj (+ o1 j 2))
                               (sb-simd-sse2:f64.2-aref adj (+ o1 j 4)) (sb-simd-sse2:f64.2-aref adj (+ o1 j 6)))
                            (dotimes (i r)
                              (let* ((ai (+ l (the %dim (* i k)))) (gb (+ j (the %dim (* i c))))
                                     (a0 (sb-simd-sse2:f64.2-broadcast (aref a ai)))
                                     (a1 (sb-simd-sse2:f64.2-broadcast (aref a (+ ai 1))))
                                     (g0 (sb-simd-sse2:f64.2-aref g gb)) (g1 (sb-simd-sse2:f64.2-aref g (+ gb 2)))
                                     (g2 (sb-simd-sse2:f64.2-aref g (+ gb 4))) (g3 (sb-simd-sse2:f64.2-aref g (+ gb 6))))
                                (declare (type %dim ai gb) (type sb-simd-sse2:f64.2 a0 a1 g0 g1 g2 g3))
                                (%acc+ s00 a0 g0) (%acc+ s01 a0 g1) (%acc+ s02 a0 g2) (%acc+ s03 a0 g3)
                                (%acc+ s10 a1 g0) (%acc+ s11 a1 g1) (%acc+ s12 a1 g2) (%acc+ s13 a1 g3)))
                            (setf (sb-simd-sse2:f64.2-aref adj (+ o0 j)) s00
                                  (sb-simd-sse2:f64.2-aref adj (+ o0 j 2)) s01
                                  (sb-simd-sse2:f64.2-aref adj (+ o0 j 4)) s02
                                  (sb-simd-sse2:f64.2-aref adj (+ o0 j 6)) s03
                                  (sb-simd-sse2:f64.2-aref adj (+ o1 j)) s10
                                  (sb-simd-sse2:f64.2-aref adj (+ o1 j 2)) s11
                                  (sb-simd-sse2:f64.2-aref adj (+ o1 j 4)) s12
                                  (sb-simd-sse2:f64.2-aref adj (+ o1 j 6)) s13)))
                (loop :for j :of-type %dim :from c8 :below c2 :by 2
                      :do (%with-f64.2-accumulators
                              (s0 s1)
                              ((sb-simd-sse2:f64.2-aref adj (+ o0 j)) (sb-simd-sse2:f64.2-aref adj (+ o1 j)))
                            (dotimes (i r)
                              (let* ((ai (+ l (the %dim (* i k))))
                                     (gv (sb-simd-sse2:f64.2-aref g (+ j (the %dim (* i c))))))
                                (declare (type %dim ai))
                                (%acc+ s0 (sb-simd-sse2:f64.2-broadcast (aref a ai)) gv)
                                (%acc+ s1 (sb-simd-sse2:f64.2-broadcast (aref a (+ ai 1))) gv)))
                            (setf (sb-simd-sse2:f64.2-aref adj (+ o0 j)) s0
                                  (sb-simd-sse2:f64.2-aref adj (+ o1 j)) s1)))
                (when (< c2 c)
                  (let ((s0 (aref adj (+ o0 c2))) (s1 (aref adj (+ o1 c2))))
                    (declare (type double-float s0 s1))
                    (dotimes (i r)
                      (let ((ai (+ l (the %dim (* i k)))) (gv (aref g (+ c2 (the %dim (* i c))))))
                        (declare (type %dim ai))
                        (setf s0 (+ s0 (* (aref a ai) gv)) s1 (+ s1 (* (aref a (+ ai 1)) gv)))))
                    (setf (aref adj (+ o0 c2)) s0 (aref adj (+ o1 c2)) s1)))))
    ;; a last single row of ADJ
    (when (< k2 k)
      (let ((o (* k2 c)))
        (declare (type %dim o))
        (loop :for j :of-type %dim :from 0 :below c8 :by 8
              :do (%with-f64.2-accumulators
                      (s0 s1 s2 s3)
                      ((sb-simd-sse2:f64.2-aref adj (+ o j)) (sb-simd-sse2:f64.2-aref adj (+ o j 2))
                       (sb-simd-sse2:f64.2-aref adj (+ o j 4)) (sb-simd-sse2:f64.2-aref adj (+ o j 6)))
                    (dotimes (i r)
                      (let* ((gb (+ j (the %dim (* i c))))
                             (a0 (sb-simd-sse2:f64.2-broadcast (aref a (+ k2 (the %dim (* i k)))))))
                        (declare (type %dim gb))
                        (%acc+ s0 a0 (sb-simd-sse2:f64.2-aref g gb))
                        (%acc+ s1 a0 (sb-simd-sse2:f64.2-aref g (+ gb 2)))
                        (%acc+ s2 a0 (sb-simd-sse2:f64.2-aref g (+ gb 4)))
                        (%acc+ s3 a0 (sb-simd-sse2:f64.2-aref g (+ gb 6)))))
                    (setf (sb-simd-sse2:f64.2-aref adj (+ o j)) s0
                          (sb-simd-sse2:f64.2-aref adj (+ o j 2)) s1
                          (sb-simd-sse2:f64.2-aref adj (+ o j 4)) s2
                          (sb-simd-sse2:f64.2-aref adj (+ o j 6)) s3)))
        (loop :for j :of-type %dim :from c8 :below c2 :by 2
              :do (%with-f64.2-accumulators (s0) ((sb-simd-sse2:f64.2-aref adj (+ o j)))
                    (dotimes (i r)
                      (%acc+ s0 (sb-simd-sse2:f64.2-broadcast (aref a (+ k2 (the %dim (* i k)))))
                             (sb-simd-sse2:f64.2-aref g (+ j (the %dim (* i c))))))
                    (setf (sb-simd-sse2:f64.2-aref adj (+ o j)) s0)))
        (when (< c2 c)
          (let ((s0 (aref adj (+ o c2))))
            (declare (type double-float s0))
            (dotimes (i r)
              (setf s0 (+ s0 (* (aref a (+ k2 (the %dim (* i k)))) (aref g (+ c2 (the %dim (* i c))))))))
            (setf (aref adj (+ o c2)) s0)))))
    nil))

)
