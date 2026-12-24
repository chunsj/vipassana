;;;; src/simd-avx2.lisp -- AVX2 and FMA kernels for the matrix products, on SBCL (x86-64) only.
;;;;
;;;; Four double-floats per instruction (SB-SIMD-AVX:F64.4) and a fused multiply-add
;;;; (SB-SIMD-FMA:F64.4-FMADD).  They exist when the feature :VIPASSANA-AVX2 is set (see
;;;; src/simd.lisp) and are used only when DETECT-SIMD-LEVEL found AVX2 and FMA on the CPU.  The fused
;;;; multiply-add rounds once where a multiply and an add round twice, so these kernels agree with
;;;; the SSE2 and scalar ones to rounding, not bit for bit.
;;;;
;;;; Two rules keep them fast.  SBCL's scalar floating-point code is encoded as legacy SSE, and a
;;;; legacy SSE instruction that runs while the upper halves of the ymm registers are in use is
;;;; slow (a scalar load inside an AVX loop made it 100 times slower in a test).  So the loops here
;;;; never touch a scalar double: a number to be broadcast is taken from a vector load by a
;;;; permutation, and a sum of lanes goes through memory.  And VZEROUPPER runs before any scalar code
;;;; and at the end of each kernel.
;;;;
;;;; The NN and TN kernels need shapes that fill their tiles.  The functions %AVX2-MM-NN and
;;;; %AVX2-MM-TN copy the operands into zero-padded arrays when a shape does not (the zeros add
;;;; nothing to a product) and %AVX2-NN-FITS-P and %AVX2-TN-FITS-P say whether that is worth it.

(in-package #:vipassana)

#+vipassana-avx2
(progn

(defmacro %with-f64.4-accumulators (names inits &body body)
  "Bind each of NAMES to the F64.4 in the matching INITS, declared so that they stay in registers."
  `(let ,(mapcar #'list names inits)
     (declare (type sb-simd-avx:f64.4 ,@names))
     ,@body))

(defmacro %fma+ (acc a b)
  "ACC += A * B on F64.4 values with one rounding."
  `(setf ,acc (sb-simd-fma:f64.4-fmadd ,a ,b ,acc)))

(defmacro %ld4 (v o) `(sb-simd-avx:f64.4-aref ,v ,o))

(defmacro %bc4 (v m)
  "Lane M (0 to 3, a constant) of the F64.4 V in all four lanes."
  `(sb-simd-avx2::f64.4-permute4x64 ,v ,(* m #b01010101)))

(declaim (inline %round-up))
(defun %round-up (n m) (* m (ceiling n m)))

(defun %avx2-nn-fits-p (r k c)
  "True if the NN kernel is worth using for these dimensions: padding adds at most a third to the
work, and the arrays copied for the padding are few next to the work."
  (let* ((r2 (%round-up r 2)) (k4 (%round-up k 4)) (c16 (%round-up c 16))
         (copied (+ (if (or (/= r r2) (/= k k4)) (* r k) 0)
                    (if (or (/= k k4) (/= c c16)) (* k c) 0)
                    (if (or (/= r r2) (/= c c16)) (* 2 r c) 0))))
    (and (<= (* 3 r2 k4 c16) (* 4 r k c)) (<= (* 64 copied) (* r k c)))))

(defun %avx2-tn-fits-p (r k c)
  "True if the TN kernel is worth using for these dimensions (see %AVX2-NN-FITS-P)."
  (let* ((k4 (%round-up k 4)) (c8 (%round-up c 8))
         (copied (+ (if (/= k k4) (* r k) 0)
                    (if (/= c c8) (* r c) 0)
                    (if (or (/= k k4) (/= c c8)) (* 2 k c) 0))))
    (and (<= (* 3 r k4 c8) (* 4 r k c)) (<= (* 64 copied) (* r k c)))))

(defun %pad-copy (m rows cols rows2 cols2)
  "A new ROWS2 by COLS2 row-major array holding the ROWS by COLS array M in its top left corner."
  (declare (type %dvec m) (type %dim rows cols rows2 cols2) (optimize (speed 3) (safety 0) (debug 0)))
  (let ((p (make-array (* rows2 cols2) :element-type 'double-float :initial-element 0d0)))
    (dotimes (i rows p)
      (let ((so (* i cols)) (to (* i cols2)))
        (declare (type %dim so to))
        (dotimes (j cols) (setf (aref p (+ to j)) (aref m (+ so j))))))))

(defun %unpad-into (p dst rows cols cols2)
  "Copy the top left ROWS by COLS corner of the array P, which has COLS2 columns, into DST."
  (declare (type %dvec p dst) (type %dim rows cols cols2) (optimize (speed 3) (safety 0) (debug 0)))
  (dotimes (i rows)
    (let ((so (* i cols2)) (to (* i cols)))
      (declare (type %dim so to))
      (dotimes (j cols) (setf (aref dst (+ to j)) (aref p (+ so j)))))))

;;; Y (R by C) += A (R by K) B (K by C) for R even, K a multiple of 4 and C a multiple of 16.  A tile
;;; is 2 rows of Y by 16 columns, summed over the whole of K in 8 registers; four numbers of a row of A
;;; are loaded at once and each is broadcast from the register.
(defun %avx2-nn-core (a b y r k c)
  (declare (type %dvec a b y) (type %dim r k c) (optimize (speed 3) (safety 0) (debug 0)))
  (macrolet ((tile-step (m)
               `(let* ((a0 (%bc4 av0 ,m)) (a1 (%bc4 av1 ,m))
                       (p (+ bo (the %dim (* ,m c))))
                       (b0 (%ld4 b p)) (b1 (%ld4 b (+ p 4))) (b2 (%ld4 b (+ p 8))) (b3 (%ld4 b (+ p 12))))
                  (declare (type %dim p) (type sb-simd-avx:f64.4 a0 a1 b0 b1 b2 b3))
                  (%fma+ y00 a0 b0) (%fma+ y01 a0 b1) (%fma+ y02 a0 b2) (%fma+ y03 a0 b3)
                  (%fma+ y10 a1 b0) (%fma+ y11 a1 b1) (%fma+ y12 a1 b2) (%fma+ y13 a1 b3))))
    (loop :for i :of-type %dim :from 0 :below r :by 2
          :do (let ((yo0 (* i c)) (yo1 (* (+ i 1) c)) (ao0 (* i k)) (ao1 (* (+ i 1) k)))
                (declare (type %dim yo0 yo1 ao0 ao1))
                (loop :for j :of-type %dim :from 0 :below c :by 16
                      :do (%with-f64.4-accumulators
                              (y00 y01 y02 y03 y10 y11 y12 y13)
                              ((%ld4 y (+ yo0 j)) (%ld4 y (+ yo0 j 4)) (%ld4 y (+ yo0 j 8)) (%ld4 y (+ yo0 j 12))
                               (%ld4 y (+ yo1 j)) (%ld4 y (+ yo1 j 4)) (%ld4 y (+ yo1 j 8)) (%ld4 y (+ yo1 j 12)))
                            (loop :for l :of-type %dim :from 0 :below k :by 4
                                  :do (let ((av0 (%ld4 a (+ ao0 l))) (av1 (%ld4 a (+ ao1 l)))
                                            (bo (+ (the %dim (* l c)) j)))
                                        (declare (type sb-simd-avx:f64.4 av0 av1) (type %dim bo))
                                        (tile-step 0) (tile-step 1) (tile-step 2) (tile-step 3)))
                            (setf (%ld4 y (+ yo0 j)) y00 (%ld4 y (+ yo0 j 4)) y01
                                  (%ld4 y (+ yo0 j 8)) y02 (%ld4 y (+ yo0 j 12)) y03
                                  (%ld4 y (+ yo1 j)) y10 (%ld4 y (+ yo1 j 4)) y11
                                  (%ld4 y (+ yo1 j 8)) y12 (%ld4 y (+ yo1 j 12)) y13)))))
    (sb-simd-avx:vzeroupper)
    nil))

(defun %avx2-mm-nn (a b y r k c)
  "Y (R by C) += A (R by K) B (K by C), all row-major."
  (declare (type %dvec a b y) (type %dim r k c))
  (let ((r2 (%round-up r 2)) (k4 (%round-up k 4)) (c16 (%round-up c 16)))
    (declare (type %dim r2 k4 c16))
    ;; only the operands that a padded dimension touches are copied
    (let ((pa (if (and (= r r2) (= k k4)) a (%pad-copy a r k r2 k4)))
          (pb (if (and (= k k4) (= c c16)) b (%pad-copy b k c k4 c16)))
          (py (if (and (= r r2) (= c c16)) y (%pad-copy y r c r2 c16))))
      (%avx2-nn-core pa pb py r2 k4 c16)
      (unless (eq py y) (%unpad-into py y r c c16)))
    nil))

;;; ADJ (K by C) += A' G, A is R by K and G is R by C, for K a multiple of 4 and C a multiple of 8.  A
;;; tile is 4 rows of ADJ by 8 columns, summed over all R rows of A and G in 8 registers.
(defun %avx2-tn-core (a g adj r k c)
  (declare (type %dvec a g adj) (type %dim r k c) (optimize (speed 3) (safety 0) (debug 0)))
  (loop :for l :of-type %dim :from 0 :below k :by 4
        :do (let ((o0 (* l c)) (o1 (* (+ l 1) c)) (o2 (* (+ l 2) c)) (o3 (* (+ l 3) c)))
              (declare (type %dim o0 o1 o2 o3))
              (loop :for j :of-type %dim :from 0 :below c :by 8
                    :do (%with-f64.4-accumulators
                            (s00 s01 s10 s11 s20 s21 s30 s31)
                            ((%ld4 adj (+ o0 j)) (%ld4 adj (+ o0 j 4)) (%ld4 adj (+ o1 j)) (%ld4 adj (+ o1 j 4))
                             (%ld4 adj (+ o2 j)) (%ld4 adj (+ o2 j 4)) (%ld4 adj (+ o3 j)) (%ld4 adj (+ o3 j 4)))
                          (dotimes (i r)
                            (let* ((av (%ld4 a (+ l (the %dim (* i k)))))
                                   (gb (+ j (the %dim (* i c))))
                                   (g0 (%ld4 g gb)) (g1 (%ld4 g (+ gb 4)))
                                   (b0 (%bc4 av 0)) (b1 (%bc4 av 1)) (b2 (%bc4 av 2)) (b3 (%bc4 av 3)))
                              (declare (type %dim gb) (type sb-simd-avx:f64.4 av g0 g1 b0 b1 b2 b3))
                              (%fma+ s00 b0 g0) (%fma+ s01 b0 g1) (%fma+ s10 b1 g0) (%fma+ s11 b1 g1)
                              (%fma+ s20 b2 g0) (%fma+ s21 b2 g1) (%fma+ s30 b3 g0) (%fma+ s31 b3 g1)))
                          (setf (%ld4 adj (+ o0 j)) s00 (%ld4 adj (+ o0 j 4)) s01
                                (%ld4 adj (+ o1 j)) s10 (%ld4 adj (+ o1 j 4)) s11
                                (%ld4 adj (+ o2 j)) s20 (%ld4 adj (+ o2 j 4)) s21
                                (%ld4 adj (+ o3 j)) s30 (%ld4 adj (+ o3 j 4)) s31)))))
  (sb-simd-avx:vzeroupper)
  nil)

(defun %avx2-mm-tn (a g adj r k c)
  "ADJ (K by C) += A' G where A is R by K and G is R by C."
  (declare (type %dvec a g adj) (type %dim r k c))
  (let ((k4 (%round-up k 4)) (c8 (%round-up c 8)))
    (declare (type %dim k4 c8))
    (let ((pa (if (= k k4) a (%pad-copy a r k r k4)))
          (pg (if (= c c8) g (%pad-copy g r c r c8)))
          (padj (if (and (= k k4) (= c c8)) adj (%pad-copy adj k c k4 c8))))
      (%avx2-tn-core pa pg padj r k4 c8)
      (unless (eq padj adj) (%unpad-into padj adj k c c8)))
    nil))

;;; ADJ (R by K) += G (R by C) B' where B is K by C: row dot products, in tiles of 2 rows of G by 4 rows
;;; of B with a vector of four partial sums for each.  The partial sums go through a small array of
;;; scratch to the scalar code after VZEROUPPER, which adds them as (p0 + p1) + (p2 + p3) and then
;;; adds the last C mod 4 products one by one.
(defun %avx2-mm-nt (g b adj r k c)
  "ADJ (R by K) += G (R by C) B' where B is K by C."
  (declare (type %dvec g b adj) (type %dim r k c) (optimize (speed 3) (safety 0) (debug 0)))
  (let ((c4 (* 4 (the %dim (floor c 4)))) (r2 (* 2 (the %dim (floor r 2)))) (k4 (* 4 (the %dim (floor k 4))))
        (scratch (make-array 32 :element-type 'double-float :initial-element 0d0)))
    (declare (type %dim c4 r2 k4) (type %dvec scratch) (dynamic-extent scratch))
    (macrolet ((fin (idx ii ll)
                 ;; add the dot product whose four partial sums are in SCRATCH[idx..idx+3] to ADJ[ii, ll]
                 `(let ((s (+ (+ (aref scratch ,idx) (aref scratch (+ ,idx 1)))
                              (+ (aref scratch (+ ,idx 2)) (aref scratch (+ ,idx 3))))))
                    (declare (type double-float s))
                    (loop :for j :of-type %dim :from c4 :below c
                          :do (setf s (+ s (* (aref g (+ (the %dim (* ,ii c)) j)) (aref b (+ (the %dim (* ,ll c)) j))))))
                    (incf (aref adj (+ (the %dim (* ,ii k)) ,ll)) s)))
               (single (ii ll)
                 `(let ((go (* ,ii c)) (bo (* ,ll c)) (acc (sb-simd-avx:f64.4-broadcast 0d0)))
                    (declare (type %dim go bo) (type sb-simd-avx:f64.4 acc))
                    (loop :for j :of-type %dim :from 0 :below c4 :by 4
                          :do (%fma+ acc (%ld4 g (+ go j)) (%ld4 b (+ bo j))))
                    (setf (%ld4 scratch 0) acc)
                    (sb-simd-avx:vzeroupper)
                    (fin 0 ,ii ,ll))))
      (loop :for i :of-type %dim :from 0 :below r2 :by 2
            :do (let ((go0 (* i c)) (go1 (* (+ i 1) c)))
                  (declare (type %dim go0 go1))
                  (loop :for l :of-type %dim :from 0 :below k4 :by 4
                        :do (let ((bo0 (* l c)) (bo1 (* (+ l 1) c)) (bo2 (* (+ l 2) c)) (bo3 (* (+ l 3) c)))
                              (declare (type %dim bo0 bo1 bo2 bo3))
                              (%with-f64.4-accumulators
                                  (a00 a01 a02 a03 a10 a11 a12 a13)
                                  ((sb-simd-avx:f64.4-broadcast 0d0) (sb-simd-avx:f64.4-broadcast 0d0)
                                   (sb-simd-avx:f64.4-broadcast 0d0) (sb-simd-avx:f64.4-broadcast 0d0)
                                   (sb-simd-avx:f64.4-broadcast 0d0) (sb-simd-avx:f64.4-broadcast 0d0)
                                   (sb-simd-avx:f64.4-broadcast 0d0) (sb-simd-avx:f64.4-broadcast 0d0))
                                (loop :for j :of-type %dim :from 0 :below c4 :by 4
                                      :do (let ((g0 (%ld4 g (+ go0 j))) (g1 (%ld4 g (+ go1 j)))
                                                (b0 (%ld4 b (+ bo0 j))) (b1 (%ld4 b (+ bo1 j)))
                                                (b2 (%ld4 b (+ bo2 j))) (b3 (%ld4 b (+ bo3 j))))
                                            (declare (type sb-simd-avx:f64.4 g0 g1 b0 b1 b2 b3))
                                            (%fma+ a00 g0 b0) (%fma+ a01 g0 b1) (%fma+ a02 g0 b2) (%fma+ a03 g0 b3)
                                            (%fma+ a10 g1 b0) (%fma+ a11 g1 b1) (%fma+ a12 g1 b2) (%fma+ a13 g1 b3)))
                                (setf (%ld4 scratch 0) a00 (%ld4 scratch 4) a01 (%ld4 scratch 8) a02 (%ld4 scratch 12) a03
                                      (%ld4 scratch 16) a10 (%ld4 scratch 20) a11 (%ld4 scratch 24) a12 (%ld4 scratch 28) a13))
                              (sb-simd-avx:vzeroupper)
                              (fin 0 i l) (fin 4 i (+ l 1)) (fin 8 i (+ l 2)) (fin 12 i (+ l 3))
                              (fin 16 (+ i 1) l) (fin 20 (+ i 1) (+ l 1)) (fin 24 (+ i 1) (+ l 2)) (fin 28 (+ i 1) (+ l 3))))
                  (loop :for l :of-type %dim :from k4 :below k
                        :do (single i l) (single (+ i 1) l))))
      (loop :for i :of-type %dim :from r2 :below r
            :do (dotimes (l k) (single i l))))
    (sb-simd-avx:vzeroupper)
    nil))

)
