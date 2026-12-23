;;;; src/simd.lisp -- SSE2 kernels for the matrix products, on SBCL (x86-64) only.
;;;;
;;;; SBCL 2.2.6 and later ship the contrib SB-SIMD.  When it can be loaded, the feature
;;;; :VIPASSANA-SSE2 is set and %SIMD-MM-NN, %SIMD-MM-NT and %SIMD-MM-TN are defined with two
;;;; double-floats per instruction (SB-SIMD-SSE2:F64.2; every x86-64 CPU has SSE2).  Anywhere
;;;; else (another Lisp, another CPU, an SBCL without the contrib) the feature is not set, the
;;;; kernels do not exist, and the scalar loops in array-ops.lisp run instead.  The result of
;;;; %SIMD-MM-NN gives the same numbers as the scalar loop for finite inputs (the sums over the
;;;; inner dimension are taken in the same order); the other two sum in a different order from a plain loop, so
;;;; they agree to rounding.  *USE-SIMD* switches the kernels off, for tests and comparisons.

(in-package #:vipassana)

(eval-when (:compile-toplevel :load-toplevel :execute)
  (when (and (member :sbcl *features*) (member :x86-64 *features*))
    (handler-case (progn (require :sb-simd)
                         (when (find-package "SB-SIMD-SSE2")
                           (pushnew :vipassana-sse2 *features*)))
      (error () nil))))

(defvar *use-simd* t
  "True to use the SSE2 matrix kernels when they exist (see src/simd.lisp).")

(defun simd-available-p ()
  "True if this build has the SSE2 kernels."
  #+vipassana-sse2 t
  #-vipassana-sse2 nil)

#+vipassana-sse2
(progn

(defmacro %with-f64.2-accumulators (names inits &body body)
  "Bind each of NAMES to the F64.2 in the matching INITS, declared as such so that they stay in registers."
  `(let ,(mapcar #'list names inits)
     (declare (type sb-simd-sse2:f64.2 ,@names))
     ,@body))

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
  "ADJ (R by K) += G (R by C) B' where B is K by C: row dot products."
  (declare (type %dvec g b adj) (type %dim r k c) (optimize (speed 3) (safety 0) (debug 0)))
  (let ((cv (* 2 (the %dim (floor c 2)))))
    (declare (type %dim cv))
    (dotimes (i r)
      (let ((go (* i c)))
        (declare (type %dim go))
        (dotimes (l k)
          (let ((bo (* l c)) (acc (sb-simd-sse2:f64.2-broadcast 0d0)))
            (declare (type %dim bo))
            (loop :for j :of-type %dim :from 0 :below cv :by 2
                  :do (setf acc (sb-simd-sse2:f64.2+ acc (sb-simd-sse2:f64.2* (sb-simd-sse2:f64.2-aref g (+ go j))
                                                      (sb-simd-sse2:f64.2-aref b (+ bo j))))))
            (multiple-value-bind (s0 s1) (sb-simd-sse2:f64.2-values acc)
              (declare (type double-float s0 s1))
              (when (< cv c) (incf s0 (* (aref g (+ go cv)) (aref b (+ bo cv)))))
              (incf (aref adj (+ (* i k) l)) (+ s0 s1)))))))))

(defun %simd-mm-tn (a g adj r k c)
  "ADJ (K by C) += A' G where A is R by K and G is R by C."
  (declare (type %dvec a g adj) (type %dim r k c) (optimize (speed 3) (safety 0) (debug 0)))
  (let ((cv (* 2 (the %dim (floor c 2)))))
    (declare (type %dim cv))
    (dotimes (i r)
      (let ((go (* i c)) (ao (* i k)))
        (declare (type %dim go ao))
        (dotimes (l k)
          (let ((ail (aref a (+ ao l))) (jo (* l c)))
            (declare (type double-float ail) (type %dim jo))
            (unless (zerop ail)
              (let ((av (sb-simd-sse2:f64.2-broadcast ail)))
                (loop :for j :of-type %dim :from 0 :below cv :by 2
                      :do (setf (sb-simd-sse2:f64.2-aref adj (+ jo j))
                                (sb-simd-sse2:f64.2+ (sb-simd-sse2:f64.2-aref adj (+ jo j))
                                        (sb-simd-sse2:f64.2* av (sb-simd-sse2:f64.2-aref g (+ go j))))))
                (loop :for j :of-type %dim :from cv :below c
                      :do (incf (aref adj (+ jo j)) (* ail (aref g (+ go j)))))))))))))

)
