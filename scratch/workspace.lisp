(defpackage :vipassana-scratch
  (:use #:common-lisp
        #:vipassana))

(in-package :vipassana-scratch)

(let* ((a ($matrix '((1d0 2d0 3d0) (4d0 5d0 6d0))))
       (b ($matrix '((7d0 8d0) (9d0 10d0) (11d0 12d0))))
       (want (make-array '(2 2) :element-type 'double-float :initial-contents '((58d0 64d0) (139d0 154d0)))))
  (mu:prn a)
  (mu:prn b)
  (mu:prn ($matmul a b))
  (mu:prn want))

($rand 2 2)
($randn 2 3)

($row)
(histogram)
(mean)

($sum)

($rand 100 100)

(setf vp::*use-simd* nil)
(let ((a ($rand 1000 1000))
      (b ($rand 1000 1000)))
  (time (loop :repeat 10 :do ($matmul a b)))
  T)

(identity vp::*use-simd*)
(identity vp::*simd-best*)
