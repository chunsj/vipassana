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

(setf vp::*use-simd* T)
(setf vp::*simd-best* :AVX2)
(let ((a ($rand 1000 1000))
      (b ($rand 1000 1000)))
  (time (loop :repeat 1 :do ($matmul a b)))
  T)

(identity vp::*use-simd*)
(identity vp::*simd-best*)

(in-package #:vipassana)

(defun rnd (n)
  (let ((v (make-array n :element-type 'double-float)))
    (dotimes (i n v) (setf (aref v i) (- (random 2d0) 1d0)))))

(defun best-ms (thunk reps)
  (funcall thunk)
  (loop :repeat reps
        :minimize (let ((t0 (get-internal-real-time)))
                    (funcall thunk)
                    (/ (* 1000d0 (- (get-internal-real-time) t0))
                       internal-time-units-per-second))))

(format t "level ~a~%" (simd-available-p))
(dolist (n '(128 256 512 1000))
  (let ((a (rnd (* n n))) (b (rnd (* n n))) (g (rnd (* n n)))
        (y (rnd (* n n))) (d (rnd (* n n))))
    (format t "n=~d~%" n)
    (dolist (mode '(nil :sse2 t))
      (let ((*use-simd* mode))
        (format t "  ~5a  A.B ~8,1f   G.B' ~8,1f   A'.G ~8,1f ms~%" mode
                (best-ms (lambda () (%mm-nn a b y n n n)) 3)
                (best-ms (lambda () (%mm-nt g b d n n n)) 3)
                (best-ms (lambda () (%mm-tn a g d n n n)) 3))))))
