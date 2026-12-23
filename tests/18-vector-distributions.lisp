;;;; tests/18-vector-distributions.lisp -- stand-alone script; prints "failures: 0" when it passes.
;;;; Run it with  sbcl --script tests/18-vector-distributions.lisp  or all of them with tests/run-tests.lisp.
;;;; It defines helpers in the VIPASSANA package, so do not load several tests into one image.
(load (merge-pathnames "support.lisp" #.(or *compile-file-truename* *load-truename*)))
(vp-load-library)
(in-package :vipassana)
(defvar *fails* 0)
(defun check (name ok &optional detail) (unless ok (incf *fails*)) (format t "~:[FAIL~;ok  ~] ~a~@[  (~a)~]~%" ok name detail))
(defun near (a b tol) (<= (abs (- a b)) tol))
(defun sum-of (f &rest vs) (apply #'+ (apply #'map 'list f vs)))
;; ---------- vector parameters make a vector distribution whose log density is the sum
(let* ((p #(0.2d0 0.5d0 0.7d0)) (a #(2d0 3d0 4d0)) (b #(5d0 2d0 1.5d0)))
  (check "beta vector log-pdf = sum of scalar log-pdfs"
         (near (log-pdf (beta a b) p) (sum-of (lambda (x y z) (log-pdf (beta x y) z)) a b p) 1d-10))
  (check "binomial vector log-pdf"
         (near (log-pdf (binomial #(10 20 5) p) #(3 9 4))
               (+ (log-pdf (binomial 10 .2d0) 3) (log-pdf (binomial 20 .5d0) 9) (log-pdf (binomial 5 .7d0) 4)) 1d-10))
  (check "binomial with a scalar n and a non-count datum gives no density"
         (null (log-pdf (binomial 10 p) #(3 9.5d0 4))))
  (check "flip vector log-pdf (booleans or 0/1)"
         (and (near (log-pdf (flip p) #(t nil t)) (+ (log .2d0) (log .5d0) (log .7d0)) 1d-10)
              (near (log-pdf (flip p) #(1d0 0d0 1d0)) (+ (log .2d0) (log .5d0) (log .7d0)) 1d-10)))
  (check "poisson vector log-pdf"
         (near (log-pdf (poisson a) #(1 2 3))
               (+ (log-pdf (poisson 2d0) 1) (log-pdf (poisson 3d0) 2) (log-pdf (poisson 4d0) 3)) 1d-10))
  (check "student-t vector log-pdf, vector mu and sigma"
         (near (log-pdf (student-t 5d0 a b) p) (sum-of (lambda (x y z) (log-pdf (student-t 5d0 x y) z)) a b p) 1d-10))
  (check "student-t vector log-pdf, vector nu"
         (near (log-pdf (student-t a 0d0 b) p) (sum-of (lambda (x y z) (log-pdf (student-t x 0d0 y) z)) a b p) 1d-10))
  (check "a vector distribution still has its component distributions"
         (= (length (independent-dists (beta a b))) 3)))
(check "$gather" (equalp ($gather #(10d0 20d0 30d0) #(2 0 0 1)) #(30d0 10d0 10d0 20d0)))
;; ---------- gradient: vector nodes agree with scalar nodes and finite differences
(defquery gq (y n g)
  (let* ((om (sample (iid (beta 2 2) 3))) (kap (sample (iid (gamma 2 0.1d0) 3)))
         (th (sample (beta ($+ ($* ($gather om g) ($gather kap g)) 1d0) ($+ ($* ($- 1d0 ($gather om g)) ($gather kap g)) 1d0))))
         (nu ($+ 1d0 (sample (exponential 0.1d0)))))
    (observe (binomial n th) y)
    (observe (student-t nu th 0.3d0) ($* 0.3d0 y))
    (observe (poisson ($exp th)) y)
    (observe (flip th) ($* 0d0 y))
    ($aref om 0)))
(let* ((m 9) (g (coerce (loop :for i :below m :collect (mod i 3)) (quote (simple-array fixnum (*))))) (y (make-array m :element-type 'double-float))
       (n (make-array m :element-type 'double-float :initial-element 12d0)))
  (dotimes (i m) (setf (aref y i) (float (+ 2 (mod (* i 5) 7)) 1d0)))
  (multiple-value-bind (s st) (doquery :nuts 'gq (list y n g) :samples 40 :burn-in 40 :gradient :vector-reverse-mode)
    (declare (ignore s))
    (check "NUTS runs with vector reverse mode on the vector distributions" (plusp (getf st :acceptance))))
  (multiple-value-bind (s st) (doquery :nuts 'gq (list y n g) :samples 40 :burn-in 40 :gradient :finite-difference)
    (declare (ignore s))
    (check "...and with finite differences" (plusp (getf st :acceptance)))))
(let* ((q0 (vector 0.3d0 0.55d0 0.8d0))
       (f (lambda (q) ($+ (log-pdf (beta #(2d0 3d0 4d0) #(5d0 2d0 1.5d0)) q)
                          (log-pdf (binomial #(10d0 20d0 5d0) q) #(3d0 9d0 4d0))
                          (log-pdf (flip q) #(1d0 0d0 1d0))
                          (log-pdf (poisson ($* 3d0 q)) #(1d0 2d0 3d0))
                          (log-pdf (student-t 4d0 q 0.5d0) #(0.2d0 0.6d0 0.9d0)))))
       (gv (vad-gradient f q0)) (gs (ad-gradient f q0)) (gf (fd-gradient f q0)))
  (check "gradients of the vector distributions: vector mode = scalar mode = finite differences"
         (and (every (lambda (a b) (near a b 1d-9)) gv gs) (every (lambda (a b) (near a b 1d-4)) gv gf))
         (format nil "~{~,5f~^ ~} | ~{~,5f~^ ~} | ~{~,5f~^ ~}" (coerce gv 'list) (coerce gs 'list) (coerce gf 'list))))
;; ---------- boundary probabilities: zero density if the data need them, finite if not
(check "flip vector: observation with probability 0 has no density" (null (log-pdf (flip #(0d0 0.5d0)) #(1d0 1d0))))
(check "flip vector: p = 0 with z = 0 is fine" (near (log-pdf (flip #(0d0 0.5d0)) #(0d0 1d0)) (log 0.5d0) 1d-12))
(check "binomial vector: p = 1 with z = n is fine, z < n has no density"
       (and (near (log-pdf (binomial 5 #(1d0 0.5d0)) #(5 2)) (+ (log 10d0) (* 5 (log 0.5d0))) 1d-10)
            (null (log-pdf (binomial 5 #(1d0 0.5d0)) #(4 2)))))
(format t "failures: ~d~%" *fails*)
