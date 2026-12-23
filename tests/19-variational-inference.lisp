;;;; tests/19-variational-inference.lisp -- stand-alone script; prints "failures: 0" when it passes.
;;;; Run it with  sbcl --script tests/19-variational-inference.lisp  or all of them with tests/run-tests.lisp.
;;;; :ADVI against exact conjugate answers, against :NUTS, and its failure modes.
(load (merge-pathnames "support.lisp" #.(or *compile-file-truename* *load-truename*)))
(vp-load-library)
(in-package :vipassana)
(setf *random-state* (sb-ext:seed-random-state 19))
(defvar *fails* 0)
(defun check (name ok &optional detail) (unless ok (incf *fails*)) (format t "~:[FAIL~;ok  ~] ~a~@[  ~a~]~%" ok name detail))
(defun sd (xs) (sqrt (variance xs)))
(defun close-p (a b tol) (<= (abs (- a b)) tol))

;;; 1. Gaussian posterior: mean-field is exact.  mu ~ N(0, 3), y | mu ~ N(mu, 1), y = 2.
;;;    posterior N(1.8, 0.9); log evidence = log N(2; 0, sqrt 10).
(defquery nn (y) (let ((mu (sample (normal 0 3)))) (observe (normal mu 1) y) mu))
(let ((log-z (- (* -0.5d0 (log (* 2 pi 10))) (/ 4d0 20))))
  (multiple-value-bind (s st) (doquery :advi #'nn '(2d0) :samples 4000)
    (check "normal-normal: fitted mean 1.8" (close-p (aref (getf st :mu) 0) 1.8d0 0.1d0) (format nil "~,3f" (aref (getf st :mu) 0)))
    (check "normal-normal: fitted sd sqrt(0.9)" (close-p (aref (getf st :sd) 0) (sqrt 0.9d0) 0.1d0) (format nil "~,3f" (aref (getf st :sd) 0)))
    (check "normal-normal: sample mean and sd" (and (close-p (mean s) 1.8d0 0.1d0) (close-p (sd s) (sqrt 0.9d0) 0.1d0))
           (format nil "~,3f ~,3f" (mean s) (sd s)))
    (check "normal-normal: ELBO is the log evidence (exact for a Gaussian posterior)"
           (close-p (getf st :elbo) log-z 0.25d0) (format nil "elbo ~,3f exact ~,3f" (getf st :elbo) log-z))
    (check "statistics: family, dimension, gradient method, step size"
           (and (eq (getf st :family) :mean-field) (= (getf st :dimension) 1)
                (eq (getf st :gradient) :vector-reverse-mode) (realp (getf st :learning-rate))))
    (check "ELBO trace: a vector of finite estimates that ends near the final ELBO"
           (let ((tr (getf st :elbo-trace)))
             (and (simple-vector-p tr) (> (length tr) 20) (every #'realp tr)
                  (close-p (mean (coerce (subseq tr (- (length tr) 20)) 'list)) (getf st :elbo) 0.5d0)))))
  (multiple-value-bind (s st) (doquery :advi #'nn '(2d0) :samples 1000 :learning-rate 0.05d0 :iterations 1500)
    (declare (ignore s))
    (check "a given learning rate is used as is" (and (= (getf st :learning-rate) 0.05d0) (close-p (aref (getf st :mu) 0) 1.8d0 0.15d0)))))

;;; 2. Correlated Gaussian posterior: y ~ MVN(mu, [[1 .9] [.9 1]]), mu ~ N(0, 10^2) per coordinate.
;;;    The posterior is nearly N(y, Sigma): sd 0.995, correlation 0.9.  Mean-field cannot represent
;;;    the correlation and shrinks to sd sqrt(1 - rho^2) = 0.436 (the precision's diagonal).
(defquery biv (y) (let ((mu (sample (iid (normal 0 10) 2))))
                    (observe (mvn mu ($matrix '((1d0 0.9d0) (0.9d0 1d0)))) y) mu))
(defun correlation (a b)
  (let ((ma (mean a)) (mb (mean b)))
    (/ (/ (reduce #'+ (mapcar (lambda (x y) (* (- x ma) (- y mb))) a b)) (length a))
       (sqrt (* (variance a) (variance b))))))
(let ((exact-log-z (- (- (log (* 2 pi))) (* 0.5d0 (log (- (* 101d0 101d0) 0.81d0)))
                      (* 0.5d0 (/ (+ (* 101d0 1) (* 101d0 4) (* -2 0.9d0 2)) (- (* 101d0 101d0) 0.81d0))))))
  (let (mf fr)
    (dolist (fam '(:mean-field :full-rank))
      (multiple-value-bind (s st) (doquery :advi #'biv (list (vector 1d0 2d0)) :samples 4000 :family fam :iterations 3000)
        (let ((a (mapcar (lambda (v) (aref v 0)) s)) (b (mapcar (lambda (v) (aref v 1)) s)))
          (if (eq fam :mean-field)
              (setf mf (list (sd a) (sd b) (correlation a b) (getf st :elbo)))
              (setf fr (list (sd a) (sd b) (correlation a b) (getf st :elbo)))))))
    (check "mean-field: independent coordinates, sd about sqrt(1 - rho^2) = 0.436"
           (and (< (abs (third mf)) 0.1d0) (close-p (first mf) 0.436d0 0.08d0) (close-p (second mf) 0.436d0 0.08d0))
           (format nil "sd ~,3f ~,3f corr ~,3f" (first mf) (second mf) (third mf)))
    (check "full-rank: recovers sd 0.995 and correlation 0.9"
           (and (close-p (first fr) 0.995d0 0.1d0) (close-p (second fr) 0.995d0 0.1d0) (close-p (third fr) 0.9d0 0.05d0))
           (format nil "sd ~,3f ~,3f corr ~,3f" (first fr) (second fr) (third fr)))
    (check "full-rank ELBO is the log evidence; mean-field is clearly lower"
           (and (close-p (fourth fr) exact-log-z 0.3d0) (> (fourth fr) (+ (fourth mf) 0.4d0)))
           (format nil "exact ~,3f full ~,3f mean-field ~,3f" exact-log-z (fourth fr) (fourth mf)))))

;;; 3. Agreement with NUTS on a model with constrained parameters.
(defparameter *ys* (loop :for i :below 40 :collect (+ 170d0 (* 8d0 (sin (* 1.7d0 i))) (* 3d0 (cos (* 0.37d0 i i))))))
(defquery normal-model (ys) (let ((mu (sample (normal 170 30))) (sigma (sample (half-normal 20))))
                              (observe (iid (normal mu sigma) (length ys)) ys) (list mu sigma)))
(let ((vi (doquery :advi #'normal-model (list *ys*) :samples 4000))
      (nuts (doquery :nuts #'normal-model (list *ys*) :samples 3000 :burn-in 1000)))
  (flet ((col (xs i) (mapcar (lambda (x) (nth i x)) xs)))
    (check "against NUTS: posterior means of mu and sigma"
           (and (close-p (mean (col vi 0)) (mean (col nuts 0)) 0.4d0) (close-p (mean (col vi 1)) (mean (col nuts 1)) 0.4d0))
           (format nil "mu ~,2f/~,2f sigma ~,2f/~,2f" (mean (col vi 0)) (mean (col nuts 0)) (mean (col vi 1)) (mean (col nuts 1))))
    (check "against NUTS: sd of mu within 20%"
           (< (abs (- (/ (sd (col vi 0)) (sd (col nuts 0))) 1)) 0.2d0)
           (format nil "~,3f/~,3f" (sd (col vi 0)) (sd (col nuts 0))))
    (check "positive parameter stays positive" (every #'plusp (col vi 1)))))

;;; 4. The scale of the parameters must not matter: the data are near 5000 and the prior is wide, so
;;;    the starting point is far from the mode (the warm start and the step-size choice handle this).
(defquery far (ys) (let ((mu (sample (normal 0 10000)))) (observe (iid (normal mu 10) (length ys)) ys) mu))
(let ((ys (loop :for i :below 25 :collect (+ 5000d0 (* 10d0 (sin (* 2.3d0 i)))))))
  (check "data near 5000 with prior N(0, 10000): posterior mean found"
         (close-p (mean (doquery :advi #'far (list ys) :samples 500)) (mean ys) 2d0)
         (format nil "~,2f vs ~,2f" (mean (doquery :advi #'far (list ys) :samples 500)) (mean ys))))

;;; 5. NUTS started from the fit samples the exact posterior.
(multiple-value-bind (s st) (doquery :nuts #'nn '(2d0) :samples 3000 :burn-in 300 :init-from :advi)
  (check ":init-from :advi for :nuts: still the exact posterior" (and (close-p (mean s) 1.8d0 0.1d0) (close-p (sd s) (sqrt 0.9d0) 0.1d0))
         (format nil "~,3f ~,3f" (mean s) (sd s)))
  (check "  ...and reports NUTS statistics" (and (realp (getf st :step-size)) (realp (getf st :acceptance)))))
(let ((s (doquery :hmc #'nn '(2d0) :samples 2000 :burn-in 300 :init-from :advi)))
  (check ":init-from :advi for :hmc" (close-p (mean s) 1.8d0 0.12d0) (format nil "~,3f" (mean s))))
(check ":init-from rejects an unknown method"
       (handler-case (progn (doquery :nuts #'nn '(2d0) :samples 10 :burn-in 10 :init-from :bogus) nil) (error () t)))

;;; 6. Failure modes and interface.
(defquery discrete () (let ((k (sample (flip 0.5d0)))) (observe (normal (if k 1 0) 1) 0.3d0) k))
(check "a discrete site is an error that points to :nuts"
       (handler-case (progn (doquery :advi #'discrete '()) nil)
         (error (e) (search "NUTS" (princ-to-string e)))))
(check "unknown family is an error" (handler-case (progn (doquery :advi #'nn '(2d0) :family :bogus) nil) (error () t)))
(multiple-value-bind (s st) (doquery :advi #'nn '(2d0) :samples 50 :pointwise t)
  (check ":pointwise gives one list of data log-likelihoods per draw"
         (and (= (length s) 50) (= (length (getf st :pointwise)) 50)
              (every (lambda (p) (= (length p) 1)) (getf st :pointwise)))))
(multiple-value-bind (ch st) (doquery-chains :advi #'nn '(2d0) :chains 3 :samples 200)
  (check "doquery-chains accepts :advi" (and (= (length ch) 3) (= (length st) 3) (every (lambda (c) (= (length c) 200)) ch))))
(defquery nothing () (+ 1 1))
(check "a query with no sites returns its value" (equal (doquery :advi #'nothing '() :samples 3) '(2 2 2)))
(multiple-value-bind (s st) (doquery :advi #'nn '(2d0) :samples 20 :iterations 0)
  (declare (ignore s st)) (check "ITERATIONS 0 still returns a result" t))

(format t "~%failures: ~d~%" *fails*)
