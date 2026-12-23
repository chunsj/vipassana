;;;; src/distributions.lisp -- the distribution classes: DRAW, LOG-PDF and the univariate distributions.

(in-package #:vipassana)

;;; ------------------------------------------------------------------
;;; Distributions
;;; DRAW and LOG-PDF are enough for :IMPORTANCE and :LMH.  A distribution that
;;; also has a finite SUPPORT can be used with :ENUMERATE.
;;; LOG-PDF returns a log-density/mass, or NIL outside the support.

(defclass distribution () ())

(defgeneric draw (dist)
  (:documentation "Return one random value from DIST."))

(defgeneric log-pdf (dist x)
  (:documentation "Log-density/mass of X under DIST, or NIL outside the support."))

(defgeneric support (dist)
  (:documentation "Finite support as a list of (value . probability), each
probability positive.  Only distributions that can be enumerated define it.")
  (:method ((d distribution))
    (error "~a has no finite support; use :IMPORTANCE or :LMH."
           (class-name (class-of d)))))

(defgeneric density (dist x)
  (:documentation "Density/mass of X: exact for finite distributions built from
rationals, otherwise exp of LOG-PDF.")
  (:method ((d distribution) x)
    (let ((lp (log-pdf d x)))
      (if lp (exp lp) 0))))

(defgeneric propose (dist old scale)
  (:documentation "Local move for :LMH.  Returns (values new-value t) for a new
value near OLD, or (values nil nil) if DIST has no local kernel.  The kernel
must be symmetric, q(new|old) = q(old|new), so that it cancels in the
acceptance probability, unless a third value is returned: the log Hastings
correction log q(old|new) - log q(new|old), added to the log acceptance ratio
(kernels on a transformed scale use it for the Jacobian).  SCALE is a step
multiplier that :LMH adapts during burn-in.")
  (:method ((d distribution) old scale)
    (declare (ignore old scale))
    (values nil nil)))

;; Normal (continuous)
(defclass normal-dist (distribution)
  ((mu    :initarg :mu    :reader mu)
   (sigma :initarg :sigma :reader sigma)))

(defun normal (mu sigma)
  (when (or (%vector-arg-p mu) (%vector-arg-p sigma) (vnode-p mu) (vnode-p sigma))
    (return-from normal (%make-normal-vec mu sigma)))
  (make-instance 'normal-dist :mu (dbl mu) :sigma (dbl sigma)))

(defmethod draw ((d normal-dist))
  (+ (mu d) (* (sigma d) (standard-normal))))

(defmethod log-pdf ((d normal-dist) x)
  (when (%scalar-p x)
    (let ((z ($/ ($- x (mu d)) (sigma d))))
      ($- ($* -0.5d0 z z) ($log (sigma d)) (* 0.5d0 (log (* 2d0 pi)))))))

(defmethod propose ((d normal-dist) old scale)
  ;; Gaussian random walk, step proportional to the distribution's own sigma.
  (values (+ old (* scale (sigma d) (standard-normal))) t))

;; Bernoulli on T / NIL.  P may be a rational, which keeps enumeration exact.
(defclass flip-dist (distribution)
  ((p :initarg :p :reader p)))

(defun flip (p)
  (when (or (%vector-arg-p p))
    (return-from flip (%broadcast-constructor #'flip (list p))))
  (make-instance 'flip-dist :p p))

(defmethod draw ((d flip-dist))
  (< (random 1d0) (p d)))

(defmethod density ((d flip-dist) x)
  (if x (p d) ($- 1 (p d))))

(defmethod log-pdf ((d flip-dist) x)
  (let ((q (dbl (density d x))))
    (when ($> q 0) ($log q))))

(defmethod support ((d flip-dist))
  (remove-if (lambda (e) (zerop (cdr e)))
             (list (cons t (p d)) (cons nil (- 1 (p d))))))

;; Categorical over arbitrary values: the paper's Dist.
;; ENTRIES is a list of (value . probability) with probabilities summing to 1;
;; the same value may appear more than once.
(defclass categorical-dist (distribution)
  ((entries :initarg :entries :reader entries)))

(defun categorical (alist)
  "From a list of (value . weight); weights are normalised, zeros dropped."
  (let ((total (reduce #'+ alist :key #'cdr)))
    (make-instance 'categorical-dist
                   :entries (loop :for (v . w) :in alist
                                  :unless (zerop w) :collect (cons v (/ w total))))))

(defun uniform-dist (xs)
  "Each element of XS (by position) equally likely."
  (categorical (mapcar (lambda (x) (cons x 1)) xs)))

(defmethod support ((d categorical-dist))
  (entries d))

(defmethod draw ((d categorical-dist))
  (let ((u (random 1d0))
        (acc 0))
    (dolist (e (entries d) (car (car (last (entries d)))))
      (incf acc (cdr e))
      (when (< u acc) (return (car e))))))

(defmethod density ((d categorical-dist) x)
  (reduce #'+ (entries d)
          :key (lambda (e) (if (equal (car e) x) (cdr e) 0))))

(defmethod log-pdf ((d categorical-dist) x)
  (let ((q (density d x)))
    (when (> q 0) (log (dbl q)))))

;;; ------------------------------------------------------------------
;;; More distributions, for Bayesian data analysis.
;;; Every class has DRAW and LOG-PDF.  The continuous and count families also
;;; have a symmetric, support-preserving PROPOSE, so :LMH can move them locally:
;;; random walks reflected at the boundary for bounded and positive variables, and
;;; steps of +-1 that hold at the ends for counts.  A reflected random walk is a
;;; symmetric kernel, so it cancels in the acceptance probability.  The step is
;;; SCALE times a characteristic width of the distribution.

;; Uniform on (lo, hi)
(defclass uniform-cont-dist (distribution)
  ((lo :initarg :lo :reader lo) (hi :initarg :hi :reader hi)))

(defun uniform-continuous (lo hi)
  (when (or (%vector-arg-p lo) (%vector-arg-p hi))
    (return-from uniform-continuous (%broadcast-constructor #'uniform-continuous (list lo hi))))
  (unless (< lo hi) (error "UNIFORM-CONTINUOUS needs lo < hi, got ~a ~a" lo hi))
  (make-instance 'uniform-cont-dist :lo (dbl lo) :hi (dbl hi)))

(defmethod draw ((d uniform-cont-dist))
  (+ (lo d) (* (- (hi d) (lo d)) (random 1d0))))

(defmethod log-pdf ((d uniform-cont-dist) x)
  (when (and (%scalar-p x) ($<= (lo d) x (hi d)))
    ($- ($log ($- (hi d) (lo d))))))

(defmethod propose ((d uniform-cont-dist) old scale)
  (values (reflect-interval (+ old (* scale 0.25d0 (- (hi d) (lo d)) (standard-normal)))
                            (lo d) (hi d))
          t))

;; Beta(a, b) on (0, 1)
(defclass beta-dist (distribution)
  ((a :initarg :a :reader shape-a) (b :initarg :b :reader shape-b)))

(defun beta (a b)
  (when (or (%vector-arg-p a) (%vector-arg-p b))
    (return-from beta (%broadcast-constructor #'beta (list a b))))
  (make-instance 'beta-dist :a (require-positive "beta a" a) :b (require-positive "beta b" b)))

(defmethod draw ((d beta-dist))
  (let ((x (gamma-sample (shape-a d))) (y (gamma-sample (shape-b d))))
    (/ x (+ x y))))

(defmethod log-pdf ((d beta-dist) x)
  (when (and (%scalar-p x) ($< 0 x 1))
    ($- ($+ ($* ($- (shape-a d) 1) ($log x)) ($* ($- (shape-b d) 1) ($log1p ($- x))))
        (log-beta (shape-a d) (shape-b d)))))

(defmethod propose ((d beta-dist) old scale)
  (let* ((a (shape-a d)) (b (shape-b d))
         (sd (sqrt (/ (* a b) (* (+ a b) (+ a b) (+ a b 1))))))
    (values (reflect-interval (+ old (* scale sd (standard-normal))) 0d0 1d0) t)))

;; Gamma(shape, rate) on (0, inf)
(defclass gamma-dist (distribution)
  ((shape :initarg :shape :reader shape) (rate :initarg :rate :reader rate)))

(defun gamma (shape rate)
  (when (or (%vector-arg-p shape) (%vector-arg-p rate))
    (return-from gamma (%broadcast-constructor #'gamma (list shape rate))))
  (make-instance 'gamma-dist :shape (require-positive "gamma shape" shape)
                             :rate (require-positive "gamma rate" rate)))

(defmethod draw ((d gamma-dist))
  (/ (gamma-sample (shape d)) (rate d)))

(defmethod log-pdf ((d gamma-dist) x)
  (when (and (%scalar-p x) ($> x 0))
    ($- ($+ ($* (shape d) ($log (rate d))) ($* ($- (shape d) 1) ($log x)))
        ($* (rate d) x) ($log-gamma (shape d)))))

(defmethod propose ((d gamma-dist) old scale)
  (values (abs (+ old (* scale (/ (sqrt (shape d)) (rate d)) (standard-normal)))) t))

;; Exponential(rate)
(defclass exponential-dist (distribution)
  ((rate :initarg :rate :reader rate)))

(defun exponential (rate)
  (when (or (%vector-arg-p rate))
    (return-from exponential (%broadcast-constructor #'exponential (list rate))))
  (make-instance 'exponential-dist :rate (require-positive "exponential rate" rate)))

(defmethod draw ((d exponential-dist))
  (/ (- (log (uniform-01))) (rate d)))

(defmethod log-pdf ((d exponential-dist) x)
  (when (and (%scalar-p x) ($>= x 0))
    ($- ($log (rate d)) ($* (rate d) x))))

(defmethod propose ((d exponential-dist) old scale)
  (values (abs (+ old (* scale (/ 1d0 (rate d)) (standard-normal)))) t))

;; Inverse-gamma(shape, scale).  Scaled inverse chi-square(nu, s2) is the
;; special case shape = nu/2, scale = nu*s2/2.
(defclass inverse-gamma-dist (distribution)
  ((shape :initarg :shape :reader shape) (scale :initarg :scale :reader scale)))

(defun inverse-gamma (shape scale)
  (when (or (%vector-arg-p shape) (%vector-arg-p scale))
    (return-from inverse-gamma (%broadcast-constructor #'inverse-gamma (list shape scale))))
  (make-instance 'inverse-gamma-dist
                 :shape (require-positive "inverse-gamma shape" shape)
                 :scale (require-positive "inverse-gamma scale" scale)))

(defun scaled-inv-chi-square (nu s2)
  "The scaled inverse chi-square distribution of BDA, Appendix A."
  (inverse-gamma (/ (dbl nu) 2) (/ (* (dbl nu) (dbl s2)) 2)))

(defmethod draw ((d inverse-gamma-dist))
  (/ (scale d) (gamma-sample (shape d))))

(defmethod log-pdf ((d inverse-gamma-dist) x)
  (when (and (%scalar-p x) ($> x 0))
    ($- ($* (shape d) ($log (scale d))) ($log-gamma (shape d))
        ($* ($+ (shape d) 1) ($log x)) ($/ (scale d) x))))

(defmethod propose ((d inverse-gamma-dist) old scale)
  (values (abs (+ old (* scale (/ (scale d) (+ (shape d) 1)) (standard-normal)))) t))

;; Lognormal(mu, sigma): log X is normal
(defclass lognormal-dist (distribution)
  ((mu :initarg :mu :reader mu) (sigma :initarg :sigma :reader sigma)))

(defun lognormal (mu sigma)
  (when (or (%vector-arg-p mu) (%vector-arg-p sigma))
    (return-from lognormal (%broadcast-constructor #'lognormal (list mu sigma))))
  (make-instance 'lognormal-dist :mu (dbl mu) :sigma (require-positive "lognormal sigma" sigma)))

(defmethod draw ((d lognormal-dist))
  (exp (+ (mu d) (* (sigma d) (standard-normal)))))

(defmethod log-pdf ((d lognormal-dist) x)
  (when (and (%scalar-p x) ($> x 0))
    (let ((z ($/ ($- ($log x) (mu d)) (sigma d))))
      ($- ($* -0.5d0 z z) ($log x) ($log (sigma d)) (* 0.5d0 (log (* 2d0 pi)))))))

(defmethod propose ((d lognormal-dist) old scale)
  (values (abs (+ old (* scale (exp (mu d)) (sigma d) (standard-normal)))) t))

;; Half-normal(sigma) on [0, inf)
(defclass half-normal-dist (distribution)
  ((sigma :initarg :sigma :reader sigma)))

(defun half-normal (sigma)
  (when (or (%vector-arg-p sigma))
    (return-from half-normal (%broadcast-constructor #'half-normal (list sigma))))
  (make-instance 'half-normal-dist :sigma (require-positive "half-normal sigma" sigma)))

(defmethod draw ((d half-normal-dist))
  (abs (* (sigma d) (standard-normal))))

(defmethod log-pdf ((d half-normal-dist) x)
  (when (and (%scalar-p x) ($>= x 0))
    (let ((z ($/ x (sigma d))))
      ($- ($+ (log 2d0) ($* -0.5d0 z z)) ($log (sigma d)) (* 0.5d0 (log (* 2d0 pi)))))))

(defmethod propose ((d half-normal-dist) old scale)
  (values (abs (+ old (* scale (sigma d) (standard-normal)))) t))

;; Half-Cauchy(sigma) on [0, inf): a common weakly informative prior for a
;; hierarchical standard deviation
(defclass half-cauchy-dist (distribution)
  ((sigma :initarg :sigma :reader sigma)))

(defun half-cauchy (sigma)
  (when (or (%vector-arg-p sigma))
    (return-from half-cauchy (%broadcast-constructor #'half-cauchy (list sigma))))
  (make-instance 'half-cauchy-dist :sigma (require-positive "half-cauchy sigma" sigma)))

(defmethod draw ((d half-cauchy-dist))
  (abs (* (sigma d) (tan (* pi (- (uniform-01) 0.5d0))))))

(defmethod log-pdf ((d half-cauchy-dist) x)
  (when (and (%scalar-p x) ($>= x 0))
    ($- ($log ($/ 2d0 ($* pi (sigma d)))) ($log1p ($expt ($/ x (sigma d)) 2)))))

(defmethod propose ((d half-cauchy-dist) old scale)
  (values (abs (+ old (* scale (sigma d) (standard-normal)))) t))

;; Student-t(nu, mu, sigma); CAUCHY is the case nu = 1
(defclass student-t-dist (distribution)
  ((nu :initarg :nu :reader dof) (mu :initarg :mu :reader mu)
   (sigma :initarg :sigma :reader sigma)))

(defun student-t (nu mu sigma)
  (when (or (%vector-arg-p nu) (%vector-arg-p mu) (%vector-arg-p sigma))
    (return-from student-t (%broadcast-constructor #'student-t (list nu mu sigma))))
  (make-instance 'student-t-dist :nu (require-positive "student-t nu" nu) :mu (dbl mu)
                                 :sigma (require-positive "student-t sigma" sigma)))

(defun cauchy (mu sigma)
  (student-t 1 mu sigma))

(defmethod draw ((d student-t-dist))
  (let ((chi2 (* 2d0 (gamma-sample (/ (dof d) 2)))))
    (+ (mu d) (/ (* (sigma d) (standard-normal)) (sqrt (/ chi2 (dof d)))))))

(defmethod log-pdf ((d student-t-dist) x)
  (when (%scalar-p x)
    (let* ((nu (dof d)) (z ($/ ($- x (mu d)) (sigma d))))
      ($- ($log-gamma ($/ ($+ nu 1) 2)) ($log-gamma ($/ nu 2))
          ($* 0.5d0 ($log ($* nu pi))) ($log (sigma d))
          ($* ($/ ($+ nu 1) 2) ($log1p ($/ ($* z z) nu)))))))

(defmethod propose ((d student-t-dist) old scale)
  (values (+ old (* scale (sigma d) (standard-normal))) t))

;; Binomial(n, p): finite support, so it can be enumerated.  P may be a rational,
;; which keeps enumeration exact.
(defclass binomial-dist (distribution)
  ((trials :initarg :trials :reader trials) (p :initarg :p :reader p)))

(defun binomial (n p)
  (when (or (%vector-arg-p n) (%vector-arg-p p))
    (return-from binomial (%broadcast-constructor #'binomial (list n p))))
  (unless (and (integerp n) (>= n 0)) (error "BINOMIAL needs a non-negative integer n, got ~a" n))
  (unless (and (%scalar-p p) ($<= 0 p 1)) (error "BINOMIAL needs 0 <= p <= 1, got ~a" p))
  (make-instance 'binomial-dist :trials n :p p))

(defmethod draw ((d binomial-dist))
  (loop :repeat (trials d) :count (< (random 1d0) (p d))))

(defmethod density ((d binomial-dist) k)
  (if (and (integerp k) (<= 0 k (trials d)))
      (* (binomial-coefficient (trials d) k)
         (expt (p d) k) (expt (- 1 (p d)) (- (trials d) k)))
      0))

(defmethod log-pdf ((d binomial-dist) k)
  (when (and (integerp k) (<= 0 k (trials d)))
    (let ((n (trials d)) (p (p d)))
      (unless (or (and (> k 0) ($<= p 0)) (and (< k n) ($>= p 1)))
        ($+ (if (<= n 1000)
                (log (dbl (binomial-coefficient n k)))   ; exact; C(1000,500) still fits a double
                (log-choose n k))                        ; larger n: the coefficient would overflow
            (if (> k 0) ($* k ($log (dbl p))) 0d0)
            (if (< k n) ($* (- n k) ($log1p ($- (dbl p)))) 0d0))))))

(defmethod support ((d binomial-dist))
  (loop :for k :from 0 :to (trials d)
        :for q := (density d k)
        :when (> q 0) :collect (cons k q)))

(defmethod propose ((d binomial-dist) old scale)
  (declare (ignore scale))
  (let ((new (+ old (if (< (random 1d0) 0.5d0) -1 1))))
    (values (if (<= 0 new (trials d)) new old) t)))

;; Poisson(lambda): countably infinite support
(defclass poisson-dist (distribution)
  ((lam :initarg :lam :reader lam)))

(defun poisson (lam)
  (when (or (%vector-arg-p lam))
    (return-from poisson (%broadcast-constructor #'poisson (list lam))))
  (make-instance 'poisson-dist :lam (require-positive "poisson rate" lam)))

(defmethod draw ((d poisson-dist))
  (poisson-sample (lam d)))

(defmethod log-pdf ((d poisson-dist) k)
  (when (and (integerp k) (>= k 0))
    ($- ($* k ($log (lam d))) (lam d) (log-gamma (+ k 1)))))

(defmethod propose ((d poisson-dist) old scale)
  (declare (ignore scale))
  (let ((new (+ old (if (< (random 1d0) 0.5d0) -1 1))))
    (values (if (>= new 0) new old) t)))

;; Dirichlet(alphas): a value is a list of probabilities summing to 1.  There is
;; no local move, so :LMH redraws it from the prior.
(defclass dirichlet-dist (distribution)
  ((alphas :initarg :alphas :reader alphas)
   (vector-p :initarg :vector-p :initform nil :reader dirichlet-vector-p)))

(defun dirichlet (alphas &key vector)
  "The Dirichlet distribution with concentration parameters ALPHAS (a list).  Its
values are lists of probabilities, or vectors if VECTOR is true (use vectors in
models written with the $ operations)."
  (make-instance 'dirichlet-dist
                 :alphas (mapcar (lambda (a) (require-positive "dirichlet alpha" a)) (coerce alphas 'list))
                 :vector-p vector))

(defun %dirichlet-value (d list)
  (if (dirichlet-vector-p d) (%tighten (coerce list 'simple-vector)) list))

(defmethod draw ((d dirichlet-dist))
  (let* ((gs (mapcar #'gamma-sample (alphas d)))
         (s (reduce #'+ gs)))
    (%dirichlet-value d (mapcar (lambda (g) (/ g s)) gs))))

(defmethod log-pdf ((d dirichlet-dist) x)
  (when (or (listp x) (%vector-arg-p x))
    (let ((xs (coerce x 'list)))
      (when (and (= (length xs) (length (alphas d)))
                 (every (lambda (xi) (and (%scalar-p xi) ($> xi 0))) xs)
                 (< (abs (- (%val (reduce #'%add2 xs)) 1)) 1d-9))
        ($+ ($log-gamma (reduce #'%add2 (alphas d)))
            ($- (reduce #'%add2 (mapcar #'$log-gamma (alphas d))))
            (reduce #'%add2 (mapcar (lambda (a xi) ($* ($- a 1) ($log xi))) (alphas d) xs)))))))
