;;;; bayesian-data-analysis-examples.lisp
;;;; Standalone Common Lisp tutorial & BDA3 examples companion file updated
;;;; for #:vipassana (nickname #:vp).

(defpackage #:vipassana-bda-tutorial
  (:use #:common-lisp
        #:vipassana)
  (:export #:female-births
           #:*newcomb*
           #:normal-unknown
           #:normal-inv-chi2
           #:*schools-y*
           #:*schools-sigma*
           #:eight-schools-centered
           #:eight-schools-nc
           #:eight-schools-half-cauchy
           #:*rat-tumors*
           #:rat-tumors-hier
           #:rat-tumors-grid-reference
           #:beta-binomial
           #:normal-mixture
           #:*galaxies-sample*
           #:gaussian-mixture-2
           #:*bioassay-data*
           #:bioassay-logistic
           #:*radon-mini*
           #:hierarchical-linear-regression
           #:*airline-accidents*
           #:overdispersed-poisson-regression
           #:*coal-disasters*
           #:coal-changepoint-model
           #:coal-changepoint-exact
           #:posterior-predictive-newcomb
           #:bayesian-p-value
           #:run-all-bda-tutorial))

(in-package #:vipassana-bda-tutorial)

(defun %dbl (x)
  "Coerce X to double-float."
  (float x 1d0))

(defun %safe-exp (x)
  "EXP with the argument limited to [-100, 100].  An LMH proposal from the prior
can make a log-rate astronomically large or small (a half-Cauchy scale times a
normal deviate), and EXP then overflows (SBCL signals FLOATING-POINT-OVERFLOW
above about 709) or underflows to 0.0, which POISSON rejects.  A rate outside
[e^-100, e^100] has probability zero for any realistic count, so the limit does
not change the posterior."
  (exp (max -100d0 (min (%dbl x) 100d0))))

;;; Internal numerics of the library (not exported): log of the beta function
;;; and of binomial coefficients.
(defun %log-beta (a b) (vipassana::log-beta a b))
(defun %log-choose (n k) (vipassana::log-choose n k))

(defun %sigmoid (eta)
  "Numerically stable logistic sigmoid 1 / (1 + exp(-eta))."
  (let ((z (%dbl eta)))
    (if (>= z 0d0)
        (/ 1d0 (+ 1d0 (exp (- z))))
        (let ((ez (exp z)))
          (/ ez (+ 1d0 ez))))))

;;; ------------------------------------------------------------------
;;; 1. BDA3 Chapter 2: Placenta Previa / Female Births

(defquery female-births (girls total)
  (let ((theta (sample (beta 1 1))))
    (observe (binomial total theta) girls)
    theta))

;;; ------------------------------------------------------------------
;;; 2. BDA3 Chapter 3: Newcomb's Speed-of-Light Measurements

(defparameter *newcomb*
  '(28 26 33 24 34 -44 27 16 40 -2 29 22 24 21 25 30 23 29 31 19
    24 20 36 32 36 28 25 21 28 29 37 25 28 26 30 32 36 26 30 22
    36 23 27 27 28 27 31 27 26 33 26 32 32 24 39 28 24 25 32 25
    29 27 28 29 16 23))

(defquery normal-unknown (ys)
  (let* ((mu        (sample (uniform-continuous -100 100)))
         (log-sigma (sample (uniform-continuous -5 10)))
         (sigma     (exp log-sigma)))
    (dolist (y ys)
      (observe (normal mu sigma) y))
    (list mu sigma)))

(defquery normal-inv-chi2 (ys nu0 s2-0)
  (let* ((sigma2 (sample (scaled-inv-chi-square nu0 s2-0)))
         (sigma  (sqrt sigma2))
         (mu     (sample (normal 0 100))))
    (dolist (y ys)
      (observe (normal mu sigma) y))
    (list mu sigma)))

;;; ------------------------------------------------------------------
;;; 3. BDA3 Chapter 5: Eight Schools Hierarchical Model

(defparameter *schools-y*     '(28 8 -3 7 -1 1 18 12))
(defparameter *schools-sigma* '(15 10 16 11 9 11 10 18))

(defquery eight-schools-centered (ys sigmas)
  (let* ((mu     (sample (uniform-continuous -100 100)))
         (tau    (sample (uniform-continuous 0 30)))
         (thetas (loop :for y :in ys
                       :for s :in sigmas
                       :collect (let ((th (sample (normal mu tau))))
                                 (observe (normal th s) y)
                                 th))))
    (list* mu tau thetas)))

(defquery eight-schools-nc (ys sigmas)
  (let* ((mu     (sample (uniform-continuous -100 100)))
         (tau    (sample (uniform-continuous 0 30)))
         (thetas (loop :for y :in ys
                       :for s :in sigmas
                       :collect (let* ((eta (sample (normal 0 1)))
                                      (th  (+ mu (* tau eta))))
                                 (observe (normal th s) y)
                                 th))))
    (list* mu tau thetas)))

(defquery eight-schools-half-cauchy (ys sigmas &key (tau-scale 5d0))
  (let* ((mu     (sample (normal 0 50)))
         (tau    (sample (half-cauchy tau-scale)))
         (thetas (loop :for y :in ys
                       :for s :in sigmas
                       :collect (let* ((eta (sample (normal 0 1)))
                                      (th  (+ mu (* tau eta))))
                                 (observe (normal th s) y)
                                 th))))
    (list* mu tau thetas)))

;;; ------------------------------------------------------------------
;;; 4. BDA3 Chapter 5: Hierarchical Binomial Model (Rat Tumors)

(defparameter *rat-tumors*
  '((0 20) (0 20) (0 20) (0 20) (0 20) (0 20) (0 20) (0 20)
    (0 19) (0 19) (0 19) (0 19) (0 18) (0 18) (0 17) (1 20)
    (1 20) (1 20) (1 20) (1 19) (1 19) (1 18) (1 18) (2 25)
    (2 24) (2 23) (2 20) (2 20) (2 20) (2 20) (2 20) (2 20)
    (1 10) (5 49) (2 19) (5 46) (2 17) (7 49) (7 47) (3 20)
    (3 20) (2 13) (9 48) (10 50) (4 20) (4 20) (4 20) (4 20)
    (4 20) (4 20) (2 10) (4 19) (4 19) (4 19) (5 19) (11 46)
    (12 49) (5 17) (6 20) (6 20) (6 20) (6 20) (6 20) (14 49)
    (6 19) (6 19) (6 17) (7 19) (7 15) (7 15) (13 24)))

;;; The experiments are exchangeable binomials, y_j ~ Bin(n_j, theta_j) with
;;; theta_j ~ Beta(alpha, beta).  Integrating the theta_j out analytically gives
;;; a beta-binomial likelihood for each y_j, so the sampler only has to explore
;;; the two hyperparameters.  (A version that samples all 71 theta_j, centered or
;;; non-centered, mixes very slowly under single-site LMH: R-hat 1.4-3.8 and an
;;; effective sample size around 10 after 160,000 draws.)
;;;
;;; The beta-binomial is a user-defined distribution: a CLOS class with
;;; LOG-PDF and DRAW methods is all the library needs.

(defclass beta-binomial-dist (distribution)
  ((n :initarg :n) (a :initarg :a) (b :initarg :b)))

(defun beta-binomial (n a b)
  "Number of successes in N trials when the success probability is Beta(A, B)."
  (make-instance 'beta-binomial-dist :n n :a (%dbl a) :b (%dbl b)))

(defun %beta-binomial-log-pmf (n a b y)
  (when (and (integerp y) (<= 0 y n))
    (- (+ (%log-choose n y) (%log-beta (+ y a) (+ (- n y) b)))
       (%log-beta a b))))

(defmethod log-pdf ((d beta-binomial-dist) y)
  (with-slots (n a b) d (%beta-binomial-log-pmf n a b y)))

(defmethod draw ((d beta-binomial-dist))
  (with-slots (n a b) d (draw (binomial n (draw (beta a b))))))

;;; Hyperparameters, as in BDA3 section 5.3: x = log(alpha/beta) and
;;; z = log(alpha+beta), with proper weakly informative normal priors (the book
;;; uses an improper prior, which this library does not support).

(defquery rat-tumors-hier (pairs)
  "Hierarchical beta-binomial model across experiments ((y_j n_j) ...).
Returns (list E[theta] alpha+beta E[theta_1 | alpha beta data]): the population
mean tumour probability, the prior sample size, and the posterior mean of the
first experiment's probability given the hyperparameters (an exact, analytic
average over theta_1)."
  (let* ((x (sample (normal -2d0 2d0)))
         (z (sample (normal 2.5d0 1.5d0)))
         (a (* (exp z) (%sigmoid x)))
         (b (* (exp z) (- 1d0 (%sigmoid x)))))
    (loop :for (y n) :in pairs :do (observe (beta-binomial n a b) y))
    (destructuring-bind (y1 n1) (first pairs)
      (list (/ a (+ a b)) (+ a b) (/ (+ a y1) (+ a b n1))))))

(defun rat-tumors-grid-reference (pairs &key (step 0.02d0))
  "Posterior means of the three quantities returned by RAT-TUMORS-HIER, by
brute-force summation over a grid of (x, z).  Used to check the sampler."
  (let ((points '()))
    (loop :for x :from -6d0 :to 4d0 :by step
          :do (loop :for z :from -2d0 :to 8d0 :by step
                   :do (let* ((a (* (exp z) (%sigmoid x)))
                             (b (* (exp z) (- 1d0 (%sigmoid x))))
                             (lp (+ (* -0.5d0 (expt (/ (+ x 2d0) 2d0) 2))
                                    (* -0.5d0 (expt (/ (- z 2.5d0) 1.5d0) 2))
                                    (loop :for (y n) :in pairs
                                          :sum (%beta-binomial-log-pmf n a b y)))))
                        (push (list lp a b) points))))
    (let ((mx (reduce #'max points :key #'first))
          (total 0d0) (m-theta 0d0) (m-size 0d0) (m-theta1 0d0))
      (destructuring-bind (y1 n1) (first pairs)
        (dolist (p points)
          (destructuring-bind (lp a b) p
            (let ((wt (exp (- lp mx))))
              (incf total wt)
              (incf m-theta  (* wt (/ a (+ a b))))
              (incf m-size   (* wt (+ a b)))
              (incf m-theta1 (* wt (/ (+ a y1) (+ a b n1))))))))
      (list (/ m-theta total) (/ m-size total) (/ m-theta1 total)))))

;;; ------------------------------------------------------------------
;;; 5. BDA3 Chapter 22: Finite Gaussian Mixture Model

(defparameter *galaxies-sample*
  '(9.172 9.350 9.483 9.558 9.775 10.227 10.406 16.084 16.170 18.419
    19.052 19.248 19.349 19.440 19.473 19.529 19.620 19.624 19.633
    19.856 19.863 19.914 20.196 20.221 20.382 20.415 20.629 20.695
    20.875 20.986 21.137 21.492 21.701 21.814 22.314 22.627 22.754))

;;; The component label of every observation is integrated out, so the mixture
;;; density is observed directly.  Sampling one label per observation (37 discrete
;;; choices) mixes poorly under LMH: an effective sample size of about 10 for mu1
;;; after 12,000 draws, against about 300 per chain here.  NORMAL-MIXTURE is a
;;; user-defined distribution (a CLOS class with LOG-PDF and DRAW methods).

(defclass normal-mixture-dist (distribution)
  ((weights :initarg :weights) (means :initarg :means) (sd :initarg :sd)))

(defun normal-mixture (weights means sd)
  "Mixture of normals with the given WEIGHTS and MEANS and a shared SD."
  (make-instance 'normal-mixture-dist
                 :weights (mapcar #'%dbl weights) :means (mapcar #'%dbl means)
                 :sd (%dbl sd)))

(defmethod log-pdf ((d normal-mixture-dist) y)
  (with-slots (weights means sd) d
    (let* ((terms (loop :for w :in weights :for m :in means
                        :collect (+ (log w)
                                   (* -0.5d0 (expt (/ (- y m) sd) 2))
                                   (- (log sd))
                                   (* -0.5d0 (log (* 2d0 pi))))))
           (top (reduce #'max terms)))
      (+ top (log (reduce #'+ terms :key (lambda (u) (exp (- u top)))))))))

(defmethod draw ((d normal-mixture-dist))
  (with-slots (weights means sd) d
    (let ((u (random 1d0)) (acc 0d0))
      (loop :for w :in weights :for m :in means
            :do (incf acc w)
               (when (< u acc) (return-from draw (draw (normal m sd)))))
      (draw (normal (car (last means)) sd)))))

(defquery gaussian-mixture-2 (ys)
  "2-component mixture with ordered means (mu1 < mu2), Dirichlet(2, 2) weights,
and shared component scale.  Returns (list p1 mu1 mu2 sigma)."
  (let* ((pi-vec (sample (dirichlet '(2d0 2d0))))
         (p1     (first pi-vec))
         (mu1    (sample (normal 12d0 6d0)))
         (delta  (sample (gamma 2d0 0.5d0)))
         (mu2    (+ mu1 delta))
         (sigma  (sample (half-cauchy 4d0)))
         (dist   (normal-mixture (list p1 (- 1d0 p1)) (list mu1 mu2) sigma)))
    (dolist (y ys)
      (observe dist y))
    (list p1 mu1 mu2 sigma)))

;;; ------------------------------------------------------------------
;;; 6. BDA3 Chapter 3: Bioassay Dose-Response Model

(defparameter *bioassay-data*
  '((-0.86d0 5 0)
    (-0.30d0 5 1)
    (-0.05d0 5 3)
    ( 0.73d0 5 5)))

(defquery bioassay-logistic (rows)
  "Logistic dose-response model for bioassay data ((x_i n_i y_i) ...).
Returns (list alpha beta ld50)."
  (let* ((alpha (sample (normal 0d0 10d0)))
         (beta  (sample (normal 5d0 10d0))))
    (dolist (row rows)
      (let* ((x (first row))
             (n (second row))
             (y (third row))
             (p (%sigmoid (+ alpha (* beta x)))))
        (observe (binomial n p) y)))
    (let ((ld50 (if (> (abs beta) 1d-9)
                    (/ (- alpha) beta)
                    0d0)))
      (list alpha beta ld50))))

;;; ------------------------------------------------------------------
;;; 7. BDA3 Chapter 15: Hierarchical Linear Regression

(defparameter *radon-mini*
  '(((0 0.83) (1 1.10) (0 0.92) (0 1.41) (1 0.65) (0 1.15))
    ((0 1.52) (0 1.78) (1 0.95) (0 1.60) (1 1.05))
    ((0 0.45) (1 0.12) (0 0.58) (1 -0.05) (0 0.40) (1 0.21))
    ((0 1.95) (1 1.32) (0 2.10) (0 1.88) (1 1.24))
    ((0 1.12) (1 0.55) (0 1.05) (1 0.68))
    ((0 1.35) (0 1.48) (1 0.81) (0 1.29) (1 0.74) (0 1.40))))

;;; Centered parametrisation: here every group has several observations and a
;;; small residual sd, so the data pin down each group's coefficients and the
;;; centered form mixes well (R-hat 1.00-1.01).  The non-centered form is the
;;; better choice when the data are weak (as in the eight schools); on this data
;;; it gave R-hat up to 5.9 and an effective sample size of 4 for mu-alpha.

(defquery hierarchical-linear-regression (groups)
  "Centered varying-intercept, varying-slope linear regression across GROUPS,
where each group is a list of (x y) pairs.
Returns (list mu-alpha mu-beta sigma-alpha sigma-beta sigma-y)."
  (let* ((mu-alpha    (sample (normal 1.0d0 2.0d0)))
         (mu-beta     (sample (normal 0.0d0 2.0d0)))
         (sigma-alpha (sample (half-cauchy 1.0d0)))
         (sigma-beta  (sample (half-cauchy 1.0d0)))
         (sigma-y     (sample (half-cauchy 1.0d0))))
    (dolist (grp groups)
      (let ((alpha-j (sample (normal mu-alpha sigma-alpha)))
            (beta-j  (sample (normal mu-beta sigma-beta))))
        (dolist (xy grp)
          (let ((x (first xy))
                (y (second xy)))
            (observe (normal (+ alpha-j (* beta-j x)) sigma-y) y)))))
    (list mu-alpha mu-beta sigma-alpha sigma-beta sigma-y)))

;;; ------------------------------------------------------------------
;;; 8. Overdispersed Poisson Regression (airline accident counts, BDA3 Table 2.2 data)

(defparameter *airline-accidents*
  '((1 24) (2 25) (3 31) (4 31) (5 22)
    (6 21) (7 26) (8 20) (9 16) (10 22)))

(defquery overdispersed-poisson-regression (rows)
  "Log-linear Poisson regression with observation-level normal random effect
for overdispersion (BDA3 Ch. 16).  ROWS is a list of (t y).
Returns (list alpha beta sigma-eps)."
  (let* ((t-mean    (/ (reduce #'+ rows :key #'first) (%dbl (length rows))))
         (alpha     (sample (normal 3.0d0 1.5d0)))
         (beta      (sample (normal 0.0d0 0.5d0)))
         (sigma-eps (sample (half-cauchy 0.5d0))))
    (dolist (row rows)
      (let* ((tt  (- (%dbl (first row)) t-mean))
             (y   (second row))
             (eps (* sigma-eps (sample (normal 0d0 1d0))))
             (lam (%safe-exp (+ alpha (* beta tt) eps))))
        (observe (poisson lam) y)))
    (list alpha beta sigma-eps)))

;;; ------------------------------------------------------------------
;;; 9. Coal-Mining Disaster Change-Point Model (a classic discrete change-point
;;;    example; the data are annual counts for 1851-1962)

(defparameter *coal-disasters*
  '(4 5 4 0 1 4 3 4 0 6 3 3 4 0 2 6 3 3 5 4 5 3 1 4 4 1 5 5 3 4 2 5
    2 2 3 4 2 1 3 2 2 1 1 1 1 3 0 0 1 0 1 1 0 0 3 1 0 3 2 2 0 1 1 1
    0 1 0 1 0 0 0 2 1 0 0 0 1 1 0 2 3 3 1 1 2 1 1 1 1 2 4 2 0 0 1 4
    0 0 0 1 0 0 0 0 0 1 0 0 1 0 1 0))

;;; Exact answer.  The two rates have conjugate Gamma(a, rate b) priors, so they
;;; can be integrated out and the posterior of tau computed by summing over its
;;; 112 values.  SMC and particle Gibbs are NOT used for this model: tau and the
;;; rates are static parameters drawn once at the start, SMC only reweights them
;;; afterwards and has no step that moves them, so the particles collapse onto a
;;; few values (1000 particles gave E[tau] = 46.5 with interval [44, 47], against
;;; the correct 40.8 with [37, 47]).  Use :LMH, or the exact summation below.

(defun coal-changepoint-exact (counts &key (a 2d0) (b 0.5d0))
  "Exact posterior of the change point for COAL-CHANGEPOINT-MODEL with
Gamma(A, rate B) priors on both rates.  Returns (list E[tau] sd[tau] E[lambda1]
E[lambda2])."
  (let* ((n (length counts))
         (v (coerce counts 'vector))
         (logs '()))
    (flet ((segment (from to)         ; log marginal likelihood without the y! terms
             (let ((sum (loop :for i :from from :below to :sum (aref v i)))
                   (len (- to from)))
               (values (- (+ (* a (log b)) (vipassana::log-gamma (+ a sum)))
                          (+ (vipassana::log-gamma a) (* (+ a sum) (log (+ b len)))))
                       (/ (+ a sum) (+ b len))))))
      (loop :for tau :from 1 :to n
            :do (multiple-value-bind (l1 r1) (segment 0 (1- tau))
                 (multiple-value-bind (l2 r2) (segment (1- tau) n)
                   (push (list tau (+ l1 l2) r1 r2) logs)))))
    (let* ((mx (reduce #'max logs :key #'second))
           (ws (mapcar (lambda (e) (exp (- (second e) mx))) logs))
           (tot (reduce #'+ ws)))
      (flet ((avg (f) (/ (loop :for e :in logs :for w :in ws :sum (* w (funcall f e))) tot)))
        (let* ((m (avg #'first)) (m2 (avg (lambda (e) (expt (first e) 2)))))
          (list m (sqrt (- m2 (* m m))) (avg #'third) (avg #'fourth)))))))

(defquery coal-changepoint-model (counts)
  "Discrete change-point model over annual disaster COUNTS.
tau in {1 .. T} is the year index where rate shifts from lambda1 to lambda2.
Returns (list tau lambda1 lambda2)."
  (let* ((n-years (length counts))
         (tau     (sample (uniform-dist (loop :for k :from 1 :to n-years :collect k))))
         (lambda1 (sample (gamma 2d0 0.5d0)))
         (lambda2 (sample (gamma 2d0 0.5d0))))
    (loop :for y :in counts
          :for yr :from 1
          :do (observe (poisson (if (< yr tau) lambda1 lambda2)) y))
    (list tau lambda1 lambda2)))

;;; ------------------------------------------------------------------
;;; 10. BDA3 Chapter 6: Posterior Predictive Checking & Bayesian p-Values

(defun posterior-predictive-newcomb (draws &key (draws-per-posterior 1))
  "Generate replicated datasets y_rep from posterior draws ((mu sigma) ...)
of NORMAL-UNKNOWN.  Returns a list of replicated datasets."
  (let ((n-obs (length *newcomb*))
        (reps '()))
    (dolist (par draws (nreverse reps))
      (let ((mu (first par))
            (sigma (second par)))
        (loop :repeat draws-per-posterior
              :do (push (loop :repeat n-obs :collect (draw (normal mu sigma))) reps))))))

(defun bayesian-p-value (obs-data rep-datasets stat-fn)
  "Compute Bayesian posterior predictive p-value P(T(y_rep) >= T(y) | y) for
discrepancy function STAT-FN."
  (let* ((t-obs (%dbl (funcall stat-fn obs-data)))
         (n-rep (length rep-datasets))
         (ge-count (count-if (lambda (y-rep)
                               (>= (%dbl (funcall stat-fn y-rep)) t-obs))
                             rep-datasets)))
    (/ (%dbl ge-count) (%dbl n-rep))))

;;; ------------------------------------------------------------------
;;; 11. End-to-End Tutorial Walkthrough Runner

(defun run-all-bda-tutorial ()
  "Run the BDA3 examples, multi-chain diagnostics, interval comparisons, and
posterior predictive check using the built-in summary suite in VIPASSANA."
  #+sbcl (setf *random-state* (sb-ext:seed-random-state 20261217))

  (format t "~%================================================================~%")
  (format t "1. BDA3 Ch. 2: Female Births (437 / 980)~%")
  (format t "   Exact Beta(438, 544): mean = ~,4f, sd = ~,4f, 95% CI [0.4151, 0.4772]~%"
          (/ 438d0 982d0)
          (sqrt (/ (* 438d0 544d0) (* 982d0 982d0 983d0))))
  (multiple-value-bind (chains _stats)
      (doquery-chains :lmh #'female-births '(437 980)
                      :chains 4 :samples 6000 :burn-in 1500)
    (declare (ignore _stats))
    (summarize-chains chains :names '("theta"))
    (let ((pooled (reduce #'append chains)))
      (multiple-value-bind (ci-lo ci-hi) (credible-interval pooled 0.95d0)
        (multiple-value-bind (hpd-lo hpd-hi) (hpd-interval pooled 0.95d0)
          (format t "   Central 95% CI: [~,4f, ~,4f] | 95% HPD: [~,4f, ~,4f]~%"
                  ci-lo ci-hi hpd-lo hpd-hi)))))

  (format t "~%================================================================~%")
  (format t "2. BDA3 Ch. 3: Newcomb Speed of Light (n = 66)~%")
  (format t "   Analytic t_65 reference: mean ~~ 26.21, sd ~~ 1.34~%")
  (multiple-value-bind (chains _stats)
      (doquery-chains :lmh #'normal-unknown (list *newcomb*)
                      :chains 4 :samples 8000 :burn-in 3000)
    (declare (ignore _stats))
    (summarize-chains chains :names '("mu" "sigma")))

  (format t "~%================================================================~%")
  (format t "3. BDA3 Ch. 5: Eight Schools (Centered vs. Non-Centered vs. Half-Cauchy)~%")
  (format t "   Grid reference (flat tau): E[tau] ~~ 6.4, E[mu] ~~ 7.9 (sd ~~ 5.1)~%")
  (multiple-value-bind (c-chains _stats)
      (doquery-chains :lmh #'eight-schools-centered (list *schools-y* *schools-sigma*)
                      :chains 4 :samples 10000 :burn-in 4000)
    (declare (ignore _stats))
    (format t "   [Centered parameterization, 4 chains: the funnel makes mu and tau mix slowly]")
    (summarize-chains c-chains
                      :names '("mu" "tau" "th1" "th2" "th3" "th4" "th5" "th6" "th7" "th8")))
  (multiple-value-bind (nc-chains _stats)
      (doquery-chains :lmh #'eight-schools-nc (list *schools-y* *schools-sigma*)
                      :chains 4 :samples 10000 :burn-in 4000)
    (declare (ignore _stats))
    (format t "   [Non-centered parameterization, 4 chains]")
    (summarize-chains nc-chains
                      :names '("mu" "tau" "th1" "th2" "th3" "th4" "th5" "th6" "th7" "th8")))
  (multiple-value-bind (hc-chains _stats)
      (doquery-chains :lmh #'eight-schools-half-cauchy (list *schools-y* *schools-sigma*)
                      :chains 4 :samples 10000 :burn-in 4000)
    (declare (ignore _stats))
    (format t "   [Non-centered + Half-Cauchy(5) prior on tau, 4 chains]")
    (summarize-chains hc-chains
                      :names '("mu" "tau" "th1" "th2" "th3" "th4" "th5" "th6" "th7" "th8")))

  (format t "~%================================================================~%")
  (format t "4. BDA3 Ch. 5: Rat Tumors (beta-binomial hierarchical model, 71 experiments)~%")
  (let ((ref (rat-tumors-grid-reference *rat-tumors*)))
    (format t "   Grid reference: E[theta] = ~,4f, E[alpha+beta] = ~,2f, E[theta_1] = ~,4f~%"
            (first ref) (second ref) (third ref)))
  (multiple-value-bind (rt-chains _stats)
      (doquery-chains :lmh #'rat-tumors-hier (list *rat-tumors*)
                      :chains 4 :samples 10000 :burn-in 3000)
    (declare (ignore _stats))
    (summarize-chains rt-chains :names '("E[theta]" "alpha+beta" "E[theta_1]")))

  (format t "~%================================================================~%")
  (format t "5. BDA3 Ch. 22: 2-Component Gaussian Mixture (Ordered Means)~%")
  (multiple-value-bind (gm-chains _stats)
      (doquery-chains :lmh #'gaussian-mixture-2 (list *galaxies-sample*)
                      :chains 4 :samples 20000 :burn-in 5000)
    (declare (ignore _stats))
    (summarize-chains gm-chains :names '("p1" "mu1" "mu2" "sigma")))

  (format t "~%================================================================~%")
  (format t "6. BDA3 Ch. 3: Bioassay Dose-Response (4 Doses, n=5 each)~%")
  (multiple-value-bind (ba-chains _stats)
      (doquery-chains :lmh #'bioassay-logistic (list *bioassay-data*)
                      :chains 4 :samples 10000 :burn-in 4000)
    (declare (ignore _stats))
    (summarize-chains ba-chains :names '("alpha" "beta" "LD50"))
    (let* ((pooled (reduce #'append ba-chains))
           (ld50s  (mapcar #'third pooled)))
      (multiple-value-bind (ci-lo ci-hi) (credible-interval ld50s 0.95d0)
        (multiple-value-bind (hpd-lo hpd-hi) (hpd-interval ld50s 0.95d0)
          (format t "   LD50 95% Central CI: [~,3f, ~,3f] | 95% HPD (asymmetric): [~,3f, ~,3f]~%"
                  ci-lo ci-hi hpd-lo hpd-hi)))))

  (format t "~%================================================================~%")
  (format t "7. BDA3 Ch. 15: Hierarchical Linear Regression (Varying Slopes)~%")
  (multiple-value-bind (hlm-chains _stats)
      (doquery-chains :lmh #'hierarchical-linear-regression (list *radon-mini*)
                      :chains 4 :samples 40000 :burn-in 20000)
    (declare (ignore _stats))
    (summarize-chains hlm-chains
                      :names '("mu_alpha" "mu_beta" "sig_alpha" "sig_beta" "sigma_y")))

  (format t "~%================================================================~%")
  (format t "8. Overdispersed Poisson Regression (airline accidents, 1976-1985)~%")
  (multiple-value-bind (pois-chains _stats)
      (doquery-chains :lmh #'overdispersed-poisson-regression (list *airline-accidents*)
                      :chains 4 :samples 40000 :burn-in 10000)
    (declare (ignore _stats))
    (summarize-chains pois-chains :names '("alpha" "beta" "sigma_eps")))

  (format t "~%================================================================~%")
  (format t "9. Coal-Mining Disaster Change-Point (:LMH against exact summation)~%")
  (destructuring-bind (e-tau sd-tau e-l1 e-l2) (coal-changepoint-exact *coal-disasters*)
    (format t "   Exact: E[tau] = ~,3f (sd ~,3f), E[lambda1] = ~,3f, E[lambda2] = ~,3f~%"
            e-tau sd-tau e-l1 e-l2))
  (multiple-value-bind (cp-chains _stats)
      (doquery-chains :lmh #'coal-changepoint-model (list *coal-disasters*)
                      :chains 4 :samples 20000 :burn-in 5000 :rw-prob 0.7d0)
    (declare (ignore _stats))
    (summarize-chains cp-chains :names '("tau" "lambda1" "lambda2")))

  (format t "~%================================================================~%")
  (format t "10. BDA3 Ch. 6: Posterior Predictive p-Value on Newcomb min(y)~%")
  (let* ((post-draws (doquery :lmh #'normal-unknown (list *newcomb*)
                              :samples 1000 :burn-in 2000))
         (reps (posterior-predictive-newcomb post-draws :draws-per-posterior 1))
         (p-min (bayesian-p-value *newcomb* reps
                                  (lambda (ys) (apply #'min ys)))))
    (format t "   Observed min(Newcomb) = ~a; P(min(y_rep) >= min(y)) = ~,4f, so P(min(y_rep) <= min(y)) = ~,4f~%"
            (apply #'min *newcomb*) p-min (- 1d0 p-min))
    (format t "   (a value near 0 for the lower tail means the normal model cannot reproduce the outlier)~%"))

  :done)