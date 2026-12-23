;;;; bayesian-analysis-with-python-examples.lisp
;;;; The models of "Bayesian Analysis with Python" (Osvaldo Martin, third edition, 2024:
;;;; PyMC, ArviZ, Bambi) written with #:vipassana, to show how a problem that the book
;;;; states in PyMC is stated and solved here.
;;;;
;;;;   (load "vipassana.lisp")                         ; or (asdf:load-system :vipassana)
;;;;   (load "examples/bayesian-analysis-with-python-examples.lisp")
;;;;   (vipassana-bap:run-all)                         ; everything
;;;;   (vipassana-bap:ch02-gaussian-and-robust)        ; or one example at a time
;;;;
;;;; Every example is a function that prints a summary and some CHECKs against an exact or
;;;; independent result, and returns its samples (or a plist).  RUN-ALL counts the failed checks.
;;;;
;;;; HOW THIS FILE RELATES TO THE BOOK
;;;;   - I could not open the book's notebooks (github.com/aloctavodia/BAP3) when writing this,
;;;;     so the models follow the structure and priors the book describes for each problem; they
;;;;     are not line-by-line translations, and the numbers will not match the book's digit for
;;;;     digit.  Where the book's data are a file, the examples use synthetic data of the same
;;;;     kind, said so in the example, unless the real file is found (see below).  Anscombe's
;;;;     third data set is the real one.
;;;;   - The real files can be used: put chemical_shifts.csv (one number per line) in a directory
;;;;     bap-data/ next to this file (or set *DATA-DIRECTORY*) and CH02-GAUSSIAN-AND-ROBUST reads it.
;;;;   - PyMC's pm.sample uses NUTS; so does :NUTS here, with the same kind of automatic
;;;;     transformation of bounded parameters.  ArviZ's summaries are SUMMARIZE-SAMPLES and
;;;;     HPD-INTERVAL; az.loo and az.compare are LOO, WAIC and ELPD-DIFFERENCE.
;;;;
;;;; PyMC to Vipassana, in one table
;;;;     with pm.Model():                     (defquery name (data) ...)
;;;;     x = pm.Normal("x", 0, 1)             (let ((x (sample (normal 0 1)))) ...)
;;;;     pm.Normal("y", mu, s, observed=d)    (observe (normal mu s) d)       one number
;;;;     pm.Normal("y", mu, s, observed=ys)   (observe (iid (normal mu s) n) ys)   n numbers, one mu
;;;;     pm.Normal("y", mu_vec, s, observed=ys)  (observe (normal mu-vec s) ys)    mu_vec a vector
;;;;     pm.Deterministic("z", expr)          return it from the query
;;;;     pm.math.sigmoid, pm.math.exp         $sigmoid, $exp, and $+ $- $* $/ for arithmetic
;;;;     pm.sample(1000, tune=1000)           (doquery :nuts #'name (list data) :samples 1000 :burn-in 1000)
;;;;     pm.sample(chains=4)                  (doquery-chains :nuts #'name (list data) :chains 4 ...)
;;;;     az.summary(idata)                    (summarize-samples samples :names '("a" "b"))
;;;;     az.hdi(x, 0.94)                      (hpd-interval list-of-numbers 0.94d0)
;;;;     pm.sample_posterior_predictive       (draw (normal mu sigma)) for each posterior sample
;;;;     pm.sample_prior_predictive           the same with draws from the prior
;;;;     az.loo, az.waic, az.compare          loo, waic, elpd-difference, with :pointwise t
;;;;     Bambi formulas (Chapter 6)           the same models as Chapter 4 written out; Vipassana has
;;;;                                          no formula interface
;;;;     BART (Chapter 9)                     not covered
;;;;
;;;; Chapters covered: 1 priors and data; 2 coin, Gaussian and robust Gaussian, groups
;;;; (the tips data); 3 hierarchical Beta-Binomial; 4 linear, robust and logistic regression,
;;;; Poisson and negative-binomial regression; 5 model comparison (LOO, WAIC, Bayes factors);
;;;; 7 mixture and zero-inflated models; 8 a Gaussian process; 10 grid, Metropolis, NUTS, ADVI.

(defpackage #:vipassana-bap
  (:use #:common-lisp
        #:vipassana)
  (:export #:run-all
           #:*data-directory*
           #:ch01-priors-and-data
           #:ch02-coin-flip
           #:ch02-gaussian-and-robust
           #:ch02-tips
           #:ch03-hierarchical-beta-binomial
           #:ch04-linear-regression
           #:ch04-robust-regression
           #:ch04-logistic-regression
           #:ch04-count-regression
           #:ch05-model-comparison
           #:ch05-bayes-factor
           #:ch07-gaussian-mixture
           #:ch07-zero-inflated-poisson
           #:ch08-gaussian-process
           #:ch10-inference-engines))

(in-package #:vipassana-bap)

;;; ------------------------------------------------------------------
;;; Helpers

(defparameter *source-file* #.(or *compile-file-truename* *load-truename*)
  "The file this code came from, NIL when it was evaluated without one.")

(defvar *data-directory* nil "Where the book's data files are (bap-data/).  NIL means: look for it.")

(defvar *failed* 0 "The number of failed checks since the last RUN-ALL started.")

(defun %seed (n) (setf *random-state* (sb-ext:seed-random-state n)))
(defun %randn () (draw (normal 0d0 1d0)))
(defun %dvec (xs) (map '(simple-array double-float (*)) (lambda (x) (float x 1d0)) xs))
(defun %mean (xs) (/ (reduce #'+ xs) (length xs)))
(defun %sd (xs) (let ((m (%mean xs))) (sqrt (/ (reduce #'+ (mapcar (lambda (x) (expt (- x m) 2)) (coerce xs 'list))) (1- (length xs))))))
(defun %col (samples k) (mapcar (lambda (s) (nth k s)) samples))
(defun %banner (title) (format t "~%~%==== ~a~%" title))
(defun %hdi-string (xs &optional (mass 0.94d0))
  (multiple-value-bind (lo hi) (hpd-interval xs mass) (format nil "[~,3f, ~,3f]" lo hi)))
(defun %phi (x)
  "The standard normal cdf (Abramowitz and Stegun 26.2.17, error below 1e-7)."
  (let* ((z (abs x))
         (tt (/ 1d0 (+ 1d0 (* 0.2316419d0 z))))
         (poly (* tt (+ 0.319381530d0
                        (* tt (+ -0.356563782d0
                                 (* tt (+ 1.781477937d0
                                          (* tt (+ -1.821255978d0 (* tt 1.330274429d0))))))))))
         (p (- 1d0 (* (/ (exp (* -0.5d0 z z)) (sqrt (* 2 pi))) poly))))
    (if (>= x 0) p (- 1d0 p))))

(defun %check (name ok &optional detail)
  (unless ok (incf *failed*))
  (format t "  ~:[CHECK FAILED~;ok~]: ~a~@[  (~a)~]~%" ok name detail)
  ok)

(defun %near (a b tol) (<= (abs (- a b)) tol))

(defun %data-dir ()
  (or *data-directory*
      (merge-pathnames "bap-data/" (if *source-file*
                                       (make-pathname :name nil :type nil :version nil :defaults *source-file*)
                                       *default-pathname-defaults*))))

(defun %read-column (name)
  "The numbers, one per line, of bap-data/NAME as a list of doubles; NIL if there is no such file.
Lines that are not numbers (a header) are skipped."
  (let ((path (merge-pathnames name (%data-dir))))
    (when (probe-file path)
      (with-open-file (in path)
        (let ((*read-default-float-format* 'double-float))
          (loop :for line := (read-line in nil) :while line
                :for v := (ignore-errors (let ((x (read-from-string (string-trim '(#\Space #\Tab #\Return #\,) line))))
                                         (and (realp x) x)))
                :when v :collect (float v 1d0)))))))

(defun %standardised (n mean sd)
  "N normal draws rescaled so that their sample mean and standard deviation are exactly MEAN and SD."
  (let* ((xs (loop :repeat n :collect (%randn))) (m (%mean xs)) (s (%sd xs)))
    (mapcar (lambda (x) (+ mean (* sd (/ (- x m) s)))) xs)))

(defun poisson-sample-count (lam)
  "A Poisson draw by Knuth's method (LAM is moderate here)."
  (let ((l (exp (- lam))) (k 0) (p 1d0))
    (loop (incf k) (setf p (* p (random 1d0))) (when (<= p l) (return (1- k))))))

;;; A potential: OBSERVE of a distribution whose log density is the number you give it.  Models
;;; that write their log likelihood by hand (the negative binomial, the zero-inflated Poisson)
;;; use it, as PyMC's pm.Potential does.
(defclass log-density (distribution) ((lp :initarg :lp :reader log-density-lp)))
(defmethod log-pdf ((d log-density) x) (declare (ignore x)) (log-density-lp d))
(defun %potential (lp) (observe (make-instance 'log-density :lp lp) 0))

(defun %nuts (query args &rest keys)
  "DOQUERY :NUTS with the settings used throughout; returns (values samples statistics)."
  (apply #'doquery :nuts query args :samples 2000 :burn-in 1000 keys))

;;; ------------------------------------------------------------------
;;; Chapter 1: Thinking probabilistically.  The coin-flipping problem and the effect of the prior
;;; and of the amount of data.  With a Beta(a, b) prior and h heads in n flips the posterior is
;;; Beta(a + h, b + n - h), so every number below can be checked exactly.

(defquery coin-binomial (n heads a b)
  "theta ~ Beta(a, b);  heads ~ Binomial(n, theta)."
  (let ((theta (sample (beta a b))))
    (observe (binomial n theta) heads)
    theta))

(defun ch01-priors-and-data ()
  "Three priors (uniform, Jeffreys, informative) and a growing number of flips.  The book's
point: the posterior is a compromise between prior and data, and the data win as n grows."
  (%seed 1)
  (%banner "Chapter 1: three priors, ten data sets (conjugate posterior and its 94% HDI)")
  (let ((trials '(0 1 2 3 4 8 16 32 50 150)) (heads '(0 1 1 1 1 4 6 9 13 48))
        (priors '((1d0 1d0 "Beta(1, 1)") (0.5d0 0.5d0 "Beta(0.5, 0.5)") (20d0 20d0 "Beta(20, 20)"))))
    (dolist (p priors)
      (format t "~%  prior ~a~%     n  heads   posterior mean   94% HDI~%" (third p))
      (loop :for n :in trials :for h :in heads
            :do (let* ((a (+ (first p) h)) (b (+ (second p) (- n h)))
                      (xs (loop :repeat 20000 :collect (draw (beta a b)))))
                 (format t "  ~4d  ~5d   ~14,3f   ~a~%" n h (/ a (+ a b)) (%hdi-string xs)))))
    ;; the same posterior as a model, with NUTS
    (let* ((n 150) (h 48)
           (s (%nuts #'coin-binomial (list n h 1d0 1d0)))
           (exact (/ (+ 1d0 h) (+ 2d0 n))))
      (format t "~%  NUTS on the last row with the uniform prior: mean ~,4f (exact ~,4f), 94% HDI ~a~%"
              (%mean s) exact (%hdi-string s))
      (%check "NUTS posterior mean matches the conjugate result" (%near (%mean s) exact 0.01d0))
      (%check "NUTS posterior sd matches the conjugate result"
              (%near (%sd s) (sqrt (/ (* (+ 1d0 h) (+ 1d0 (- n h))) (* (expt (+ 2d0 n) 2) (+ 3d0 n)))) 0.005d0))
      s)))

;;; ------------------------------------------------------------------
;;; Chapter 2: Programming probabilistically.

;;; 2.1 The coin-flipping model of the book:  theta ~ Beta(1, 1);  y ~ Bernoulli(theta).
;;; PyMC:  with pm.Model() as our_first_model:
;;;            theta = pm.Beta("theta", alpha=1., beta=1.)
;;;            y = pm.Bernoulli("y", p=theta, observed=data)

(defquery our-first-model (data)
  (let ((theta (sample (beta 1 1))))
    (dolist (y data) (observe (flip theta) y))
    theta))

(defun ch02-coin-flip ()
  "Four flips of a coin with theta = 0.35: posterior, prior and posterior predictive."
  (%seed 2)
  (%banner "Chapter 2: the coin-flipping model with four synthetic flips (theta = 0.35)")
  (let* ((data (loop :repeat 4 :collect (< (random 1d0) 0.35d0)))
         (h (count t data)) (n (length data))
         (s (%nuts #'our-first-model (list data)))
         (exact-mean (/ (+ 1d0 h) (+ 2d0 n))))
    (format t "  data: ~a  (~d heads of ~d)~%" (mapcar (lambda (x) (if x 1 0)) data) h n)
    (summarize-samples (mapcar #'list s) :names '("theta"))
    (format t "  exact posterior Beta(~d, ~d): mean ~,4f~%" (+ 1 h) (+ 1 (- n h)) exact-mean)
    ;; predictive checks: draw a theta, then a data set of the same size
    (let* ((prior-heads (loop :repeat 2000
                              :collect (let ((th (draw (beta 1 1)))) (count t (loop :repeat n :collect (< (random 1d0) th))))))
           (post-heads (loop :for th :in s
                             :collect (count t (loop :repeat n :collect (< (random 1d0) th))))))
      (format t "  prior predictive, number of heads in ~d flips (0..~d): ~{~,3f~^ ~}~%" n n
              (loop :for k :to n :collect (/ (count k prior-heads) 2000d0)))
      (format t "  posterior predictive                             : ~{~,3f~^ ~}~%"
              (loop :for k :to n :collect (/ (count k post-heads) 2000d0)))
      (%check "NUTS mean matches Beta(1 + h, 1 + n - h)" (%near (%mean s) exact-mean 0.01d0))
      (%check "the prior predictive is flat on 0..n (a uniform prior on theta)"
              (every (lambda (k) (%near (/ (count k prior-heads) 2000d0) (/ 1d0 (1+ n)) 0.03d0)) (loop :for k :to n :collect k))))
    s))

;;; 2.2 Gaussian inference and the robust (Student's t) version.  The book's data are 48
;;; chemical shifts from NMR spectroscopy, two of them outliers.
;;;     mu ~ Uniform(40, 70), sigma ~ HalfNormal(10), y ~ Normal(mu, sigma)
;;;     robust: nu ~ Exponential(1/30), y ~ StudentT(nu, mu, sigma)

(defquery gaussian-shifts (data)
  (let ((mu (sample (uniform-continuous 40 70)))
        (sigma (sample (half-normal 10))))
    (observe (iid (normal mu sigma) (length data)) data)
    (list mu sigma)))

(defquery robust-shifts (data)
  (let ((mu (sample (uniform-continuous 40 75)))
        (sigma (sample (half-normal 10)))
        (nu (sample (exponential (/ 1d0 30)))))
    (observe (iid (student-t nu mu sigma) (length data)) data)
    (list mu sigma nu)))

(defun %shift-data ()
  "The real chemical_shifts.csv if it is in bap-data/, else 46 values from Normal(53.5, 3.2)
and the two outliers 63.4 and 68.6."
  (let ((real (%read-column "chemical_shifts.csv")))
    (if real
        (values real t)
        (let ((*random-state* (sb-ext:seed-random-state 48)))
          (values (append (loop :repeat 46 :collect (+ 53.5d0 (* 3.2d0 (%randn)))) (list 63.4d0 68.6d0)) nil)))))

(defun ch02-gaussian-and-robust ()
  "A Gaussian model and a Student's t model on data with outliers; posterior predictive checks."
  (%seed 3)
  (multiple-value-bind (data real) (%shift-data)
    (%banner (format nil "Chapter 2: Gaussian and robust inference, ~d chemical-shift-like values (~a)"
                     (length data) (if real "bap-data/chemical_shifts.csv" "synthetic")))
    (let* ((y (%dvec data)) (n (length y))
           (g (%nuts #'gaussian-shifts (list y)))
           (r (%nuts #'robust-shifts (list y))))
      (format t "  sample mean ~,3f, sd ~,3f, median ~,3f~%" (%mean data) (%sd data) (quantile data 0.5d0))
      (format t "~%  Gaussian model:~%")
      (summarize-samples g :names '("mu" "sigma"))
      (format t "~%  Student's t model:~%")
      (summarize-samples r :names '("mu" "sigma" "nu"))
      ;; posterior predictive check: how often is the replicated maximum at least the observed one?
      (let* ((obs-max (reduce #'max data))
             (pp (lambda (draw-fn samples)
                   (/ (loop :for s :in (subseq samples 0 1000)
                            :count (>= (reduce #'max (loop :repeat n :collect (funcall draw-fn s))) obs-max))
                      1000d0)))
             (p-g (funcall pp (lambda (s) (draw (normal (first s) (second s)))) g))
             (p-r (funcall pp (lambda (s) (draw (student-t (third s) (first s) (second s)))) r)))
        (format t "~%  posterior predictive: P(replicated max >= observed max ~,1f)  Gaussian ~,3f, Student ~,3f~%"
                obs-max p-g p-r)
        (%check "the t model has a smaller scale than the Gaussian (it explains the tails with nu)"
                (< (%mean (%col r 1)) (%mean (%col g 1))))
        (%check "the Gaussian posterior mean is the sample mean (the prior is vague)"
                (%near (%mean (%col g 0)) (%mean data) 0.1d0))
        (%check "the t model's nu is small (heavy tails are needed)" (< (%mean (%col r 2)) 30d0)
                (format nil "mean nu ~,1f" (%mean (%col r 2)))))
      (list :gaussian g :robust r))))

;;; 2.3 Comparing groups: the tips data (tips by day of the week).  The book fits one mean and
;;; one standard deviation per day, and reports Cohen's d and the probability of superiority.
;;;     mu[day] ~ Normal(0, 10), sigma[day] ~ HalfNormal(10), y ~ Normal(mu[day], sigma[day])
;;; The data below are synthetic with the n, mean and sd per day that I remember for the tips data
;;; (Thur 62, 2.77, 1.24;  Fri 19, 2.73, 1.02;  Sat 87, 2.99, 1.63;  Sun 76, 3.26, 1.23).

(defquery tips-by-day (idx tips)
  (let* ((mus (loop :repeat 4 :collect (sample (normal 0 10))))
         (sigmas (loop :repeat 4 :collect (sample (half-normal 10))))
         (mu-vec ($gather (apply #'$vector mus) idx))
         (sigma-vec ($gather (apply #'$vector sigmas) idx)))
    (observe (normal mu-vec sigma-vec) tips)
    (append mus sigmas)))

(defun ch02-tips ()
  "Cohen's d and the probability of superiority between Thursday and Sunday."
  (%seed 4)
  (%banner "Chapter 2: groups comparison, tips by day (synthetic data with the tips data's summary statistics)")
  (let* ((days '(("Thur" 62 2.77d0 1.24d0) ("Fri" 19 2.73d0 1.02d0) ("Sat" 87 2.99d0 1.63d0) ("Sun" 76 3.26d0 1.23d0)))
         (idx nil) (tips nil))
    (loop :for (nil n m sd) :in days :for k :from 0
          :do (dolist (x (%standardised n m sd)) (push k idx) (push x tips)))
    (setf idx (nreverse idx) tips (nreverse tips))
    (let* ((s (%nuts #'tips-by-day (list (coerce idx '(simple-array fixnum (*))) (%dvec tips))))
           (names (append (mapcar (lambda (d) (format nil "mu_~a" (first d))) days)
                          (mapcar (lambda (d) (format nil "sigma_~a" (first d))) days))))
      (summarize-samples s :names names)
      ;; Cohen's d = (mu_a - mu_b) / sqrt((sigma_a^2 + sigma_b^2) / 2); P(a > b) = Phi(d / sqrt 2)
      (let* ((a 3) (b 0)
             (ds (mapcar (lambda (r) (/ (- (nth a r) (nth b r)) (sqrt (/ (+ (expt (nth (+ 4 a) r) 2) (expt (nth (+ 4 b) r) 2)) 2)))) s))
             (ps (mapcar (lambda (d) (%phi (/ d (sqrt 2d0)))) ds))
             (sample-d (/ (- 3.26d0 2.77d0) (sqrt (/ (+ (expt 1.23d0 2) (expt 1.24d0 2)) 2)))))
        (format t "~%  Sunday vs Thursday: Cohen's d mean ~,3f, 94% HDI ~a~%" (%mean ds) (%hdi-string ds))
        (format t "  probability of superiority (a random Sunday tip exceeds a random Thursday tip): mean ~,3f, 94% HDI ~a~%"
                (%mean ps) (%hdi-string ps))
        (%check "posterior means of mu are the sample means"
                (every (lambda (k d) (%near (%mean (%col s k)) (third d) 0.05d0)) '(0 1 2 3) days))
        (%check "Cohen's d is close to the one computed from the summary statistics"
                (%near (%mean ds) sample-d 0.08d0) (format nil "d = ~,3f" sample-d)))
      s)))

;;; ------------------------------------------------------------------
;;; Chapter 3: Hierarchical models.  Water quality in several groups (the book's example):
;;; each group has its own probability theta_i of a good sample, and the thetas come from a
;;; common Beta distribution whose mean mu and concentration kappa are estimated:
;;;     mu ~ Beta(1, 1), kappa ~ HalfNormal(10), theta_i ~ Beta(mu kappa, (1 - mu) kappa),
;;;     y_i ~ Binomial(n_i, theta_i)
;;; Partial pooling shrinks each group's estimate towards the common mean, most for small groups.

(defquery hierarchical-binomial (ns ys)
  (let* ((mu (sample (beta 1 1)))
         (kappa (sample (half-normal 10)))
         (thetas (loop :for n :in ns :for y :in ys
                       :collect (let ((theta (sample (beta ($* mu kappa) ($* ($- 1 mu) kappa)))))
                                 (observe (binomial n theta) y)
                                 theta))))
    (list* mu kappa thetas)))

(defun ch03-hierarchical-beta-binomial ()
  "Five groups of different sizes: unpooled, completely pooled and partially pooled estimates."
  (%seed 5)
  (%banner "Chapter 3: hierarchical Beta-Binomial (synthetic groups)")
  (let* ((ns '(5 10 30 30 60)) (ys '(4 7 15 22 31))
         (raw (mapcar #'/ ys ns))
         (pooled (/ (reduce #'+ ys) (reduce #'+ ns)))
         (s (multiple-value-bind (samples stats)
                (doquery :nuts #'hierarchical-binomial (list ns ys) :samples 3000 :burn-in 2000)
              (format t "  NUTS: gradient ~a, divergences ~a~%" (getf stats :gradient) (getf stats :divergences))
              samples))
         (hier (loop :for k :from 2 :below 7 :collect (%mean (%col s k)))))
    (format t "~%  group    n   y    raw y/n   no pooling (Beta(1,1) posterior)   partial pooling   94% HDI~%")
    (loop :for n :in ns :for y :in ys :for r :in raw :for h :in hier :for k :from 2
          :do (format t "  ~5d ~4d ~3d ~10,3f ~22,3f ~29,3f   ~a~%" (1+ (- k 2)) n y (float r 1d0)
                     (/ (+ 1d0 y) (+ 2d0 n)) h (%hdi-string (%col s k))))
    (format t "~%  complete pooling: ~,3f;  hierarchical mean mu: ~,3f (94% HDI ~a), kappa: ~,1f~%"
            (float pooled 1d0) (%mean (%col s 0)) (%hdi-string (%col s 0)) (%mean (%col s 1)))
    (let ((mu-hat (%mean (%col s 0))))
      (%check "every partially pooled estimate lies between the raw proportion and the common mean"
              (every (lambda (r h) (<= (- (abs (- h mu-hat)) (abs (- r mu-hat))) 0.02d0)) raw hier))
      (%check "the smallest group (n = 5) is shrunk by more than the largest (n = 60)"
              (> (abs (- (first raw) (first hier))) (abs (- (car (last raw)) (car (last hier)))))))
    s))

;;; ------------------------------------------------------------------
;;; Chapter 4: Modeling with lines.

;;; 4.1 Simple linear regression, y = alpha + beta x + noise, with the book's synthetic data:
;;; alpha = 2.5, beta = 0.9, noise sd 0.5, x ~ Normal(10, 1).  The book also shows that centring
;;; x removes the strong correlation between alpha and beta (and makes sampling easier).

(defquery simple-line (xs ys)
  (let* ((alpha (sample (normal 0 10)))
         (beta (sample (normal 0 1)))
         (sigma (sample (half-normal 5))))
    (observe (normal ($+ alpha ($* beta xs)) sigma) ys)
    (list alpha beta sigma)))

(defun %correlation (xs ys)
  (let* ((mx (%mean xs)) (my (%mean ys))
         (sxy (loop :for x :in xs :for y :in ys :sum (* (- x mx) (- y my))))
         (sxx (loop :for x :in xs :sum (expt (- x mx) 2))) (syy (loop :for y :in ys :sum (expt (- y my) 2))))
    (/ sxy (sqrt (* sxx syy)))))

(defun %ols (xs ys)
  "(values intercept slope) of the least-squares line, for lists."
  (let* ((mx (%mean xs)) (my (%mean ys))
         (b (/ (loop :for x :in xs :for y :in ys :sum (* (- x mx) (- y my))) (loop :for x :in xs :sum (expt (- x mx) 2)))))
    (values (- my (* b mx)) b)))

(defun ch04-linear-regression ()
  "Simple linear regression, with and without centring the predictor."
  (%seed 6)
  (%banner "Chapter 4: simple linear regression (alpha = 2.5, beta = 0.9, sigma = 0.5; x ~ Normal(10, 1))")
  (let* ((n 100)
         (x (loop :repeat n :collect (+ 10d0 (%randn))))
         (y (loop :for xi :in x :collect (+ 2.5d0 (* 0.9d0 xi) (* 0.5d0 (%randn)))))
         (xbar (%mean x))
         (xc (mapcar (lambda (xi) (- xi xbar)) x)))
    (multiple-value-bind (ols-a ols-b) (%ols x y)
      (let* ((raw (multiple-value-list (%nuts #'simple-line (list (%dvec x) (%dvec y)))))
             (cen (multiple-value-list (%nuts #'simple-line (list (%dvec xc) (%dvec y)))))
             (raw-s (first raw)) (cen-s (first cen))
             (ess-raw (effective-sample-size (%col raw-s 0))) (ess-cen (effective-sample-size (%col cen-s 0)))
             (corr-raw (%correlation (%col raw-s 0) (%col raw-s 1))) (corr-cen (%correlation (%col cen-s 0) (%col cen-s 1))))
        (format t "  least squares: alpha ~,3f, beta ~,3f~%~%  x as it is:~%" ols-a ols-b)
        (summarize-samples raw-s :names '("alpha" "beta" "sigma"))
        (format t "~%  x centred (alpha is then the mean of y):~%")
        (summarize-samples cen-s :names '("alpha_c" "beta" "sigma"))
        (format t "~%  correlation of alpha and beta: ~,3f with x, ~,3f centred;  ESS of alpha: ~,0f against ~,0f~%"
                corr-raw corr-cen ess-raw ess-cen)
        ;; the line's uncertainty at a new x, and the prediction band
        (let* ((new (loop :for s :in (subseq raw-s 0 1500) :collect (draw (normal (+ (first s) (* (second s) 11d0)) (third s)))))
               (mean-at (loop :for s :in raw-s :collect (+ (first s) (* (second s) 11d0)))))
          (format t "  at x = 11: mean line ~,3f (94% HDI ~a), a new observation ~a~%"
                  (%mean mean-at) (%hdi-string mean-at) (%hdi-string new)))
        (%check "posterior means of alpha and beta match least squares"
                (and (%near (%mean (%col raw-s 0)) ols-a 0.1d0) (%near (%mean (%col raw-s 1)) ols-b 0.01d0)))
        (%check "centring removes the correlation between alpha and beta" (and (< corr-raw -0.9d0) (< (abs corr-cen) 0.2d0)))
        (list :raw raw-s :centred cen-s)))))

;;; 4.2 Robust regression: Anscombe's third data set, a straight line with one outlier.  The line
;;; of the other ten points is y = 4.0 + 0.345 x; ordinary regression is pulled by the outlier.
;;;     alpha ~ Normal(mean(y), 1), beta ~ Normal(0, 1), sigma ~ HalfNormal(5),
;;;     nu - 1 ~ Exponential(1/29), y ~ StudentT(nu, alpha + beta x, sigma)

(defquery line-normal (xs ys ybar)
  (let* ((alpha (sample (normal ybar 1))) (beta (sample (normal 0 1))) (sigma (sample (half-normal 5))))
    (observe (normal ($+ alpha ($* beta xs)) sigma) ys)
    (list alpha beta sigma)))

(defquery line-robust (xs ys ybar)
  (let* ((alpha (sample (normal ybar 1))) (beta (sample (normal 0 1))) (sigma (sample (half-normal 5)))
         (nu ($+ 1 (sample (exponential (/ 1d0 29))))))
    (observe (student-t nu ($+ alpha ($* beta xs)) sigma) ys)
    (list alpha beta sigma nu)))

(defun ch04-robust-regression ()
  "Normal against Student's t errors on Anscombe's third data set."
  (%seed 7)
  (%banner "Chapter 4: robust linear regression, Anscombe's third data set")
  (let* ((x '(10d0 8d0 13d0 9d0 11d0 14d0 6d0 4d0 12d0 7d0 5d0))
         (y '(7.46d0 6.77d0 12.74d0 7.11d0 7.81d0 8.84d0 6.08d0 5.39d0 8.15d0 6.42d0 5.73d0))
         (ybar (%mean y))
         (xc (mapcar (lambda (v) (- v (%mean x))) x)))
    (multiple-value-bind (all-a all-b) (%ols x y)
      (multiple-value-bind (clean-a clean-b) (%ols (remove 13d0 x) (remove 12.74d0 y))
        (let* ((n (%nuts #'line-normal (list (%dvec xc) (%dvec y) ybar)))
               (r (%nuts #'line-robust (list (%dvec xc) (%dvec y) ybar)))
               ;; alpha is at the mean of x: convert to the intercept at x = 0
               (xbar (%mean x))
               (a-n (mapcar (lambda (s) (- (first s) (* (second s) xbar))) n))
               (a-r (mapcar (lambda (s) (- (first s) (* (second s) xbar))) r)))
          (format t "  least squares, all points: y = ~,3f + ~,3f x;  without the outlier: y = ~,3f + ~,3f x~%"
                  all-a all-b clean-a clean-b)
          (format t "  Gaussian errors:   alpha ~,3f, beta ~,3f, sigma ~,3f~%" (%mean a-n) (%mean (%col n 1)) (%mean (%col n 2)))
          (format t "  Student t errors:  alpha ~,3f, beta ~,3f, sigma ~,3f, nu ~,2f~%"
                  (%mean a-r) (%mean (%col r 1)) (%mean (%col r 2)) (%mean (%col r 3)))
          (%check "the Gaussian model follows the all-points least-squares line" (%near (%mean (%col n 1)) all-b 0.05d0))
          (%check "the t model recovers the line of the ten clean points"
                  (and (%near (%mean (%col r 1)) clean-b 0.03d0) (%near (%mean a-r) clean-a 0.25d0)))
          (%check "the t model's sigma is a small fraction of the Gaussian one" (< (%mean (%col r 2)) (* 0.5d0 (%mean (%col n 2)))))
          (list :normal n :robust r))))))

;;; 4.3 Logistic regression: classify two kinds of iris (setosa 0, versicolor 1) from the sepal
;;; length, and find the decision boundary, where the probability is one half:  x = -alpha / beta.
;;;     alpha ~ Normal(0, 1), beta ~ Normal(0, 5), y ~ Bernoulli(sigmoid(alpha + beta x_c))
;;; The data are synthetic with the iris data's n, mean and sd per species (50 each; setosa 5.006,
;;; 0.352; versicolor 5.936, 0.516).

(defquery logistic-one-predictor (xc ys)
  (let* ((alpha (sample (normal 0 1))) (beta (sample (normal 0 5))))
    (observe (flip ($sigmoid ($+ alpha ($* beta xc)))) ys)
    (list alpha beta)))

(defun %logistic-ml-1d (xs ys)
  "(values alpha beta) maximising the logistic likelihood, by Newton's method (lists)."
  (let ((a 0d0) (b 0d0))
    (dotimes (it 50 (values a b))
      (let ((g0 0d0) (g1 0d0) (h00 0d0) (h01 0d0) (h11 0d0))
        (loop :for x :in xs :for y :in ys
              :do (let* ((p (/ 1d0 (+ 1d0 (exp (- (+ a (* b x))))))) (w (* p (- 1d0 p))))
                   (incf g0 (- y p)) (incf g1 (* x (- y p)))
                   (incf h00 w) (incf h01 (* w x)) (incf h11 (* w x x))))
        (let ((det (- (* h00 h11) (* h01 h01))))
          (incf a (/ (- (* h11 g0) (* h01 g1)) det))
          (incf b (/ (- (* h00 g1) (* h01 g0)) det)))))))

(defun ch04-logistic-regression ()
  "Posterior of the decision boundary, with a check against the maximum-likelihood boundary."
  (%seed 8)
  (%banner "Chapter 4: logistic regression, setosa against versicolor (synthetic sepal lengths)")
  (let* ((x (append (%standardised 50 5.006d0 0.352d0) (%standardised 50 5.936d0 0.516d0)))
         (y (append (make-list 50 :initial-element 0d0) (make-list 50 :initial-element 1d0)))
         (xbar (%mean x)) (xc (mapcar (lambda (v) (- v xbar)) x))
         (s (%nuts #'logistic-one-predictor (list (%dvec xc) (%dvec y))))
         (boundary (mapcar (lambda (r) (+ xbar (- (/ (first r) (second r))))) s)))
    (multiple-value-bind (ml-a ml-b) (%logistic-ml-1d xc y)
      (summarize-samples s :names '("alpha" "beta"))
      (format t "~%  decision boundary: mean ~,3f, 94% HDI ~a;  maximum likelihood ~,3f~%"
              (%mean boundary) (%hdi-string boundary) (+ xbar (- (/ ml-a ml-b))))
      (format t "  P(versicolor) at sepal length 5.0 / 5.5 / 6.0: ~{~,3f~^ / ~}~%"
              (loop :for xv :in '(5d0 5.5d0 6d0)
                    :collect (%mean (mapcar (lambda (r) (/ 1d0 (+ 1d0 (exp (- (+ (first r) (* (second r) (- xv xbar)))))))) s))))
      (%check "the posterior boundary is near the maximum-likelihood boundary"
              (%near (%mean boundary) (+ xbar (- (/ ml-a ml-b))) 0.1d0))
      (%check "the boundary lies between the two class means" (< 5.006d0 (%mean boundary) 5.936d0))
      s)))

;;; 4.4 Counts: Poisson regression, and the negative binomial when the counts are more variable
;;; than a Poisson allows.  log(mean) = alpha + beta x.  The negative binomial log pmf is written
;;; out (PyMC's pm.NegativeBinomial):
;;;     lgamma(y + a) - lgamma(a) - lgamma(y + 1) + a log(a / (a + m)) + y log(m / (a + m)),
;;; with m = exp(alpha + beta x) and dispersion a.

(defquery poisson-line (xs ys)
  (let* ((alpha (sample (normal 0 2))) (beta (sample (normal 0 1))))
    (observe (poisson ($exp ($+ alpha ($* beta xs)))) ys)
    (list alpha beta)))

(defquery negbin-line (xs ys log-y-factorial)
  (let* ((alpha (sample (normal 0 2))) (beta (sample (normal 0 1))) (disp (sample (half-normal 10)))
         (eta ($+ alpha ($* beta xs)))
         (m ($exp eta))
         (n (length ys)))
    (%potential ($- ($+ ($sum ($log-gamma ($+ ys disp)))
                        ($* n ($- ($* disp ($log disp)) ($log-gamma disp)))
                        ($sum ($- ($* ys eta) ($* ($+ ys disp) ($log ($+ disp m))))))
                    log-y-factorial))
    (list alpha beta disp)))

(defun ch04-count-regression ()
  "Over-dispersed counts: the Poisson model is too confident, the negative binomial is not."
  (%seed 9)
  (%banner "Chapter 4: Poisson and negative binomial regression (synthetic over-dispersed counts)")
  (let* ((n 150) (x (loop :repeat n :collect (%randn)))
         ;; gamma-Poisson draws: mean exp(0.8 + 0.5 x), dispersion 2
         (y (loop :for xi :in x
                  :collect (let* ((m (exp (+ 0.8d0 (* 0.5d0 xi)))) (lam (/ (draw (gamma 2d0 1d0)) 2d0)) (l (* m lam)))
                            (poisson-sample-count l))))
         (xv (%dvec x)) (yv (%dvec y))
         (lyf (loop :for yi :in y :sum (log-gamma (+ yi 1d0))))
         (p (%nuts #'poisson-line (list xv yv)))
         (nb (%nuts #'negbin-line (list xv yv lyf))))
    (format t "  counts: mean ~,2f, variance ~,2f (a Poisson has variance = mean)~%~%  Poisson model:~%" (%mean y) (expt (%sd y) 2))
    (summarize-samples p :names '("alpha" "beta"))
    (format t "~%  negative binomial model (truth: alpha 0.8, beta 0.5, dispersion 2):~%")
    (summarize-samples nb :names '("alpha" "beta" "dispersion"))
    ;; the Poisson posterior is much narrower for beta: over-confidence
    (let ((sd-p (%sd (%col p 1))) (sd-nb (%sd (%col nb 1))))
      (format t "~%  sd of beta: Poisson ~,4f, negative binomial ~,4f~%" sd-p sd-nb)
      (%check "the negative binomial recovers alpha, beta and the dispersion (within 3 posterior sd)"
              (and (%near (%mean (%col nb 0)) 0.8d0 (* 3 (%sd (%col nb 0))))
                   (%near (%mean (%col nb 1)) 0.5d0 (* 3 sd-nb))
                   (%near (%mean (%col nb 2)) 2d0 (* 3 (%sd (%col nb 2))))))
      (%check "the Poisson model reports a smaller uncertainty for beta than the negative binomial" (< sd-p sd-nb)))
    (list :poisson p :negbin nb)))

;;; ------------------------------------------------------------------
;;; Chapter 5: Comparing models.

;;; 5.1 Polynomial regression of order 1, 2 and 3 on data from a quadratic, compared by
;;; the expected log predictive density estimated with PSIS-LOO and WAIC (az.compare).

(defquery polynomial (design ys order)
  (let* ((beta (sample (iid (normal 0 5) (1+ order))))
         (sigma (sample (half-normal 2))))
    (observe (normal ($matvec design beta) sigma) ys)
    (append (coerce beta 'list) (list sigma))))

(defun %design (xs order)
  ($matrix (loop :for x :in xs :collect (loop :for k :to order :collect (expt x k)))))

(defun ch05-model-comparison ()
  "LOO and WAIC for polynomials of order 1, 2 and 3, from data with a quadratic trend."
  (%seed 10)
  (%banner "Chapter 5: comparing models with LOO and WAIC (quadratic data, orders 1, 2, 3)")
  (let* ((n 40) (x (loop :repeat n :collect (- (random 4d0) 2d0)))
         (y (loop :for xi :in x :collect (+ 1d0 (* 0.5d0 xi) (* 1.2d0 xi xi) (* 0.7d0 (%randn)))))
         (fits (loop :for order :in '(1 2 3)
                     :collect (multiple-value-list
                              (doquery :nuts #'polynomial (list (%design x order) (%dvec y) order)
                                       :samples 2000 :burn-in 1000 :pointwise t))))
         (loos (mapcar (lambda (f) (loo (second f))) fits))
         (waics (mapcar (lambda (f) (waic (second f))) fits)))
    (format t "~%  order   elpd_loo   p_loo   elpd_waic   (higher elpd is better)~%")
    (loop :for order :in '(1 2 3) :for l :in loos :for w :in waics
          :do (format t "  ~5d ~10,2f ~7,2f ~11,2f~%" order (getf l :elpd-loo) (getf l :p-loo) (getf w :elpd-waic)))
    (multiple-value-bind (d se) (elpd-difference (second loos) (first loos))
      (format t "~%  order 2 minus order 1: ~,2f (se ~,2f)~%" d se))
    (multiple-value-bind (d se) (elpd-difference (second loos) (third loos))
      (format t "  order 2 minus order 3: ~,2f (se ~,2f)   (a difference of this size is within noise)~%" d se))
    (%check "the quadratic beats the straight line by many standard errors"
            (multiple-value-bind (d se) (elpd-difference (second loos) (first loos)) (> d (* 3 se))))
    (%check "LOO and WAIC rank the three models the same way"
            (equal (sort (list 1 2 3) #'> :key (lambda (o) (getf (nth (1- o) loos) :elpd-loo)))
                   (sort (list 1 2 3) #'> :key (lambda (o) (getf (nth (1- o) waics) :elpd-waic)))))
    (list :loo loos :waic waics)))

;;; 5.2 Bayes factors for the coin problem: the marginal likelihood p(y | model) under two priors.
;;; Exactly, for h heads in n flips with a Beta(a, b) prior it is C(n, h) B(a + h, b + n - h) / B(a, b).
;;; :TSMC (tempered SMC) estimates it from the model alone.

(defquery coin-for-evidence (n heads a b) (coin-binomial n heads a b))

(defun ch05-bayes-factor ()
  "The Bayes factor of a Beta(30, 30) prior against a uniform prior, exactly and by :tsmc."
  (%seed 11)
  (%banner "Chapter 5: Bayes factor for the coin, exact and from :tsmc (12 flips, 9 heads)")
  (let* ((n 12) (h 9)
         (exact (lambda (a b) (+ (log-choose n h) (log-beta (+ a h) (+ b (- n h))) (- (log-beta a b)))))
         (est (lambda (a b)
                (let ((runs (loop :repeat 3
                                  :collect (getf (nth-value 1 (doquery :tsmc #'coin-for-evidence (list n h a b) :particles 3000)) :log-evidence))))
                  (%mean runs))))
         (e1 (funcall exact 1d0 1d0)) (e2 (funcall exact 30d0 30d0))
         (t1 (funcall est 1d0 1d0)) (t2 (funcall est 30d0 30d0)))
    (format t "  log evidence, Beta(1, 1):   exact ~,4f, :tsmc ~,4f~%" e1 t1)
    (format t "  log evidence, Beta(30, 30): exact ~,4f, :tsmc ~,4f~%" e2 t2)
    (format t "  Bayes factor (uniform over Beta(30, 30)): exact ~,3f, :tsmc ~,3f~%" (exp (- e1 e2)) (exp (- t1 t2)))
    (%check "the :tsmc log evidence matches the exact one (uniform prior)" (%near t1 e1 0.1d0))
    (%check "the :tsmc log evidence matches the exact one (Beta(30, 30) prior)" (%near t2 e2 0.1d0))
    (list e1 e2 t1 t2)))

;;; ------------------------------------------------------------------
;;; Chapter 7: Mixture models.

;;; 7.1 A finite Gaussian mixture of two components.  To avoid label switching the means are
;;; ordered, mu_2 = mu_1 + a positive gap (the book uses pm.transforms.ordered).
;;;     p ~ Beta(1, 1), mu_1 ~ Normal(0, 10), gap ~ HalfNormal(10), sigma_k ~ HalfNormal(5)
;;;     y ~ p Normal(mu_1, s_1) + (1 - p) Normal(mu_1 + gap, s_2)

(defquery gaussian-mixture (data)
  (let* ((p (sample (beta 1 1)))
         (mu1 (sample (normal 0 10))) (gap (sample (half-normal 10)))
         (s1 (sample (half-normal 5))) (s2 (sample (half-normal 5)))
         (mu2 ($+ mu1 gap)))
    (observe (iid (mixture (list p ($- 1 p)) (list (normal mu1 s1) (normal mu2 s2))) (length data)) data)
    (list p mu1 mu2 s1 s2)))

(defun ch07-gaussian-mixture ()
  "Two clusters, 120 points from Normal(0, 1) and 80 from Normal(5, 1.5); responsibilities."
  (%seed 12)
  (%banner "Chapter 7: a Gaussian mixture (truth: p 0.6, means 0 and 5, sds 1 and 1.5)")
  (let* ((data (append (loop :repeat 120 :collect (%randn)) (loop :repeat 80 :collect (+ 5d0 (* 1.5d0 (%randn))))))
         (s (%nuts #'gaussian-mixture (list (%dvec data)))))
    (summarize-samples s :names '("p" "mu_1" "mu_2" "sigma_1" "sigma_2"))
    ;; the posterior probability that a point belongs to component 2, averaged over the draws
    (let ((resp (lambda (x)
                  (%mean (loop :for r :in (subseq s 0 500)
                               :collect (destructuring-bind (p m1 m2 s1 s2) r
                                         (let ((a (* p (exp (log-pdf (normal m1 s1) x)))) (b (* (- 1 p) (exp (log-pdf (normal m2 s2) x)))))
                                           (/ b (+ a b)))))))))
      (format t "~%  P(component 2) at x = -1, 2, 2.5, 3, 6: ~{~,3f~^ ~}~%" (mapcar resp '(-1d0 2d0 2.5d0 3d0 6d0)))
      (let ((wrong (loop :for x :in data :for i :from 0
                         :count (not (eq (> (funcall resp x) 0.5d0) (>= i 120))))))
        (format t "  points assigned to the wrong cluster at the 0.5 threshold: ~d of 200~%" wrong)
        (%check "the means and the weight are recovered"
                (and (%near (%mean (%col s 1)) 0d0 0.4d0) (%near (%mean (%col s 2)) 5d0 0.5d0) (%near (%mean (%col s 0)) 0.6d0 0.1d0)))
        (%check "few points are misassigned" (< wrong 20))))
    s))

;;; 7.2 Zero-inflated Poisson: a count is zero either "structurally" (probability psi) or
;;; because the Poisson drew zero.
;;;     P(y = 0) = psi + (1 - psi) exp(-lam),   P(y = k > 0) = (1 - psi) Poisson(k; lam)

(defquery zero-inflated-poisson (n-zero positives)
  "N-ZERO zeros and the list POSITIVES of the positive counts."
  (let* ((psi (sample (beta 1 1))) (lam (sample (gamma 2 0.5d0)))
         (n-pos (length positives))
         (sum-pos (reduce #'+ positives))
         (log-fact (loop :for y :in positives :sum (log-gamma (+ y 1d0)))))
    (%potential ($+ ($* n-zero ($log ($+ psi ($* ($- 1 psi) ($exp ($- lam))))))
                    ($* n-pos ($+ ($log ($- 1 psi)) ($- lam)))
                    ($* sum-pos ($log lam))
                    (- log-fact)))
    (list psi lam)))

(defun ch07-zero-inflated-poisson ()
  "Counts with extra zeros (psi = 0.3, lambda = 2.5)."
  (%seed 13)
  (%banner "Chapter 7: zero-inflated Poisson (truth: psi 0.3, lambda 2.5)")
  (let* ((n 300)
         (y (loop :repeat n :collect (if (< (random 1d0) 0.3d0) 0 (poisson-sample-count 2.5d0))))
         (zeros (count 0 y)) (pos (remove 0 y))
         (s (%nuts #'zero-inflated-poisson (list zeros (mapcar (lambda (v) (float v 1d0)) pos)))))
    (format t "  ~d counts, ~d zeros (~,1f%); a plain Poisson with the same mean would give ~,1f% zeros~%"
            n zeros (* 100d0 (/ zeros n)) (* 100 (exp (- (%mean y)))))
    (summarize-samples s :names '("psi" "lambda"))
    (%check "psi and lambda are recovered"
            (and (%near (%mean (%col s 0)) 0.3d0 0.08d0) (%near (%mean (%col s 1)) 2.5d0 0.4d0)))
    s))

;;; ------------------------------------------------------------------
;;; Chapter 8: Gaussian processes.  A GP regression with a squared-exponential kernel:
;;; the hyperparameters (lengthscale ell, variance eta, noise sigma) are inferred from the
;;; marginal likelihood (pm.gp.Marginal), then the posterior mean of the function is computed
;;; at new points with the conditional-normal formulas.

(defquery gp-regression (xs ys)
  (let* ((ell (sample (gamma 3 1)))
         (eta (sample (half-normal 2)))
         (sigma (sample (half-normal 1))))
    (observe (gp xs :lengthscale ell :variance eta :noise sigma) ys)
    (list ell eta sigma)))

(defun %se-matrix (as bs ell eta)
  (let ((k (make-array (list (length as) (length bs)) :element-type 'double-float)))
    (loop :for a :across as :for i :from 0
          :do (loop :for b :across bs :for j :from 0
                   :do (setf (aref k i j) (* eta (exp (/ (- (expt (- a b) 2)) (* 2 ell ell)))))))
    k))

(defun ch08-gaussian-process ()
  "Noisy observations of sin(x) at 25 jittered, evenly spread points; hyperparameters, and the predictive mean at a grid."
  (%seed 14)
  (%banner "Chapter 8: Gaussian process regression on y = sin(x) + noise (sd 0.2)")
  (let* ((n 25) (x (loop :for i :below n :collect (* (+ i (random 1d0)) (/ 10d0 n))))   ; one point in each tenth of the range
         (y (loop :for xi :in x :collect (+ (sin xi) (* 0.2d0 (%randn)))))
         (xv (%dvec x)) (yv (%dvec y))
         (s (%nuts #'gp-regression (list xv yv) :gradient :reverse-mode))
         (ell (%mean (%col s 0))) (eta (%mean (%col s 1))) (sigma (%mean (%col s 2)))
         (grid (%dvec (loop :for g :from 0 :to 10 :by 0.5d0 :collect g)))
         (kxx (%se-matrix xv xv ell eta)) (kgx (%se-matrix grid xv ell eta)))
    (dotimes (i n) (incf (aref kxx i i) (+ (* sigma sigma) 1d-9)))
    (summarize-samples s :names '("lengthscale" "variance" "noise sd"))
    ;; posterior mean f* = K(x*, x) (K + sigma^2 I)^-1 y
    (let* ((alpha ($solve kxx yv))
           (fstar (make-array (length grid) :element-type 'double-float))
           (rmse 0d0))
      (dotimes (i (length grid))
        (setf (aref fstar i) (loop :for j :below n :sum (* (aref kgx i j) (aref alpha j))))
        (incf rmse (expt (- (aref fstar i) (sin (aref grid i))) 2)))
      (setf rmse (sqrt (/ rmse (length grid))))
      (format t "~%  x*      f* (posterior mean)   sin(x*)~%")
      (loop :for i :from 0 :below (length grid) :by 4
            :do (format t "  ~4,1f ~14,3f ~14,3f~%" (aref grid i) (aref fstar i) (sin (aref grid i))))
      (format t "  RMSE of the posterior mean against sin(x) on the grid: ~,3f~%" rmse)
      (%check "the noise sd is recovered" (%near sigma 0.2d0 0.08d0) (format nil "~,3f" sigma))
      (%check "the posterior mean follows sin(x) to within about the noise level (25 points, noise sd 0.2)" (< rmse 0.2d0))
      s)))

;;; ------------------------------------------------------------------
;;; Chapter 10: Inference engines.  The book builds the grid method and a Metropolis sampler for
;;; the coin problem from scratch and then compares them with PyMC's NUTS and ADVI.  Here: the
;;; grid, a hand-written Metropolis sampler, and Vipassana's :nuts, :lmh and :advi, all against the
;;; exact Beta posterior.

(defun %metropolis-coin (heads tails steps &optional (scale 0.1d0))
  "Random-walk Metropolis for theta with a uniform prior; returns the list of draws."
  (flet ((logpost (th) (if (<= 0 th 1)
                           (+ (* heads (log (max th 1d-300))) (* tails (log (max (- 1 th) 1d-300))))
                           nil)))
    (let ((th 0.5d0) (lp (logpost 0.5d0)) (out nil))
      (dotimes (i steps (nreverse out))
        (let* ((new (+ th (* scale (%randn)))) (nlp (logpost new)))
          (when (and nlp (< (log (max (random 1d0) 1d-300)) (- nlp lp)))
            (setf th new lp nlp)))
        (push th out)))))

(defun ch10-inference-engines ()
  "Grid, Metropolis, NUTS, LMH and ADVI on one posterior (14 heads in 20 flips, uniform prior)."
  (%seed 15)
  (%banner "Chapter 10: inference engines on the coin posterior Beta(15, 7)")
  (let* ((h 14) (n 20) (exact-mean (/ (+ 1d0 h) (+ 2d0 n)))
         (exact-sd (sqrt (/ (* (+ 1d0 h) (+ 1d0 (- n h))) (* (expt (+ 2d0 n) 2) (+ 3d0 n)))))
         (grid (loop :for i :from 1 :to 999 :collect (/ i 1000d0)))
         (w (mapcar (lambda (th) (* (expt th h) (expt (- 1 th) (- n h)))) grid))
         (z (reduce #'+ w))
         (grid-mean (/ (loop :for th :in grid :for wi :in w :sum (* th wi)) z))
         (metro (subseq (%metropolis-coin h (- n h) 12000) 2000))
         (nuts (%nuts #'coin-binomial (list n h 1d0 1d0)))
         (lmh (doquery :lmh #'coin-binomial (list n h 1d0 1d0) :samples 8000 :burn-in 1000))
         (advi (doquery :advi #'coin-binomial (list n h 1d0 1d0) :samples 4000)))
    (format t "  method               mean     sd~%  exact Beta(15, 7) ~8,4f ~7,4f~%" exact-mean exact-sd)
    (format t "  grid (999 points) ~8,4f~%" grid-mean)
    (loop :for (name xs) :in (list (list "Metropolis (own)" metro) (list "NUTS" nuts) (list "LMH" lmh) (list "ADVI" advi))
          :do (format t "  ~17a ~8,4f ~7,4f~%" name (%mean xs) (%sd xs)))
    (%check "the grid is exact to three decimals" (%near grid-mean exact-mean 0.001d0))
    (%check "the hand-written Metropolis sampler agrees" (%near (%mean metro) exact-mean 0.01d0))
    (%check "NUTS agrees" (%near (%mean nuts) exact-mean 0.01d0))
    (%check "LMH agrees" (%near (%mean lmh) exact-mean 0.015d0))
    (%check "ADVI is close (it is an approximation: a Gaussian on the logit scale)"
            (and (%near (%mean advi) exact-mean 0.02d0) (%near (%sd advi) exact-sd 0.02d0)))
    (list :nuts nuts :lmh lmh :advi advi)))

;;; ------------------------------------------------------------------

(defun run-all ()
  "Run every example in order; print how many checks failed."
  (setf *failed* 0)
  (let ((start (get-internal-real-time)))
    (dolist (f '(ch01-priors-and-data ch02-coin-flip ch02-gaussian-and-robust ch02-tips
                 ch03-hierarchical-beta-binomial ch04-linear-regression ch04-robust-regression
                 ch04-logistic-regression ch04-count-regression ch05-model-comparison ch05-bayes-factor
                 ch07-gaussian-mixture ch07-zero-inflated-poisson ch08-gaussian-process ch10-inference-engines))
      (funcall f))
    (format t "~%~%~d check~:p failed; ~,0f seconds~%" *failed*
            (/ (- (get-internal-real-time) start) internal-time-units-per-second)))
  *failed*)
