;;;; bayesian-analysis-with-python-2nd-examples.lisp
;;;; The models of "Bayesian Analysis with Python", second edition (Osvaldo Martin, Packt, 2018:
;;;; PyMC3 and ArviZ) written with #:vipassana, to show how a problem that the book states in PyMC3
;;;; is stated and solved here.
;;;;
;;;;   (load "vipassana.lisp")                         ; or (asdf:load-system :vipassana)
;;;;   (load "examples/bayesian-analysis-with-python-2nd-examples.lisp")
;;;;   (vipassana-bap2:run-all)                        ; everything
;;;;   (vipassana-bap2:ch03-multiple-regression)       ; or one example at a time
;;;;
;;;; Every example is a function that prints a summary and some CHECKs against an exact or
;;;; independent result (a conjugate posterior, least squares, maximum likelihood, a grid) and
;;;; returns its samples.  RUN-ALL counts the failed checks.
;;;;
;;;; HOW THIS FILE RELATES TO THE BOOK
;;;;   - The chapters are the 2nd edition's: 1 Thinking Probabilistically; 2 Programming
;;;;     Probabilistically (coin, Gaussian, groups, hierarchical models); 3 Modeling with Linear
;;;;     Regression; 4 Generalizing Linear Models; 5 Model Comparison; 6 Mixture Models; 7 Gaussian
;;;;     Processes; 8 Inference Engines; 9 is a list of resources.  I read the book's table of
;;;;     contents and chapter summaries before writing this, not its text or its notebooks.
;;;;   - So the models follow the structure and priors that the chapters describe; they are not
;;;;     line-by-line translations and the numbers will not match the book's digit for digit.  The
;;;;     book's data are files (the chemical shifts, the tips, iris, the babies' lengths, the fish
;;;;     counts, ...).  I do not have them, so the examples use synthetic data of the same kind, said
;;;;     so in each example, unless a real file is found (see below).  Anscombe's second and third
;;;;     data sets are the real ones.  Iris-like data have the n, mean and sd of each species.
;;;;   - The real chemical shifts can be used: put chemical_shifts.csv (one number per line) in a
;;;;     directory bap-data/ next to this file (or set *DATA-DIRECTORY*).
;;;;   - The 3rd edition's topics (Bambi, BART) are not in this edition; the same for the 3rd edition
;;;;     is bayesian-analysis-with-python-examples.lisp.
;;;;   - Not included: the Dirichlet process mixture of chapter 6.  A stick-breaking mixture with a
;;;;     NUTS sampler did not finish in 200 s here, so I left it out instead of shipping a slow or flaky example.
;;;;   - Real data: Anscombe's second and third sets and the eight schools (Rubin 1981); everything else is synthetic.
;;;;   - PyMC3's pm.sample uses NUTS; so does :NUTS here.  ArviZ's az.summary, az.hpd, az.waic, az.loo
;;;;     and az.compare are SUMMARIZE-SAMPLES, HPD-INTERVAL, WAIC, LOO and ELPD-DIFFERENCE.
;;;;
;;;; PyMC3 to Vipassana, in one table
;;;;     with pm.Model():                     (defquery name (data) ...)
;;;;     x = pm.Normal("x", 0, 1)             (let ((x (sample (normal 0 1)))) ...)
;;;;     pm.Normal("y", mu, s, observed=d)    (observe (normal mu s) d)       one number
;;;;     pm.Normal("y", mu, s, observed=ys)   (observe (iid (normal mu s) n) ys)   n numbers, one mu
;;;;     pm.Normal("y", mu_vec, s, observed=ys)  (observe (normal mu-vec s) ys)    mu_vec a vector
;;;;     pm.Deterministic("z", expr)          return it from the query
;;;;     pm.math.sigmoid, pm.math.exp         $sigmoid, $exp, and $+ $- $* $/ for arithmetic
;;;;     pm.math.dot(X, beta)                 ($matvec X beta)
;;;;     pm.Potential("name", logp)           %POTENTIAL (defined below)
;;;;     pm.sample(1000, tune=1000)           (doquery :nuts #'name (list data) :samples 1000 :burn-in 1000)
;;;;     pm.sample(chains=4)                  (doquery-chains :nuts #'name (list data) :chains 4 ...)
;;;;     az.summary(trace)                    (summarize-samples samples :names '("a" "b"))
;;;;     az.hpd(x, credible_interval=0.94)    (hpd-interval list-of-numbers 0.94d0)
;;;;     pm.sample_posterior_predictive       (draw (normal mu sigma)) for each posterior sample
;;;;     pm.waic, pm.loo, pm.compare          waic, loo, elpd-difference, with :pointwise t
;;;;     pm.Metropolis, pm.HamiltonianMC, pm.NUTS, pm.SMC, pm.ADVI
;;;;                                          :lmh (Metropolis), :hmc, :nuts, :tsmc (SMC), :advi
;;;;     pm.Mixture                           (mixture weights components), pm.Dirichlet: dirichlet
;;;;     pm.gp.Marginal                       (gp xs :lengthscale l :variance v :noise s)

(defpackage #:vipassana-bap2
  (:use #:common-lisp
        #:vipassana)
  (:export #:run-all
           #:*data-directory*
           #:ch01-priors-and-data
           #:ch01-loss-functions
           #:ch02-coin-flip
           #:ch02-gaussian-and-robust
           #:ch02-tips
           #:ch02-hierarchical-beta-binomial
           #:ch03-simple-linear-regression
           #:ch03-robust-regression
           #:ch03-hierarchical-regression
           #:ch03-polynomial-regression
           #:ch03-multiple-regression
           #:ch03-interactions
           #:ch03-variable-variance
           #:ch04-logistic-regression
           #:ch04-multiple-logistic
           #:ch04-softmax
           #:ch04-poisson-and-zip
           #:ch04-robust-logistic
           #:ch05-polynomial-comparison
           #:ch05-bayes-factor
           #:ch05-regularizing-priors
           #:ch06-finite-mixture
           #:ch06-zero-inflated-and-hurdle
           #:ch06-beta-binomial
           #:ch06-negative-binomial
           #:ch06-scale-mixture
           #:ch07-gp-prior
           #:ch07-gp-regression
           #:ch08-inference-engines
           #:ch08-diagnostics))

(in-package #:vipassana-bap2)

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


;;; More helpers: least squares for several predictors, used to check the Bayesian fits.

(defun %gauss-solve (a b)
  "Solve A x = B (A a list of row lists) by elimination with partial pivoting; X as a list."
  (let* ((n (length b)) (m (make-array (list n (1+ n)) :element-type 'double-float)))
    (dotimes (i n)
      (dotimes (j n) (setf (aref m i j) (float (elt (elt a i) j) 1d0)))
      (setf (aref m i n) (float (elt b i) 1d0)))
    (dotimes (c n)
      (let ((p c))
        (loop :for r :from (1+ c) :below n :when (> (abs (aref m r c)) (abs (aref m p c))) :do (setf p r))
        (dotimes (j (1+ n)) (rotatef (aref m c j) (aref m p j)))
        (loop :for r :from (1+ c) :below n
              :do (let ((f (/ (aref m r c) (aref m c c))))
                   (loop :for j :from c :to n :do (decf (aref m r j) (* f (aref m c j))))))))
    (let ((x (make-array n :element-type 'double-float)))
      (loop :for i :from (1- n) :downto 0
            :do (setf (aref x i) (/ (- (aref m i n) (loop :for j :from (1+ i) :below n :sum (* (aref m i j) (aref x j))))
                                   (aref m i i))))
      (coerce x 'list))))

(defun %ols-multi (columns y)
  "Least-squares coefficients (intercept first) of the list Y on COLUMNS, a list of lists."
  (let* ((cols (cons (make-list (length y) :initial-element 1d0) columns))
         (xtx (loop :for a :in cols :collect (loop :for b :in cols :collect (loop :for u :in a :for v :in b :sum (* u v)))))
         (xty (loop :for a :in cols :collect (loop :for u :in a :for v :in y :sum (* u v)))))
    (%gauss-solve xtx xty)))

(defun %matrix-of (columns)
  "The n x k matrix whose columns are the lists COLUMNS, for $MATVEC."
  ($matrix (apply #'mapcar #'list (mapcar (lambda (c) (mapcar (lambda (v) (float v 1d0)) c)) columns))))

(defun %correlation (xs ys)
  (let* ((mx (%mean xs)) (my (%mean ys))
         (sxy (loop :for x :in xs :for y :in ys :sum (* (- x mx) (- y my))))
         (sxx (loop :for x :in xs :sum (expt (- x mx) 2))) (syy (loop :for y :in ys :sum (expt (- y my) 2))))
    (/ sxy (sqrt (* sxx syy)))))

(defun %standardise-list (xs)
  (let ((m (%mean xs)) (s (%sd xs))) (mapcar (lambda (x) (/ (- x m) s)) xs)))

(defun %draw-normals (n) (loop :repeat n :collect (%randn)))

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


;;; 1.2 Point estimates and loss functions.  A posterior is a whole distribution; a single number
;;; summarising it is the answer to "which value minimises the expected loss?".  Quadratic loss gives
;;; the mean, absolute loss the median, and 0-1 loss (right or wrong, to within a small tolerance) the mode.

(defun ch01-loss-functions ()
  "A skewed posterior (2 heads in 11 flips, uniform prior: Beta(3, 10)) and three loss functions."
  (%seed 21)
  (%banner "Chapter 1: loss functions and point estimates (2 heads in 11 flips)")
  (let* ((s (doquery :nuts #'coin-binomial (list 11 2 1d0 1d0) :samples 20000 :burn-in 1000))
         (grid (loop :for c :from 0.005d0 :below 0.6d0 :by 0.005d0 :collect c))
         (n (float (length s) 1d0))
         (quad (mapcar (lambda (c) (/ (reduce #'+ s :key (lambda (th) (expt (- th c) 2))) n)) grid))
         (abs-loss (mapcar (lambda (c) (/ (reduce #'+ s :key (lambda (th) (abs (- th c)))) n)) grid))
         (zero-one (mapcar (lambda (c) (/ (count-if (lambda (th) (> (abs (- th c)) 0.02d0)) s) n)) grid))
         (argmin (lambda (losses) (nth (position (reduce #'min losses) losses) grid)))
         (best-q (funcall argmin quad)) (best-a (funcall argmin abs-loss)) (best-0 (funcall argmin zero-one))
         (mean (/ 3d0 13d0)) (mode (/ 2d0 11d0)) (median (quantile s 0.5d0)))
    (format t "  loss function    minimiser   what it is        value~%")
    (format t "  quadratic        ~9,3f   posterior mean    ~,3f~%" best-q mean)
    (format t "  absolute         ~9,3f   posterior median  ~,3f~%" best-a median)
    (format t "  0-1 (tol. 0.02)  ~9,3f   posterior mode    ~,3f~%" best-0 mode)
    (multiple-value-bind (lo hi) (hpd-interval s 0.94d0)
      (format t "~%  94% HPD [~,3f, ~,3f] (width ~,3f);  94% equal-tailed interval [~,3f, ~,3f] (width ~,3f)~%"
              lo hi (- hi lo) (quantile s 0.03d0) (quantile s 0.97d0) (- (quantile s 0.97d0) (quantile s 0.03d0)))
      (%check "the HPD interval is narrower than the equal-tailed interval for a skewed posterior"
              (< (- hi lo) (- (quantile s 0.97d0) (quantile s 0.03d0)))))
    (%check "quadratic loss is minimised at the mean" (%near best-q mean 0.01d0))
    (%check "absolute loss is minimised at the median" (%near best-a median 0.01d0))
    (%check "0-1 loss is minimised near the mode" (%near best-0 mode 0.04d0))
    s))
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
;;; 2.4 Hierarchical models.  Water quality in several groups (the book's example):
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

(defun ch02-hierarchical-beta-binomial ()
  "Five groups of different sizes: unpooled, completely pooled and partially pooled estimates."
  (%seed 5)
  (%banner "Chapter 2: hierarchical Beta-Binomial (synthetic groups)")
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
;;; Chapter 3: Modeling with linear regression.

;;; 3.1 Simple linear regression, y = alpha + beta x + noise, with the book's synthetic data:
;;; alpha = 2.5, beta = 0.9, noise sd 0.5, x ~ Normal(10, 1).  The book also shows that centring
;;; x removes the strong correlation between alpha and beta (and makes sampling easier).

(defquery simple-line (xs ys)
  (let* ((alpha (sample (normal 0 10)))
         (beta (sample (normal 0 1)))
         (sigma (sample (half-normal 5))))
    (observe (normal ($+ alpha ($* beta xs)) sigma) ys)
    (list alpha beta sigma)))

(defun %ols (xs ys)
  "(values intercept slope) of the least-squares line, for lists."
  (let* ((mx (%mean xs)) (my (%mean ys))
         (b (/ (loop :for x :in xs :for y :in ys :sum (* (- x mx) (- y my))) (loop :for x :in xs :sum (expt (- x mx) 2)))))
    (values (- my (* b mx)) b)))

(defun ch03-simple-linear-regression ()
  "Simple linear regression, with and without centring the predictor."
  (%seed 6)
  (%banner "Chapter 3: simple linear regression (alpha = 2.5, beta = 0.9, sigma = 0.5; x ~ Normal(10, 1))")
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
        ;; the slope of standardised y on standardised x is the Pearson correlation coefficient
        (let* ((fit (%nuts #'simple-line (list (%dvec (%standardise-list x)) (%dvec (%standardise-list y)))))
               (r (%correlation x y)))
          (format t "  standardised x and y: slope ~,3f (94% HDI ~a), Pearson r ~,3f~%" (%mean (%col fit 1)) (%hdi-string (%col fit 1)) r)
          (%check "the slope between standardised variables is the Pearson correlation coefficient"
                  (%near (%mean (%col fit 1)) r 0.02d0)))
        (list :raw raw-s :centred cen-s)))))

;;; 3.2 Robust regression: Anscombe's third data set, a straight line with one outlier.  The line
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

(defun ch03-robust-regression ()
  "Normal against Student's t errors on Anscombe's third data set."
  (%seed 7)
  (%banner "Chapter 3: robust linear regression, Anscombe's third data set")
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


;;; 3.3 Hierarchical linear regression.  Eight groups, each with its own line, the intercepts and
;;; slopes coming from common distributions.  The book's point: the last group has a single point, and
;;; partial pooling lets it borrow its slope from the others.
;;;     alpha_j = mu_a + sd_a z_j, beta_j = mu_b + sd_b w_j (z, w standard normal)
;;;     y ~ Normal(alpha_j + beta_j x, eps)

(defquery hierarchical-lines (xs ys gidx ng)
  (let* ((mu-a (sample (normal 0 10))) (mu-b (sample (normal 0 5)))
         (sd-a (sample (half-normal 5))) (sd-b (sample (half-normal 2)))
         (eps (sample (half-normal 5)))
         (za (sample (iid (normal 0 1) ng))) (zb (sample (iid (normal 0 1) ng)))
         (alpha ($+ mu-a ($* sd-a za))) (beta ($+ mu-b ($* sd-b zb))))
    (observe (normal ($+ ($gather alpha gidx) ($* ($gather beta gidx) xs)) eps) ys)
    (list* mu-a mu-b sd-a sd-b eps (loop :for j :below ng :collect ($aref beta j)))))

(defun ch03-hierarchical-regression ()
  "Seven groups of 15 points and an eighth with one point; lines with slopes ~ Normal(1.5, 0.3)."
  (%seed 22)
  (%banner "Chapter 3: hierarchical linear regression (synthetic: 7 groups of 15 points and one of a single point)")
  (let* ((ng 8) (xs '()) (ys '()) (gs '()) (true-slopes '()))
    (dotimes (j ng)
      (let ((a (+ 5d0 (* 2d0 (%randn)))) (b (+ 1.5d0 (* 0.3d0 (%randn)))))
        (push b true-slopes)
        (dotimes (i (if (= j 7) 1 15))
          (let ((x (%randn)))
            (push x xs) (push (+ a (* b x) (* 0.5d0 (%randn))) ys) (push j gs)))))
    (setf xs (nreverse xs) ys (nreverse ys) gs (nreverse gs) true-slopes (nreverse true-slopes))
    (let* ((s (%nuts #'hierarchical-lines (list (%dvec xs) (%dvec ys) (coerce gs '(simple-array fixnum (*))) ng)))
           (mu-b (%col s 1)) (sd-b (%col s 3)) (b8 (%col s 12)))
      (format t "  group slopes: mu_b ~,3f (94% HDI ~a), sd_b ~,3f; eps ~,3f   (truth 1.5, 0.3, 0.5)~%"
              (%mean mu-b) (%hdi-string mu-b) (%mean sd-b) (%mean (%col s 4)))
      (format t "~%  group  points   true slope   least squares   posterior slope (sd)~%")
      (dotimes (j ng)
        (let* ((gx (loop :for x :in xs :for g :in gs :when (= g j) :collect x)) (gy (loop :for y :in ys :for g :in gs :when (= g j) :collect y))
               (b (%col s (+ 5 j))))
          (format t "  ~5d ~7d ~11,3f ~15a ~14,3f (~,3f)~%" (1+ j) (length gx) (nth j true-slopes)
                  (if (> (length gx) 2) (format nil "~,3f" (second (%ols-multi (list gx) gy))) "undefined")
                  (%mean b) (%sd b))))
      (%check "the population slope is recovered (within 3 posterior sd)" (%near (%mean mu-b) 1.5d0 (* 3 (%sd mu-b))))
      (%check "the group with one point gets a slope close to the population slope (within half of sd_b)"
              (< (abs (- (%mean b8) (%mean mu-b))) (* 0.5d0 (%mean sd-b))))
      (%check "each well-measured group's slope is close to its least-squares slope"
              (loop :for j :below 7
                    :always (let ((gx (loop :for x :in xs :for g :in gs :when (= g j) :collect x)) (gy (loop :for y :in ys :for g :in gs :when (= g j) :collect y)))
                             (%near (%mean (%col s (+ 5 j))) (second (%ols-multi (list gx) gy)) 0.15d0))))
      s)))

;;; 3.4 Polynomial regression.  Anscombe's second data set (real): the relation is a smooth curve and a
;;; straight line has the same least-squares fit as for the other three sets; a parabola fits almost exactly.
;;;     mu = b0 + b1 z + b2 z^2 (z the standardised x), b ~ Normal(0, 10), sigma ~ HalfNormal(2)

(defquery polynomial (design ys prior-sd)
  "y ~ Normal(design beta, sigma); beta_k ~ Normal(0, PRIOR-SD); sigma ~ HalfNormal(2)."
  (let* ((k (array-dimension design 1))
         (beta (sample (iid (normal 0 prior-sd) k)))
         (sigma (sample (half-normal 2))))
    (observe (normal ($matvec design beta) sigma) ys)
    (append (loop :for j :below k :collect ($aref beta j)) (list sigma))))

(defun %poly-design (zs order)
  (%matrix-of (loop :for k :to order :collect (mapcar (lambda (z) (expt z k)) zs))))

(defun ch03-polynomial-regression ()
  "A straight line and a parabola for Anscombe's second data set."
  (%seed 23)
  (%banner "Chapter 3: polynomial regression, Anscombe's second data set")
  (let* ((x '(10d0 8d0 13d0 9d0 11d0 14d0 6d0 4d0 12d0 7d0 5d0))
         (y '(9.14d0 8.14d0 8.74d0 8.77d0 9.26d0 8.10d0 6.13d0 3.10d0 9.13d0 7.26d0 4.74d0))
         (z (%standardise-list x))
         (lin (%nuts #'polynomial (list (%poly-design z 1) (%dvec y) 10d0)))
         (quad (%nuts #'polynomial (list (%poly-design z 2) (%dvec y) 10d0)))
         (ols1 (%ols-multi (list z) y)) (ols2 (%ols-multi (list z (mapcar (lambda (v) (* v v)) z)) y)))
    (format t "  straight line:  least squares ~{~,3f~^, ~};  posterior means ~{~,3f~^, ~};  sigma ~,3f~%"
            ols1 (list (%mean (%col lin 0)) (%mean (%col lin 1))) (%mean (%col lin 2)))
    (format t "  parabola:       least squares ~{~,3f~^, ~};  posterior means ~{~,3f~^, ~};  sigma ~,4f~%"
            ols2 (list (%mean (%col quad 0)) (%mean (%col quad 1)) (%mean (%col quad 2))) (%mean (%col quad 3)))
    (%check "the line's posterior means match least squares"
            (and (%near (%mean (%col lin 0)) (first ols1) 0.1d0) (%near (%mean (%col lin 1)) (second ols1) 0.1d0)))
    (%check "the parabola's posterior means match least squares"
            (loop :for j :below 3 :always (%near (%mean (%col quad j)) (nth j ols2) 0.05d0)))
    (%check "the parabola leaves a residual scale of at most 5% of the line's"
            (< (%mean (%col quad 3)) (* 0.05d0 (%mean (%col lin 2)))))
    (list :line lin :parabola quad)))

;;; 3.5 Multiple linear regression: redundant variables and masking.  Two predictors that carry
;;; (nearly) the same information cannot be separated, and two correlated predictors that act in opposite
;;; directions hide each other in the one-variable regressions.

(defquery multi-linear (xmat ys)
  "y ~ Normal(alpha + X beta, sigma); alpha ~ Normal(0, 10), beta_j ~ Normal(0, 5), sigma ~ HalfNormal(5).
Returns (alpha beta_1 ... beta_k sigma)."
  (let* ((k (array-dimension xmat 1))
         (alpha (sample (normal 0 10))) (beta (sample (iid (normal 0 5) k))) (sigma (sample (half-normal 5))))
    (observe (normal ($+ alpha ($matvec xmat beta)) sigma) ys)
    (append (list alpha) (loop :for j :below k :collect ($aref beta j)) (list sigma))))

(defun ch03-multiple-regression ()
  "Scenario A: x2 is x1 plus a little noise and y depends on x1 alone.  Scenario B (masking): x2 correlated
with x1, y = x1 - 0.8 x2 + noise, so that y has no marginal relation with x2."
  (%seed 24)
  (%banner "Chapter 3: multiple linear regression, redundant and masking variables (synthetic)")
  (let* ((n 150)
         ;; A: redundant
         (x1 (%draw-normals n)) (x2 (mapcar (lambda (a) (+ a (* 0.05d0 (%randn)))) x1))
         (ya (mapcar (lambda (a) (+ (* 1d0 a) (* 0.5d0 (%randn)))) x1))
         (sa (%nuts #'multi-linear (list (%matrix-of (list x1 x2)) (%dvec ya))))
         (alone (%nuts #'multi-linear (list (%matrix-of (list x1)) (%dvec ya))))
         (b1 (%col sa 1)) (b2 (%col sa 2)) (bsum (mapcar #'+ b1 b2)))
    (format t "  A: y = x1 + noise; x2 = x1 + 0.05 noise (correlation ~,4f)~%" (%correlation x1 x2))
    (format t "     x1 alone:        beta1 ~,3f (sd ~,3f)~%" (%mean (%col alone 1)) (%sd (%col alone 1)))
    (format t "     x1 and x2:       beta1 ~,2f (sd ~,2f), beta2 ~,2f (sd ~,2f), correlation of the two ~,4f; beta1 + beta2 ~,3f (sd ~,3f)~%"
            (%mean b1) (%sd b1) (%mean b2) (%sd b2) (%correlation b1 b2) (%mean bsum) (%sd bsum))
    (%check "the two redundant coefficients are almost perfectly negatively correlated" (< (%correlation b1 b2) -0.95d0))
    (%check "their sum is determined far better than either (sd of the sum is 1/5 of the sd of beta1)" (< (%sd bsum) (* 0.2d0 (%sd b1))))
    (%check "the sum is near the true effect 1 (within 3 sd)" (%near (%mean bsum) 1d0 (* 3 (%sd bsum))))
    ;; B: masking
    (let* ((x1 (%draw-normals 200)) (x2 (mapcar (lambda (a) (+ (* 0.8d0 a) (* 0.6d0 (%randn)))) x1))
           (yb (mapcar (lambda (a b) (+ a (* -0.8d0 b) (* 0.3d0 (%randn)))) x1 x2))
           (sb (%nuts #'multi-linear (list (%matrix-of (list x1 x2)) (%dvec yb))))
           (marg2 (second (%ols-multi (list x2) yb))) (marg1 (second (%ols-multi (list x1) yb))))
      (format t "~%  B: y = x1 - 0.8 x2 + noise, x2 = 0.8 x1 + 0.6 noise (correlation ~,3f)~%" (%correlation x1 x2))
      (format t "     one-variable least squares: y on x1 ~,3f, y on x2 ~,3f~%" marg1 marg2)
      (format t "     both variables:  beta1 ~,3f (sd ~,3f), beta2 ~,3f (sd ~,3f)   (truth 1, -0.8)~%"
              (%mean (%col sb 1)) (%sd (%col sb 1)) (%mean (%col sb 2)) (%sd (%col sb 2)))
      (%check "x2 looks irrelevant alone and has a large coefficient with x1 in the model"
              (and (< (abs marg2) 0.3d0) (> (abs (%mean (%col sb 2))) 0.6d0)))
      (%check "the joint coefficients are recovered (within 3 posterior sd)"
              (and (%near (%mean (%col sb 1)) 1d0 (* 3 (%sd (%col sb 1)))) (%near (%mean (%col sb 2)) -0.8d0 (* 3 (%sd (%col sb 2)))))))
    (list :redundant sa)))

;;; 3.6 Interactions: the effect of x1 depends on x2.  The model adds the product x1 x2 as a predictor.

(defun ch03-interactions ()
  "y = 1 + 0.5 x1 + 1 x2 + 0.8 x1 x2 + noise (0.5): fitted with and without the interaction term."
  (%seed 25)
  (%banner "Chapter 3: interactions (synthetic: y = 1 + 0.5 x1 + x2 + 0.8 x1 x2 + noise)")
  (let* ((n 200) (x1 (%draw-normals n)) (x2 (%draw-normals n))
         (y (mapcar (lambda (a b) (+ 1d0 (* 0.5d0 a) b (* 0.8d0 a b) (* 0.5d0 (%randn)))) x1 x2))
         (prod (mapcar #'* x1 x2)) (fits '()))
    (dolist (cols (list (list x1 x2) (list x1 x2 prod)))
      (multiple-value-bind (s st) (doquery :nuts #'multi-linear (list (%matrix-of cols) (%dvec y))
                                           :samples 2000 :burn-in 1000 :pointwise t)
        (push (cons (length cols) (cons s st)) fits)))
    (let* ((with (cdr (assoc 3 fits))) (without (cdr (assoc 2 fits)))
           (b3 (%col (car with) 3)) (lw (loo (cdr with))) (lo (loo (cdr without))))
      (format t "  interaction coefficient: ~,3f (sd ~,3f, 94% HDI ~a), truth 0.8~%" (%mean b3) (%sd b3) (%hdi-string b3))
      (format t "  LOO: with the interaction ~,2f, without ~,2f~%" (getf lw :elpd-loo) (getf lo :elpd-loo))
      (multiple-value-bind (d se) (elpd-difference lw lo)
        (format t "  difference ~,2f (se ~,2f)~%" d se)
        (%check "the interaction coefficient is recovered (within 3 posterior sd)" (%near (%mean b3) 0.8d0 (* 3 (%sd b3))))
        (%check "the model with the interaction is better by many standard errors" (> d (* 3 se))))
      (car with))))

;;; 3.7 Variable variance.  The spread of the data changes with x: sigma = g0 + d1 x, modelled with the
;;; book's example of babies' length against age in months, mean a + b sqrt(month).

(defquery heteroscedastic (months ys)
  "y ~ Normal(a + b sqrt(month), g0 + d1 month); a ~ Normal(0, 100), b ~ Normal(0, 20), g0, d1 ~ HalfNormal."
  (let* ((a (sample (normal 0 100))) (b (sample (normal 0 20)))
         (g0 (sample (half-normal 5))) (d1 (sample (half-normal 2))))
    (observe (normal ($+ a ($* b ($sqrt months))) ($+ g0 ($* d1 months))) ys)
    (list a b g0 d1)))

(defquery homoscedastic (months ys)
  (let* ((a (sample (normal 0 100))) (b (sample (normal 0 20))) (s (sample (half-normal 5))))
    (observe (normal ($+ a ($* b ($sqrt months))) s) ys)
    (list a b s)))

(defun ch03-variable-variance ()
  "Synthetic babies: 300 ages from 0 to 24 months; length = 50 + 7.5 sqrt(month) + noise with sd 1.2 + 0.1 month."
  (%seed 26)
  (%banner "Chapter 3: variable variance (synthetic babies: length = 50 + 7.5 sqrt(month), sd 1.2 + 0.1 month)")
  (let* ((n 300) (months (loop :repeat n :collect (random 24d0)))
         (ys (mapcar (lambda (m) (+ 50d0 (* 7.5d0 (sqrt m)) (* (+ 1.2d0 (* 0.1d0 m)) (%randn)))) months)))
    (multiple-value-bind (sh sth) (doquery :nuts #'heteroscedastic (list (%dvec months) (%dvec ys)) :samples 2000 :burn-in 1000 :pointwise t)
      (multiple-value-bind (so sto) (doquery :nuts #'homoscedastic (list (%dvec months) (%dvec ys)) :samples 2000 :burn-in 1000 :pointwise t)
        (format t "~%  variable variance:~%")
        (summarize-samples sh :names '("a" "b" "g0" "d1"))
        (format t "  constant variance: sigma ~,3f~%" (%mean (%col so 2)))
        (let ((d1 (%col sh 3)) (lh (loo sth)) (lo (loo sto)))
          (multiple-value-bind (d se) (elpd-difference lh lo)
            (format t "  LOO: variable variance ~,2f, constant variance ~,2f; difference ~,2f (se ~,2f)~%"
                    (getf lh :elpd-loo) (getf lo :elpd-loo) d se)
            (%check "the slope of the standard deviation is recovered (0.1, within 3 posterior sd)" (%near (%mean d1) 0.1d0 (* 3 (%sd d1))))
            (%check "its 94% HDI excludes 0" (> (hpd-interval d1 0.94d0) 0d0))
            (%check "the variable-variance model is better by many standard errors" (> d (* 3 se)))))
        (list sh so)))))

;;; ------------------------------------------------------------------
;;; Chapter 4: Generalizing linear models.

;;; 4.1 Logistic regression: classify two kinds of iris (setosa 0, versicolor 1) from the sepal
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


(defun %logistic-ml (columns y)
  "Maximum-likelihood coefficients (intercept first) of a logistic regression, by Newton's method."
  (let* ((k (1+ (length columns))) (b (make-list k :initial-element 0d0))
         (rows (apply #'mapcar (lambda (&rest xs) (cons 1d0 xs)) columns)))
    (dotimes (it 30 b)
      (let ((grad (make-list k :initial-element 0d0))
            (hess (loop :repeat k :collect (make-list k :initial-element 0d0))))
        (loop :for r :in rows :for yi :in y
              :do (let* ((p (/ 1d0 (+ 1d0 (exp (- (loop :for bj :in b :for x :in r :sum (* bj x)))))))
                        (w (* p (- 1d0 p))))
                   (loop :for x :in r :for g :on grad :do (incf (car g) (* x (- yi p))))
                   (loop :for hrow :in hess :for xi :in r
                         :do (loop :for h :on hrow :for xj :in r :do (incf (car h) (* w xi xj))))))
        (setf b (mapcar #'+ b (%gauss-solve hess grad)))))))

(defun %iris-like (species)
  "n = 50 values of (sepal-length sepal-width), with the iris species' means and standard deviations
and a within-species correlation of 0.5; SPECIES is :setosa, :versicolor or :virginica."
  (destructuring-bind (m1 s1 m2 s2)
      (ecase species
        (:setosa '(5.006d0 0.352d0 3.428d0 0.379d0))
        (:versicolor '(5.936d0 0.516d0 2.770d0 0.314d0))
        (:virginica '(6.588d0 0.636d0 2.974d0 0.322d0)))
    (let* ((z1 (%standardised 50 0d0 1d0)) (z2 (%standardised 50 0d0 1d0)))
      (loop :for a :in z1 :for b :in z2
            :collect (list (+ m1 (* s1 a)) (+ m2 (* s2 (+ (* 0.5d0 a) (* (sqrt 0.75d0) b)))))))))

;;; 4.2 Multiple logistic regression: versicolor (0) against virginica (1) from sepal length and width.
;;;     alpha, beta_1, beta_2 ~ Normal(0, 5), y ~ Bernoulli(sigmoid(alpha + beta_1 x_1 + beta_2 x_2))
;;; The decision boundary is the line where the probability is one half.

(defquery logistic-two-predictors (x1 x2 ys)
  (let* ((a (sample (normal 0 5))) (b1 (sample (normal 0 5))) (b2 (sample (normal 0 5))))
    (observe (flip ($sigmoid ($+ a ($* b1 x1) ($* b2 x2)))) ys)
    (list a b1 b2)))

(defun ch04-multiple-logistic ()
  (%seed 31)
  (%banner "Chapter 4: multiple logistic regression (iris-like data: versicolor against virginica)")
  (let* ((pts (append (%iris-like :versicolor) (%iris-like :virginica)))
         (y (append (make-list 50 :initial-element 0d0) (make-list 50 :initial-element 1d0)))
         (l (mapcar #'first pts)) (w (mapcar #'second pts))
         (zl (%standardise-list l)) (zw (%standardise-list w))
         (s (%nuts #'logistic-two-predictors (list (%dvec zl) (%dvec zw) (%dvec y))))
         (ml (%logistic-ml (list zl zw) y))
         (b1 (%col s 1)) (b2 (%col s 2))
         (acc (lambda (a c1 c2) (/ (loop :for u :in zl :for v :in zw :for yi :in y
                                         :count (eq (> (+ a (* c1 u) (* c2 v)) 0) (> yi 0.5d0)))
                                   100d0))))
    (summarize-samples s :names '("alpha" "beta_length" "beta_width"))
    (format t "~%  maximum likelihood: ~{~,3f~^, ~}~%" ml)
    (format t "  correlation of the two slopes in the posterior: ~,3f~%" (%correlation b1 b2))
    (format t "  classification accuracy at probability 1/2: posterior means ~,2f, maximum likelihood ~,2f~%"
            (funcall acc (%mean (%col s 0)) (%mean b1) (%mean b2)) (funcall acc (first ml) (second ml) (third ml)))
    (%check "the posterior means are within 2 posterior sd of maximum likelihood"
            (loop :for j :below 3 :always (%near (%mean (%col s j)) (nth j ml) (* 2 (%sd (%col s j))))))
    (%check "sepal length helps: the 94% HDI of its slope excludes 0" (> (hpd-interval b1 0.94d0) 0d0))
    (format t "  sepal width adds little once length is in the model: the 94% HDI of its slope is ~a~%" (%hdi-string b2))
    s))

;;; 4.3 Softmax regression: three classes.  P(class k) = exp(eta_k) / sum_j exp(eta_j), eta_0 = 0 for
;;; the reference class (setosa).  The likelihood is written with %POTENTIAL.  Setosa is separable from
;;; the other two species, so without a prior the coefficients would run off to infinity: the priors
;;; Normal(0, 5) keep them finite.

(defquery softmax-iris (x1 x2 masks)
  "MASKS is a list of 0/1 vectors, one per class, marking the members.  Returns (b0_1 b1_1 b2_1 b0_2 ...)."
  (let* ((k (length masks)) (n (length x1)) (zero (make-array n :element-type 'double-float :initial-element 0d0))
         (coefs (loop :repeat (* 3 (1- k)) :collect (sample (normal 0d0 5d0))))
         (lins (cons zero (loop :for c :on coefs :by #'cdddr
                                :collect ($+ (first c) ($* (second c) x1) ($* (third c) x2)))))
         (chosen (reduce #'$+ (mapcar (lambda (m l) ($dot m l)) masks lins)))
         (logz ($sum ($log (reduce #'$+ (mapcar #'$exp lins))))))
    (%potential ($- chosen logz))
    coefs))

(defun ch04-softmax ()
  (%seed 32)
  (%banner "Chapter 4: softmax regression, three iris-like species")
  (let* ((species '(:setosa :versicolor :virginica))
         (pts (loop :for sp :in species :append (%iris-like sp)))
         (cls (loop :for k :below 3 :append (make-list 50 :initial-element k)))
         (z1 (%standardise-list (mapcar #'first pts))) (z2 (%standardise-list (mapcar #'second pts)))
         (masks (loop :for k :below 3 :collect (%dvec (mapcar (lambda (c) (if (= c k) 1d0 0d0)) cls))))
         (s (doquery :nuts #'softmax-iris (list (%dvec z1) (%dvec z2) masks) :samples 1500 :burn-in 1000 :gradient :vector-reverse-mode))
         (post (loop :for j :below 6 :collect (%mean (%col s j))))
         (probs (loop :for u :in z1 :for v :in z2
                      :collect (let* ((lin (cons 0d0 (loop :for c :on post :by #'cdddr
                                                          :collect (+ (first c) (* (second c) u) (* (third c) v)))))
                                     (e (mapcar #'exp lin)) (tot (reduce #'+ e)))
                                (mapcar (lambda (x) (/ x tot)) e))))
         (hits (loop :for pr :in probs :for c :in cls :count (= (position (reduce #'max pr) pr) c))))
    (summarize-samples s :names '("b0 versicolor" "b1 versicolor" "b2 versicolor" "b0 virginica" "b1 virginica" "b2 virginica"))
    (format t "~%  confusion (rows: true species, columns: predicted)~%")
    (dotimes (k 3)
      (format t "    ~11a ~{~4d~}~%" (nth k species)
              (loop :for j :below 3 :collect (loop :for pr :in probs :for c :in cls :count (and (= c k) (= (position (reduce #'max pr) pr) j))))))
    (format t "  ~d of 150 correct~%" hits)
    (%check "the fitted class probabilities add up to the class shares of the data (1/3 each)"
            (loop :for k :below 3 :always (%near (/ (reduce #'+ probs :key (lambda (pr) (nth k pr))) 150d0) (/ 1d0 3d0) 0.02d0)))
    (%check "more than 80% of the flowers are classified correctly (two sepal measurements cannot separate versicolor from virginica well)" (> hits 120))
    s))

;;; 4.4 Poisson regression and the zero-inflated Poisson.  Counts of fish caught depend on the party size;
;;; many parties catch nothing because they did not fish at all.  The Poisson model cannot give that many
;;; zeros.  ZIP: P(y = 0) = psi + (1 - psi) exp(-lam), P(y = k) = (1 - psi) Poisson(k; lam) for k > 0.

(defquery zip-regression (xs zeros pos ys log-fact)
  "log lam = a + b x; ZEROS and POS are 0/1 vectors marking y = 0 and y > 0; LOG-FACT is the sum of
log y!.  Returns (psi a b)."
  (let* ((psi (sample (beta 1 1))) (a (sample (normal 0 2))) (b (sample (normal 0 1)))
         (eta ($+ a ($* b xs))) (lam ($exp eta)))
    (%potential ($- ($+ ($sum ($* zeros ($log ($+ psi ($* ($- 1 psi) ($exp ($- lam)))))))
                        ($sum ($* pos ($+ ($* ys eta) ($- lam) ($log ($- 1 psi))))))
                    log-fact))
    (list psi a b)))

(defun ch04-poisson-and-zip ()
  "250 parties of 1 to 4 people; log(lambda) = 0.7 + 0.35 (size - 2.5); 35% never fished."
  (%seed 33)
  (%banner "Chapter 4: Poisson and zero-inflated Poisson regression (synthetic fish counts: psi 0.35)")
  (let* ((n 250) (size (loop :repeat n :collect (float (1+ (random 4)) 1d0))) (xs (mapcar (lambda (v) (- v 2.5d0)) size))
         (ys (loop :for x :in xs
                   :collect (float (if (< (random 1d0) 0.35d0) 0 (poisson-sample-count (exp (+ 0.7d0 (* 0.35d0 x))))) 1d0)))
         (zeros (mapcar (lambda (y) (if (zerop y) 1d0 0d0)) ys)) (pos (mapcar (lambda (z) (- 1d0 z)) zeros))
         (lf (loop :for y :in ys :sum (log-gamma (+ y 1d0))))
         (p (%nuts #'poisson-line (list (%dvec xs) (%dvec ys))))
         (z (%nuts #'zip-regression (list (%dvec xs) (%dvec zeros) (%dvec pos) (%dvec ys) lf)))
         (obs-zero (/ (count 0d0 ys) (float n 1d0)))
         (pred-p (%mean (loop :for th :in (subseq p 0 400)
                              :collect (/ (loop :for x :in xs :sum (exp (- (exp (+ (first th) (* (second th) x)))))) n))))
         (pred-z (%mean (loop :for th :in (subseq z 0 400)
                              :collect (/ (loop :for x :in xs :sum (+ (first th) (* (- 1 (first th)) (exp (- (exp (+ (second th) (* (third th) x)))))))) n)))))
    (format t "  Poisson regression:~%")
    (summarize-samples p :names '("a" "b"))
    (format t "~%  zero-inflated Poisson regression (truth: psi 0.35, a 0.7, b 0.35):~%")
    (summarize-samples z :names '("psi" "a" "b"))
    (format t "~%  fraction of zeros: observed ~,3f; posterior prediction of the Poisson model ~,3f, of the ZIP model ~,3f~%"
            obs-zero pred-p pred-z)
    (%check "the Poisson model predicts far too few zeros" (> (- obs-zero pred-p) 0.08d0))
    (%check "the ZIP model predicts the zeros" (%near pred-z obs-zero 0.04d0))
    (%check "the ZIP model recovers psi, a and b (within 3 posterior sd)"
            (and (%near (%mean (%col z 0)) 0.35d0 (* 3 (%sd (%col z 0)))) (%near (%mean (%col z 1)) 0.7d0 (* 3 (%sd (%col z 1))))
                 (%near (%mean (%col z 2)) 0.35d0 (* 3 (%sd (%col z 2))))))
    (list :poisson p :zip z)))

;;; 4.5 Robust logistic regression.  Some labels are wrong.  With probability pi a case is labelled by a
;;; coin flip instead of by the logistic model:  p = pi 0.5 + (1 - pi) sigmoid(alpha + beta x),  pi ~ Beta(1, 9).

(defquery robust-logistic (xc ys)
  (let* ((alpha (sample (normal 0 1))) (beta (sample (normal 0 5))) (pi-r (sample (beta 1 9)))
         (p ($+ ($* pi-r 0.5d0) ($* ($- 1d0 pi-r) ($sigmoid ($+ alpha ($* beta xc)))))))
    (observe (flip p) ys)
    (list alpha beta pi-r)))

(defun ch04-robust-logistic ()
  "Setosa against versicolor by sepal length, with the 6 versicolor flowers of largest length mislabelled as setosa."
  (%seed 34)
  (%banner "Chapter 4: robust logistic regression (iris-like sepal lengths; 6 of 100 labels wrong)")
  (let* ((x (append (%standardised 50 5.006d0 0.352d0) (%standardised 50 5.936d0 0.516d0)))
         (clean (append (make-list 50 :initial-element 0d0) (make-list 50 :initial-element 1d0)))
         (order (sort (loop :for i :from 50 :below 100 :collect i) #'> :key (lambda (i) (nth i x))))
         (bad (subseq order 0 6))
         (dirty (loop :for y :in clean :for i :from 0 :collect (if (member i bad) 0d0 y)))
         (xbar (%mean x)) (xc (mapcar (lambda (v) (- v xbar)) x))
         (ordinary (%nuts #'logistic-one-predictor (list (%dvec xc) (%dvec dirty))))
         (robust (%nuts #'robust-logistic (list (%dvec xc) (%dvec dirty))))
         (boundary (lambda (s) (mapcar (lambda (r) (+ xbar (- (/ (first r) (second r))))) s))))
    (multiple-value-bind (ml-a ml-b) (%logistic-ml-1d xc clean)
      (let* ((b-true (+ xbar (- (/ ml-a ml-b)))) (b-ord (%mean (funcall boundary ordinary))) (b-rob (%mean (funcall boundary robust))))
        (format t "  decision boundary (sepal length):  clean labels, maximum likelihood ~,3f;  wrong labels: ordinary ~,3f, robust ~,3f~%"
                b-true b-ord b-rob)
        (format t "  slope: ordinary ~,2f, robust ~,2f;  pi (the share of labels set by a coin flip): mean ~,3f, 94% HDI ~a~%"
                (%mean (%col ordinary 1)) (%mean (%col robust 1)) (%mean (%col robust 2)) (%hdi-string (%col robust 2)))
        (%check "the robust boundary is closer to the clean-label boundary than the ordinary one"
                (< (abs (- b-rob b-true)) (abs (- b-ord b-true))))
        (%check "the robust model finds a clearly nonzero pi (94% HDI excludes 0.01)" (> (hpd-interval (%col robust 2) 0.94d0) 0.01d0))
        (list :ordinary ordinary :robust robust)))))

;;; 6.3 (b) Counts: Poisson regression, and the negative binomial when the counts are more variable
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

(defun ch06-negative-binomial ()
  "Over-dispersed counts: the Poisson model is too confident, the negative binomial is not."
  (%seed 9)
  (%banner "Chapter 6: Poisson and negative binomial regression (a gamma mixture of Poissons; synthetic over-dispersed counts)")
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
;;; Chapter 5: Model comparison.

;;; 5.1 Information criteria.  Polynomials of order 1 to 5 fitted to 40 points from a quadratic.  The
;;; log likelihood of the data under the fitted model always improves as parameters are added; the expected
;;; log predictive density estimated by PSIS-LOO and WAIC (az.compare) does not.  The pseudo-BMA weights
;;; are proportional to exp(elpd).

(defun %in-sample-loglik (design ys means sigma)
  "The log likelihood of the data at the posterior-mean coefficients and scale."
  (loop :for i :below (length ys)
        :sum (log-pdf (normal (loop :for j :below (array-dimension design 1) :for b :in means :sum (* (aref design i j) b)) sigma)
                     (aref ys i))))

(defun ch05-polynomial-comparison ()
  (%seed 41)
  (%banner "Chapter 5: information criteria, polynomials of order 1 to 5 (quadratic data)")
  (let* ((n 40) (x (loop :repeat n :collect (- (random 4d0) 2d0)))
         (y (loop :for xi :in x :collect (+ 1d0 (* 0.5d0 xi) (* 1.2d0 xi xi) (* 0.7d0 (%randn)))))
         (orders '(1 2 3 4 5)) (yv (%dvec y))
         (fits (loop :for order :in orders
                     :collect (let ((design (%poly-design x order)))
                               (multiple-value-bind (s st) (doquery :nuts #'polynomial (list design yv 5d0)
                                                                     :samples 2000 :burn-in 1000 :pointwise t)
                                 (list order s st design)))))
         (loos (mapcar (lambda (f) (loo (third f))) fits))
         (waics (mapcar (lambda (f) (waic (third f))) fits))
         (ins (mapcar (lambda (f)
                        (let* ((k (1+ (first f))))
                          (%in-sample-loglik (fourth f) yv (loop :for j :below k :collect (%mean (%col (second f) j)))
                                             (%mean (%col (second f) k)))))
                      fits))
         (elpds (mapcar (lambda (l) (getf l :elpd-loo)) loos))
         (mx (reduce #'max elpds)) (w (mapcar (lambda (e) (exp (- e mx))) elpds)) (tw (reduce #'+ w)))
    (format t "~%  order  log lik (fitted)   elpd_loo    p_loo   elpd_waic   weight   (higher elpd is better)~%")
    (loop :for order :in orders :for in-s :in ins :for l :in loos :for wa :in waics :for wi :in w
          :do (format t "  ~5d ~15,2f ~10,2f ~8,2f ~11,2f ~8,3f~%" order in-s (getf l :elpd-loo) (getf l :p-loo)
                     (getf wa :elpd-waic) (/ wi tw)))
    (let ((best-loo (nth (position mx elpds) orders))
          (best-waic (nth (position (reduce #'max (mapcar (lambda (v) (getf v :elpd-waic)) waics))
                                    (mapcar (lambda (v) (getf v :elpd-waic)) waics))
                          orders)))
      (%check "the fitted log likelihood never gets worse as parameters are added (to within 0.5)"
              (loop :for (a b) :on ins :while b :always (>= b (- a 0.5d0))))
      (%check "the quadratic beats the straight line by many standard errors"
              (multiple-value-bind (d se) (elpd-difference (second loos) (first loos)) (> d (* 3 se))))
      (%check "LOO and WAIC choose the same order, and it is 2 or 3" (and (= best-loo best-waic) (member best-loo '(2 3)))
              (format nil "LOO ~d, WAIC ~d" best-loo best-waic))
      (%check "the straight line gets no weight" (< (/ (first w) tw) 0.01d0)))
    (mapcar #'second fits)))

;;; 5.2 Bayes factors for the coin problem: the marginal likelihood p(y | model) under two priors.
;;; Exactly, for h heads in n flips with a Beta(a, b) prior it is C(n, h) B(a + h, b + n - h) / B(a, b).
;;; :TSMC (tempered SMC) estimates it from the model alone, as pm.sample_smc does in the book.

(defquery coin-for-evidence (n heads a b) (coin-binomial n heads a b))

(defun ch05-bayes-factor ()
  "The Bayes factor of a Beta(30, 30) prior against a uniform prior, exactly and by :tsmc."
  (%seed 11)
  (%banner "Chapter 5: Bayes factors for the coin, exact and from :tsmc (12 flips, 9 heads)")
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


;;; 5.3 Regularizing priors.  A polynomial of order 5 is flexible enough to chase the noise.  A prior
;;; that keeps the coefficients small (a "regularizing" prior, the Bayesian version of ridge regression)
;;; reduces the effective number of parameters.

(defun ch05-regularizing-priors ()
  (%seed 42)
  (%banner "Chapter 5: regularizing priors, a polynomial of order 5 on 20 points of a quadratic")
  (let* ((n 20) (x (loop :repeat n :collect (- (random 4d0) 2d0)))
         (y (loop :for xi :in x :collect (+ 1d0 (* 0.5d0 xi) (* 1.2d0 xi xi) (* 0.7d0 (%randn)))))
         (design (%poly-design x 5)) (yv (%dvec y)) (rows '()))
    (format t "  prior sd of the coefficients   sd of beta_5 (posterior)   p_loo    elpd_loo~%")
    (dolist (psd '(10d0 1d0 0.2d0))
      (multiple-value-bind (s st) (doquery :nuts #'polynomial (list design yv psd) :samples 2000 :burn-in 1000 :pointwise t)
        (let ((l (loo st)))
          (push (list psd (%sd (%col s 5)) (getf l :p-loo) (getf l :elpd-loo)) rows)
          (format t "  ~26,1f ~25,3f ~10,2f ~11,2f~%" psd (%sd (%col s 5)) (getf l :p-loo) (getf l :elpd-loo)))))
    (setf rows (nreverse rows))
    (%check "the tighter the prior, the smaller the posterior sd of the highest-order coefficient"
            (and (> (second (first rows)) (second (second rows))) (> (second (second rows)) (second (third rows)))))
    (%check "the tighter the prior, the smaller the effective number of parameters (p_loo)"
            (and (> (third (first rows)) (third (second rows))) (> (third (second rows)) (third (third rows)))))
    rows))

;;; ------------------------------------------------------------------
;;; Chapter 6: Mixture models.

;;; 6.1 Finite mixtures.  Two clusters, then three, compared with LOO ("choosing K").  The means are
;;; ordered (mu_2 = mu_1 + a positive gap, the book's pm.potential or ordered transform) to avoid label
;;; switching.

(defquery gaussian-mixture (data)
  (let* ((p (sample (beta 1 1)))
         (mu1 (sample (normal 0 10))) (gap (sample (half-normal 10)))
         (s1 (sample (half-normal 5))) (s2 (sample (half-normal 5)))
         (mu2 ($+ mu1 gap)))
    (observe (iid (mixture (list p ($- 1 p)) (list (normal mu1 s1) (normal mu2 s2))) (length data)) data)
    (list p mu1 mu2 s1 s2)))

(defquery gaussian-mixture-3 (data)
  (let* ((w (sample (dirichlet (list 1d0 1d0 1d0) :vector t)))
         (mu1 (sample (normal 0 10))) (g1 (sample (half-normal 10))) (g2 (sample (half-normal 10)))
         (s1 (sample (half-normal 5))) (s2 (sample (half-normal 5))) (s3 (sample (half-normal 5)))
         (mu2 ($+ mu1 g1)) (mu3 ($+ mu2 g2)))
    (observe (iid (mixture (list ($aref w 0) ($aref w 1) ($aref w 2))
                           (list (normal mu1 s1) (normal mu2 s2) (normal mu3 s3)))
                  (length data))
             data)
    (list ($aref w 0) ($aref w 1) ($aref w 2) mu1 mu2 mu3)))

(defun ch06-finite-mixture ()
  "Two clusters, 120 points from Normal(0, 1) and 80 from Normal(5, 1.5); responsibilities, and K = 2 against K = 3."
  (%seed 43)
  (%banner "Chapter 6: a Gaussian mixture (truth: p 0.6, means 0 and 5, sds 1 and 1.5)")
  (let ((data (append (loop :repeat 120 :collect (%randn)) (loop :repeat 80 :collect (+ 5d0 (* 1.5d0 (%randn)))))))
    (multiple-value-bind (s st) (doquery :nuts #'gaussian-mixture (list (%dvec data)) :samples 2000 :burn-in 1000 :pointwise t)
      (summarize-samples s :names '("p" "mu_1" "mu_2" "sigma_1" "sigma_2"))
      (let ((resp (lambda (x)
                    (%mean (loop :for r :in (subseq s 0 500)
                                 :collect (destructuring-bind (p m1 m2 s1 s2) r
                                           (let ((a (* p (exp (log-pdf (normal m1 s1) x)))) (b (* (- 1 p) (exp (log-pdf (normal m2 s2) x)))))
                                             (/ b (+ a b)))))))))
        (format t "~%  P(component 2) at x = -1, 2, 2.5, 3, 6: ~{~,3f~^ ~}~%" (mapcar resp '(-1d0 2d0 2.5d0 3d0 6d0)))
        (let ((wrong (loop :for x :in data :for i :from 0 :count (not (eq (> (funcall resp x) 0.5d0) (>= i 120))))))
          (format t "  points assigned to the wrong cluster at the 0.5 threshold: ~d of 200~%" wrong)
          (%check "the means and the weight are recovered"
                  (and (%near (%mean (%col s 1)) 0d0 0.4d0) (%near (%mean (%col s 2)) 5d0 0.5d0) (%near (%mean (%col s 0)) 0.6d0 0.1d0)))
          (%check "few points are misassigned" (< wrong 20))))
      ;; choosing K: three components against two
      (multiple-value-bind (s3 st3) (doquery :nuts #'gaussian-mixture-3 (list (%dvec data)) :samples 2000 :burn-in 1500 :pointwise t)
        (let ((l2 (loo st)) (l3 (loo st3)))
          (multiple-value-bind (d se) (elpd-difference l3 l2)
            (format t "~%  choosing K by LOO: elpd(K = 2) ~,2f, elpd(K = 3) ~,2f; K = 3 minus K = 2: ~,2f (se ~,2f)~%"
                    (getf l2 :elpd-loo) (getf l3 :elpd-loo) d se)
            (format t "  mean weights of the three components: ~{~,3f~^ ~}~%" (loop :for k :below 3 :collect (%mean (%col s3 k))))
            (%check "a third component does not improve the predictions by more than 3 standard errors (the data have two)"
                    (< d (* 3 (max se 0.5d0)))))))
      s)))

;;; 6.2 Zero-inflated and hurdle models.  A count is zero either "structurally" (probability psi) or
;;; because the Poisson drew zero (ZIP):  P(y = 0) = psi + (1 - psi) exp(-lam), P(y = k > 0) = (1 - psi) Poisson(k; lam).
;;; In a hurdle model a Bernoulli decides zero against positive and the positive counts follow a Poisson
;;; truncated at zero:  P(y = 0) = psi, P(y = k > 0) = (1 - psi) Poisson(k; lam) / (1 - exp(-lam)).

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

(defquery hurdle-poisson (n-zero positives)
  (let* ((psi (sample (beta 1 1))) (lam (sample (gamma 2 0.5d0)))
         (n-pos (length positives))
         (sum-pos (reduce #'+ positives))
         (log-fact (loop :for y :in positives :sum (log-gamma (+ y 1d0)))))
    (%potential ($+ ($* n-zero ($log psi))
                    ($* n-pos ($log ($- 1 psi)))
                    ($* sum-pos ($log lam))
                    ($* n-pos ($- lam))
                    ($* n-pos ($- ($log ($- 1 ($exp ($- lam))))))
                    (- log-fact)))
    (list psi lam)))

(defun ch06-zero-inflated-and-hurdle ()
  "Counts with extra zeros (psi = 0.3, lambda = 2.5), fitted by both models."
  (%seed 44)
  (%banner "Chapter 6: zero-inflated Poisson and hurdle Poisson (truth: psi 0.3, lambda 2.5)")
  (let* ((n 300)
         (y (loop :repeat n :collect (if (< (random 1d0) 0.3d0) 0 (poisson-sample-count 2.5d0))))
         (zeros (count 0 y)) (pos (mapcar (lambda (v) (float v 1d0)) (remove 0 y)))
         (z (%nuts #'zero-inflated-poisson (list zeros pos)))
         (h (%nuts #'hurdle-poisson (list zeros pos))))
    (format t "  ~d counts, ~d zeros (~,1f%); a plain Poisson with the same mean would give ~,1f% zeros~%"
            n zeros (* 100d0 (/ zeros n)) (* 100 (exp (- (%mean y)))))
    (format t "~%  zero-inflated Poisson:~%")
    (summarize-samples z :names '("psi" "lambda"))
    (format t "~%  hurdle Poisson (psi is here the probability of any zero, = psi_zip + (1 - psi_zip) exp(-lambda)):~%")
    (summarize-samples h :names '("psi" "lambda"))
    (%check "ZIP: psi and lambda are recovered"
            (and (%near (%mean (%col z 0)) 0.3d0 0.08d0) (%near (%mean (%col z 1)) 2.5d0 0.4d0)))
    (%check "hurdle: lambda is the same, and psi is the observed fraction of zeros"
            (and (%near (%mean (%col h 1)) (%mean (%col z 1)) 0.3d0) (%near (%mean (%col h 0)) (/ zeros (float n 1d0)) 0.05d0)))
    (list :zip z :hurdle h)))

;;; 6.3 Continuous mixtures.  (a) The beta-binomial: each group's success probability is drawn from a
;;; Beta(mu kappa, (1 - mu) kappa), so the counts are more variable than a binomial allows.
;;;     p(y) = C(n, y) B(a + y, b + n - y) / B(a, b), a = mu kappa, b = (1 - mu) kappa.

(defquery binomial-pooled (n ys)
  (let ((theta (sample (beta 1 1))))
    (dolist (y ys) (observe (binomial n theta) y))
    theta))

(defquery beta-binomial-model (n ys log-choose-sum)
  "mu ~ Beta(1, 1), kappa ~ HalfNormal(30).  The log pmf is written out and added with %POTENTIAL."
  (let* ((mu (sample (beta 1 1))) (kappa (sample (half-normal 30)))
         (a ($* mu kappa)) (b ($* ($- 1 mu) kappa)) (m (length ys)))
    (%potential ($+ log-choose-sum
                    ($sum ($log-gamma ($+ a ys))) ($sum ($log-gamma ($- ($+ b n) ys)))
                    ($* m ($- ($- ($log-gamma ($+ a b)) ($log-gamma ($+ ($+ a b) n)))
                              ($+ ($log-gamma a) ($log-gamma b))))))
    (list mu kappa)))

(defun ch06-beta-binomial ()
  "40 groups of 20 trials; group probabilities from Beta(1.8, 4.2) (mean 0.3, kappa 6)."
  (%seed 45)
  (%banner "Chapter 6: the beta-binomial, a continuous mixture (truth: mu 0.3, kappa 6)")
  (let* ((m 40) (n 20)
         (ys (loop :repeat m :collect (float (%binomial-count n (draw (beta 1.8d0 4.2d0))) 1d0)))
         (lcs (loop :for y :in ys :sum (log-choose n (round y))))
         (pooled (%nuts #'binomial-pooled (list n (mapcar #'round ys))))
         (bb (%nuts #'beta-binomial-model (list (float n 1d0) (%dvec ys) lcs)))
         (obs-var (expt (%sd ys) 2))
         (bin-var (* n (%mean pooled) (- 1 (%mean pooled))))
         (mu (%mean (%col bb 0))) (kappa (%mean (%col bb 1)))
         (bb-var (* n mu (- 1 mu) (+ 1 (/ (1- n) (+ kappa 1))))))
    (format t "  ~d groups of ~d trials: mean count ~,2f, variance ~,2f~%" m n (%mean ys) obs-var)
    (format t "  binomial model:       theta ~,3f, predicted variance ~,2f~%" (%mean pooled) bin-var)
    (format t "  beta-binomial model:  mu ~,3f (sd ~,3f), kappa ~,2f (sd ~,2f), predicted variance ~,2f~%"
            mu (%sd (%col bb 0)) kappa (%sd (%col bb 1)) bb-var)
    (%check "the observed variance is far larger than the binomial's (over-dispersion)" (> obs-var (* 1.5d0 bin-var)))
    (%check "the beta-binomial's variance matches the observed one (within 25%)" (%near bb-var obs-var (* 0.25d0 obs-var)))
    (%check "mu and kappa are recovered (within 3 posterior sd)"
            (and (%near mu 0.3d0 (* 3 (%sd (%col bb 0)))) (%near kappa 6d0 (* 3 (%sd (%col bb 1))))))
    (list :binomial pooled :beta-binomial bb)))

(defun %binomial-count (n p) (loop :repeat n :count (< (random 1d0) p)))

;;; 6.3 (b) The negative binomial is a gamma mixture of Poissons (see below), and (c) Student's t is a scale
;;; mixture of normals: if w ~ Gamma(nu/2, rate nu/2) and x | w ~ Normal(0, 1/sqrt(w)) then x ~ StudentT(nu).

(defun ch06-scale-mixture ()
  (%seed 46)
  (%banner "Chapter 6: Student's t as a scale mixture of normals (nu = 4)")
  (let* ((nu 4d0) (m 40000)
         (mixed (loop :repeat m :collect (let ((w (draw (gamma (/ nu 2) (/ nu 2))))) (* (/ 1d0 (sqrt w)) (%randn)))))
         (direct (loop :repeat m :collect (draw (student-t nu 0d0 1d0))))
         (ps '(0.1d0 0.25d0 0.5d0 0.75d0 0.9d0)))
    (format t "  quantile   normal scale mixture   Student t draws~%")
    (loop :for p :in ps :do (format t "  ~8,2f ~20,3f ~17,3f~%" p (quantile mixed p) (quantile direct p)))
    (%check "the quantiles of the mixture and of the t distribution agree (within 0.06)"
            (every (lambda (p) (%near (quantile mixed p) (quantile direct p) 0.06d0)) ps))
    (values)))

;;; ------------------------------------------------------------------
;;; Chapter 7: Gaussian processes.

;;; 7.1 A Gaussian process is a distribution over functions: any finite set of points has a multivariate
;;; normal distribution whose covariance is the kernel.  Drawing a function is drawing from a multivariate
;;; normal, f = L z with K = L L'.  Here the squared-exponential kernel K(a, b) = eta exp(-(a - b)^2 / (2 ell^2)).

(defun %cholesky (k)
  "The lower Cholesky factor of the symmetric positive definite array K."
  (let* ((n (array-dimension k 0)) (l (make-array (list n n) :element-type 'double-float :initial-element 0d0)))
    (dotimes (i n l)
      (dotimes (j (1+ i))
        (let ((sum (- (aref k i j) (loop :for p :below j :sum (* (aref l i p) (aref l j p))))))
          (setf (aref l i j) (if (= i j) (sqrt sum) (/ sum (aref l j j)))))))))

(defun ch07-gp-prior ()
  "Functions drawn from the prior for three lengthscales, and the library's log density of a GP against the same
quantity computed here from the Cholesky factor."
  (%seed 51)
  (%banner "Chapter 7: functions from a Gaussian process prior, and the GP log density")
  (let* ((n 60) (xs (%dvec (loop :for i :below n :collect (* 10d0 (/ i (- n 1d0))))))
         (eta 1d0) (rough '()))
    (format t "  lengthscale   mean |f(x+h) - f(x)|   sd of f over 20 draws   (truth sd = ~,1f)~%" (sqrt eta))
    (dolist (ell '(0.3d0 1d0 3d0))
      (let* ((k (%se-matrix xs xs ell eta)))
        (dotimes (i n) (incf (aref k i i) 1d-8))
        (let* ((l (%cholesky k))
               (fs (loop :repeat 20
                         :collect (let ((z (%draw-normals n)))
                                   (loop :for i :below n :collect (loop :for j :to i :for zj :in z :sum (* (aref l i j) zj))))))
               (step (%mean (loop :for f :in fs :collect (%mean (loop :for (a b) :on f :while b :collect (abs (- b a)))))))
               (sd (sqrt (%mean (loop :for f :in fs :append (mapcar (lambda (v) (* v v)) f))))))
          (push (cons ell step) rough)
          (format t "  ~10,1f ~21,3f ~22,3f~%" ell step sd)
          (%check (format nil "lengthscale ~,1f: the pointwise variance of the draws is eta (within 30%)" ell)
                  (%near sd (sqrt eta) (* 0.3d0 (sqrt eta)))))))
    (%check "longer lengthscales give smoother functions"
            (and (> (cdr (assoc 0.3d0 rough)) (cdr (assoc 1d0 rough))) (> (cdr (assoc 1d0 rough)) (cdr (assoc 3d0 rough)))))
    ;; the log density of the library's GP against the Cholesky formula
    (let* ((m 12) (x (%dvec (loop :for i :below m :collect (* 0.7d0 i)))) (ell 1.3d0) (eta 1.5d0) (noise 0.2d0)
           (y (%dvec (loop :for xi :across x :collect (+ (sin xi) (* 0.2d0 (%randn)))))) (k (%se-matrix x x ell eta)))
      (dotimes (i m) (incf (aref k i i) (* noise noise)))
      (let* ((l (%cholesky k))
             ;; solve L v = y, then log p = -1/2 v'v - sum log L_ii - m/2 log(2 pi)
             (v (let ((v (make-array m :element-type 'double-float)))
                  (dotimes (i m v)
                    (setf (aref v i) (/ (- (aref y i) (loop :for j :below i :sum (* (aref l i j) (aref v j)))) (aref l i i))))))
             (mine (- (* -0.5d0 (loop :for e :across v :sum (* e e))) (loop :for i :below m :sum (log (aref l i i))) (* 0.5d0 m (log (* 2 pi)))))
             (theirs (log-pdf (gp x :lengthscale ell :variance eta :noise noise) y)))
        (format t "~%  log density of 12 noisy sine values: Cholesky formula ~,6f, vipassana's gp ~,6f~%" mine theirs)
        (%check "the library's GP log density equals the multivariate-normal formula" (%near mine theirs 1d-6))))
    (values)))

;;; 7.2 GP regression with a squared-exponential kernel: the hyperparameters (lengthscale ell, variance
;;; eta, noise sigma) are inferred from the marginal likelihood (pm.gp.Marginal), then the posterior mean of
;;; the function is computed at new points with the conditional-normal formulas.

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

(defun ch07-gp-regression ()
  "Noisy observations of sin(x) at 25 jittered, evenly spread points; hyperparameters, and the predictive mean at a grid."
  (%seed 14)
  (%banner "Chapter 7: Gaussian process regression on y = sin(x) + noise (sd 0.2)")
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
;;; Chapter 8: Inference engines.  The book builds the grid method and a Metropolis sampler for the coin
;;; problem from scratch and compares them with PyMC3's samplers; and explains how to check that a sampler
;;; worked: R-hat, effective sample size, autocorrelation, divergences.  Here: the grid, a hand-written
;;; Metropolis sampler, and Vipassana's :nuts, :lmh and :advi against the exact Beta posterior.

(defun %metropolis-coin (heads tails steps &optional (scale 0.1d0) (start 0.5d0))
  "Random-walk Metropolis for theta with a uniform prior; returns the list of draws."
  (flet ((logpost (th) (if (< 0 th 1)
                           (+ (* heads (log th)) (* tails (log (- 1 th))))
                           nil)))
    (let ((th start) (lp (logpost start)) (out nil))
      (dotimes (i steps (nreverse out))
        (let* ((new (+ th (* scale (%randn)))) (nlp (logpost new)))
          (when (and nlp (< (log (max (random 1d0) 1d-300)) (- nlp lp)))
            (setf th new lp nlp)))
        (push th out)))))

(defun ch08-inference-engines ()
  "Grid, Metropolis, NUTS, LMH and ADVI on one posterior (14 heads in 20 flips, uniform prior)."
  (%seed 15)
  (%banner "Chapter 8: inference engines on the coin posterior Beta(15, 7)")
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


;;; 8.2 Diagnostics: is the sample trustworthy?  (a) autocorrelation and the effective sample size,
;;; (b) R-hat, the ratio of the between-chain and within-chain variability, and (c) divergences, which
;;; signal a posterior whose geometry the sampler cannot follow.  For (c) the eight-schools problem
;;; (Rubin 1981, real data) in its centred and its non-centred form.

(defun %acf (xs lag)
  (let* ((m (%mean xs)) (v (loop :for x :in xs :sum (expt (- x m) 2))))
    (/ (loop :for a :in xs :for b :in (nthcdr lag xs) :sum (* (- a m) (- b m))) v)))

(defun %rhat (chains)
  "The Gelman-Rubin statistic of a list of equally long chains (lists of numbers)."
  (let* ((n (length (first chains))) (m (length chains))
         (means (mapcar #'%mean chains)) (grand (%mean means))
         (b (* (/ n (- m 1d0)) (loop :for mu :in means :sum (expt (- mu grand) 2))))
         (w (%mean (mapcar (lambda (c) (expt (%sd c) 2)) chains))))
    (sqrt (/ (+ (* (/ (- n 1d0) n) w) (/ b n)) w))))

(defquery eight-schools-centred (ys sigmas)
  (let* ((mu (sample (normal 0 5))) (tau (sample (half-cauchy 5)))
         (theta (sample (iid (normal mu tau) 8))))
    (observe (normal theta sigmas) ys)
    (list mu tau)))

(defquery eight-schools-noncentred (ys sigmas)
  (let* ((mu (sample (normal 0 5))) (tau (sample (half-cauchy 5)))
         (z (sample (iid (normal 0 1) 8)))
         (theta ($+ mu ($* tau z))))
    (observe (normal theta sigmas) ys)
    (list mu tau)))

(defun ch08-diagnostics ()
  (%seed 52)
  (%banner "Chapter 8: diagnostics, autocorrelation, R-hat and divergences")
  ;; (a) a Metropolis sampler with a bad and a good proposal width
  (let* ((small (nthcdr 500 (%metropolis-coin 14 6 12000 0.01d0))) (good (nthcdr 500 (%metropolis-coin 14 6 12000 0.3d0)))
         (ess-small (effective-sample-size small)) (ess-good (effective-sample-size good)))
    (format t "  autocorrelation and effective sample size of 11500 Metropolis draws (coin posterior Beta(15, 7)):~%")
    (format t "    proposal sd 0.01: acf at lag 1, 10, 50 = ~,3f ~,3f ~,3f;  ESS ~,0f~%" (%acf small 1) (%acf small 10) (%acf small 50) ess-small)
    (format t "    proposal sd 0.30: acf at lag 1, 10, 50 = ~,3f ~,3f ~,3f;  ESS ~,0f~%" (%acf good 1) (%acf good 10) (%acf good 50) ess-good)
    (%check "the narrow proposal is strongly autocorrelated at lag 10, the good one is not" (and (> (%acf small 10) 0.5d0) (< (%acf good 10) 0.3d0)))
    (%check "the good proposal has more than 5 times the effective sample size" (> ess-good (* 5 ess-small))))
  ;; (b) R-hat
  (let* ((starts '(0.05d0 0.3d0 0.6d0 0.95d0))
         (bad (loop :for s0 :in starts :collect (%metropolis-coin 14 6 300 0.01d0 s0)))
         (chains (doquery-chains :nuts #'coin-binomial (list 20 14 1d0 1d0) :chains 4 :samples 1000 :burn-in 500))
         (r-nuts (%rhat chains)) (r-bad (%rhat bad)))
    (format t "~%  R-hat: four NUTS chains ~,4f;  four short Metropolis chains with tiny steps from 0.05, 0.3, 0.6, 0.95: ~,2f~%" r-nuts r-bad)
    (%check "R-hat is close to 1 for NUTS and far above 1 for chains that have not mixed" (and (< r-nuts 1.02d0) (> r-bad 1.5d0))))
  ;; (c) divergences
  (let* ((ys (%dvec '(28 8 -3 7 -1 1 18 12))) (sg (%dvec '(15 10 16 11 9 11 10 18))))
    (multiple-value-bind (sc stc) (doquery :nuts #'eight-schools-centred (list ys sg) :samples 2000 :burn-in 1000)
      (multiple-value-bind (sn stn) (doquery :nuts #'eight-schools-noncentred (list ys sg) :samples 2000 :burn-in 1000)
        (let ((dc (getf stc :divergences)) (dn (getf stn :divergences)))
          (format t "~%  eight schools: divergent transitions, centred ~a, non-centred ~a~%" dc dn)
          (format t "  posterior mean of tau: centred ~,2f, non-centred ~,2f;  ESS of tau: centred ~,0f, non-centred ~,0f~%"
                  (%mean (%col sc 1)) (%mean (%col sn 1))
                  (effective-sample-size (%col sc 1)) (effective-sample-size (%col sn 1)))
          (%check "the non-centred form has no more divergences than the centred form" (<= dn dc))
          (%check "the non-centred form has at most 1% divergent transitions" (<= dn 20)))))))

;;; ------------------------------------------------------------------

(defun run-all ()
  "Run every example in order; print how many checks failed."
  (setf *failed* 0)
  (let ((start (get-internal-real-time)))
    (dolist (f '(ch01-priors-and-data ch01-loss-functions
                 ch02-coin-flip ch02-gaussian-and-robust ch02-tips ch02-hierarchical-beta-binomial
                 ch03-simple-linear-regression ch03-robust-regression ch03-hierarchical-regression
                 ch03-polynomial-regression ch03-multiple-regression ch03-interactions ch03-variable-variance
                 ch04-logistic-regression ch04-multiple-logistic ch04-softmax ch04-poisson-and-zip ch04-robust-logistic
                 ch05-polynomial-comparison ch05-bayes-factor ch05-regularizing-priors
                 ch06-finite-mixture ch06-zero-inflated-and-hurdle ch06-beta-binomial ch06-negative-binomial
                 ch06-scale-mixture
                 ch07-gp-prior ch07-gp-regression
                 ch08-inference-engines ch08-diagnostics))
      (let ((t0 (get-internal-real-time)))
        (funcall f)
        (format t "~%  [~(~a~) took ~,1f s]~%" f (/ (- (get-internal-real-time) t0) (float internal-time-units-per-second 1d0)))))
    (format t "~%~%~d check~:p failed; ~,0f seconds~%" *failed*
            (/ (- (get-internal-real-time) start) internal-time-units-per-second)))
  *failed*)
