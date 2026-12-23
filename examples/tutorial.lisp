;;;; tutorial.lisp -- probabilistic programming with Vipassana, step by step
;;;;
;;;; A single-file, hands-on tutorial.  It starts from the meaning of a random
;;;; variable and ends with hierarchical models, model comparison, particle
;;;; filters and multivariate models.  It is meant to be read in Emacs with
;;;; SLIME or SLY and evaluated a little at a time.
;;;;
;;;; HOW TO USE THIS FILE
;;;;
;;;;   1. Open it in Emacs (with SLIME or SLY running) and compile and load it
;;;;      with  C-c C-k.  This defines the package, a few helpers and the models
;;;;      of every lesson.  It does not run any example, so it is quick.
;;;;
;;;;   2. Read a lesson from the top.  The examples are inside (TRY ...) forms.
;;;;      Put the cursor right after the closing parenthesis of ONE example and
;;;;      press  C-x C-e  (eval-last-sexp).  The result appears in the echo area
;;;;      and whatever the example prints appears in the REPL.  You can change
;;;;      the numbers and evaluate again; that is the point of the file.
;;;;
;;;;   3. Put the cursor inside a (TRY ...) form, outside any example, and press
;;;;      C-c C-c to run every example of that block in order, printing each
;;;;      example and its value.  (TRY ...) does nothing when the file is
;;;;      loaded; it runs only when you evaluate it yourself.
;;;;
;;;;   Lessons build on each other, and later ones use data and helpers defined
;;;;   in earlier ones, so work through the file in order.  Evaluating an
;;;;   example twice is harmless.  Random results differ a little from run to
;;;;   run unless you call (SEED n) first, and the numbers quoted in the
;;;;   comments are approximate.  Several lessons take a few seconds to run, the
;;;;   slowest about half a minute.
;;;;
;;;; THE LESSONS
;;;;
;;;;    1. Distributions are objects you can draw from
;;;;    2. A model is an ordinary function
;;;;    3. Conditioning, exactly: :ENUMERATE
;;;;    4. Conditioning by weighting: :IMPORTANCE, and why it is not enough
;;;;    5. Markov chain Monte Carlo: :LMH, and a grid to check it against
;;;;    6. Continuous parameters, chains and diagnostics; HMC and NUTS
;;;;    7. Regression, and vectors with the $ operations
;;;;    8. Hierarchical models, and the funnel
;;;;    9. Comparing models: WAIC and LOO
;;;;   10. Discrete unknowns: a change point
;;;;   11. Mixtures, and summing out a discrete variable
;;;;   12. Sequences: HMM, state-space model, SMC and particle MCMC
;;;;   13. How much does the data support a model?  Evidence from SMC
;;;;   14. Multivariate models: correlations and covariances
;;;;   15. Variational inference: a fast approximation, and its limits
;;;;   16. Where to go next
;;;;
;;;; Requirements: SBCL, and the Vipassana library (vipassana.lisp, or the
;;;; ASDF system :vipassana).  Nothing else.

;;; ------------------------------------------------------------------
;;; Preliminaries (evaluate once, by loading the file with C-c C-k)

;; Load the library if it is not loaded yet: through ASDF when the system is
;; registered, otherwise from vipassana.lisp in the directory above this file.
(eval-when (:compile-toplevel :load-toplevel :execute)
  (unless (find-package "VIPASSANA")
    (if (and (find-package "ASDF")
             (funcall (intern "FIND-SYSTEM" "ASDF") "vipassana" nil))
        (funcall (intern "LOAD-SYSTEM" "ASDF") "vipassana")
        (load (merge-pathnames "../vipassana.lisp"
                               (or *compile-file-truename* *load-truename*))))))

;; The tutorial lives in its own package, which uses the library's package.  So
;; SAMPLE, OBSERVE, NORMAL, BETA, MEAN, $+ and the rest need no prefix here.
;; In the REPL, type (in-package :vipassana-tutorial) or press C-c M-p, or just
;; evaluate things from this buffer: SLIME and SLY use the buffer's package.
(defpackage #:vipassana-tutorial
  (:use #:common-lisp
        #:vipassana))

(in-package #:vipassana-tutorial)

;;; Three small helpers.  They are ours, not the library's.

(defun seed (n)
  "Make the random numbers repeatable: (seed 1) before an example gives the same
results every time (SBCL)."
  #+sbcl (setf *random-state* (sb-ext:seed-random-state n))
  #-sbcl (declare (ignore n))
  n)

(defun draws (dist n)
  "A list of N independent draws from the distribution DIST."
  (loop :repeat n :collect (draw dist)))

(defun dvec (list)
  "A vector of double floats from a list of numbers.  The library computes fastest,
and the $ operations insist on this type, for data that are arrays."
  (make-array (length list) :element-type 'double-float
                            :initial-contents (mapcar (lambda (x) (float x 1d0)) list)))

;;; TRY, the macro that keeps the examples quiet when the file is loaded.

(defvar *echo-start* 0 "When the example now running started.")

(defun %echo-form (form)
  "Print FORM the way a REPL transcript shows it."
  (let ((*print-right-margin* 78) (*print-case* :downcase)
        (*package* (find-package '#:vipassana-tutorial)))
    (format t "~&~%>> ~s~%" form)
    (finish-output)
    (setf *echo-start* (get-internal-real-time))))

(defun %echo-values (&rest values)
  "Print VALUES after a form (and the time it took, if that was long) and return them."
  (let ((*print-right-margin* 78) (*print-case* :downcase)
        (*print-length* 40) (*print-level* 6) (*package* (find-package '#:vipassana-tutorial))
        (seconds (/ (- (get-internal-real-time) *echo-start*) internal-time-units-per-second)))
    (if values
        (dolist (v values) (format t "=> ~s~%" v))
        (format t "=> (no values)~%"))
    (when (>= seconds 3) (format t "   [~d seconds]~%" (round seconds)))
    (finish-output))
  (values-list values))

(defmacro try (&body examples)
  "A group of examples.  Loading or compiling the file skips them.  Evaluating the
(TRY ...) form itself, for example with C-c C-c, runs every example in order and
echoes each with its value.  Evaluate an example on its own with C-x C-e after its
last parenthesis; it is an ordinary form."
  (if (or (member :vipassana-tutorial-run *features*)
          (not (or *compile-file-truename* *load-truename*)))
      `(progn ,@(loop :for e :in examples
                      :collect `(progn (%echo-form ',e)
                                      (multiple-value-call #'%echo-values ,e))))
      nil))

;;; ==================================================================
;;; LESSON 1.  Distributions are objects you can draw from
;;; ==================================================================
;;;
;;; Probabilistic programming starts from a simple idea: a random variable is
;;; a value you can draw, and its distribution is an object that knows how to
;;; draw it and how likely each value is.  In Vipassana a distribution is a
;;; CLOS object made by a constructor with the familiar name.  Two generic
;;; functions work on every one of them:
;;;
;;;    (draw dist)            a random value
;;;    (log-pdf dist x)       the log of the density (or probability) of x
;;;
;;; Evaluate the examples below one at a time.

(try
  ;; A standard normal.  DRAW gives a different number every time.
  (draw (normal 0 1))

  ;; The log density of a standard normal at 0 is -log(sqrt(2 pi)) = -0.9189.
  (log-pdf (normal 0 1) 0)

  ;; DRAWS is our helper: a list of independent draws.  With enough of them the
  ;; sample resembles the distribution, which is how you check a distribution
  ;; you do not know well.  MEAN and VARIANCE work on lists of numbers.
  (let ((xs (draws (normal 10 2) 5000)))
    (list (mean xs) (sqrt (variance xs))))

  ;; QUANTILE gives sample quantiles; a normal(0,1) has median 0 and 97.5%
  ;; point 1.96.
  (let ((xs (draws (normal 0 1) 5000)))
    (list (quantile xs 0.5d0) (quantile xs 0.975d0))))

;;; Discrete distributions give numbers, symbols, or T and NIL:

(try
  ;; FLIP is a coin that comes up T with the given probability, NIL otherwise.
  (draws (flip 0.3) 10)

  ;; CATEGORICAL takes an alist of (outcome . weight); the outcomes can be any
  ;; Lisp object.  Weights can be exact rationals, and then so are the results.
  (draws (categorical '((:rain . 1/5) (:cloud . 2/5) (:sun . 2/5))) 8)

  ;; UNIFORM-DIST picks uniformly from a list.
  (draws (uniform-dist '(1 2 3 4 5 6)) 10)

  ;; BINOMIAL (n trials, probability p) and POISSON (rate) give counts.
  (list (draw (binomial 10 0.3d0)) (draw (poisson 4)))

  ;; FREQUENCIES turns a list of outcomes into an alist (outcome . fraction).
  (frequencies (draws (flip 0.3d0) 2000)))

;;; Discrete distributions also know their support and their probabilities
;;; exactly (SUPPORT and DENSITY).  We need this in Lesson 3.

(try
  (support (categorical '((:rain . 1/5) (:cloud . 2/5) (:sun . 2/5))))
  (density (flip 1/4) t)
  (density (binomial 3 1/2) 2))

;;; Continuous families you will meet in this file: NORMAL, BETA, GAMMA,
;;; EXPONENTIAL, HALF-NORMAL, HALF-CAUCHY, LOGNORMAL, STUDENT-T, UNIFORM-CONTINUOUS
;;; (all take plain numbers), and multivariate ones (Lesson 14).
;;;
;;; EXERCISE: draw 5000 values from (beta 2 5) and check that the mean is
;;; near 2/7, then from (gamma 3 2) and (exponential 0.5): guess what the mean
;;; of each should be from the arguments, then check.  The reference manual
;;; (docs/vipassana-reference.pdf) gives each parametrisation.

;;; ==================================================================
;;; LESSON 2.  A model is an ordinary function
;;; ==================================================================
;;;
;;; A model describes how the data could have been generated.  In Vipassana
;;; you write it as a Lisp function with DEFQUERY (which is DEFUN under another
;;; name) and use two operators inside it:
;;;
;;;    (sample dist)          introduce a random variable with this
;;;                           distribution: "this value is unknown"
;;;    (observe dist value)   "the value VALUE was observed, and it came from
;;;                           dist": this is how data enter the model
;;;
;;; The result of the function is whatever you want to know about.  Outside
;;; DOQUERY, SAMPLE just draws and OBSERVE does nothing, so a model is also a
;;; simulator.  Running it forward like this is called a prior predictive
;;; simulation and is a good way to check that a model says sensible things
;;; before it sees any data.

;; The model: pick a coin bias from a uniform prior, then flip the coin n times.
(defquery coin-simulator (n)
  (let* ((theta (sample (beta 1 1)))                 ; unknown bias, uniform on (0,1)
         (flips (loop :repeat n :collect (sample (flip theta)))))
    (list theta (count t flips))))                   ; the bias and the number of heads

(try
  ;; Each call is one imagined world: a bias and the heads it produced.
  (coin-simulator 10)
  (loop :repeat 6 :collect (coin-simulator 10))

  ;; With a uniform prior on the bias, the number of heads in 10 flips is
  ;; uniform on 0..10.  Check by simulation: each count should be near 1/11.
  (sort (frequencies (loop :repeat 4400 :collect (second (coin-simulator 10))))
        #'< :key #'car))

;;; Read the model again.  There is no probability calculus in it: it is a
;;; recipe.  Inference is the opposite direction: given the number of heads,
;;; what was the bias?  The next lessons run that direction, with four
;;; algorithms of increasing power.  You choose one with the first argument of
;;; DOQUERY:
;;;
;;;    (doquery :algorithm 'model-name (list arg1 arg2 ...) :keyword options)
;;;
;;; It returns the samples (or a distribution) and a second value of statistics.

;;; ==================================================================
;;; LESSON 3.  Conditioning, exactly: :ENUMERATE
;;; ==================================================================
;;;
;;; When every SAMPLE is from a distribution with a finite support, the
;;; computer can run the model along every possible path, weigh each path by
;;; its probability (and by the OBSERVE terms), and add up: that is exact
;;; inference, called :ENUMERATE.  It is the paper "Probabilistic Functional
;;; Programming" (Erwig and Kollmansberger) in one keyword.  Use rational
;;; probabilities (1/6, not 0.1667) and the answers are exact fractions.
;;;
;;; DOQUERY :ENUMERATE returns three values: the posterior as an alist
;;; (value . probability), the probability of the evidence (the total weight of
;;; all paths that survived the observations), and the number of paths.
;;; PROB (probability of a condition) and EXPECT (mean of a function) read the
;;; alist, and SHOW prints it.

(defparameter *die* (uniform-dist '(1 2 3 4 5 6)))

(defquery two-dice ()
  (+ (sample *die*) (sample *die*)))

(try
  ;; The distribution of the sum of two dice.
  (show (doquery :enumerate #'two-dice '()) :sort-by #'<)

  ;; Exact probability of a 7: 1/6.
  (prob (lambda (s) (= s 7)) (doquery :enumerate #'two-dice '())))

;;; Observing data: the diagnostic test.  A disease affects 1 person in 100.  A
;;; test is positive for 90% of sick people and for 10% of healthy people.  You
;;; test positive.  How likely are you to be sick?  Most people guess about
;;; 90%.  The model:

(defquery disease-test ()
  (let ((sick (sample (flip 1/100))))
    ;; The test result is observed to be positive (T).  Its probability
    ;; depends on whether you are sick.
    (observe (flip (if sick 9/10 1/10)) t)
    sick))

(try
  ;; The posterior: P(sick | positive) = 1/12, about 8%.  The second value is
  ;; the probability of a positive test, 27/250.
  (doquery :enumerate #'disease-test '())
  (show (doquery :enumerate #'disease-test '())))

;;; The same machinery handles puzzles that have caused long arguments.  Monty
;;; Hall: a prize is behind one of three doors, you pick one, the host (who
;;; knows) opens another door with no prize, and you may switch.  Note that
;;; this model has no OBSERVE: the host's rule is part of the simulation.

(defquery monty-hall (strategy)
  (let* ((doors '(1 2 3))
         (prize (sample (uniform-dist doors)))
         (choice (sample (uniform-dist doors)))
         ;; the host opens a door that is neither your choice nor the prize
         (opened (sample (uniform-dist
                          (remove-if (lambda (d) (member d (list prize choice))) doors))))
         (final (ecase strategy
                  (:stay choice)
                  (:switch (find-if (lambda (d) (not (member d (list choice opened))))
                                    doors)))))
    (if (eql final prize) :win :lose)))

(try
  (show (doquery :enumerate #'monty-hall '(:stay)))     ; wins 1/3 of the time
  (show (doquery :enumerate #'monty-hall '(:switch))))  ; wins 2/3 of the time

;;; CONSTRAIN is OBSERVE for a yes-or-no fact: runs where the condition is
;;; false are thrown away.  "A family has two children; at least one is a
;;; boy.  How likely are two boys?"  1/3, not 1/2:

(defquery two-children ()
  (let ((a (sample (uniform-dist '(:boy :girl))))
        (b (sample (uniform-dist '(:boy :girl)))))
    (constrain (or (eq a :boy) (eq b :boy)))
    (list a b)))

(try
  (show (doquery :enumerate #'two-children '())))

;;; The limit of :ENUMERATE is plain: the number of paths grows with every
;;; SAMPLE (ten fair coins make 1024 paths, a hundred make about 10^30
;;; paths) and continuous variables have no finite support.
;;; EXERCISE: add a third die to TWO-DICE and look at the third value of
;;; DOQUERY, the number of paths.

;;; ==================================================================
;;; LESSON 4.  Conditioning by weighting: :IMPORTANCE, and why it is not enough
;;; ==================================================================
;;;
;;; :ENUMERATE cannot handle a continuous variable such as the coin bias of
;;; Lesson 2.  The simplest approximate method is likelihood weighting
;;; (importance sampling): run the model forward many times, drawing every
;;; SAMPLE from its prior, and give each run a weight equal to the likelihood of
;;; the observations in that run.  A run in which the observed data were very
;;; unlikely gets a tiny weight.  The result is again an alist (value . weight),
;;; normalised, so PROB, EXPECT and SHOW apply to it.
;;;
;;; The model is the coin of Lesson 2 with the data observed: 15 heads in 50
;;; flips, written with one BINOMIAL instead of fifty FLIPs.  With a uniform
;;; prior the exact posterior is Beta(16, 36), mean 16/52 = 0.3077.

(defquery coin-posterior (heads flips)
  (let ((theta (sample (beta 1 1))))
    (observe (binomial flips theta) heads)      ; "heads" out of "flips" were seen
    theta))

(defun weights-ess (d)
  "The effective number of samples in a weighted sample D, 1 / sum of squared
weights: N when the weights are equal, near 1 when one run has all the weight."
  (/ 1d0 (reduce #'+ d :key (lambda (e) (expt (cdr e) 2)))))

(try
  (seed 1)
  ;; The same disease test as in Lesson 3, now by weighting: close to 1/12.
  (prob #'identity (doquery :importance #'disease-test '() :samples 20000))

  ;; The coin: posterior mean near 0.3077.
  (expect #'identity (doquery :importance #'coin-posterior '(15 50) :samples 20000))

  ;; Now the trouble.  Of the 20000 runs, how many "count"?  The more data,
  ;; the more peaked the likelihood and the fewer prior draws land in it.
  (weights-ess (doquery :importance #'coin-posterior '(15 50) :samples 20000))
  (weights-ess (doquery :importance #'coin-posterior '(150 500) :samples 20000))
  (weights-ess (doquery :importance #'coin-posterior '(1500 5000) :samples 20000)))

;;; Every tenfold increase in data cuts the effective sample by roughly a factor
;;; of three (the posterior narrows like 1 / sqrt(n), and so does the part of
;;; the prior it occupies).  With one parameter that is tolerable.  With k
;;; parameters the posterior fills a fraction of the prior that shrinks like
;;; n^(-k/2), and with ten parameters importance sampling from the prior is
;;; hopeless.  We need a method that moves towards the region where the
;;; posterior lives.

;;; ==================================================================
;;; LESSON 5.  Markov chain Monte Carlo: :LMH, and a grid to check it against
;;; ==================================================================
;;;
;;; :LMH is "lightweight Metropolis-Hastings" (Wingate, Stuhlmuller and Goodman).
;;; Every SAMPLE in a run has an address, and a run is the list of values at
;;; those addresses.  The chain proposes a change to ONE address (a draw from
;;; the prior, or a small random step), reruns the model with the other values
;;; kept, and accepts or rejects the new run by the Metropolis-Hastings ratio.
;;; It works for any model, discrete or continuous, in which only SAMPLE is
;;; random; it is slow to mix when there are many parameters.
;;;
;;; DOQUERY returns two values: the list of samples (here the returned value of
;;; the model for each iteration, so a list of numbers) and a property list of
;;; statistics.  :BURN-IN iterations at the start are discarded; the chain
;;; needs them to forget its starting point.

(try
  (seed 1)
  (multiple-value-bind (samples stats)
      (doquery :lmh #'coin-posterior '(15 50) :samples 5000 :burn-in 1000)
    ;; exact: mean 0.3077, sd 0.0634
    (list :mean (mean samples)
          :sd (sqrt (variance samples))
          :acceptance (getf stats :acceptance)))

  ;; SUMMARIZE-SAMPLES prints a table: mean, sd, quantiles, effective sample
  ;; size and R-hat (explained in Lesson 6).
  (summarize-samples (doquery :lmh #'coin-posterior '(15 50) :samples 5000 :burn-in 1000)
                     :names '("theta"))

  ;; Intervals.  CREDIBLE-INTERVAL cuts equal tails; HPD-INTERVAL gives the
  ;; shortest interval with the given mass.  Both return two values.  The exact
  ;; central 95% interval of Beta(16,36) is about [0.191, 0.438].
  (let ((samples (doquery :lmh #'coin-posterior '(15 50) :samples 5000 :burn-in 1000)))
    (list :equal-tails (multiple-value-list (credible-interval samples 0.95d0))
          :hpd (multiple-value-list (hpd-interval samples 0.95d0))))

  ;; A question the posterior answers directly: how probable is it that the
  ;; coin favours heads, P(theta > 0.5)?  Exactly: 0.0023.
  (let ((samples (doquery :lmh #'coin-posterior '(15 50) :samples 5000 :burn-in 1000)))
    (/ (count-if (lambda (x) (> x 0.5d0)) samples) (length samples) 1d0)))

;;; A check you can always do: compare with a grid.  Replace the continuous
;;; bias by one that takes the values 0.01, 0.02, ..., 0.99, each equally
;;; likely, and the model is discrete again, so :ENUMERATE applies.  This is
;;; the method of the book "Think Bayes", and it is a handy way to test a
;;; sampler on a small model.

(defquery coin-on-a-grid (grid heads flips)
  (let ((theta (sample (uniform-dist grid))))
    (observe (binomial flips theta) heads)
    theta))

(defparameter *grid* (loop :for i :from 1 :to 99 :collect (/ i 100d0)))

(try
  (let ((d (doquery :enumerate #'coin-on-a-grid (list *grid* 15 50))))
    (list :mean (float (expect #'identity d))
          :interval (multiple-value-list (dist-interval d 0.95d0)))))

;;; EXERCISE: change the data to 3 heads in 4 flips, and compare the posteriors
;;; of the three methods.  Then use a prior that believes the coin is nearly
;;; fair, (beta 20 20), in COIN-POSTERIOR: what do 15 heads in 50 say now?

;;; ==================================================================
;;; LESSON 6.  Continuous parameters, chains and diagnostics; HMC and NUTS
;;; ==================================================================
;;;
;;; A real analysis has several continuous parameters.  The classic example:
;;; a sample of measurements from a normal distribution with unknown mean and
;;; unknown standard deviation.  Our data are 40 simulated heights in cm
;;; (true mean 170, true sd 8, so we can see how well the analysis recovers
;;; them).  WITH-SEED makes the simulation repeatable.

(defmacro with-seed ((n) &body body)
  "Run BODY with a private random state seeded with N (SBCL), so that simulated
data are the same on every machine and every run."
  #+sbcl `(let ((*random-state* (sb-ext:seed-random-state ,n))) ,@body)
  #-sbcl (progn n `(progn ,@body)))

(defparameter *heights*
  (with-seed (2) (dvec (draws (normal 170 8) 40)))
  "Simulated heights: 40 draws from a normal(170, 8).")

;; Priors: the mean is somewhere around 170 give or take 30; the standard
;; deviation is positive, probably below 40.  The likelihood is written once for
;; the whole vector with IID ("independent and identically distributed"): the
;; observed vector is a draw of 40 independent normals.  The query returns the
;; parameters, so those are what the samples are.
(defquery normal-model (ys)
  (let ((mu (sample (normal 170 30)))
        (sigma (sample (half-normal 20))))
    (observe (iid (normal mu sigma) (length ys)) ys)
    (list mu sigma)))

(try
  ;; Sample mean and sd of the data, for comparison.
  (list :mean (mean (coerce *heights* 'list))
        :sd (sqrt (variance (coerce *heights* 'list))))

  ;; One chain of LMH.  Each sample is the list (mu sigma).
  (seed 3)
  (summarize-samples (doquery :lmh #'normal-model (list *heights*) :samples 4000 :burn-in 1000)
                     :names '("mu" "sigma")))

;;; MCMC samples are correlated, so 4000 samples carry less information than
;;; 4000 independent draws.  The "n_eff" column of the table is the effective
;;; sample size, the equivalent number of independent draws.  And a single
;;; chain cannot tell you whether it has converged.  The standard check is to
;;; run several chains from different starting points and compare them:
;;; R-hat (split R-hat) is the ratio of the total spread to the within-chain
;;; spread, 1.00 when the chains agree; above 1.01 do not trust the run.
;;; DOQUERY-CHAINS runs several chains and SUMMARIZE-CHAINS reads them.

(try
  (seed 4)
  (multiple-value-bind (chains stats)
      (doquery-chains :lmh #'normal-model (list *heights*)
                      :chains 4 :samples 2000 :burn-in 1000)
    (declare (ignore stats))
    (summarize-chains chains :names '("mu" "sigma"))))

;;; Metropolis-Hastings moves one site at a time by small steps, so its chains
;;; wander slowly.  Hamiltonian Monte Carlo (:HMC) and the No-U-Turn sampler
;;; (:NUTS) use the GRADIENT of the log posterior to make long, informed moves.
;;; The gradient comes from automatic differentiation: Vipassana differentiates
;;; your query itself, as long as it uses the $ operations of Lesson 7 or the
;;; distributions (which do).  You write nothing new.  Positive and bounded
;;; parameters (like sigma) are moved on a transformed scale (log, logit), and
;;; the sampler adapts its step size and a mass matrix during burn-in.
;;; :NUTS also chooses the length of each trajectory by itself.  It is the
;;; default choice for continuous models.

(try
  (seed 4)
  (multiple-value-bind (chains stats)
      (doquery-chains :nuts #'normal-model (list *heights*)
                      :chains 4 :samples 1000 :burn-in 1000)
    (summarize-chains chains :names '("mu" "sigma"))
    ;; The statistics of a NUTS chain: acceptance rate of the proposals, the
    ;; adapted step size, the mean number of leapfrog steps per iteration, and
    ;; DIVERGENCES, trajectories that went numerically wrong.  Any number above
    ;; zero deserves attention (Lesson 8).
    (list :acceptance (getf (first stats) :acceptance)
          :step-size (getf (first stats) :step-size)
          :leapfrog-steps (getf (first stats) :leapfrog-steps)
          :divergences (getf (first stats) :divergences)
          :gradient (getf (first stats) :gradient))))

;;; Compare the n_eff columns: 1000 NUTS draws are worth several times more
;;; than 2000 LMH draws, and the gap widens quickly as parameters are added.
;;; Use :LMH when the model has discrete structure that NUTS cannot handle or
;;; when you cannot differentiate it; use :NUTS otherwise.
;;;
;;; Questions about the posterior are answered from the samples.

(try
  (seed 5)
  (let ((samples (doquery :nuts #'normal-model (list *heights*) :samples 4000 :burn-in 1000)))
    (list
     ;; The probability that the true mean is above 170.
     :p-mu>170 (/ (count-if (lambda (s) (> (first s) 170)) samples) (length samples) 1d0)
     ;; A 90% interval for the coefficient of variation, sigma / mu: a function
     ;; of two parameters, computed draw by draw.  The uncertainty of the
     ;; combination takes care of itself.
     :cv-interval (multiple-value-list
                   (credible-interval (mapcar (lambda (s) (/ (second s) (first s))) samples)
                                      0.9d0))
     ;; A posterior predictive draw: the height of a NEW person.  For each
     ;; posterior sample, simulate one person from normal(mu, sigma).  This is
     ;; wider than the posterior of mu, because it includes the variation
     ;; between people.
     :new-person-90%
     (let ((new (mapcar (lambda (s) (draw (normal (first s) (second s)))) samples)))
       (list (quantile new 0.05d0) (quantile new 0.95d0))))))

;;; EXERCISE: change *HEIGHTS* to only the first five values
;;; (subseq *heights* 0 5) and watch the posterior of mu and sigma widen.
;;; Then try a very different prior for mu, (normal 0 1000), and then a
;;; (normal 100 1), and see how much the data and how much the prior decide.

;;; ==================================================================
;;; LESSON 7.  Regression, and vectors with the $ operations
;;; ==================================================================
;;;
;;; Linear regression is the workhorse model: y = alpha + beta x + noise.
;;; Our data are 50 points simulated from y = 1 + 2 x with noise sd 0.5, so the
;;; right answer is known: alpha = 1, beta = 2, sigma = 0.5.

(defparameter *line-data*
  (with-seed (3)
    (let* ((xs (dvec (loop :repeat 50 :collect (- (random 4d0) 2d0))))
           (ys (dvec (map 'list (lambda (x) (+ 1 (* 2 x) (* 0.5d0 (draw (normal 0 1)))))
                          xs))))
      (list xs ys)))
  "(xs ys), two vectors of 50 numbers.")

;;; THE $ OPERATIONS.  A model for NUTS must be differentiable, and the library
;;; differentiates your code automatically.  For that to work, arithmetic on
;;; parameters is written with the $ operations: $+ $- $* $/ $exp $log $sqrt
;;; $sin $dot $sum $matvec $matmul $solve ... On plain numbers they behave
;;; exactly like the Common Lisp functions; on vectors and matrices they work
;;; element by element (with a number combined with every element); and on the
;;; special values the differentiator passes in, they record how to compute
;;; derivatives.  Use them on vectors of data too.  Data vectors should be
;;; DOUBLE-FLOAT arrays, which DVEC makes.

(try
  ($+ 1 2)                                    ; 3, as with +
  ($* 2 (dvec '(1 2 3)))                      ; #(2.0 4.0 6.0): a number times a vector
  ($+ (dvec '(1 2 3)) (dvec '(10 20 30)))     ; elementwise sum
  ($exp (dvec '(0 1)))                        ; elementwise exp
  ($dot (dvec '(1 2 3)) (dvec '(4 5 6)))      ; inner product, 32.0
  ($sum (dvec '(1 2 3)))                      ; 6.0
  ($matvec ($matrix '((1 2) (3 4))) (dvec '(1 1))))   ; matrix times vector

;; The regression model.  XS and YS are vectors; the mean of every observation
;; is computed in one vectorised expression, and OBSERVE of a NORMAL whose
;; parameters are vectors means "each y_i comes from its own normal".
(defquery linear-regression (xs ys)
  (let* ((alpha (sample (normal 0 10)))
         (beta (sample (normal 0 10)))
         (sigma (sample (half-normal 5))))
    (observe (normal ($+ alpha ($* beta xs)) sigma) ys)
    (list alpha beta sigma)))

(defun least-squares-line (xs ys)
  "Intercept and slope of the least-squares line, for comparison."
  (let* ((n (length xs)) (mx (/ (reduce #'+ xs) n)) (my (/ (reduce #'+ ys) n))
         (sxy (loop :for x :across xs :for y :across ys :sum (* (- x mx) (- y my))))
         (sxx (loop :for x :across xs :sum (expt (- x mx) 2)))
         (b (/ sxy sxx)))
    (list :alpha (- my (* b mx)) :beta b)))

(try
  (least-squares-line (first *line-data*) (second *line-data*))

  (seed 6)
  (multiple-value-bind (chains stats)
      (doquery-chains :nuts #'linear-regression *line-data* :chains 4 :samples 1000 :burn-in 1000)
    (summarize-chains chains :names '("alpha" "beta" "sigma"))
    ;; :GRADIENT says how the gradient was computed.
    (getf (first stats) :gradient)))

;;; The posterior means sit near the least-squares answer (with a vague prior
;;; they must) and near the truth (1, 2, 0.5); the posterior also tells you
;;; how uncertain each is, and what values of (alpha, beta) are jointly
;;; plausible.  The line's uncertainty at a new x, for example x = 1:

(try
  (seed 6)
  (let* ((samples (doquery :nuts #'linear-regression *line-data* :samples 2000 :burn-in 1000))
         ;; the mean at x = 1 for every posterior draw, and a new observation there
         (means (mapcar (lambda (s) (+ (first s) (second s))) samples))
         (new (mapcar (lambda (s) (draw (normal (+ (first s) (second s)) (third s)))) samples)))
    (list :mean-at-1 (list (quantile means 0.05d0) (quantile means 0.95d0))
          :new-obs-at-1 (list (quantile new 0.05d0) (quantile new 0.95d0)))))

;;; The second interval is wider: it adds the noise of one observation to the
;;; uncertainty about the line.
;;;
;;; WHAT IF YOU USE PLAIN + AND * ON PARAMETERS?  The query still runs and the
;;; answer is right, because the library notices that its automatic
;;; differentiation cannot see through the plain Lisp arithmetic and switches
;;; to a slower method (complex-step differentiation, then finite differences).
;;; It reports the method in :GRADIENT.  This version loops over lists:

(defquery linear-regression-slow (xs ys)
  (let ((alpha (sample (normal 0 10)))
        (beta (sample (normal 0 10)))
        (sigma (sample (half-normal 5))))
    (loop :for x :across xs
          :for y :across ys
          :do (observe (normal (+ alpha (* beta x)) sigma) y))      ; plain + and *
    (list alpha beta sigma)))

(try
  (seed 6)
  (multiple-value-bind (samples stats)
      (doquery :nuts #'linear-regression-slow *line-data* :samples 300 :burn-in 300)
    (list :posterior-mean-beta (mean (mapcar #'second samples))
          :gradient (getf stats :gradient))))

;;; With a few dozen points you will hardly notice; with thousands of points and
;;; several parameters the difference is large.  Whole-vector expressions with $ operations are the
;;; fast path.  The same holds for the distributions: NORMAL, BETA, BINOMIAL,
;;; FLIP, POISSON and STUDENT-T accept vector arguments and then represent one
;;; independent distribution per element.
;;;
;;; MANY PREDICTORS.  With several predictors the model is a matrix product:
;;; y = X beta + noise, where X has one row per observation and one column per
;;; predictor.  The prior on the whole coefficient vector is one SAMPLE of an
;;; IID vector.  Here 100 observations and three predictors, true coefficients
;;; (0.5, -1, 2), intercept 3, noise sd 1.

(defparameter *multi-data*
  (with-seed (8)
    (let* ((rows (loop :repeat 100 :collect (loop :repeat 3 :collect (draw (normal 0 1)))))
           (truth (dvec '(0.5 -1 2)))
           (x ($matrix rows))
           (ys (dvec (loop :for row :in rows
                           :collect (+ 3 (loop :for v :in row :for b :across truth :sum (* v b))
                                      (draw (normal 0 1)))))))
      (list x ys)))
  "(X y): X a 100 by 3 matrix, y a vector of 100.")

(defquery multiple-regression (x ys)
  (let* ((alpha (sample (normal 0 10)))
         (beta (sample (iid (normal 0 5) 3)))                 ; a vector of 3 coefficients
         (sigma (sample (half-normal 5))))
    (observe (normal ($+ alpha ($matvec x beta)) sigma) ys)
    ;; SUMMARIZE-CHAINS wants a flat list of numbers, so the vector BETA is
    ;; spread out: the result is (alpha sigma beta1 beta2 beta3).
    (list* alpha sigma (coerce beta 'list))))

(try
  ;; Least squares by the normal equations, (X'X) b = X'y, with a column of
  ;; ones prepended.  The library's $SOLVE solves a linear system.  The
  ;; intercept is the first coefficient.
  (let* ((x (first *multi-data*)) (ys (second *multi-data*))
         (xa ($matrix (loop :for i :below 100
                            :collect (list* 1d0 (loop :for j :below 3 :collect (aref x i j))))))
         (xt ($transpose xa)))
    ($solve ($matmul xt xa) ($matvec xt ys)))

  ;; The posterior.  The true values are alpha 3, beta (0.5 -1 2), sigma 1.
  (seed 9)
  (summarize-chains
   (doquery-chains :nuts #'multiple-regression *multi-data* :chains 4 :samples 1000 :burn-in 1000)
   :names '("alpha" "sigma" "beta1" "beta2" "beta3")))

;;; EXERCISE: replace the prior on BETA by (iid (normal 0 0.1) 3), a prior
;;; that is sure the coefficients are small, and see them shrink towards zero.
;;; That is ridge regression.  Replace the normal likelihood by a Student-t
;;; (Lesson 9) to make the fit robust to outliers.

;;; ==================================================================
;;; LESSON 8.  Hierarchical models, and the funnel
;;; ==================================================================
;;;
;;; Often the data come in groups: schools, patients, players, regions.  Fit
;;; each group alone and the small groups are noisy; pool everything and you
;;; ignore real differences.  A hierarchical model sits in between: each group
;;; has its own parameter, and the group parameters come from a common
;;; distribution whose centre and spread are also unknown and learned.  Small
;;; groups borrow strength from the others ("partial pooling" or "shrinkage").
;;;
;;; The standard example, from Bayesian Data Analysis, chapter 5: the effect
;;; of coaching on SAT scores in eight schools.  For each school we have the
;;; estimated effect y_j and its standard error s_j, assumed known.
;;;
;;;    y_j ~ normal(theta_j, s_j)        theta_j ~ normal(mu, tau)
;;;    mu ~ normal(0, 50)                tau ~ half-cauchy(5)

(defparameter *schools-y* '(28d0 8d0 -3d0 7d0 -1d0 1d0 18d0 12d0))
(defparameter *schools-s* '(15d0 10d0 16d0 11d0 9d0 11d0 10d0 18d0))

;; The model exactly as written above ("centred" parametrisation).  The query
;; returns mu, tau and the eight thetas.
(defquery schools-centred (ys sigmas)
  (let* ((mu (sample (normal 0 50)))
         (tau (sample (half-cauchy 5)))
         (thetas (loop :for y :in ys
                       :for s :in sigmas
                       :collect (let ((theta (sample (normal mu tau))))
                                 (observe (normal theta s) y)
                                 theta))))
    (list* mu tau thetas)))

;; The same model with the group effects written as mu + tau * z, z standard
;; normal ("non-centred").  NONCENTERED (mu sigma) is a macro that does it.
(defquery schools-noncentred (ys sigmas)
  (let* ((mu (sample (normal 0 50)))
         (tau (sample (half-cauchy 5)))
         (thetas (loop :for y :in ys
                       :for s :in sigmas
                       :collect (let ((theta (noncentered mu tau)))
                                 (observe (normal theta s) y)
                                 theta))))
    (list* mu tau thetas)))

(defparameter *school-names*
  '("mu" "tau" "theta1" "theta2" "theta3" "theta4" "theta5" "theta6" "theta7" "theta8"))

(try
  ;; The non-centred model.  Look at the theta rows: school 1 has an observed
  ;; effect of 28, but its theta has a posterior mean of only about 9, pulled
  ;; strongly towards mu (about 8): shrinkage.  That effect is noisy (s = 15),
  ;; and the other schools suggest that the true effects are not far apart.
  ;; Tau, the spread between schools, is small and very uncertain.
  (seed 10)
  (multiple-value-bind (chains stats)
      (doquery-chains :nuts #'schools-noncentred (list *schools-y* *schools-s*)
                      :chains 4 :samples 1000 :burn-in 1000)
    (summarize-chains chains :names *school-names*)
    (list :divergences (mapcar (lambda (s) (getf s :divergences)) stats))))

;;; THE FUNNEL.  Now run the centred form.  When tau is small the thetas must
;;; all be close to mu, a narrow neck; when tau is large they can spread out, a
;;; wide mouth.  The posterior has the shape of a funnel, and a sampler with
;;; one step size cannot be right at both ends: it is either too bold for the
;;; neck (the trajectory leaves the funnel, which shows up as a DIVERGENCE) or
;;; too timid for the mouth.  Samples then miss the neck, where small tau lives,
;;; and the posterior of tau comes out biased upwards: the analysis looks
;;; fine and is wrong.  Divergences are the warning.  Count them:

(try
  (seed 10)
  (multiple-value-bind (chains stats)
      (doquery-chains :nuts #'schools-centred (list *schools-y* *schools-s*)
                      :chains 4 :samples 1000 :burn-in 1000)
    (summarize-chains chains :names *school-names*)
    (list :divergences (mapcar (lambda (s) (getf s :divergences)) stats))))

;;; The centred run typically shows divergences, lower n_eff for tau and a
;;; posterior for tau that places less mass near zero than the non-centred
;;; run: compare the 2.5% and 25% columns of the tau rows.  Writing
;;; theta = mu + tau * z removes the dependence of the sampled variable on tau,
;;; so the geometry is a plain bowl.  Rules of thumb:
;;;
;;;   - many groups with plenty of data each: centred is fine;
;;;   - few data per group, or tau possibly near zero: use NONCENTERED;
;;;   - whichever you use, check DIVERGENCES, R-hat and n_eff.
;;;
;;; EXERCISE: make the schools' standard errors ten times smaller (every
;;; s_j divided by 10) so that the data speak loudly, and compare the centred
;;; and non-centred runs again.  Then multiply them by ten and compare.

;;; ==================================================================
;;; LESSON 9.  Comparing models: WAIC and LOO
;;; ==================================================================
;;;
;;; Which model predicts new data better?  Cross-validation answers it
;;; directly: hold out each observation, fit on the rest, and score the
;;; held-out one by its predictive density.  Doing that n times is expensive,
;;; so Vipassana offers two cheap approximations built from a single fit:
;;; WAIC and Pareto-smoothed importance sampling LOO (leave-one-out).  Both
;;; need the log-likelihood of every observation at every posterior draw,
;;; which DOQUERY records when you give :POINTWISE T.  The score is ELPD, the
;;; expected log predictive density, where higher is better.
;;;
;;; The example: 30 measurements, 29 from a standard normal and one gross
;;; outlier (8).  We compare a normal model with a Student-t model with 4
;;; degrees of freedom, which has heavier tails.

(defparameter *outlier-data*
  (with-seed (5)
    (dvec (append (draws (normal 0 1) 29) (list 8d0))))
  "30 numbers, the last an outlier.")

(defquery location-normal (ys)
  (let ((mu (sample (normal 0 10)))
        (sigma (sample (half-normal 5))))
    (observe (iid (normal mu sigma) (length ys)) ys)
    (list mu sigma)))

(defquery location-student (ys)
  (let ((mu (sample (normal 0 10)))
        (sigma (sample (half-normal 5))))
    (observe (iid (student-t 4 mu sigma) (length ys)) ys)
    (list mu sigma)))

(try
  ;; Fit both models, recording the pointwise log-likelihoods, then score them.
  (seed 11)
  (let* ((fit-n (multiple-value-list         ; (samples statistics)
                 (doquery :nuts #'location-normal (list *outlier-data*)
                          :samples 2000 :burn-in 1000 :pointwise t)))
         (fit-t (multiple-value-list
                 (doquery :nuts #'location-student (list *outlier-data*)
                          :samples 2000 :burn-in 1000 :pointwise t)))
         (loo-n (loo (second fit-n)))
         (loo-t (loo (second fit-t))))
    (list
     ;; The outlier drags the normal model's mean towards it and inflates its
     ;; sigma; the t model shrugs it off.  (mu sigma), posterior means:
     :normal (list (mean (mapcar #'first (first fit-n)))
                   (mean (mapcar #'second (first fit-n))))
     :student (list (mean (mapcar #'first (first fit-t)))
                    (mean (mapcar #'second (first fit-t))))
     ;; ELPD-LOO: higher is better.  P-LOO is the effective number of
     ;; parameters (the normal model "spends" more of them on one point).
     ;; :N-BAD counts observations whose Pareto k exceeds 0.7, for which the
     ;; LOO estimate is unreliable: the outlier, in the normal model.  The
     ;; library also prints a warning about it.
     :normal-elpd (getf loo-n :elpd-loo)
     :normal-p-loo (getf loo-n :p-loo)
     :normal-n-bad (getf loo-n :n-bad)
     :student-elpd (getf loo-t :elpd-loo)
     :student-p-loo (getf loo-t :p-loo)
     ;; The difference in ELPD, student minus normal, and its standard error.
     ;; Positive means the t model predicts better.  A difference of two
     ;; standard errors or more is fairly convincing; much less is not.
     :difference (multiple-value-list (elpd-difference loo-t loo-n))
     ;; WAIC is read the same way, and usually agrees.
     :waic-normal (getf (waic (second fit-n)) :elpd-waic)
     :waic-student (getf (waic (second fit-t)) :elpd-waic))))

;;; WAIC and LOO agree on well-behaved models; LOO also tells you, through the
;;; Pareto k values, when it cannot be trusted.  When it cannot, LOO-REFIT
;;; refits the model without the troublesome observations, and KFOLD does honest
;;; k-fold cross-validation; see the reference manual.  Remember that these
;;; scores rank models on THIS data; with a small difference compared with its
;;; standard error, they cannot tell the models apart.

;;; ==================================================================
;;; LESSON 10.  Discrete unknowns: a change point
;;; ==================================================================
;;;
;;; So far the unknowns were continuous.  Models also have discrete unknowns:
;;; which of several explanations is true, how many groups there are, WHEN
;;; something happened.  Example: the number of support calls per day for 60
;;; days.  At some day the rate changed (a new release, say).  The rate before
;;; is lambda_1, after it is lambda_2, and the day of the change, tau, is
;;; unknown and discrete.  This is the first example of "Bayesian Methods for
;;; Hackers".  We simulate: rate 4 for the first 25 days, rate 11 after that.
;;;
;;;    lambda_1, lambda_2 ~ exponential (mean = the average count)
;;;    tau ~ uniform over the days
;;;    count_i ~ poisson(lambda_1) if i < tau, else poisson(lambda_2)

(defparameter *calls*
  (with-seed (12)
    ;; Counts must stay integers (not DVEC): POISSON gives zero probability to
    ;; a value such as 3.0d0 that is not an integer.
    (coerce (append (loop :repeat 25 :collect (draw (poisson 4)))
                    (loop :repeat 35 :collect (draw (poisson 11))))
            'vector))
  "Daily counts for 60 days; the rate changes after day 25 (days numbered from 0).")

(defquery change-point (counts)
  (let* ((n (length counts))
         (alpha (/ n (reduce #'+ counts)))               ; 1 / (average count)
         (lambda-1 (sample (exponential alpha)))
         (lambda-2 (sample (exponential alpha)))
         (tau (sample (uniform-dist (loop :for i :below n :collect i)))))   ; discrete!
    (dotimes (i n)
      (observe (poisson (if (< i tau) lambda-1 lambda-2)) (aref counts i)))
    (list lambda-1 lambda-2 tau)))

;;; NUTS cannot move a discrete variable by following a gradient, so Vipassana
;;; does the sensible thing: it updates the continuous sites (the two rates)
;;; with NUTS and each discrete site with a Gibbs step, drawn from its exact
;;; conditional distribution given everything else.  You change nothing in the
;;; model.  (:GIBBS alone would also work; :LMH works for everything but is
;;; slower.)

(try
  (seed 13)
  (let ((samples (doquery :nuts #'change-point (list *calls*) :samples 4000 :burn-in 1000)))
    (list
     ;; Posterior means of the two rates: near 4 and 11.
     :rates (list (mean (mapcar #'first samples)) (mean (mapcar #'second samples)))
     ;; The three most probable change days, with probabilities.  The truth is
     ;; day 25 (the first day of the new rate), but that day's count, 5, looks
     ;; more like the old rate than the new one, so most of the probability is
     ;; on day 26 and the rest on day 25: the data cannot say more than that.
     :tau (subseq (sort (frequencies (mapcar #'third samples)) #'> :key #'cdr) 0 3)
     ;; A question the model answers: by what factor did the rate grow?
     :ratio-interval (multiple-value-list
                      (credible-interval (mapcar (lambda (s) (/ (second s) (first s))) samples)
                                         0.9d0)))))

;;; A check.  This model is conjugate (a gamma-Poisson), so for each value of
;;; tau the rates can be integrated out in closed form, leaving the exact
;;; posterior of tau.  For a segment of m days with total count s, and an
;;; exponential(alpha) prior on its rate, the marginal likelihood is, up to a
;;; factor that does not depend on tau, alpha * s! / (m + alpha)^(s + 1).

(defun change-point-exact (counts)
  "The exact posterior of tau as an alist (tau . probability)."
  (let* ((n (length counts))
         (alpha (/ n (reduce #'+ counts))))
    (flet ((segment (from to)
             (let ((s (loop :for i :from from :below to :sum (aref counts i))) (m (- to from)))
               (- (+ (log alpha) (log-gamma (+ s 1))) (* (+ s 1) (log (+ m alpha)))))))
      (let* ((logs (loop :for tau :below n :collect (+ (segment 0 tau) (segment tau n))))
             (top (reduce #'max logs))
             (weights (mapcar (lambda (l) (exp (- l top))) logs))
             (total (reduce #'+ weights)))
        (loop :for tau :from 0 :for w :in weights :collect (cons tau (/ w total)))))))

(try
  ;; The three most probable days: the same as the sampler's, to within its noise.
  (subseq (sort (change-point-exact *calls*) #'> :key #'cdr) 0 3))

;;; EXERCISE: lower the second rate to 6 and see the posterior of tau spread
;;; over more days.  Then add a second change point (two uniform sites, with
;;; the constraint tau_1 < tau_2 handled by sorting them).

;;; ==================================================================
;;; LESSON 11.  Mixtures, and summing out a discrete variable
;;; ==================================================================
;;;
;;; Another discrete unknown: the cluster each observation came from.  Data
;;; from two groups, no labels: 40% of the values near 0 and 60% near 5, all
;;; with standard deviation 1.  A mixture model says each value is a draw from
;;; normal(m1, s) with probability w, otherwise from normal(m2, s).
;;;
;;; One way is to sample the label of every point (100 discrete sites) and let
;;; Gibbs handle them.  A better way, when you can, is to SUM OUT the label:
;;; the density of a point is w * normal(x; m1, s) + (1 - w) * normal(x; m2, s),
;;; which is what the MIXTURE distribution computes.  The model then has only
;;; four continuous parameters, and NUTS is happy.  Summing out discrete
;;; variables is the first trick to know in this field.
;;;
;;; One trap: the labels "group 1" and "group 2" are arbitrary, so the
;;; posterior has two mirror images (m1 low and m2 high, or the reverse) and
;;; chains can land in either: "label switching".  With the mirror images in
;;; the posterior, the pooled summaries are nonsense and R-hat is huge.  The
;;; cure is to break the symmetry in the model: define the second mean as the
;;; first plus a positive gap, so that m1 < m2 always.

(defparameter *clusters*
  (with-seed (14)
    (dvec (loop :repeat 60
                :collect (if (< (random 1d0) 0.4d0) (draw (normal 0 1)) (draw (normal 5 1))))))
  "60 values from 0.4 normal(0,1) + 0.6 normal(5,1).")

(defquery two-clusters (xs)
  (let* ((w (sample (beta 1 1)))                          ; share of the first group
         (m1 (sample (normal 0 5)))                       ; mean of the first group
         (gap (sample (half-normal 10)))                  ; positive, so m2 > m1
         (m2 ($+ m1 gap))
         (s (sample (half-normal 3))))
    (dotimes (i (length xs))
      (observe (mixture (list w ($- 1 w))                 ; weights; $- because w is a parameter
                        (list (normal m1 s) (normal m2 s)))
               (aref xs i)))
    (list w m1 m2 s)))

(try
  ;; Truth: w 0.4, m1 0, m2 5, s 1.  About ten seconds.
  (seed 15)
  (summarize-chains
   (doquery-chains :nuts #'two-clusters (list *clusters*) :chains 4 :samples 500 :burn-in 500)
   :names '("w" "m1" "m2" "s")))

;;; EXERCISE: give the two means independent priors instead, m1 ~ normal(0, 3)
;;; and m2 ~ normal(6, 3), and run four chains.  The priors favour m1 < m2
;;; but do not forbid the mirror image; look at R-hat and at the m1 and m2
;;; rows when some chains find it.

;;; ==================================================================
;;; LESSON 12.  Sequences: HMM, state-space model, SMC and particle MCMC
;;; ==================================================================
;;;
;;; Data that arrive one after another, with a hidden state that evolves:
;;; tracking, speech, a sensor, a price with latent volatility.  The model is
;;; a loop with a SAMPLE for the next hidden state and an OBSERVE for each
;;; measurement.  The cost of the exact methods grows with the length of the
;;; sequence, and MCMC struggles with long paths.  Sequential Monte Carlo
;;; (SMC, a "particle filter") is made for it: run many copies of the model
;;; (particles) in parallel; at each OBSERVE weigh them by how well they
;;; explain the datum, and resample so that the unlikely die and the likely
;;; multiply.  :SMC reads the model as it is, with every OBSERVE a checkpoint.
;;;
;;; First a hidden Markov model with two states, :a and :b, and two symbols,
;;; :x and :y.  Every probability is a rational, so :ENUMERATE gives the exact
;;; answer to compare with.

(defparameter *trans-a* (categorical '((:a . 9/10) (:b . 1/10))))   ; from state :a
(defparameter *trans-b* (categorical '((:a . 1/5)  (:b . 4/5))))    ; from state :b
(defparameter *emit-a*  (categorical '((:x . 7/10) (:y . 3/10))))   ; symbols seen in :a
(defparameter *emit-b*  (categorical '((:x . 1/5)  (:y . 4/5))))    ; symbols seen in :b

(defquery hmm (observations)
  "The final hidden state, given a list of observed symbols."
  (let ((state (sample (categorical '((:a . 1/2) (:b . 1/2))))))
    (dolist (o observations)
      (setf state (sample (if (eq state :a) *trans-a* *trans-b*)))
      (observe (if (eq state :a) *emit-a* *emit-b*) o))
    state))

(defparameter *symbols* '(:x :x :y :y :y :x :y :y))

(try
  ;; Exact: the posterior of the final state (about 0.284 for :a), the
  ;; probability of the whole sequence (the "evidence") and the number of paths
  ;; followed, 512.
  (multiple-value-list (doquery :enumerate #'hmm (list *symbols*)))

  ;; SMC with 1000 particles returns the posterior as a weighted alist and an
  ;; estimate of the LOG evidence.  Compare with the exact values above: P(:a)
  ;; is within a few hundredths, the log evidence (-5.94 exactly) within a
  ;; hundredth or so.  SMC is approximate, and the error shrinks with more
  ;; particles.
  (seed 16)
  (multiple-value-bind (d log-z) (doquery :smc #'hmm (list *symbols*) :particles 1000)
    (list :p-a (float (prob (lambda (s) (eq s :a)) d))
          :log-evidence log-z
          :exact-log-evidence (log (float (second (multiple-value-list
                                                   (doquery :enumerate #'hmm (list *symbols*))))
                                          1d0)))))

;;; The evidence P(data) is the average, over particles, of the product of the
;;; observation weights, a by-product of the filter.  It is the quantity that
;;; compares models (Lesson 13).
;;;
;;; A continuous example: a hidden quantity x that does a random walk, seen
;;; through noise.  This is a linear-Gaussian "state-space model", for which
;;; the Kalman filter is exact, so we can see how good SMC is.
;;;
;;;    x_1 ~ normal(0, 1)    x_t = x_(t-1) + normal(0, 0.5)    y_t ~ normal(x_t, 0.7)

(defparameter *sd0* 1d0  "Prior sd of the first state.")
(defparameter *sdq* 0.5d0 "Sd of each step of the walk.")
(defparameter *sdr* 0.7d0 "Sd of the observation noise.")

(defquery state-space (ys)
  "The final state of the walk, given noisy observations YS of every state."
  (let ((x (sample (normal 0 *sd0*))))
    (observe (normal x *sdr*) (first ys))
    (dolist (y (rest ys))
      (setf x (+ x (sample (normal 0 *sdq*))))
      (observe (normal x *sdr*) y))
    x))

(defun kalman (ys)
  "Exact filtering for STATE-SPACE: (values mean variance log-evidence) of the final
state.  The textbook Kalman filter for a random walk."
  (let ((m 0d0) (p (* *sd0* *sd0*)) (log-z 0d0))
    (loop :for (y . more) :on ys
          :do (let* ((s (+ p (* *sdr* *sdr*)))            ; variance of the prediction of y
                    (k (/ p s)))                          ; Kalman gain
               (incf log-z (log-pdf (normal 0 (sqrt s)) (- y m)))
               (setf m (+ m (* k (- y m)))
                     p (* (- 1 k) p)))
             (when more (incf p (* *sdq* *sdq*))))
    (values m p log-z)))

(defun smooth-signal (n)
  "A made-up sequence of N noisy observations."
  (loop :for k :from 1 :to n
        :collect (+ (* 2d0 (sin (/ k 4d0))) (* 0.3d0 (cos (* 1.7d0 k))))))

(try
  ;; Exact: mean, variance and log evidence of the final state.
  (multiple-value-list (kalman (smooth-signal 20)))

  ;; SMC with 1000 particles: a weighted alist and the log evidence.
  (seed 17)
  (multiple-value-bind (d log-z) (doquery :smc #'state-space (list (smooth-signal 20)) :particles 1000)
    (let ((m (expect #'identity d)))
      (list :mean m
            :variance (expect (lambda (x) (expt (- x m) 2)) d)
            :log-evidence log-z))))

;;; SMC is approximate, and its error is random.  PARTICLE MCMC runs SMC
;;; inside a Markov chain in a way that makes the chain's long-run answer
;;; EXACT however few particles you use (Andrieu, Doucet and Holenstein).
;;; :PIMH proposes a whole new SMC run and accepts or rejects it with the
;;; ratio of evidence estimates; :PGIBBS reruns SMC keeping the current path
;;; as one of the particles.  SAMPLES, BURN-IN count whole SMC runs, so these
;;; are costly, and the payoff is a posterior over entire paths with a
;;; guarantee.  Here the same HMM, with only 20 particles:

(try
  (seed 18)
  (let ((exact (float (prob (lambda (s) (eq s :a)) (doquery :enumerate #'hmm (list *symbols*))) 1d0)))
    (list :exact exact
          :pimh (let ((xs (doquery :pimh #'hmm (list *symbols*) :samples 3000 :burn-in 200
                                                                :particles 20)))
                  (mean (mapcar (lambda (s) (if (eq s :a) 1d0 0d0)) xs)))
          :pgibbs (let ((xs (doquery :pgibbs #'hmm (list *symbols*) :samples 3000 :burn-in 200
                                                                    :particles 20)))
                    (mean (mapcar (lambda (s) (if (eq s :a) 1d0 0d0)) xs))))))

;;; EXERCISE: make the HMM sequence much longer (repeat *SYMBOLS* ten times)
;;; and watch :ENUMERATE become impractical while :SMC still takes a second.
;;; Try :SMC with 20 particles repeatedly and look at the spread of the
;;; log-evidence estimates.

;;; ==================================================================
;;; LESSON 13.  How much does the data support a model?  Evidence from SMC
;;; ==================================================================
;;;
;;; The posterior tells you about parameters inside a model.  To compare
;;; models you need the EVIDENCE (marginal likelihood) P(data | model): the
;;; probability the model gives to the data, averaged over its prior.  The
;;; ratio of two evidences is the Bayes factor.  SMC, which weighs particles
;;; observation by observation, estimates it as a by-product (the second
;;; value of :SMC); the LOO of Lesson 9 is the predictive alternative.
;;;
;;; Two beliefs about a coin that came up heads 15 times in 50 flips:
;;;   vague:  theta ~ beta(1, 1)         "any bias is possible"
;;;   fair:   theta ~ beta(50, 50)       "the coin is almost certainly near 0.5"
;;; Each flip is an OBSERVE, so that SMC has a checkpoint after each datum.

(defquery coin-sequence (flips a b)
  (let ((theta (sample (beta a b))))
    (dolist (f flips)
      (observe (flip theta) f))
    theta))

(defparameter *flips*
  (loop :for i :below 50 :collect (< (mod (* i 7) 10) 3))
  "50 flips, 15 heads (T) and 35 tails (NIL), interleaved.")

(defun exact-log-evidence (flips a b)
  "Exact log P(flips | beta(a, b) prior): log B(a + k, b + n - k) - log B(a, b)."
  (let ((k (count t flips)) (n (length flips)))
    (- (log-beta (+ a k) (+ b (- n k))) (log-beta a b))))

(try
  ;; The exact log evidences, and the log Bayes factor of the vague model
  ;; against the fair one (positive: the vague model explains the data better).
  (list :vague (exact-log-evidence *flips* 1 1)
        :fair (exact-log-evidence *flips* 50 50)
        :log-bayes-factor (- (exact-log-evidence *flips* 1 1)
                             (exact-log-evidence *flips* 50 50)))

  ;; The SMC estimates (2000 particles).  They should be close.
  (seed 19)
  (list :vague (nth-value 1 (doquery :smc #'coin-sequence (list *flips* 1 1) :particles 2000))
        :fair (nth-value 1 (doquery :smc #'coin-sequence (list *flips* 50 50) :particles 2000))))

;;; 15 heads in 50 flips is a long way from fair (the expected number is 25),
;;; so the vague model wins, by a factor of about 3 (a log Bayes factor of
;;; about 1.1): modest evidence, not overwhelming, because the "fair" prior
;;; still allows biases like 0.4.  Evidence has a built-in Occam
;;; factor, since a model that spreads its prior thinly over many possibilities
;;; pays for it, but it is sensitive to the prior: change (beta 50 50) to
;;; (beta 2 2) and see.  The evidence of a model with a vague prior depends on
;;; how vague the prior is, which is why people often prefer LOO for
;;; comparing models and keep evidence for choosing among a few well-defined
;;; hypotheses.  (:TSMC, tempered SMC, is the variant for static models with
;;; many continuous parameters, where reading the data one point at a time from
;;; the prior degenerates; it also returns the log evidence.  See the
;;; reference manual.)

;;; ==================================================================
;;; LESSON 14.  Multivariate models: correlations and covariances
;;; ==================================================================
;;;
;;; Often the data are vectors: heights and weights, returns of several
;;; assets, a sensor's x, y and z.  The multivariate normal, MVN, takes a mean
;;; vector and a covariance matrix.  The covariance has to be a valid
;;; (symmetric positive-definite) matrix, which makes it hard to give a prior
;;; to directly.  The robust approach (Stan's, and Vipassana's) splits it into
;;; scales and correlations:
;;;
;;;    covariance = diag(sd) * R * diag(sd)       R = a correlation matrix
;;;
;;; with a half-normal prior on every sd and an LKJ prior on R.  LKJ is
;;; written in terms of the Cholesky factor L of R (R = L L'), the object the
;;; sampler works with; (lkj-cholesky n eta) with eta = 1 is uniform over all
;;; correlation matrices and larger eta favours correlations near zero.
;;; The Cholesky factor of the whole covariance is then diag(sd) * L, which
;;; is what MVN-FROM-CHOLESKY wants.

(try
  ;; Look at the pieces.  A covariance matrix and draws from the MVN.
  (draw (mvn (dvec '(1 -1)) ($matrix '((1 1.2) (1.2 4)))))

  ;; One draw from LKJ-CHOLESKY for a 3 by 3 correlation matrix: a lower
  ;; triangular matrix whose rows have unit length.
  (draw (lkj-cholesky 3 2d0)))

;; Data: 100 pairs with mean (1, -1), sds (1, 2) and correlation 0.6.  The
;; covariance is [[1, 1.2], [1.2, 4]].
(defparameter *pairs*
  (with-seed (20)
    (let ((d (mvn (dvec '(1 -1)) ($matrix '((1 1.2) (1.2 4))))))
      (loop :repeat 100 :collect (draw d))))
  "A list of 100 two-element vectors.")

(defquery correlated-pairs (ys)
  (let* ((mu (sample (iid (normal 0 5) 2)))               ; the mean vector
         (sd (sample (iid (half-normal 5) 2)))            ; the two scales
         (l (sample (lkj-cholesky 2 2d0)))                ; Cholesky factor of the correlations
         (d (mvn-from-cholesky mu ($matmul ($diag sd) l))))
    (dolist (y ys)
      (observe d y))
    (list mu sd l)))

(defun correlation-from-cholesky (l i j)
  "The (i, j) correlation of R = L L', from its Cholesky factor L."
  (loop :for k :below (array-dimension l 1) :sum (* (aref l i k) (aref l j k))))

(try
  ;; The sample correlation of the data, for comparison (about 0.6).
  (let* ((a (mapcar (lambda (y) (aref y 0)) *pairs*))
         (b (mapcar (lambda (y) (aref y 1)) *pairs*))
         (ma (mean a)) (mb (mean b)))
    (/ (loop :for x :in a :for y :in b :sum (* (- x ma) (- y mb)))
       (sqrt (* (loop :for x :in a :sum (expt (- x ma) 2))
                (loop :for y :in b :sum (expt (- y mb) 2))))))

  ;; The posterior: means, scales, and the correlation (a function of the
  ;; matrix L, computed from each draw).
  (seed 21)
  (let* ((samples (doquery :nuts #'correlated-pairs (list *pairs*) :samples 2000 :burn-in 1000))
         (rho (mapcar (lambda (s) (correlation-from-cholesky (third s) 1 0)) samples)))
    (list :mean-1 (mean (mapcar (lambda (s) (aref (first s) 0)) samples))
          :mean-2 (mean (mapcar (lambda (s) (aref (first s) 1)) samples))
          :sd-1 (mean (mapcar (lambda (s) (aref (second s) 0)) samples))
          :sd-2 (mean (mapcar (lambda (s) (aref (second s) 1)) samples))
          :rho-mean (mean rho)
          :rho-95%-hpd (multiple-value-list (hpd-interval rho 0.95d0)))))

;;; Uncertainty about a covariance propagates to anything computed from it.
;;; For a portfolio of assets, the minimum-variance weights depend on the
;;; whole covariance matrix, and the posterior gives a distribution of
;;; weights instead of one number; the reference manual works that example in
;;; detail (chapter 12), including a check against the exact conjugate
;;; posterior (an inverse-Wishart prior for the covariance, WISHART and
;;; INVERSE-WISHART).
;;;
;;; Other multivariate pieces: MVT (multivariate Student-t), DIRICHLET and
;;; MULTINOMIAL (proportions and counts of several categories), GP (Gaussian
;;; process priors for curves), MIXTURE with MVN components.

;;; ==================================================================
;;; LESSON 15.  Variational inference: a fast approximation, and its limits
;;; ==================================================================
;;;
;;; Every algorithm so far draws samples that, given time, follow the true
;;; posterior.  VARIATIONAL INFERENCE does something else: it picks a simple
;;; family of distributions (here a Gaussian on the unconstrained scale that
;;; NUTS also uses) and OPTIMISES it to be as close to the posterior as it can.
;;; "Close" means a large ELBO, the evidence lower bound, which is also a lower
;;; bound on the log evidence of Lesson 13.  The gradients come from the same
;;; automatic differentiation that NUTS uses, so the model is unchanged and
;;; only the first word of DOQUERY changes:  :ADVI.
;;;
;;; The trade: much faster on big problems, but the answer is only as good as
;;; the family, and nothing tells you when it is wrong.  Expect the spread to be
;;; too small.  Use it to get an idea fast, to start NUTS, or when the model is
;;; too big to sample; use NUTS when the answer matters.

(try
  ;; The heights of Lesson 6.  Compare with the NUTS rows: mu comes out about
  ;; 172.27 +- 1.42 against 172.28 +- 1.50, sigma 9.39 +- 1.03 against 9.32 +-
  ;; 1.10.  ADVI returns SAMPLES draws from the fitted Gaussian, so every
  ;; function you know (SUMMARIZE-SAMPLES, PROB, EXPECT ...) works.  The n_eff
  ;; and R-hat columns are meaningless here: the draws are independent by
  ;; construction, and say nothing about how close the Gaussian is to the
  ;; posterior.
  (seed 15)
  (summarize-samples (doquery :advi #'normal-model (list *heights*) :samples 4000)
                     :names '("mu" "sigma"))
  (summarize-samples (doquery :nuts #'normal-model (list *heights*) :samples 4000 :burn-in 1000)
                     :names '("mu" "sigma")))

;;; The statistics say how the fit went: :ELBO is the final estimate, and
;;; :ELBO-TRACE is a vector of noisy estimates along the way (a fit that is
;;; still climbing at the end needs more :ITERATIONS).  :MU and :SD describe the
;;; fitted Gaussian on the unconstrained scale (sigma lives on a log scale).

(try
  (seed 15)
  (let ((stats (nth-value 1 (doquery :advi #'normal-model (list *heights*) :samples 10))))
    (list :elbo (getf stats :elbo)
          :elbo-trace-end (subseq (getf stats :elbo-trace)
                                  (- (length (getf stats :elbo-trace)) 3))
          :learning-rate (getf stats :learning-rate)
          :gradient (getf stats :gradient))))

;;; WHAT IT GETS WRONG.  A mean-field Gaussian treats the coordinates as
;;; independent.  Take two quantities that the data say are strongly
;;; correlated (0.9) and compare :MEAN-FIELD with :FULL-RANK, which also fits
;;; the correlations:

(defquery correlated-target (y)
  (let ((mu (sample (iid (normal 0 10) 2))))
    (observe (mvn mu ($matrix '((1d0 0.9d0) (0.9d0 1d0)))) y)
    mu))

(defparameter *target-y* (vector 1d0 2d0))

(defun %correlation (xs ys)
  (let ((mx (mean xs)) (my (mean ys)))
    (/ (mean (mapcar (lambda (x y) (* (- x mx) (- y my))) xs ys))
       (sqrt (* (variance xs) (variance ys))))))

(try
  ;; The true posterior has sd about 1.0 for both and correlation 0.9.
  ;; Mean-field reports independence and an sd of about 0.43: confident and
  ;; wrong.  Full-rank recovers both, and its ELBO is higher.
  (seed 15)
  (dolist (family '(:mean-field :full-rank))
    (multiple-value-bind (s stats)
        (doquery :advi #'correlated-target (list *target-y*) :samples 4000
                                                              :family family :iterations 3000)
      (let ((a (mapcar (lambda (v) (aref v 0)) s))
            (b (mapcar (lambda (v) (aref v 1)) s)))
        (format t "~&~12a sd ~,2f ~,2f  correlation ~5,2f  ELBO ~,2f~%"
                family (sqrt (variance a)) (sqrt (variance b)) (%correlation a b)
                (getf stats :elbo))))))

;;; The same problem, with something that matters: the eight schools of
;;; Lesson 8.  Here the posterior for tau, the spread between schools, comes out
;;; too tight at both ends: with seed 15 the 2.5% and 97.5% quantiles are about
;;; 0.55 and 8.2 for mean-field, 0.58 and 9.0 for full-rank and 0.18 and 11.6 for
;;; NUTS, and the means are 2.6, 2.9 and 3.6.

(try
  (seed 15)
  (flet ((tau-summary (samples)
           (let ((tau (mapcar #'second samples)))
             (list :mean (mean tau) :q2.5% (quantile tau 0.025d0) :q97.5% (quantile tau 0.975d0)))))
    (list :advi-mean-field
          (tau-summary (doquery :advi #'schools-noncentred (list *schools-y* *schools-s*)
                                :samples 4000))
          :advi-full-rank
          (tau-summary (doquery :advi #'schools-noncentred (list *schools-y* *schools-s*)
                                :samples 4000 :family :full-rank))
          :nuts
          (tau-summary (doquery :nuts #'schools-noncentred (list *schools-y* *schools-s*)
                                :samples 4000 :burn-in 1000)))))

;;; Why too narrow?  The fit minimises KL(q || p), which punishes q for putting
;;; mass where the posterior has none much more than for missing part of the
;;; posterior.  So q avoids the tails, and the tails (small tau here) are what
;;; you cared about.  The ELBO cannot warn you: it can be high and the fit still
;;; wrong.  If two fits of the same model (different seeds or families) disagree,
;;; trust neither.
;;;
;;; Things ADVI will not do: a model with a DISCRETE site is an error (use
;;; :NUTS, which updates discrete sites by Gibbs steps), and a centred funnel
;;; such as SCHOOLS-CENTRED is hard for it too; fit the non-centred form.
;;;
;;; THE PRACTICAL USE.  Let the fast fit find the neighbourhood and let NUTS
;;; do the sampling: INIT-FROM :ADVI starts NUTS at the mean of the fit with
;;; the fitted variances as its initial mass matrix.  The chain is still an
;;; exact sampler; only the start is better.

(try
  (seed 15)
  (let ((s (doquery :nuts #'normal-model (list *heights*)
                    :samples 2000 :burn-in 500 :init-from :advi)))
    (list :mu (mean (mapcar #'first s)) :sigma (mean (mapcar #'second s)))))

;;; Exercises:
;;;  - Give :LEARNING-RATE a number (0.05, say) instead of the default NIL, which
;;;    tries five step sizes briefly and keeps the best.  What happens with 0.001?
;;;  - Fit LINEAR-REGRESSION (Lesson 7) with :ADVI and compare the posterior of
;;;    beta with NUTS.  Gaussian-like posteriors are where VI does well.
;;;  - Run the correlated example with :FULL-RANK on the model of Lesson 14.

;;; ==================================================================
;;; LESSON 16.  Where to go next
;;; ==================================================================
;;;
;;; You have now seen the whole workflow:
;;;
;;;   1. write the model as a function: SAMPLE for what you do not know,
;;;      OBSERVE for what you saw (Lessons 1-2);
;;;   2. check it by simulating forward, and on a small version with
;;;      :ENUMERATE or a grid, where the exact answer is available (3, 5);
;;;   3. fit it with :NUTS (continuous), NUTS or :GIBBS with discrete sites
;;;      (10), :SMC for sequences (12); use :LMH for anything else;
;;;   4. DIAGNOSE: several chains, R-hat, n_eff, divergences (6, 8);
;;;   5. summarise the posterior, and compute what you care about draw by draw
;;;      (6, 7); check the fit by posterior predictive simulation;
;;;   6. compare models by LOO (9) or evidence (13);
;;;   7. when sampling is too slow, a variational fit (:ADVI, 15) gives a quick
;;;      approximation, or a starting point for NUTS; do not report it as final.
;;;
;;; Worked examples from books, each a file of its own in this directory, with
;;; checks against exact or independent results:
;;;
;;;   basic-examples.lisp                          the paper's examples, HMM, state space
;;;   think-bayes-examples.lisp                    Think Bayes (Downey)
;;;   bayesian-data-analysis-examples.lisp         Bayesian Data Analysis (Gelman et al.)
;;;   doing-bayesian-data-analysis-examples.lisp   Kruschke: hierarchical models, ANOVA,
;;;                                                logistic, softmax and ordinal regression
;;;   bayesian-methods-for-hackers-examples.lisp   Davidson-Pilon: change point, mixtures,
;;;                                                A/B tests, bandits
;;;
;;; The reference manual (docs/vipassana-reference.pdf) documents every
;;; distribution, algorithm and option, the automatic differentiation, and the
;;; mathematics of each sampler.  Features not met here: :HMC with a fixed
;;; trajectory length, :TSMC (tempered SMC with HMC or NUTS moves), conjugate
;;; Gibbs updates (:GIBBS recognises conjugate pairs and updates them
;;; exactly), LOO-REFIT and KFOLD, the complex-step and finite-difference
;;; gradients, Gaussian processes, and the matrix distributions WISHART and
;;; INVERSE-WISHART.
;;;
;;; Two habits to keep: simulate data from the model before fitting real data
;;; (does the fit recover what you put in?), and distrust a result you have
;;; not tried to break.
