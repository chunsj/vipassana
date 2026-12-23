;;;; basic-examples.lisp -- the example models and the demonstration run that
;;;; used to be at the end of vipassana.lisp.  Plain Common Lisp, no dependencies;
;;;; tested on SBCL.
;;;;
;;;; Contents
;;;;   - the paper's examples: dice, marbles, Monty Hall, tree growth
;;;;   - conditioning: boys and girls, a disease test, a coin of unknown bias,
;;;;     a Gaussian mean, a trans-dimensional mixture, a variable-length trace
;;;;   - sequential models for :SMC and particle MCMC: an HMM and a linear-Gaussian
;;;;     state-space model with its Kalman filter and smoother
;;;;   - two models from Bayesian Data Analysis: placenta previa and the eight schools
;;;;   - RUN-EXAMPLES, which runs them all and prints the results
;;;;
;;;; Usage
;;;;   (load "vipassana.lisp")
;;;;   (load "basic-examples.lisp")
;;;;   (vipassana-examples:run-examples)
;;;;
;;;; Loading this file only defines the models; it does not run them.  Load
;;;; vipassana.lisp first.

(defpackage #:vipassana-examples
  (:use #:common-lisp
        #:vipassana)
  (:export #:run-examples
           #:dice
           #:draw-marbles
           #:monty-hall
           #:win-p
           #:*die*
           #:evolve
           #:grow-years
           #:alive-p
           #:*fate*
           #:*growth*
           #:boys
           #:disease
           #:coin-bias
           #:gaussian-mean
           #:trans-dimensional-mixture
           #:varlen
           #:hmm
           #:ssm
           #:ssm-data
           #:ssm-path
           #:kalman
           #:rts-smoother
           #:placenta-previa
           #:beta-binomial
           #:eight-schools
           #:*schools-y*
           #:*schools-s*))

(in-package #:vipassana-examples)

;;; ------------------------------------------------------------------
;;; Queries: the paper's examples

(defparameter *die* (uniform-dist '(1 2 3 4 5 6)))

(defquery dice (n)
  (loop :repeat n :collect (sample *die*)))

(defquery draw-marbles (n bag)
  "Draw N marbles without replacement."
  (let ((bag (copy-list bag))
        (drawn '()))
    (dotimes (i n (nreverse drawn))
      (declare (ignorable i))
      (let ((m (sample (uniform-dist bag))))
        (push m drawn)
        (setf bag (remove m bag :count 1))))))

(defquery monty-hall (strategy &optional (doors '(1 2 3)))
  (let* ((prize (sample (uniform-dist doors)))
         (choice (sample (uniform-dist doors)))
         (opened (sample (uniform-dist
                          (remove-if (lambda (d) (member d (list prize choice)))
                                     doors))))
         (final (ecase strategy
                  (:stay choice)
                  (:switch (find-if (lambda (d) (not (member d (list choice opened))))
                            doors)))))
    (if (eql final prize) :win :lose)))

;;; Tree growth.  A tree is (:alive h), (:hit h) or :fallen.

(defparameter *fate* (categorical '((:grow . 9/10) (:hit . 1/25) (:fall . 3/50))))
(defparameter *growth* (categorical '((1 . 1) (2 . 4) (3 . 6) (4 . 4) (5 . 1)))
  "Growth in feet: my 1-4-6-4-1 bell shape.")

(defun alive-p (tree)
  (and (consp tree) (eq (first tree) :alive)))

(defquery evolve (tree)
  "One year: a live tree grows (0.9), is hit by lightning (0.04) or falls (0.06)."
  (if (alive-p tree)
      (ecase (sample *fate*)
        (:grow (list :alive (+ (second tree) (sample *growth*))))
        (:hit  (list :hit (second tree)))
        (:fall :fallen))
      tree))

(defquery grow-years (n tree)
  (dotimes (i n tree)
    (declare (ignorable i))
    (setf tree (evolve tree))))

;;; ------------------------------------------------------------------
;;; Queries: conditioning

(defparameter *child* (uniform-dist '(:boy :girl)))

(defquery boys (given)
  "Two children, (older younger), conditioned on GIVEN."
  (let ((kids (list (sample *child*) (sample *child*))))
    (ecase given
      (:at-least-one-boy (constrain (member :boy kids)))
      (:older-is-boy     (constrain (eq (first kids) :boy))))
    kids))

(defquery disease ()
  "1% prevalence, 90% sensitivity, 5% false positives; given a positive test."
  (let ((sick (sample (flip 1/100))))
    (observe (flip (if sick 9/10 1/20)) t)
    sick))

(defquery coin-bias (flips)
  "Unknown bias on a grid of 11 values; FLIPS is a list of T (heads) / NIL."
  (let ((b (sample (uniform-dist (loop :for k :to 10 :collect (/ k 10))))))
    (dolist (f flips) (observe (flip b) f))
    b))

;;; Continuous model, from mini-anglican.lisp.  Exact posterior:
;;; Normal(7.25, sqrt(5/6)) for data (9 8).
(defquery gaussian-mean (data)
  (let ((mu (sample (normal 1 (sqrt 5)))))
    (dolist (x data) (observe (normal mu (sqrt 2)) x))
    mu))

;;; Two models that stress the Metropolis-Hastings acceptance ratio.
;;; TRANS-DIMENSIONAL-MIXTURE: a discrete choice changes the prior of a continuous variable.
(defquery trans-dimensional-mixture ()
  (let* ((z (sample (flip 1/2)))
         (mu (sample (normal (if z 0 5) 1))))
    (observe (normal mu 1) 3)
    (list z mu)))

;;; VARLEN: the number of random sites in the trace is itself random.
(defquery varlen ()
  (let ((k (sample (uniform-dist '(1 2 3))))
        (sum 0))
    (dotimes (i k)
      (declare (ignorable i))
      (incf sum (sample (normal 0 1))))
    (observe (normal sum 0.5) 1)
    k))

;;; Sequential models, for :SMC.  Each OBSERVE is a checkpoint.
;;; HMM: two hidden states, two symbols; every probability is rational, so
;;; :ENUMERATE gives the exact posterior and evidence to compare with.
(defparameter *trans-a* (categorical '((:a . 9/10) (:b . 1/10))))
(defparameter *trans-b* (categorical '((:a . 1/5)  (:b . 4/5))))
(defparameter *emit-a*  (categorical '((:x . 7/10) (:y . 3/10))))
(defparameter *emit-b*  (categorical '((:x . 1/5)  (:y . 4/5))))

(defquery hmm (observations)
  "The final hidden state, given a sequence of observed symbols."
  (let ((state (sample (categorical '((:a . 1/2) (:b . 1/2))))))
    (dolist (o observations)
      (setf state (sample (if (eq state :a) *trans-a* *trans-b*)))
      (observe (if (eq state :a) *emit-a* *emit-b*) o))
    state))

;;; SSM: a random walk observed with noise (a linear-Gaussian state-space
;;; model).  A Kalman filter gives the exact filtering distribution.
(defparameter *sd0* 1d0  "Prior sd of the first state.")
(defparameter *sdq* 0.5d0 "Sd of each step of the walk.")
(defparameter *sdr* 0.7d0 "Sd of the observation noise.")

(defquery ssm (ys)
  "The final state of the walk, given noisy observations YS of every state."
  (let ((x (sample (normal 0 *sd0*))))
    (observe (normal x *sdr*) (first ys))
    (dolist (y (rest ys))
      (setf x (+ x (sample (normal 0 *sdq*))))
      (observe (normal x *sdr*) y))
    x))

(defun ssm-data (n)
  "A fixed, smooth-ish observation sequence of length N."
  (loop :for k :from 1 :to n
        :collect (+ (* 2d0 (sin (/ k 4d0))) (* 0.3d0 (cos (* 1.7d0 k))))))

(defun kalman (ys)
  "Exact filtering for SSM.  Returns (values mean variance log-evidence) of the
final state."
  (let ((m 0d0) (p (* *sd0* *sd0*)) (log-z 0d0))
    (loop :for (y . more) :on ys
          :do (let* ((s (+ p (* *sdr* *sdr*)))
                    (k (/ p s)))
               (incf log-z (log-pdf (normal 0 (sqrt s)) (- y m)))
               (setf m (+ m (* k (- y m)))
                     p (* (- 1 k) p)))
             (when more (incf p (* *sdq* *sdq*))))
    (values m p log-z)))

(defquery ssm-path (ys)
  "Every state of the walk, as a list, given noisy observations YS."
  (let* ((x (sample (normal 0 *sd0*)))
         (path (list x)))
    (observe (normal x *sdr*) (first ys))
    (dolist (y (rest ys))
      (setf x (+ x (sample (normal 0 *sdq*))))
      (push x path)
      (observe (normal x *sdr*) y))
    (reverse path)))

(defun rts-smoother (ys)
  "Exact posterior means and variances (as vectors) of every state of SSM given
all observations: a Kalman filter followed by the Rauch-Tung-Striebel backward
pass."
  (let* ((n (length ys))
         (mf (make-array n)) (pf (make-array n))      ; filtered
         (mp (make-array n)) (pp (make-array n))      ; predicted
         (m 0d0) (p (* *sd0* *sd0*)))
    (loop :for y :in ys :for i :from 0
          :do (when (> i 0) (setf p (+ p (* *sdq* *sdq*))))
             (setf (aref mp i) m (aref pp i) p)
             (let* ((s (+ p (* *sdr* *sdr*)))
                    (k (/ p s)))
               (setf m (+ m (* k (- y m)))
                     p (* (- 1 k) p))
               (setf (aref mf i) m (aref pf i) p)))
    (let ((ms (copy-seq mf)) (ps (copy-seq pf)))
      (loop :for i :from (- n 2) :downto 0
            :do (let ((j (/ (aref pf i) (aref pp (1+ i)))))
                 (setf (aref ms i) (+ (aref mf i)
                                      (* j (- (aref ms (1+ i)) (aref mp (1+ i)))))
                       (aref ps i) (+ (aref pf i)
                                      (* j j (- (aref ps (1+ i)) (aref pp (1+ i))))))))
      (values ms ps))))

;;; ------------------------------------------------------------------
;;; Examples

;;; Models from Bayesian Data Analysis (Gelman et al.).
;;; Chapter 2: the placenta previa data, 437 girls among 980 births, with a
;;; uniform prior on the probability of a girl.  The exact posterior is
;;; Beta(438, 544).
(defquery placenta-previa (grid girls boys)
  "Grid approximation: THETA ranges over GRID, each birth is one observation."
  (let ((theta (sample (uniform-dist grid))))
    (dotimes (i girls) (declare (ignorable i)) (observe (flip theta) t))
    (dotimes (i boys)  (declare (ignorable i)) (observe (flip theta) nil))
    theta))

(defquery beta-binomial (n y)
  "The same model with a Beta(1,1) prior and a binomial likelihood."
  (let ((theta (sample (beta 1 1))))
    (observe (binomial n theta) y)
    theta))

;;; Chapter 5: the eight schools, with a half-Cauchy prior on the between-school
;;; standard deviation and the non-centred parametrisation theta = mu + tau * eta.
(defparameter *schools-y* '(28d0 8d0 -3d0 7d0 -1d0 1d0 18d0 12d0))
(defparameter *schools-s* '(15d0 10d0 16d0 11d0 9d0 11d0 10d0 18d0))

(defquery eight-schools (ys sigmas)
  "Returns (mu tau theta1 ... theta8)."
  (let* ((mu (sample (normal 0 50)))
         (tau (sample (half-cauchy 5)))
         (thetas (loop :for y :in ys :for s :in sigmas
                       :collect (let* ((eta (sample (normal 0 1)))
                                      (theta ($+ mu ($* tau eta))))
                                 (observe (normal theta s) y)
                                 theta))))
    (list* mu tau thetas)))

(defun win-p (r) (eq r :win))

(defun run-examples ()
  #+sbcl (setf *random-state* (sb-ext:seed-random-state 2006))
  (let ((n 20000))

    (format t "~%Dice and marbles, :enumerate~%")
    (format t "P(at least 2 sixes in 4 dice) = ~a~%"
            (prob (lambda (l) (>= (count 6 l) 2)) (doquery :enumerate #'dice '(4))))
    (format t "P(R,G,B in order from R R G G B) = ~a~%"
            (prob (lambda (l) (equal l '(r g b)))
                  (doquery :enumerate #'draw-marbles '(3 (r r g g b)))))

    (format t "~%Monty Hall: one query, :enumerate and :importance~%")
    (dolist (s '(:stay :switch))
      (multiple-value-bind (d evidence runs) (doquery :enumerate #'monty-hall (list s))
        (declare (ignore evidence))
        (format t "~(~7a~) exact P(win) = ~a (~a runs), randomized ~,3f~%"
                s (prob #'win-p d) runs
                (float (prob #'win-p (doquery :importance #'monty-hall (list s)
                                              :samples n))))))
    (format t "four doors: stay ~a, switch ~a~%"
            (prob #'win-p (doquery :enumerate #'monty-hall (list :stay '(1 2 3 4))))
            (prob #'win-p (doquery :enumerate #'monty-hall (list :switch '(1 2 3 4)))))
    (format t "one game run forward: ~a~%" (monty-hall :switch))

    (format t "~%Tree growth~%")
    (let* ((start '(:alive 0))
           (space (trace-dists 5 #'evolve start)))
      (format t "P(alive) after 1..5 years (merging):  ~{~a~^ ~}~%"
              (mapcar (lambda (d) (prob #'alive-p d)) space))
      (format t "entries per year (merging):           ~{~a~^ ~}~%"
              (mapcar #'length space))
      (multiple-value-bind (d evidence runs)
          (doquery :enumerate #'grow-years (list 5 start))
        (declare (ignore evidence))
        (format t "whole-query replay, 5 years: ~a runs, P(alive) = ~a~%"
                runs (prob #'alive-p d)))
      (let ((d (doquery :importance #'grow-years (list 5 start) :samples 500)))
        (format t "500 randomized runs: ~a distinct outcomes, P(alive) = ~,3f~%"
                (length d) (float (prob #'alive-p d)))))

    (format t "~%Conditioning~%")
    (flet ((both-boys (k) (every (lambda (c) (eq c :boy)) k)))
      (dolist (g '(:at-least-one-boy :older-is-boy))
        (format t "P(both boys | ~(~a~)): exact ~a, :importance ~,3f~%"
                g
                (prob #'both-boys (doquery :enumerate #'boys (list g)))
                (float (prob #'both-boys
                             (doquery :importance #'boys (list g) :samples n))))))
    (format t "P(sick | positive): exact ~a, :importance ~,3f~%"
            (prob #'identity (doquery :enumerate #'disease '()))
            (float (prob #'identity (doquery :importance #'disease '() :samples n))))

    (format t "~%Coin bias after 7 heads, 3 tails (one query, three algorithms)~%")
    (let ((flips '(t t t t t t t nil nil nil)))
      (format t ":enumerate  posterior mean ~,4f~%"
              (float (expect #'identity (doquery :enumerate #'coin-bias (list flips)))))
      (format t ":importance  posterior mean ~,4f~%"
              (float (expect #'identity (doquery :importance #'coin-bias (list flips)
                                                 :samples n))))
      (format t ":lmh         posterior mean ~,4f~%"
              (float (mean (doquery :lmh #'coin-bias (list flips) :samples n)))))

    (format t "~%Continuous model (mini-anglican's example; exact: mean 7.25, variance 0.8333)~%")
    (handler-case (doquery :enumerate #'gaussian-mean '((9 8)))
      (error (e) (format t ":enumerate -> error: ~a~%" e)))
    (let ((d (doquery :importance #'gaussian-mean '((9 8)) :samples 100000)))
      (let ((m (expect #'identity d)))
        (format t ":importance  mean ~,3f, variance ~,3f~%"
                m (expect (lambda (x) (expt (- x m) 2)) d))))
    (dolist (cfg '(("prior moves only (:rw-prob 0)  " 0)
                   ("random-walk moves (default)    " 0.8)))
      (multiple-value-bind (xs stats)
          (doquery :lmh #'gaussian-mean '((9 8)) :samples n :rw-prob (second cfg))
        (format t ":lmh ~a mean ~,3f, variance ~,3f, ESS ~,0f of ~a, acceptance ~,2f~%"
                (first cfg) (mean xs) (variance xs) (effective-sample-size xs) n
                (getf stats :acceptance))))

    (format t "~%LMH on models with dependent parameters and variable-size traces~%")
    (let* ((wt (exp (/ -9 4d0))) (wf (exp -1d0)) (pz (/ wt (+ wt wf)))
           (xs (doquery :lmh #'trans-dimensional-mixture '() :samples 200000)))
      (format t "mixture: P(z) exact ~,4f, :lmh ~,4f;  E[mu] exact ~,4f, :lmh ~,4f~%"
              pz (mean (mapcar (lambda (x) (if (first x) 1d0 0d0)) xs))
              (+ (* pz 1.5d0) (* (- 1 pz) 4d0)) (mean (mapcar #'second xs))))
    (let* ((w (loop :for k :in '(1 2 3)
                    :collect (exp (log-pdf (normal 0 (sqrt (+ k 0.25d0))) 1d0))))
           (xs (doquery :lmh #'varlen '() :samples 200000)))
      (format t "varlen:  P(k=1,2,3) exact ~{~,3f~^ ~}, :lmh ~{~,3f~^ ~}~%"
              (mapcar (lambda (x) (/ x (reduce #'+ w))) w)
              (loop :for k :in '(1 2 3)
                    :collect (mean (mapcar (lambda (x) (if (= x k) 1d0 0d0)) xs)))))

    (format t "~%Sequential Monte Carlo: many observations in sequence~%")
    (let ((obs '(:x :x :y :y :y :x :y :y)))
      (multiple-value-bind (d evidence runs) (doquery :enumerate #'hmm (list obs))
        (multiple-value-bind (ds log-z) (doquery :smc #'hmm (list obs) :particles 1000)
          (format t "HMM, 8 observations: P(final state = :a) exact ~,4f (~a runs), :smc ~,4f~%"
                  (float (prob (lambda (s) (eq s :a)) d)) runs
                  (float (prob (lambda (s) (eq s :a)) ds)))
          (format t "                      log evidence exact ~,4f, :smc ~,4f~%"
                  (log (float evidence 1d0)) log-z))))
    (let ((ys (ssm-data 20)))
      (multiple-value-bind (m p log-z) (kalman ys)
        (format t "State-space model, 20 observations; final state, exact (Kalman):~%")
        (format t "  mean ~,4f, variance ~,4f, log evidence ~,3f~%" m p log-z)
        (flet ((moments (d)
                 (let ((mu (expect #'identity d)))
                   (values mu (expect (lambda (x) (expt (- x mu) 2)) d)))))
          (multiple-value-bind (d lz) (doquery :smc #'ssm (list ys) :particles 1000)
            (multiple-value-bind (mu var) (moments d)
              (format t ":smc (1000 particles)  mean ~,4f, variance ~,4f, log evidence ~,3f~%"
                      mu var lz)))
          (multiple-value-bind (mu var)
              (moments (doquery :importance #'ssm (list ys) :samples 20000))
            (format t ":importance (20000)    mean ~,4f, variance ~,4f~%" mu var))
          (let ((xs (doquery :lmh #'ssm (list ys) :samples 20000)))
            (format t ":lmh (20000)           mean ~,4f, variance ~,4f, ESS ~,0f~%"
                    (mean xs) (variance xs) (effective-sample-size xs))))))

    (format t "~%Particle MCMC: exact in the limit, even with few particles~%")
    (let* ((obs '(:x :x :y :y :y :x :y :y))
           (exact (float (prob (lambda (s) (eq s :a))
                               (doquery :enumerate #'hmm (list obs))))))
      (format t "HMM, P(final state = :a), exact ~,4f~%" exact)
      (dolist (cfg '((:pimh 20) (:pgibbs 5) (:pgibbs 20)))
        (multiple-value-bind (xs stats)
            (doquery (first cfg) #'hmm (list obs) :samples 4000 :burn-in 200
                                                  :particles (second cfg))
          (format t "  ~(~7a~) with ~2d particles: ~,4f   (~a ~,2f)~%"
                  (first cfg) (second cfg)
                  (mean (mapcar (lambda (s) (if (eq s :a) 1d0 0d0)) xs))
                  (if (eq (first cfg) :pimh) "acceptance" "refresh rate")
                  (or (getf stats :acceptance) (getf stats :refresh-rate))))))
    (let ((ys (ssm-data 20)))
      (multiple-value-bind (ms) (rts-smoother ys)
        (format t "State-space model, whole path; exact smoothed means of x1, x10, x20: ~{~,3f~^ ~}~%"
                (list (aref ms 0) (aref ms 9) (aref ms 19)))
        (flet ((report (label estimates)
                 (format t "  ~36a ~{~,3f~^ ~}~%" label estimates))
               (from-dist (d)
                 (loop :for i :in '(0 9 19)
                       :collect (expect (lambda (p) (nth i p)) d)))
               (from-samples (xs)
                 (loop :for i :in '(0 9 19)
                       :collect (mean (mapcar (lambda (p) (nth i p)) xs)))))
          (report ":smc, 1000 particles"
                  (from-dist (doquery :smc #'ssm-path (list ys) :particles 1000)))
          (report ":lmh, 20000 samples"
                  (from-samples (doquery :lmh #'ssm-path (list ys) :samples 20000)))
          (report ":pimh, 100 particles, 400 runs"
                  (from-samples (doquery :pimh #'ssm-path (list ys)
                                         :particles 100 :samples 400 :burn-in 100)))
          (report ":pgibbs, 50 particles, 400 sweeps"
                  (from-samples (doquery :pgibbs #'ssm-path (list ys)
                                         :particles 50 :samples 400 :burn-in 100))))))

    (format t "~%Bayesian data analysis~%")
    (let* ((grid (loop :for k :below 1000 :collect (/ (+ k 0.5d0) 1000)))
           (d (doquery :enumerate #'placenta-previa (list grid 437 543))))
      (multiple-value-bind (lo hi) (dist-interval d 0.95)
        (format t "placenta previa, grid posterior: mean ~,4f, 95% interval [~,4f, ~,4f]~%"
                (expect #'identity d) lo hi))
      (format t "  exact Beta(438, 544): mean 0.4460, 95% interval [0.4151, 0.4772]~%"))
    (format t "same model, Beta(1,1) prior and binomial likelihood, :lmh (20000 samples):")
    (summarize-samples (doquery :lmh #'beta-binomial '(980 437) :samples 20000)
                       :names '("theta"))
    (format t "~%eight schools, half-Cauchy prior on tau, four :lmh chains of 20000:")
    (summarize-chains (doquery-chains :lmh #'eight-schools (list *schools-y* *schools-s*)
                                      :chains 4 :samples 20000 :burn-in 2000)
                      :names '("mu" "tau" "theta1" "theta2" "theta3" "theta4"
                               "theta5" "theta6" "theta7" "theta8"))))
