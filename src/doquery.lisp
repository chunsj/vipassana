;;;; src/doquery.lisp -- DOQUERY and iteration with state merging.

(in-package #:vipassana)

;;; ------------------------------------------------------------------
;;; DOQUERY

(defun %advi-init (init-from thunk iterations elbo-samples family learning-rate init-tries
                   gradient)
  (ecase init-from
    ((nil) nil)
    (:advi (advi-start thunk iterations elbo-samples family
                       (and learning-rate (dbl learning-rate)) init-tries gradient))))

(defun doquery (algorithm query args &key (samples 1000) (burn-in 1000) (thin 1)
                                       (init-tries 10000)
                                       (rw-prob 0.8d0) (adapt t)
                                       (target-acceptance nil)
                                       (trajectory-length 2d0)
                                       (max-tree-depth 10)
                                       (gradient :auto)
                                       (particles nil)
                                       (resample-threshold 0.5d0)
                                       (pointwise nil) (omit nil) (moves 5) (ess-target 0.5d0) (conjugate t) (kernel :lmh)
                                       (iterations 2000) (elbo-samples 4) (learning-rate nil)
                                       (family :mean-field) (init-from nil))
  "Run (APPLY QUERY ARGS) under ALGORITHM: :ENUMERATE, :IMPORTANCE, :LMH, :GIBBS,
:SMC, :PIMH, :PGIBBS, :HMC, :NUTS or :ADVI.
SAMPLES is the number of runs for :IMPORTANCE and of samples for :LMH.
The remaining keywords are for :LMH only: RW-PROB is the probability of a local
random-walk move (0 gives the original prior-only moves), ADAPT turns on
step-size adaptation during burn-in toward TARGET-ACCEPTANCE (0.44 is the
optimum for one-dimensional random-walk moves, and each step moves one site).
PARTICLES and RESAMPLE-THRESHOLD are for :SMC, :PIMH and :PGIBBS: the number
of particles (default 1000 for :SMC, 100 for :PIMH and :PGIBBS), and the fraction
of it below which the effective sample size triggers resampling (a value above 1
resamples at every observation).  For :PIMH and :PGIBBS, SAMPLES, BURN-IN and
THIN count whole SMC runs.
:HMC is Hamiltonian Monte Carlo on the continuous sites, with Metropolis-Hastings
for the discrete ones.  TARGET-ACCEPTANCE (default 0.8 for :HMC and 0.44 for
:LMH) is the goal of the step-size adaptation during BURN-IN (ADAPT NIL turns
the adaptation off), TRAJECTORY-LENGTH is step size times number of leapfrog
steps, and GRADIENT is :AUTO (the default: vector reverse-mode differentiation
or, if the model does not support it, scalar reverse-mode or complex-step
differentiation, each checked against finite differences, which is the last
resort), :VECTOR-REVERSE-MODE, :REVERSE-MODE, :COMPLEX-STEP, :FINITE-DIFFERENCE, or a function (LOG-DENSITY Q) that returns
the gradient vector at Q.  See the comment before HMC-RUN.
:NUTS is the No-U-Turn sampler on the same unconstrained space (it ignores
TRAJECTORY-LENGTH; MAX-TREE-DEPTH, default 10, bounds the trajectory at
2^depth leapfrog steps).
:ADVI is automatic differentiation variational inference: a Gaussian
approximation to the posterior over the unconstrained coordinates of the
continuous sites, fitted by stochastic gradient ascent (Adam) on the ELBO.
FAMILY is :MEAN-FIELD (independent coordinates; the default) or :FULL-RANK
(with correlations), ITERATIONS the number of optimiser steps, ELBO-SAMPLES the
number of draws per gradient, LEARNING-RATE the initial Adam step size (NIL, the
default, tries five step sizes briefly and continues with the best), and
SAMPLES the number of draws taken from the fitted approximation.  It returns
(values samples statistics), the statistics including :ELBO, :ELBO-TRACE, :MU
and :SD; the models must have no discrete sites.  GRADIENT is as for :HMC.
INIT-FROM :ADVI (for :HMC and :NUTS) starts the sampler at the mean of a
variational fit with its variances as the initial mass matrix (the
variational keywords above apply to that fit).  The fit is only a starting
point: the chain is still an exact sampler.
:GIBBS updates every discrete site that has a finite support from its exact
conditional distribution (see GIBBS-SITE-STEP) and the other sites by
single-site Metropolis-Hastings; the discrete sites of :HMC and :NUTS are
updated the same way.
POINTWISE T (for :LMH, :GIBBS, :HMC and :NUTS) records the log-likelihood of each
observed datum for every retained sample, as the :POINTWISE entry of the
statistics, for WAIC and LOO.  A vector observed under INDEPENDENT, IID or
a vector NORMAL counts as one datum per component.
OMIT I, or a list of indices, (for the same algorithms) leaves those data out of the conditioning, counted
the same way: it is still recorded under POINTWISE but does not affect the
posterior.  LOO-REFIT uses this."
  (let ((thunk (lambda () (apply query args)))
        (*collect-pointwise* pointwise)
        (*omit* (if (integerp omit) (list omit) omit)))
    (ecase algorithm
      (:enumerate  (enumerate-query thunk))
      (:importance (importance-query thunk samples))
      (:lmh        (lmh-query thunk samples burn-in thin init-tries
                              (dbl rw-prob) adapt (dbl (or target-acceptance 0.44d0))))
      (:hmc        (hmc-query thunk samples burn-in thin init-tries
                              (dbl (or target-acceptance 0.8d0)) (dbl trajectory-length)
                              gradient adapt :hmc 10
                              (%advi-init init-from thunk iterations elbo-samples family
                                          learning-rate init-tries gradient)))
      (:nuts       (hmc-query thunk samples burn-in thin init-tries
                              (dbl (or target-acceptance 0.8d0)) (dbl trajectory-length)
                              gradient adapt :nuts max-tree-depth
                              (%advi-init init-from thunk iterations elbo-samples family
                                          learning-rate init-tries gradient)))
      (:advi       (advi-query thunk samples iterations elbo-samples family
                               (and learning-rate (dbl learning-rate)) init-tries gradient))
      (:gibbs      (gibbs-query thunk samples burn-in thin init-tries (dbl rw-prob) conjugate))
      (:smc        (smc-query thunk (or particles 1000) (dbl resample-threshold)))
      (:tsmc       (tsmc-query thunk (or particles 1000) init-tries (dbl rw-prob) moves
                               (dbl ess-target) kernel gradient max-tree-depth))
      (:pimh       (pimh-query thunk samples burn-in thin (or particles 100)
                               (dbl resample-threshold)))
      (:pgibbs     (pgibbs-query thunk samples burn-in thin (or particles 100)
                                 (dbl resample-threshold))))))

(defun doquery-chains (algorithm query args &rest keys &key (chains 4) &allow-other-keys)
  "Run CHAINS independent chains of :LMH, :GIBBS, :HMC, :NUTS, :ADVI, :PIMH or :PGIBBS.  The other keywords
are those of DOQUERY.  Each :LMH chain starts from its own draw from the prior,
which is usually overdispersed relative to the posterior, as BDA recommends for
checking convergence.  Returns (values list-of-chains list-of-statistics)."
  (unless (member algorithm '(:lmh :gibbs :pimh :pgibbs :hmc :nuts :advi))
    (error "DOQUERY-CHAINS needs :LMH, :GIBBS, :HMC, :NUTS, :ADVI, :PIMH or :PGIBBS, not ~a" algorithm))
  (let ((options (loop :for (k v) :on keys :by #'cddr
                       :unless (eq k :chains) :append (list k v)))
        (results '()))
    (loop :repeat chains
          :do (push (multiple-value-list (apply #'doquery algorithm query args options))
                   results))
    (setf results (nreverse results))
    (values (mapcar #'first results) (mapcar #'second results))))

;;; ------------------------------------------------------------------
;;; Iteration with state merging (paper Sections 4 and 5)
;;; A step is a query from a state to a next state.  Enumerating one step per
;;; distinct state and merging between steps keeps iteration polynomial.

(defun trace-dists (n query x &key (merge t))
  "Exact distributions after 1..N steps, oldest first."
  (let ((d (list (cons x 1)))
        (ds '()))
    (dotimes (i n (nreverse ds))
      (declare (ignorable i))
      (setf d (loop :for (s . p) :in d
                    :nconc (loop :for (s2 . q) :in (doquery :enumerate query (list s))
                                :collect (cons s2 (* p q)))))
      (when merge (setf d (collect d)))
      (push d ds))))

(defun iterate-dist (n query x &key (merge t))
  (if (zerop n)
      (list (cons x 1))
      (car (last (trace-dists n query x :merge merge)))))
