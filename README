Vipassana
=========

An Anglican-style probabilistic programming library in plain Common Lisp, with a
built-in automatic differentiation layer. No external dependencies; developed on SBCL.

You write a model as an ordinary function using sample and observe, then run any
of several inference algorithms on it.

Installation
------------

Put the repository where ASDF can find it (for example ~/common-lisp/ or
~/quicklisp/local-projects/), then:

(asdf:load-system :vipassana)
;; or, with Quicklisp
(ql:quickload :vipassana)

The package is vipassana, with the nickname vp.

Example
-------

A coin with an unknown bias, 15 heads in 50 flips:

(use-package :vipassana)

(defquery coin (heads flips)
  (let ((theta (sample (beta 1 1))))
    (observe (binomial flips theta) heads)
    theta))

(multiple-value-bind (samples stats)
    (doquery :nuts 'coin '(15 50) :samples 2000 :burn-in 1000)
  (format t "posterior mean ~,3f~%" (/ (reduce #'+ samples) (length samples))))
;; posterior mean is about 0.308; the exact answer is Beta(16, 36), mean 0.3077

What is in it
-------------

- **Models**: defquery, sample, observe, with vector parameters for normal,
  beta, binomial, flip, poisson and student-t, iid, independent, and the
  noncentered macro.
- **Distributions**: normal, beta, gamma, inverse-gamma, exponential, uniform, student-t,
  binomial, poisson, categorical, Dirichlet, multinomial, multivariate normal, LKJ,
  Wishart, mixtures, Gaussian processes, and others.
- **Inference** (doquery algorithm argument): :nuts, :hmc, :lmh, :gibbs (with
  conjugate updates), :smc, :tsmc (tempered SMC, returns the log evidence),
  :pimh, :pgibbs, :importance.
- **Automatic differentiation**: reverse-mode AD with $-prefixed operations ($+, $*,
  $exp, $matvec, $solve, $cholesky, $gather, and so on), including vector nodes
  for fast array code.
- **Diagnostics and model comparison**: summarize-chains, effective-sample-size,
  hpd-interval, waic, loo, loo-refit, kfold, elpd-difference.

License
-------

GPL-3.0. See LICENSE.
