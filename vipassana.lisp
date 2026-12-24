;;;; vipassana.lisp -- the library's entry point.  The code is in src/ (see the list below);
;;;; loading this file loads those files in order.  What the library is:
;;;;
;;;; the probabilistic functional programming of
;;;; pfp-paper.lisp / pfp-lisp.lisp, restructured in the style of
;;;; mini-anglican.lisp.  Plain Common Lisp with CLOS, no dependencies;
;;;; tested on SBCL.
;;;;
;;;; What is shared with mini-anglican.lisp
;;;;   - A query is an ordinary function (DEFQUERY) that calls SAMPLE and OBSERVE.
;;;;   - Distributions are CLOS objects with DRAW and LOG-PDF methods.
;;;;   - SAMPLE is a macro that gives each call site a unique id.
;;;;   - DOQUERY takes an algorithm keyword; the runtime is a set of special
;;;;     variables; zero-probability runs are abandoned with THROW.
;;;;   - :LMH is mini-anglican's lightweight Metropolis-Hastings, adapted.
;;;;
;;;; What is added
;;;;   - SUPPORT and DENSITY, generics for distributions with a finite support.
;;;;     CATEGORICAL is the paper's Dist as a distribution class; FLIP too.
;;;;   - :ENUMERATE, exact inference by replaying the query over every path
;;;;     through its choices (the paper's exhaustive enumeration).  Discrete
;;;;     probabilities stay exact rationals if you construct them as rationals.
;;;;   - :PIMH and :PGIBBS, particle MCMC: Markov chains whose moves are SMC runs
;;;;     (independent Metropolis-Hastings on the evidence estimate, and iterated
;;;;     conditional SMC), giving exact samples of whole execution paths.
;;;;   - :SMC, sequential Monte Carlo (a particle filter whose checkpoints are
;;;;     the OBSERVE calls).  Particles are advanced by replaying their recorded
;;;;     choices, so no continuations are needed.
;;;;   - Distributions for Bayesian data analysis: uniform, beta, gamma,
;;;;     exponential, inverse-gamma and scaled inverse chi-square, lognormal,
;;;;     half-normal, half-Cauchy, Student-t, Cauchy, binomial, Poisson and
;;;;     Dirichlet.  All but the Dirichlet have a symmetric, support-preserving
;;;;     local move (PROPOSE): reflected random walks for bounded and positive
;;;;     variables, steps of +-1 for counts.
;;;;   - Summaries: QUANTILE, CREDIBLE-INTERVAL, HPD-INTERVAL, DIST-QUANTILE and
;;;;     DIST-INTERVAL; DOQUERY-CHAINS with SPLIT-R-HAT, MULTI-CHAIN-ESS and the
;;;;     table printed by SUMMARIZE-CHAINS (BDA3, chapter 11).
;;;;   - :IMPORTANCE, likelihood weighting.  Without OBSERVE every run has weight
;;;;     1, which is the paper's randomization (rDist).
;;;;   - CONSTRAIN, hard conditioning on a boolean (an OBSERVE of probability 0
;;;;     or 1).
;;;;   - The $ operations ($+ $- $* $/ $exp $log ... $dot $matmul $cholesky $solve
;;;;     ...), arithmetic that is the CL operation on numbers and works
;;;;     elementwise on vectors and matrices, written once for plain numbers,
;;;;     complex numbers and the nodes of automatic differentiation.
;;;;   - Multivariate and matrix distributions: MVN, MVT, IID, INDEPENDENT (and
;;;;     vectorised constructors), MULTINOMIAL, DIRICHLET (list or vector values),
;;;;     LKJ-CHOLESKY, WISHART, INVERSE-WISHART, MIXTURE, CATEGORICAL-VECTOR and
;;;;     the Gaussian-process prior GP; local :LMH moves for matrix sites.
;;;;   - Automatic differentiation without dependencies: reverse mode (AD-GRADIENT,
;;;;     with fused rules for array operations), vector reverse mode (VAD-GRADIENT,
;;;;     whose nodes hold whole vectors and matrices), complex-step (CS-GRADIENT)
;;;;     and finite differences (FD-GRADIENT).
;;;;   - :HMC and :NUTS, Hamiltonian Monte Carlo and the No-U-Turn sampler on the
;;;;     unconstrained space of the continuous sites (log, logit, stick-breaking,
;;;;     Cholesky transforms), with dual-averaging step-size adaptation, a
;;;;     windowed diagonal mass matrix and Metropolis-Hastings moves for the
;;;;     discrete sites.
;;;;   - :ADVI, automatic differentiation variational inference with a
;;;;     mean-field or full-rank Gaussian, and INIT-FROM :ADVI to start :HMC and
;;;;     :NUTS from a fit.
;;;;
;;;; Return values of DOQUERY
;;;;   :enumerate  (values distribution evidence runs); the distribution is a
;;;;               normalised alist (value . probability)
;;;;   :importance a normalised alist (value . probability)
;;;;   :smc        (values alist log-evidence): a normalised alist and the
;;;;               estimate of the log marginal likelihood of the observations
;;;;   :pimh, :pgibbs  (values samples statistics), as :lmh
;;;;   :lmh        (values samples statistics): a list of SAMPLES return values,
;;;;               as in mini-anglican, and a plist with acceptance rates
;;;;   :hmc, :nuts (values samples statistics), the statistics including
;;;;               :ACCEPTANCE, :STEP-SIZE, :LEAPFROG-STEPS, :DIVERGENCES and
;;;;               :GRADIENT, the method used (:VECTOR-REVERSE-MODE, :REVERSE-MODE,
;;;;               :COMPLEX-STEP or :FINITE-DIFFERENCE)
;;;;   :advi       (values samples statistics): draws from a fitted Gaussian
;;;;               approximation; the statistics include :ELBO, :ELBO-TRACE,
;;;;               :MU and :SD (unconstrained scale), :FAMILY and :GRADIENT
;;;;
;;;; Model requirements: a query must be replay-safe (its only nondeterminism
;;;; is SAMPLE, and it changes no state outside itself).  :ENUMERATE needs every
;;;; SAMPLE to be from a distribution with a finite support.

;;;; SOURCE FILES, in load order (the same list is in vipassana.asd; tests/24-source-files.lisp
;;;; checks that the two agree and that no file in src/ is missing from them):
;;;;   package            the package and its exports
;;;;   base               types and forward declarations
;;;;   simd               SSE2 matrix-product kernels, and the choice of kernels (SBCL on x86-64 with the sb-simd contrib; else nothing)
;;;;   simd-avx2          AVX2 and FMA matrix-product kernels (used when the CPU has them)
;;;;   numerics           reverse-mode AD: nodes, the tape, scalar rules
;;;;   dollar-ops         the $ operations on numbers, complex numbers and nodes
;;;;   array-ops          vector nodes, matrices and the larger array toolkit under AD
;;;;   linalg             SVD, QR, eigendecomposition, PCA on plain numbers
;;;;   optimization       linear and quadratic programming, portfolios, the critical line algorithm
;;;;   gradients          more vector rules, Cholesky, AD-GRADIENT and VAD-GRADIENT
;;;;   distributions      the distribution classes and the univariate distributions
;;;;   multivariate       multivariate and matrix-valued distributions
;;;;   runtime            unconstrained parametrisation, the runtime, SAMPLE and OBSERVE
;;;;   more-distributions structured distributions; EMPIRICAL, HISTOGRAM, KDE
;;;;   exact-inference    distribution utilities, :ENUMERATE, :IMPORTANCE, :LMH
;;;;   hmc nuts gibbs     :HMC, :NUTS, :GIBBS
;;;;   smc pmcmc advi     :SMC and :TSMC, :PIMH and :PGIBBS, :ADVI
;;;;   doquery            DOQUERY and iteration with state merging
;;;;   diagnostics        summaries, R-hat, ESS, WAIC and LOO
;;;;   neural-networks    activations, networks, optimizers, training, Bayesian networks
;;;;   hmm                hidden Markov models: forward-backward, a differentiable likelihood, EM, Viterbi
;;;;
;;;; (load "vipassana.lisp") loads the sources, which takes a few seconds.  For fasls use
;;;; (asdf:load-system :vipassana), which compiles each file of src/ once.

(in-package #:cl-user)

(defparameter *vipassana-source-files*
  '("package" "base" "simd" "simd-avx2" "numerics" "dollar-ops" "array-ops" "linalg" "optimization" "gradients"
    "distributions" "multivariate" "runtime" "more-distributions" "exact-inference" "hmc" "nuts"
    "gibbs" "smc" "pmcmc" "advi" "doquery" "diagnostics" "neural-networks" "hmm")
  "The files of src/, in load order.")

(let ((here (make-pathname :name nil :type nil :version nil
                           :defaults (or *load-truename* *compile-file-truename*))))
  (dolist (name *vipassana-source-files*)
    (load (merge-pathnames (concatenate 'string "src/" name ".lisp") here))))
