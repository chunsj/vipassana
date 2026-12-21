;;;; vipassana.lisp -- the probabilistic functional programming of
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

(defpackage #:vipassana (:nicknames #:vp)
            (:use #:cl)
            (:export #:defquery #:sample #:observe #:constrain #:doquery
                     #:distribution #:draw #:log-pdf #:support #:density
                     #:normal #:flip #:categorical #:uniform-dist
                     #:uniform-continuous #:beta #:gamma #:exponential #:inverse-gamma
                     #:scaled-inv-chi-square #:lognormal #:half-normal #:half-cauchy
                     #:student-t #:cauchy #:binomial #:poisson #:dirichlet
                     #:quantile #:quantiles #:credible-interval #:hpd-interval
                     #:dist-quantile #:dist-interval #:doquery-chains #:split-r-hat
                     #:multi-chain-ess #:summarize-chains #:summarize-samples
                     #:iterate-dist #:trace-dists
                     #:propose #:effective-sample-size
                     #:mean #:variance #:frequencies #:prob #:expect #:show
                     #:log-gamma #:log-beta #:log-choose
                     #:$+ #:$- #:$* #:$/ #:$exp #:$log #:$sqrt #:$expt #:$sin #:$cos #:$tan
                     #:$tanh #:$abs #:$log1p #:$sigmoid #:$log-gamma #:$max #:$min
                     #:$< #:$> #:$<= #:$>= #:$= #:$plusp #:$minusp
                     #:$vector #:$matrix #:$identity #:$diag #:$aref #:$length #:$sum #:$dot
                     #:$matvec #:$matmul #:$transpose #:$cholesky #:$solve-lower
                     #:$solve-lower-t #:$log-det-chol
                     #:$zeros #:$ones #:$trace #:$outer #:$subvector #:$row #:$col #:$concat #:$map
                     #:$logsumexp #:$softmax #:$solve #:$inverse #:$cholesky-solve #:$solve-spd #:$logdet #:mvt #:mvt-from-cholesky #:mixture #:categorical-vector #:gp #:$se-kernel #:$matern32-kernel #:$matern52-kernel
                     #:independent #:lkj-cholesky #:wishart #:inverse-wishart #:not-positive-definite #:mvn #:mvn-from-cholesky #:iid #:$gather #:noncentered #:multinomial
                     #:fd-gradient #:cs-gradient #:waic #:loo #:loo-refit #:kfold #:elpd-difference #:ad-gradient #:vad-gradient #:digamma #:hmc-kind
                     #:empirical #:histogram #:kde #:histogram-edges #:histogram-probabilities #:kde-bandwidth
                     #:svd #:qr #:symmetric-eigen #:pinv #:lstsq #:matrix-rank #:condition-number #:matrix-norm #:slogdet #:determinant #:pca
                     #:linear-program #:box-constraints #:quadratic-program #:mean-variance-portfolio
                     #:cla #:efficient-frontier #:frontier-portfolio #:frontier-portfolios #:frontier-returns
                     #:frontier-variances #:frontier-lambdas #:mean-covariance))

(in-package #:vipassana)

;; Functions used before their definition below.
(deftype %dvec () '(simple-array double-float (*)))
(deftype %dim () '(unsigned-byte 28))

(declaim (ftype function %logsumexp-seq %log-pdf-vn %has-node-p %real-array ad-gradient %make-normal-vec %scalarize %gather-range %vtransform %size %vp1 %vtranspose %vrow %vcol %vsubvector %vdiag %vtrace %vouter %vlogdet %vsolve-lower %vcholesky $> $+ $- $log-gamma %vector-arg-p %broadcast-constructor hmc-site hmc-observe hmc-problem hmc-trial-ratio-1 square quantile-of-sorted))

;;; ------------------------------------------------------------------
;;; Numerics

;;; Reverse-mode automatic differentiation.  A NODE is a scalar computed from
;;; the variables whose gradient is wanted: it records its value, its (at most
;;; two) parent nodes and the partial derivative with respect to each.  The $
;;; operations below build nodes whenever an argument is one, and push them on
;;; *TAPE* in creation order; AD-GRADIENT then runs the tape backwards.  A
;;; vector or matrix of nodes is an ordinary array whose elements are nodes, so
;;; every array operation is differentiated through its scalar operations.
(defstruct (node (:constructor %make-node (value a da b db)) (:copier nil))
  (value 0d0 :type double-float)
  (adjoint 0d0 :type double-float)
  (a nil) (da 0d0 :type double-float)
  (b nil) (db 0d0 :type double-float))

(defstruct (vnode (:constructor %make-vnode (value adjoint dims)) (:copier nil))
  (value nil :type (simple-array double-float (*)))
  (adjoint nil :type (simple-array double-float (*)))
  (dims nil :type list))

(defvar *vector-nodes* nil
  "True while VAD-GRADIENT runs: array operations on nodes make vector nodes.")

(defvar *tape* :off
  "The nodes created so far (latest first) while AD-GRADIENT runs; :OFF otherwise.")

(declaim (inline %val %scalar-p))
(defun %val (x) (if (node-p x) (node-value x) x))
(defun %scalar-p (x) (or (numberp x) (node-p x)))

(declaim (inline %on-tape %add-adjoint %dv))
(defun %on-tape (fn) (when (listp *tape*) (push fn *tape*)))
(defun %add-adjoint (x g) (when (node-p x) (incf (node-adjoint x) g)))
(defun %dv (x)
  "The value of the number or node X as a double-float."
  (if (node-p x) (node-value x) (float x 1d0)))

(defun %mk (value a da b db)
  "A node with value VALUE and partial derivatives DA and DB with respect to the
parents A and B, or just VALUE if neither parent is a node."
  (if (or (node-p a) (node-p b))
      (let ((n (%make-node (float value 1d0) (and (node-p a) a) (float da 1d0)
                           (and (node-p b) b) (float db 1d0))))
        (when (listp *tape*) (push n *tape*))
        n)
      value))

(defun dbl (x)
  "X as a double-float (a complex number becomes a complex of double-floats; an
automatic-differentiation node is returned unchanged)."
  (cond ((node-p x) x)
        ((complexp x) (coerce x '(complex double-float)))
        (t (float x 1d0))))

(defun uniform-01 ()
  "Uniform on (0,1], safe to pass to LOG."
  (- 1d0 (random 1d0)))

(defun standard-normal ()
  (* (sqrt (* -2d0 (log (uniform-01))))
     (cos (* 2d0 pi (uniform-01)))))

(defparameter *lanczos*
  #(676.5203681218851d0 -1259.1392167224028d0 771.32342877765313d0
    -176.61502916214059d0 12.507343278686905d0 -0.13857109526572012d0
    9.9843695780195716d-6 1.5056327351493116d-7))

(declaim (type (simple-array double-float (8)) *lanczos-d*))
(defparameter *lanczos-d*
  (make-array 8 :element-type 'double-float
                :initial-contents '(676.5203681218851d0 -1259.1392167224028d0 771.32342877765313d0
                                    -176.61502916214059d0 12.507343278686905d0 -0.13857109526572012d0
                                    9.9843695780195716d-6 1.5056327351493116d-7)))

(declaim (inline %log-gamma-fast))
(defun %log-gamma-fast (x)
  "LOG-GAMMA for a double-float X >= 0.5, without generic arithmetic."
  (declare (type (double-float 0.5d0) x) (optimize speed (safety 0))
           #+sbcl (sb-ext:muffle-conditions sb-ext:compiler-note))   ; the boxed result is inherent
  (let* ((x (- x 1d0)) (a 0.99999999999980993d0) (tt (+ x 7.5d0)))
    (declare (type (double-float -0.5d0) x) (type double-float a) (type (double-float 7d0) tt))
    (dotimes (i 8)
      (incf a (/ (aref *lanczos-d* i) (+ x (float (1+ i) 1d0)))))
    ;; TT >= 7, and the Lanczos sum A is positive for X >= -1/2 (it is about 1 to 3);
    ;; saying so lets SBCL see that both logarithms are real, so no generic arithmetic.
    (+ 0.9189385332046727d0 (* (+ x 0.5d0) (log tt)) (- tt)
       (log (the (double-float 0d0) a)))))

(defun log-gamma (x)
  "log Gamma(x) for x > 0 (Lanczos approximation, g = 7); also accepts complex
arguments with a positive real part."
  (declare #+sbcl (sb-ext:muffle-conditions sb-ext:compiler-note))
  (when (and (typep x 'double-float) (>= x 0.5d0))
    (return-from log-gamma (%log-gamma-fast x)))
  (let ((x (dbl x)))
    (if (< (realpart x) 0.5d0)
        (- (log (/ pi (sin (* pi x)))) (log-gamma (- 1d0 x)))
        (let* ((x (- x 1d0))
               (a 0.99999999999980993d0)
               (tt (+ x 7.5d0)))
          (loop for c across *lanczos*
                for i from 1
                do (incf a (/ c (+ x i))))
          (+ (* 0.5d0 (log (* 2d0 pi)))
             (* (+ x 0.5d0) (log tt))
             (- tt)
             (log a))))))

(defun log-choose (n k)
  "log of the binomial coefficient C(n, k), for real n and k with 0 <= k <= n."
  (- (log-gamma (+ n 1)) (log-gamma (+ k 1)) (log-gamma (+ (- n k) 1))))

(defun binomial-coefficient (n k)
  "Exact integer C(n,k)."
  (let ((k (min k (- n k))) (c 1))
    (loop for i from 1 to k do (setf c (/ (* c (- (1+ n) i)) i)))
    c))

(defun gamma-sample (k)
  "A draw from Gamma(shape K, scale 1), by the Marsaglia-Tsang method."
  (if (< k 1d0)
      (* (gamma-sample (+ k 1d0)) (expt (uniform-01) (/ 1d0 k)))
      (let* ((d (- k (/ 1d0 3d0)))
             (c (/ 1d0 (sqrt (* 9d0 d)))))
        (loop
          (let* ((z (standard-normal))
                 (v (expt (+ 1d0 (* c z)) 3)))
            (when (and (> v 0d0)
                       (< (log (uniform-01))
                          (+ (* 0.5d0 z z)
                             (* d (+ (- 1d0 v) (log v))))))
              (return (* d v))))))))

(defun poisson-sample (lam)
  "A draw from Poisson(LAM).  Large rates are split into chunks of at most 30
so that exp(-rate) cannot underflow."
  (let ((total 0) (lam (dbl lam)))
    (loop while (> lam 0d0)
          do (let* ((chunk (min lam 30d0))
                    (limit (exp (- chunk)))
                    (p 1d0)
                    (k -1))
               (loop do (incf k)
                        (setf p (* p (random 1d0)))
                     while (> p limit))
               (incf total k)
               (decf lam chunk)))
    total))

(defun reflect-interval (x lo hi)
  "Fold X back into [LO, HI] by reflection at the ends."
  (let* ((w (- hi lo))
         (y (mod (- x lo) (* 2 w))))
    (+ lo (if (> y w) (- (* 2 w) y) y))))

(defun require-positive (name x)
  (unless (and (%scalar-p x) ($> x 0))
    (error "~a must be positive, got ~a" name x))
  (dbl x))

;;; ------------------------------------------------------------------
;;; $ operations: arithmetic written once for plain numbers, complex numbers
;;; and arrays.
;;;
;;; $+ $- $* $/ and the $-functions work on
;;;   - numbers: they are then exactly the CL operations (inlined, no overhead);
;;;   - vectors and matrices (arrays of numbers): elementwise, with a number
;;;     broadcast against an array (two arrays must have equal dimensions).
;;; Code written with them runs unchanged under every algorithm.  The
;;; multivariate distributions below are written with them so that, when
;;; gradients are added, the same code can be differentiated.  A new numeric
;;; type (such as a node of an automatic-differentiation tape) is added by
;;; extending the scalar and array dispatch in this section.
;;;
;;; Rules.  $* is the elementwise product ($MATMUL is the matrix product).
;;; Comparisons and $ABS, $MAX, $MIN look only at the real part, so they are
;;; correct for the complex numbers used by complex-step differentiation.
;;; Arrays are vectors (rank 1) and matrices (rank 2).  Results are
;;; (SIMPLE-ARRAY DOUBLE-FLOAT) when every element is a double-float.

(defun %float (x)
  (if (realp x) (float x 1d0) x))

(defun %tighten (a)
  "A fresh array like A, with element type DOUBLE-FLOAT when every element is one."
  (let ((n (array-total-size a)))
    (if (loop for i below n always (typep (row-major-aref a i) 'double-float))
        (let ((out (make-array (array-dimensions a) :element-type 'double-float)))
          (dotimes (i n out) (setf (row-major-aref out i) (row-major-aref a i))))
        a)))

(defun %map1 (f a)
  (let ((out (make-array (array-dimensions a))))
    (dotimes (i (array-total-size a))
      (setf (row-major-aref out i) (funcall f (row-major-aref a i))))
    (%tighten out)))

(defun %map2 (f a b)
  (unless (equal (array-dimensions a) (array-dimensions b))
    (error "$ operation on arrays of different dimensions: ~a and ~a"
           (array-dimensions a) (array-dimensions b)))
  (let ((out (make-array (array-dimensions a))))
    (dotimes (i (array-total-size a))
      (setf (row-major-aref out i)
            (funcall f (row-major-aref a i) (row-major-aref b i))))
    (%tighten out)))

(defun %broadcast2 (f a b)
  (cond ((and (arrayp a) (arrayp b)) (%map2 f a b))
        ((arrayp a) (%map1 (lambda (x) (funcall f x b)) a))
        ((arrayp b) (%map1 (lambda (y) (funcall f a y)) b))
        ((and (%scalar-p a) (%scalar-p b)) (funcall f a b))
        (t (error "No $ operation for ~s and ~s" a b))))

;; Scalar operations on numbers and nodes.
(defun %sadd (a b)
  (if (and (numberp a) (numberp b)) (+ a b) (%mk (+ (%val a) (%val b)) a 1d0 b 1d0)))
(defun %ssub (a b)
  (if (and (numberp a) (numberp b)) (- a b) (%mk (- (%val a) (%val b)) a 1d0 b -1d0)))
(defun %smul (a b)
  (if (and (numberp a) (numberp b))
      (* a b)
      (let ((va (%val a)) (vb (%val b))) (%mk (* va vb) a vb b va))))
(defun %sdiv (a b)
  (if (and (numberp a) (numberp b))
      (/ a b)
      (let ((va (%val a)) (vb (%val b)))
        (%mk (/ va vb) a (/ 1 vb) b (- (/ va (* vb vb)))))))
(defun %sneg (a) (%mk (- (%val a)) a -1d0 nil 0d0))
(defun %sexpt (a b)
  (if (and (numberp a) (numberp b))
      (expt a b)
      (let* ((va (%val a)) (vb (%val b)) (r (expt va vb)))
        (%mk r a (if (node-p a) (* vb (expt va (- vb 1))) 0d0)
             b (if (node-p b) (* r (log va)) 0d0)))))

(declaim (ftype function %fused1 %fused2 %arith2 %arith1 %fused-add %fused-sub %fused-mul %fused-div %fused-neg %rule-expt %vfused-add %vfused-sub %vfused-mul %vfused-div %vfused-neg %vfused-expt))
(declaim (inline %add2 %sub2 %mul2 %div2))
(defun %add2 (a b) (if (and (numberp a) (numberp b)) (+ a b) (%arith2 #'%fused-add #'%sadd a b #'%vfused-add)))
(defun %sub2 (a b) (if (and (numberp a) (numberp b)) (- a b) (%arith2 #'%fused-sub #'%ssub a b #'%vfused-sub)))
(defun %mul2 (a b) (if (and (numberp a) (numberp b)) (* a b) (%arith2 #'%fused-mul #'%smul a b #'%vfused-mul)))
(defun %div2 (a b) (if (and (numberp a) (numberp b)) (/ a b) (%arith2 #'%fused-div #'%sdiv a b #'%vfused-div)))

(defun $+ (&rest args)
  "Sum of the arguments (numbers or arrays, elementwise); 0 for no arguments."
  (if args (reduce #'%add2 args) 0))
(define-compiler-macro $+ (&whole form &rest args)
  (if (= (length args) 2) `(%add2 ,@args) form))

(defun $- (first &rest rest)
  "(- a) negates; (- a b c ...) subtracts.  Numbers or arrays, elementwise."
  (cond ((null rest) (cond ((numberp first) (- first))
                           ((node-p first) (%sneg first))
                           (t (%arith1 #'%fused-neg #'$- first #'%vfused-neg))))
        (t (reduce #'%sub2 rest :initial-value first))))
(define-compiler-macro $- (&whole form first &rest rest)
  (if (= (length rest) 1) `(%sub2 ,first ,@rest) form))

(defun $* (&rest args)
  "Elementwise product of the arguments (not the matrix product); 1 for none."
  (if args (reduce #'%mul2 args) 1))
(define-compiler-macro $* (&whole form &rest args)
  (if (= (length args) 2) `(%mul2 ,@args) form))

(defun $/ (first &rest rest)
  "(/ a) is the reciprocal; (/ a b c ...) divides.  Numbers or arrays, elementwise."
  (cond ((null rest) (%div2 1 first))
        (t (reduce #'%div2 rest :initial-value first))))
(define-compiler-macro $/ (&whole form first &rest rest)
  (if (= (length rest) 1) `(%div2 ,first ,@rest) form))

(declaim (inline %storage %elt-dv))
(defun %storage (a)
  "The flat storage vector of a simple array."
  (if (typep a '(simple-array * (*))) a (sb-ext:array-storage-vector a)))
(defun %elt-dv (s i)
  (declare (type fixnum i))
  (if (simple-vector-p s) (%dv (svref s i)) (aref (the (simple-array double-float (*)) s) i)))
(defun %simple-array-p (a)
  (typep a '(or (simple-array t) (simple-array double-float))))

(defmacro %fused1-loop (a v form)
  "Elementwise function of the array A of nodes, with one tape entry for all the
elements.  FORM, with V bound to an element's value, returns the function value
and its derivative."
  `(let* ((a ,a) (n (array-total-size a)) (sa (%storage a))
          (out (make-array (array-dimensions a))) (so (%storage out))
          (d (make-array n :element-type 'double-float)))
     (declare (type fixnum n) (type simple-vector so)
              (type (simple-array double-float (*)) d))
     (dotimes (i n)
       (let ((,v (%elt-dv sa i)))
         (declare (type double-float ,v))
         (multiple-value-bind (value dv) ,form
           (declare (type double-float value dv))
           (setf (aref d i) dv (svref so i) (%make-node value nil 0d0 nil 0d0)))))
     (when (simple-vector-p sa)
       (%on-tape
        (lambda ()
          (dotimes (i n)
            (let ((g (node-adjoint (svref so i))))
              (declare (type double-float g))
              (unless (zerop g) (%add-adjoint (svref sa i) (* g (aref d i)))))))))
     out))

(defmacro %define-fused2 (name (va vb) value da db)
  "Elementwise binary operation on arrays (or an array and a scalar, which is
broadcast) with one tape entry for all the elements."
  `(defun ,name (a b)
     (let* ((a-arr (arrayp a)) (b-arr (arrayp b))
            (dims (array-dimensions (if a-arr a b))))
       (when (and a-arr b-arr (not (equal dims (array-dimensions b))))
         (error "$ operation on arrays of different dimensions: ~a and ~a" dims (array-dimensions b)))
       (let* ((n (reduce #'* dims))
              (sa (and a-arr (%storage a))) (sb (and b-arr (%storage b)))
              (ca (if a-arr 0d0 (%dv a))) (cb (if b-arr 0d0 (%dv b)))
              (out (make-array dims)) (so (%storage out))
              (pa (make-array n :element-type 'double-float))
              (pb (make-array n :element-type 'double-float)))
         (declare (type fixnum n) (type double-float ca cb) (type simple-vector so)
                  (type (simple-array double-float (*)) pa pb))
         (dotimes (i n)
           (let ((,va (if a-arr (%elt-dv sa i) ca)) (,vb (if b-arr (%elt-dv sb i) cb)))
             (declare (type double-float ,va ,vb))
             (setf (aref pa i) ,da (aref pb i) ,db
                   (svref so i) (%make-node ,value nil 0d0 nil 0d0))))
         (%on-tape
          (lambda ()
            (let ((total-a 0d0) (total-b 0d0))
              (declare (type double-float total-a total-b))
              (dotimes (i n)
                (let ((g (node-adjoint (svref so i))))
                  (declare (type double-float g))
                  (unless (zerop g)
                    (if a-arr
                        (when (simple-vector-p sa) (%add-adjoint (svref sa i) (* g (aref pa i))))
                        (incf total-a (* g (aref pa i))))
                    (if b-arr
                        (when (simple-vector-p sb) (%add-adjoint (svref sb i) (* g (aref pb i))))
                        (incf total-b (* g (aref pb i)))))))
              (unless a-arr (%add-adjoint a total-a))
              (unless b-arr (%add-adjoint b total-b)))))
         out))))

(%define-fused2 %fused-add (a b) (+ a b) 1d0 1d0)
(%define-fused2 %fused-sub (a b) (- a b) 1d0 -1d0)
(%define-fused2 %fused-mul (a b) (* a b) b a)
(%define-fused2 %fused-div (a b) (/ a b) (/ 1d0 b) (- (/ a (* b b))))
(defun %fused-neg (a) (%fused1-loop a v (values (- v) -1d0)))

;;; Vector nodes.  A VNODE is a whole vector or matrix in the computation graph:
;;; its values and its adjoints are two arrays of double-floats, so an
;;; elementwise operation, a product or a reduction costs one loop over unboxed
;;; numbers forward, one closure on the tape and one loop backward, with no node
;;; per element.  They are made only when *VECTOR-NODES* is true (VAD-GRADIENT
;;; binds it): an array of nodes meets a $ operation, or HMC-FROM-U slices the
;;; coordinates of a vector-valued site.  A vnode is not a Lisp array, so AREF
;;; and LENGTH do not work on it; use $AREF and $LENGTH.  An operation with no
;;; vector rule turns its vnode arguments into arrays of ordinary nodes
;;; (%SCALARIZE), so it still differentiates correctly, only more slowly.

(defun %new-vnode (values dims)
  (%make-vnode values (make-array (length values) :element-type 'double-float :initial-element 0d0)
               dims))

(defun %gather (a)
  "A vnode with the values of the simple array A of numbers and nodes; its
adjoint goes to the nodes in A."
  (let* ((dims (array-dimensions a)) (n (array-total-size a)) (sa (%storage a))
         (val (make-array n :element-type 'double-float)))
    (declare (type fixnum n))
    (dotimes (i n) (setf (aref val i) (%elt-dv sa i)))
    (let ((v (%new-vnode val dims)))
      (when (simple-vector-p sa)
        (%on-tape
         (lambda ()
           (let ((adj (vnode-adjoint v)))
             (dotimes (i n)
               (let ((g (aref adj i)))
                 (unless (zerop g) (%add-adjoint (svref sa i) g))))))))
      v)))

(defun %gather-range (nodes start n)
  "A vector vnode from the N nodes NODES[START ...]."
  (declare (type fixnum start n) (type simple-vector nodes))
  (let ((val (make-array n :element-type 'double-float)))
    (dotimes (i n) (setf (aref val i) (%dv (svref nodes (+ start i)))))
    (let ((v (%new-vnode val (list n))))
      (%on-tape
       (lambda ()
         (let ((adj (vnode-adjoint v)))
           (dotimes (i n) (%add-adjoint (svref nodes (+ start i)) (aref adj i))))))
      v)))

(defun %scalarize (v)
  "An array of ordinary nodes with the values of the vnode V; their adjoints
are added to V's."
  (let* ((val (vnode-value v)) (n (length val))
         (out (make-array (vnode-dims v))) (so (%storage out)))
    (declare (type simple-vector so))
    (dotimes (i n) (setf (svref so i) (%make-node (aref val i) nil 0d0 nil 0d0)))
    (%on-tape
     (lambda ()
       (let ((adj (vnode-adjoint v)))
         (dotimes (i n) (incf (aref adj i) (node-adjoint (svref so i)))))))
    out))

(defun %vnode-of (x)
  "X as a vnode: a vnode is returned as it is, an array is gathered."
  (cond ((vnode-p x) x)
        ((and (arrayp x) (%simple-array-p x)) (%gather x))
        ((and (vectorp x) (not (stringp x))) (%gather (coerce x 'simple-vector)))
        (t (error "Not a vector or matrix: ~s" x))))

(defun %size (x)
  (cond ((vnode-p x) (length (vnode-value x)))
        ((arrayp x) (array-total-size x))
        ((listp x) (length x))
        (t 1)))

(defun %operand (x)
  "(values DATA CONSTANT OWNER DIMS) for an argument of a vector operation: DATA
is a double-float vector of values (NIL for a scalar, whose value is CONSTANT);
OWNER is the vnode or scalar node that receives the adjoint, or NIL."
  (cond ((vnode-p x) (values (vnode-value x) 0d0 x (vnode-dims x)))
        ((arrayp x)
         (cond ((%has-node-p x)
                (let ((g (%vnode-of x))) (values (vnode-value g) 0d0 g (vnode-dims g))))
               ((typep x '(simple-array double-float))
                (values (%storage x) 0d0 nil (array-dimensions x)))
               (t (values (%storage (%real-array x)) 0d0 nil (array-dimensions x)))))
        ((listp x) (%operand (coerce x 'simple-vector)))
        (t (values nil (%dv x) (and (node-p x) x) nil))))

(defun %vector-path-p (a b)
  "True if a binary vector operation on A and B should use vnodes."
  (or (vnode-p a) (vnode-p b)
      (and *vector-nodes*
           (or (arrayp a) (arrayp b))
           (or (%has-node-p a) (%has-node-p b))
           (or (not (arrayp a)) (%simple-array-p a))
           (or (not (arrayp b)) (%simple-array-p b)))))

(defun %vback (r owner p)
  "Add (adjoint of R) * P to the adjoint of OWNER, a vnode or a scalar node."
  (declare (type vnode r) (type (simple-array double-float (*)) p) (optimize speed))
  (let ((g (vnode-adjoint r)) (n (length p)))
    (cond ((vnode-p owner)
           (let ((adj (vnode-adjoint owner)))
             (dotimes (i n) (incf (aref adj i) (* (aref g i) (aref p i))))))
          ((node-p owner)
           (let ((s 0d0))
             (declare (type double-float s))
             (dotimes (i n) (incf s (* (aref g i) (aref p i))))
             (incf (node-adjoint owner) s))))
    nil))

(defmacro %define-vfused2 (name (va vb) value da db)
  "Elementwise binary operation with vnodes: one loop, one tape entry."
  `(defun ,name (a b)
     (multiple-value-bind (xa ca oa dima) (%operand a)
       (multiple-value-bind (xb cb ob dimb) (%operand b)
         (declare (type double-float ca cb))
         (when (and xa xb (not (equal dima dimb)))
           (error "$ operation on arrays of different dimensions: ~a and ~a" dima dimb))
         (let* ((dims (or dima dimb)) (n (if xa (length xa) (length xb)))
                (out (make-array n :element-type 'double-float))
                (pa (make-array n :element-type 'double-float))
                (pb (make-array n :element-type 'double-float)))
           (declare (type fixnum n) (type (simple-array double-float (*)) out pa pb))
           (dotimes (i n)
             (let ((,va (if xa (aref (the (simple-array double-float (*)) xa) i) ca))
                   (,vb (if xb (aref (the (simple-array double-float (*)) xb) i) cb)))
               (declare (type double-float ,va ,vb))
               (setf (aref out i) ,value (aref pa i) ,da (aref pb i) ,db)))
           (let ((r (%new-vnode out dims)))
             (%on-tape (lambda () (when oa (%vback r oa pa)) (when ob (%vback r ob pb))))
             r))))))

(%define-vfused2 %vfused-add (a b) (+ a b) 1d0 1d0)
(%define-vfused2 %vfused-sub (a b) (- a b) 1d0 -1d0)
(%define-vfused2 %vfused-mul (a b) (* a b) b a)
(%define-vfused2 %vfused-div (a b) (/ a b) (/ 1d0 b) (- (/ a (* b b))))
(%define-vfused2 %vfused-expt (a b) (expt a b) (* b (expt a (- b 1d0)))
                 (if (> a 0d0) (* (expt a b) (log a)) 0d0))

(defmacro %vfused1-loop (a v form)
  "Elementwise function of a vnode or array A of nodes.  FORM, with V bound to an
element's value, returns the function value and its derivative."
  `(let* ((in (%vnode-of ,a)) (x (vnode-value in)) (n (length x))
          (y (make-array n :element-type 'double-float))
          (d (make-array n :element-type 'double-float)))
     (declare (type vnode in) (type fixnum n)
              (type (simple-array double-float (*)) x y d))
     (dotimes (i n)
       (let ((,v (aref x i)))
         (declare (type double-float ,v))
         (multiple-value-bind (value dv) ,form
           (declare (type double-float value dv))
           (setf (aref y i) value (aref d i) dv))))
     (let ((r (%new-vnode y (vnode-dims in))))
       (%on-tape (lambda () (%vback r in d)))
       r)))

(defun %vfused-neg (a) (%vfused1-loop a v (values (- v) -1d0)))

(defmacro %define-unary (name fn node-fn doc)
  "NODE-FN has a companion NODE-FN-D that gives the value and the derivative of
the function at a real number; an array of nodes then goes through the fused
rule (one tape entry for the whole array)."
  `(progn (declaim (inline ,name))
          (defun ,name (x) ,doc
            (cond ((numberp x) (,fn x))
                  ((node-p x) (,node-fn x))
                  (t (%arith1 #',(intern (format nil "~a-F" node-fn) (symbol-package node-fn)) #',name x
                              #',(intern (format nil "~a-V" node-fn) (symbol-package node-fn))))))))

(defmacro %define-node-fn (name (v) form)
  "NAME maps a node to a node.  FORM, with V bound to the node's value, returns
the value of the function and its derivative."
  `(progn
     (defun ,(intern (format nil "~a-D" name) (symbol-package name)) (,v)
       ,form)
     (defun ,(intern (format nil "~a-F" name) (symbol-package name)) (a)
       (%fused1-loop a ,v ,form))
     (defun ,(intern (format nil "~a-V" name) (symbol-package name)) (a)
       (%vfused1-loop a ,v ,form))
     (defun ,name (x)
       (let ((,v (node-value x)))
         (multiple-value-bind (value derivative) ,form
           (%mk value x derivative nil 0d0))))))

(defun %real-sign-abs (x)
  (if (complexp x) (if (minusp (realpart x)) (- x) x) (abs x)))

(defun %log1p (x)
  (if (complexp x)
      (log (+ 1 x))
      (let* ((x (float x 1d0)) (u (+ 1d0 x)))
        (if (= u 1d0) x (* (log u) (/ x (- u 1d0)))))))

(defun %sigmoid-number (z)
  (if (>= (realpart z) 0)
      (/ 1 (+ 1 (exp (- z))))
      (let ((e (exp z))) (/ e (+ 1 e)))))

(defun digamma (x)
  "The digamma function, the derivative of LOG-GAMMA, for real X (recurrence to
X >= 10, then the asymptotic series; reflection for X < 0.5)."
  (let ((x (float x 1d0)))
    (declare (type double-float x))
    (if (< x 0.5d0)
        (- (digamma (- 1d0 x)) (/ pi (tan (* pi x))))
        (let ((acc 0d0))
          (loop while (< x 10d0) do (decf acc (/ 1d0 x)) (incf x 1d0))
          (let* ((i (/ 1d0 x)) (i2 (* i i)))
            (+ acc (log x) (* -0.5d0 i)
               (* i2 (+ (/ -1d0 12)
                        (* i2 (+ (/ 1d0 120)
                                 (* i2 (+ (/ -1d0 252)
                                          (* i2 (+ (/ 1d0 240) (* i2 (/ -5d0 660))))))))))))))))

(%define-node-fn %n-exp (v) (let ((e (exp v))) (values e e)))
(%define-node-fn %n-log (v) (values (log v) (/ 1d0 v)))
(%define-node-fn %n-sqrt (v) (let ((r (sqrt v))) (values r (/ 0.5d0 r))))
(%define-node-fn %n-sin (v) (values (sin v) (cos v)))
(%define-node-fn %n-cos (v) (values (cos v) (- (sin v))))
(%define-node-fn %n-tan (v) (let ((r (tan v))) (values r (+ 1d0 (* r r)))))
(%define-node-fn %n-tanh (v) (let ((r (tanh v))) (values r (- 1d0 (* r r)))))
(%define-node-fn %n-log1p (v) (values (%log1p v) (/ 1d0 (+ 1d0 v))))
(%define-node-fn %n-sigmoid (v) (let ((r (%sigmoid-number v))) (values r (* r (- 1d0 r)))))
(%define-node-fn %n-log-gamma (v) (values (log-gamma v) (digamma v)))
(defun %n-abs (x) (if (minusp (node-value x)) (%sneg x) x))
(defun %n-abs-d (v) (if (minusp v) (values (- v) -1d0) (values v 1d0)))
(defun %n-abs-f (a) (%fused1-loop a v (if (minusp v) (values (- v) -1d0) (values v 1d0))))
(defun %n-abs-v (a) (%vfused1-loop a v (if (minusp v) (values (- v) -1d0) (values v 1d0))))

(%define-unary $exp exp %n-exp "Exponential, elementwise.")
(%define-unary $log log %n-log "Natural logarithm, elementwise.")
(%define-unary $sqrt sqrt %n-sqrt "Square root, elementwise.")
(%define-unary $sin sin %n-sin "Sine, elementwise.")
(%define-unary $cos cos %n-cos "Cosine, elementwise.")
(%define-unary $tan tan %n-tan "Tangent, elementwise.")
(%define-unary $tanh tanh %n-tanh "Hyperbolic tangent, elementwise.")
(%define-unary $abs %real-sign-abs %n-abs
               "Absolute value, elementwise.  For a complex number it is X or -X by the sign of the real part, so complex-step derivatives are correct.")
(%define-unary $log1p %log1p %n-log1p "log(1 + x), accurate for small x, elementwise.")
(%define-unary $sigmoid %sigmoid-number %n-sigmoid "The logistic function 1/(1+exp(-x)), elementwise, stable for large |x|.")
(%define-unary $log-gamma log-gamma %n-log-gamma "log Gamma(x) for x > 0, elementwise.")

(defun log-beta (a b)
  "log of the beta function B(a, b)."
  ($- ($+ ($log-gamma a) ($log-gamma b)) ($log-gamma ($+ a b))))

(defun $expt (base power)
  "BASE raised to POWER, elementwise (numbers or arrays)."
  (if (and (numberp base) (numberp power)) (expt base power) (%arith2 (lambda (a b) (%fused2 #'%rule-expt a b)) #'%sexpt base power #'%vfused-expt)))

(defun %max2 (a b) (if (>= (realpart (%val a)) (realpart (%val b))) a b))
(defun %min2 (a b) (if (<= (realpart (%val a)) (realpart (%val b))) a b))

(defun $max (first &rest rest)
  "Largest argument by real part; elementwise for arrays."
  (reduce (lambda (a b) (if (and (numberp a) (numberp b)) (%max2 a b) (%broadcast2 #'%max2 a b)))
          rest :initial-value first))

(defun $min (first &rest rest)
  "Smallest argument by real part; elementwise for arrays."
  (reduce (lambda (a b) (if (and (numberp a) (numberp b)) (%min2 a b) (%broadcast2 #'%min2 a b)))
          rest :initial-value first))

(defmacro %define-comparison (name test doc)
  `(defun ,name (first &rest rest)
     ,doc
     (loop for a = first then b
           for b in rest
           always (,test (realpart (%val a)) (realpart (%val b))))))

(%define-comparison $< < "True if the real parts of the arguments are strictly increasing.")
(%define-comparison $> > "True if the real parts of the arguments are strictly decreasing.")
(%define-comparison $<= <= "True if the real parts of the arguments are non-decreasing.")
(%define-comparison $>= >= "True if the real parts of the arguments are non-increasing.")
(%define-comparison $= = "True if the real parts of the arguments are all equal.")

(defun $plusp (x) "True if the real part of X is positive." (plusp (realpart (%val x))))
(defun $minusp (x) "True if the real part of X is negative." (minusp (realpart (%val x))))

;;; Vectors and matrices

(defun %to-vector (x)
  "A list or vector of numbers as a vector (reals become double-floats)."
  (cond ((and (typep x '(simple-array double-float (*)))) x)
        ((and (vnode-p x) (= (length (vnode-dims x)) 1)) x)
        ((listp x) (%tighten (make-array (length x) :initial-contents (mapcar #'%float x))))
        ((vectorp x) (%tighten (map 'simple-vector #'%float x)))
        (t (error "Not a vector: ~s" x))))

(defun $vector (&rest elements)
  "A vector of the ELEMENTS (reals are converted to double-float)."
  (%to-vector elements))

(defun $matrix (rows)
  "A matrix from a list of rows, each a list of numbers."
  (let* ((r (length rows)) (c (length (first rows)))
         (m (make-array (list r c))))
    (loop for row in rows for i from 0
          do (unless (= (length row) c) (error "$MATRIX: rows of different lengths"))
             (loop for x in row for j from 0 do (setf (aref m i j) (%float x))))
    (%tighten m)))

(defun $identity (n)
  "The N by N identity matrix."
  (let ((m (make-array (list n n) :element-type 'double-float :initial-element 0d0)))
    (dotimes (i n m) (setf (aref m i i) 1d0))))

(defun $diag (v)
  "The diagonal matrix with the vector V on the diagonal."
  (when (%vp1 v) (return-from $diag (%vdiag v)))
  (let* ((v (%to-vector v)) (n (length v))
         (m (make-array (list n n) :initial-element 0d0)))
    (dotimes (i n) (setf (aref m i i) (aref v i)))
    (%tighten m)))

(defun $aref (array &rest indices)
  "Element of a vector or matrix (also of a vector node)."
  (if (vnode-p array)
      (let* ((dims (vnode-dims array))
             (k (if (= (length indices) 1)
                    (first indices)
                    (+ (* (first indices) (second dims)) (second indices))))
             (out (%make-node (aref (vnode-value array) k) nil 0d0 nil 0d0)))
        (%on-tape (lambda () (incf (aref (vnode-adjoint array) k) (node-adjoint out))))
        out)
      (apply #'aref array indices)))

(defun $length (vector)
  "Number of elements of a vector."
  (if (vnode-p vector) (first (vnode-dims vector)) (length vector)))

(defun %sum-plain (x)
  "Sum of all elements of an array or list (a number is returned unchanged)."
  (cond ((numberp x) x)
        ((node-p x) x)
        ((arrayp x) (let ((s 0)) (dotimes (i (array-total-size x) s) (setf s (%add2 s (row-major-aref x i))))))
        (t (reduce #'%add2 x))))

(defun %check-vector (x what)
  (unless (and (vectorp x) (not (stringp x))) (error "~a needs a vector, got ~s" what x)))

(defun %check-matrix (m what)
  (unless (and (arrayp m) (= (array-rank m) 2)) (error "~a needs a matrix, got ~s" what m)))

(defun %dot-plain (a b)
  "Inner product of two vectors of equal length."
  (%check-vector a "$DOT") (%check-vector b "$DOT")
  (unless (= (length a) (length b)) (error "$DOT: lengths ~d and ~d" (length a) (length b)))
  (if (and (typep a '(simple-array double-float (*))) (typep b '(simple-array double-float (*))))
      (let ((s 0d0))
        (declare (type double-float s) (type (simple-array double-float (*)) a b) (optimize speed (safety 0))
                 #+sbcl (sb-ext:muffle-conditions sb-ext:compiler-note))   ; the boxed result is inherent
        (dotimes (i (length a) s) (incf s (* (aref a i) (aref b i)))))
      (let ((s 0)) (dotimes (i (length a) s) (setf s (%add2 s (%mul2 (aref a i) (aref b i))))))))

(defun %matvec-plain (m v)
  "Matrix times vector."
  (%check-matrix m "$MATVEC") (%check-vector v "$MATVEC")
  (destructuring-bind (r c) (array-dimensions m)
    (unless (= c (length v)) (error "$MATVEC: matrix has ~d columns, vector length ~d" c (length v)))
    (when (and (typep m '(simple-array double-float (* *))) (typep v '(simple-array double-float (*))))
      (return-from %matvec-plain
        (let ((out (make-array r :element-type 'double-float)))
          (declare (type (simple-array double-float (* *)) m) (type (simple-array double-float (*)) v out)
                   (type fixnum r c) (optimize speed (safety 0)))
          (dotimes (i r out)
            (let ((s 0d0))
              (declare (type double-float s))
              (dotimes (j c) (incf s (* (aref m i j) (aref v j))))
              (setf (aref out i) s))))))
    (let ((out (make-array r)))
      (dotimes (i r)
        (let ((s 0)) (dotimes (j c) (setf s (%add2 s (%mul2 (aref m i j) (aref v j))))) (setf (aref out i) s)))
      (%tighten out))))

(defun %matmul-plain (a b)
  "Matrix product of two matrices."
  (%check-matrix a "$MATMUL") (%check-matrix b "$MATMUL")
  (destructuring-bind (r k) (array-dimensions a)
    (destructuring-bind (k2 c) (array-dimensions b)
      (unless (= k k2) (error "$MATMUL: inner dimensions ~d and ~d" k k2))
      (when (and (typep a '(simple-array double-float (* *))) (typep b '(simple-array double-float (* *))))
        (return-from %matmul-plain
          (let ((out (make-array (list r c) :element-type 'double-float :initial-element 0d0)))
            (declare (type (simple-array double-float (* *)) a b out) (type fixnum r k c)
                     (optimize speed (safety 0)))
            (dotimes (i r out)
              (dotimes (l k)
                (let ((ail (aref a i l)))
                  (dotimes (j c) (incf (aref out i j) (* ail (aref b l j))))))))))
      (let ((out (make-array (list r c))))
        (dotimes (i r)
          (dotimes (j c)
            (let ((s 0)) (dotimes (l k) (setf s (%add2 s (%mul2 (aref a i l) (aref b l j))))) (setf (aref out i j) s))))
        (%tighten out)))))

(defun $transpose (m)
  "Transpose of a matrix."
  (when (%vp1 m) (return-from $transpose (%vtranspose m)))
  (%check-matrix m "$TRANSPOSE")
  (destructuring-bind (r c) (array-dimensions m)
    (let ((out (make-array (list c r))))
      (dotimes (i r) (dotimes (j c) (setf (aref out j i) (aref m i j))))
      (%tighten out))))

(defun %square-size (m what)
  (%check-matrix m what)
  (destructuring-bind (r c) (array-dimensions m)
    (unless (= r c) (error "~a needs a square matrix, got ~d by ~d" what r c))
    r))

(define-condition not-positive-definite (arithmetic-error) ()
  (:report "$CHOLESKY: the matrix is not positive definite")
  (:documentation "Signalled by $CHOLESKY (and so by MVN).  The inference algorithms treat
it as a run of probability zero."))

(defun %cholesky-double (m)
  "Cholesky factor of a double-float matrix: row dot products in plain arithmetic."
  (declare (type (simple-array double-float (* *)) m) (optimize (speed 3) (safety 0) (debug 0)))
  (let* ((n (array-dimension m 0))
         (l (make-array (list n n) :element-type 'double-float :initial-element 0d0)))
    (declare (type %dim n) (type (simple-array double-float (* *)) l))
    (let ((ls (sb-ext:array-storage-vector l)) (ms (sb-ext:array-storage-vector m)))
      (declare (type %dvec ls ms))
      (dotimes (i n)
        (let ((io (* i n)))
          (declare (type %dim io))
          (dotimes (j (1+ i))
            (let ((jo (* j n)) (s (aref ms (+ io j))) (s2 0d0) (k 0))
              (declare (type %dim jo k) (type double-float s s2))
              (loop while (<= (+ k 2) j)
                    do (decf s (* (aref ls (+ io k)) (aref ls (+ jo k))))
                       (decf s2 (* (aref ls (+ io k 1)) (aref ls (+ jo k 1))))
                       (incf k 2))
              (when (< k j) (decf s (* (aref ls (+ io k)) (aref ls (+ jo k)))))
              (incf s s2)
              (if (= i j)
                  (progn (unless (> s 0d0) (error 'not-positive-definite))
                         (setf (aref ls (+ io i)) (sqrt s)))
                  (setf (aref ls (+ io j)) (/ s (aref ls (+ jo j))))))))))
    l))

(defun %cholesky-plain (m)
  "The lower-triangular L with L L' = M, for a symmetric positive-definite matrix
M (only the lower triangle is read).  Signals NOT-POSITIVE-DEFINITE if M is not positive definite."
  (when (typep m '(simple-array double-float (* *)))
    (return-from %cholesky-plain (%cholesky-double m)))
  (let* ((n (%square-size m "$CHOLESKY"))
         (l (make-array (list n n) :initial-element 0d0)))
    (dotimes (i n)
      (dotimes (j (1+ i))
        (let ((s (%float (aref m i j))))
          (dotimes (k j) (setf s (%sub2 s (%mul2 (aref l i k) (aref l j k)))))
          (if (= i j)
              (progn
                (unless (plusp (realpart (%val s)))
                  (error 'not-positive-definite))
                (setf (aref l i i) ($sqrt s)))
              (setf (aref l i j) (%div2 s (aref l j j)))))))
    (%tighten l)))

(defun %solve-lower-plain (l b)
  "The vector x with L x = B, for a lower-triangular matrix L (forward substitution)."
  (let* ((n (%square-size l "$SOLVE-LOWER")) (b (%to-vector b)) (x (make-array n)))
    (unless (= n (length b)) (error "$SOLVE-LOWER: matrix is ~d by ~d, vector length ~d" n n (length b)))
    (dotimes (i n)
      (let ((s (aref b i)))
        (dotimes (k i) (setf s (%sub2 s (%mul2 (aref l i k) (aref x k)))))
        (setf (aref x i) (%div2 s (aref l i i)))))
    (%tighten x)))

(defun %solve-lower-t-plain (l b)
  "The vector x with L' x = B, for a lower-triangular matrix L (back substitution).
With $SOLVE-LOWER it solves (L L') x = b."
  (let* ((n (%square-size l "$SOLVE-LOWER-T")) (b (%to-vector b)) (x (make-array n)))
    (unless (= n (length b)) (error "$SOLVE-LOWER-T: matrix is ~d by ~d, vector length ~d" n n (length b)))
    (loop for i from (1- n) downto 0
          do (let ((s (aref b i)))
               (loop for k from (1+ i) below n do (setf s (%sub2 s (%mul2 (aref l k i) (aref x k)))))
               (setf (aref x i) (%div2 s (aref l i i)))))
    (%tighten x)))

(defun $log-det-chol (l)
  "log det(L L') = 2 sum log L_ii, from the Cholesky factor L."
  (when (%vp1 l) (return-from $log-det-chol (%vlogdet l)))
  (let ((n (%square-size l "$LOG-DET-CHOL")) (s 0))
    (dotimes (i n) (setf s (%add2 s ($log (aref l i i)))))
    (%mul2 2 s)))

;;; ------------------------------------------------------------------
;;; Array operations under automatic differentiation
;;; When an argument holds nodes, $DOT, $MATVEC, $MATMUL, $SOLVE-LOWER,
;;; $SOLVE-LOWER-T, $CHOLESKY and $SUM do not record one node per scalar
;;; operation.  They compute on the values with the plain routines, make one
;;; leaf node per output element and put a single closure on the tape that
;;; propagates the adjoints of the outputs to the inputs by the usual rules
;;; (O(n^2) or O(n^3) work, no per-operation nodes).

(defun %has-node-p (x)
  (cond ((node-p x) t)
        ((vnode-p x) t)
        ((typep x '(simple-array double-float)) nil)
        ((and (arrayp x) (not (stringp x)))
         (dotimes (i (array-total-size x) nil) (when (node-p (row-major-aref x i)) (return t))))
        ((consp x) (some #'node-p x))
        (t nil)))

(defun %real-array (x)
  "A fresh array of double-floats holding the values of the array X."
  (let ((out (make-array (array-dimensions x) :element-type 'double-float)))
    (dotimes (i (array-total-size x) out)
      (setf (row-major-aref out i) (float (%val (row-major-aref x i)) 1d0)))))

(defun %leaf-array (values)
  "An array of leaf nodes with the given double-float VALUES."
  (let ((out (make-array (array-dimensions values))))
    (dotimes (i (array-total-size values) out)
      (setf (row-major-aref out i) (%make-node (row-major-aref values i) nil 0d0 nil 0d0)))))

(defun %adjoint-array (nodes)
  (let ((out (make-array (array-dimensions nodes) :element-type 'double-float)))
    (dotimes (i (array-total-size nodes) out)
      (let ((x (row-major-aref nodes i)))
        (setf (row-major-aref out i) (if (node-p x) (node-adjoint x) 0d0))))))


(deftype %dmat () '(simple-array double-float (* *)))

(defun %cholesky-adjoint (l lbar)
  "For A = L L' (L lower triangular), the matrix S whose entry S_ii is the
gradient with respect to A_ii and S_ij + S_ji that with respect to A_ij, i > j,
given the gradient LBAR with respect to L (Murray 2016): S = L^-T Phi(L^T Lbar) L^-1,
where Phi keeps the lower triangle and halves the diagonal.  Plain double-float
arithmetic on triangular matrices, O(n^3)."
  (declare (type %dmat l lbar) (optimize (speed 2) (safety 0)))
  (let* ((n (array-dimension l 0))
         (linv (make-array (list n n) :element-type 'double-float :initial-element 0d0))
         (p (make-array (list n n) :element-type 'double-float :initial-element 0d0))
         (tmp (make-array (list n n) :element-type 'double-float :initial-element 0d0))
         (s (make-array (list n n) :element-type 'double-float :initial-element 0d0)))
    (declare (type %dmat linv p tmp s) (type fixnum n))
    ;; the inverse of L, column by column
    (dotimes (j n)
      (setf (aref linv j j) (/ 1d0 (aref l j j)))
      (loop for i of-type fixnum from (1+ j) below n
            do (let ((acc 0d0))
                 (declare (type double-float acc))
                 (loop for k of-type fixnum from j below i do (incf acc (* (aref l i k) (aref linv k j))))
                 (setf (aref linv i j) (/ (- acc) (aref l i i))))))
    ;; P = Phi(L^T Lbar)
    (dotimes (i n)
      (dotimes (j (1+ i))
        (let ((acc 0d0))
          (declare (type double-float acc))
          (loop for k of-type fixnum from i below n do (incf acc (* (aref l k i) (aref lbar k j))))
          (setf (aref p i j) (if (= i j) (* 0.5d0 acc) acc)))))
    ;; tmp = P Linv, S = Linv^T tmp (both factors lower triangular)
    (dotimes (i n)
      (dotimes (j (1+ i))
        (let ((acc 0d0))
          (declare (type double-float acc))
          (loop for k of-type fixnum from j to i do (incf acc (* (aref p i k) (aref linv k j))))
          (setf (aref tmp i j) acc))))
    (dotimes (i n)
      (dotimes (j n)
        (let ((acc 0d0))
          (declare (type double-float acc))
          (loop for k of-type fixnum from (max i j) below n do (incf acc (* (aref linv k i) (aref tmp k j))))
          (setf (aref s i j) acc))))
    s))

;;; Elementwise operations on arrays that hold nodes.  An operation such as
;;; ($* a b) or ($exp v) on a vector of nodes would otherwise make one tape
;;; entry per element, each reached through generic dispatch.  Instead the
;;; values and the local derivatives of all the elements are computed in one
;;; loop, the outputs are leaf nodes, and ONE closure goes on the tape that adds
;;; adjoint * derivative to every input.  A scalar argument (a number or a node)
;;; is broadcast, and its adjoint receives the sum over the elements.

(defun %rule-expt (a b)
  (let ((r (expt a b)))
    (values r (* b (expt a (- b 1))) (if (> a 0d0) (* r (log a)) 0d0))))

(defun %arith2 (fused scalar-fn a b &optional vfn)
  "Elementwise binary operation: VFN (vnodes) when one is called for, else FUSED
when an argument array holds nodes."
  (cond ((and vfn (%vector-path-p a b)) (funcall vfn a b))
        ((and (or (arrayp a) (arrayp b)) (or (%has-node-p a) (%has-node-p b))
              (or (not (arrayp a)) (%simple-array-p a)) (or (not (arrayp b)) (%simple-array-p b)))
         (funcall fused a b))
        (t (%broadcast2 scalar-fn a b))))

(defun %arith1 (fused scalar-fn a &optional vfn)
  (cond ((and vfn (or (vnode-p a)
                      (and *vector-nodes* (arrayp a) (%simple-array-p a) (%has-node-p a))))
         (funcall vfn a))
        ((and (%has-node-p a) (%simple-array-p a)) (funcall fused a))
        (t (%map1 scalar-fn a))))

(defun %fused2 (rule a b)
  (declare (type function rule))
  (let* ((a-arr (arrayp a)) (b-arr (arrayp b))
         (dims (array-dimensions (if a-arr a b))))
    (when (and a-arr b-arr (not (equal dims (array-dimensions b))))
      (error "$ operation on arrays of different dimensions: ~a and ~a" dims (array-dimensions b)))
    (let* ((n (reduce #'* dims))
           (out (make-array dims))
           (da (make-array n :element-type 'double-float))
           (db (make-array n :element-type 'double-float))
           (va (if a-arr nil (float (%val a) 1d0)))
           (vb (if b-arr nil (float (%val b) 1d0))))
      (dotimes (i n)
        (multiple-value-bind (v pa pb)
            (funcall rule (or va (float (%val (row-major-aref a i)) 1d0))
                     (or vb (float (%val (row-major-aref b i)) 1d0)))
          (setf (aref da i) pa (aref db i) pb
                (row-major-aref out i) (%make-node v nil 0d0 nil 0d0))))
      (%on-tape
       (lambda ()
         (let ((sa 0d0) (sb 0d0))
           (declare (type double-float sa sb))
           (dotimes (i n)
             (let ((g (node-adjoint (row-major-aref out i))))
               (unless (zerop g)
                 (if a-arr (%add-adjoint (row-major-aref a i) (* g (aref da i))) (incf sa (* g (aref da i))))
                 (if b-arr (%add-adjoint (row-major-aref b i) (* g (aref db i))) (incf sb (* g (aref db i)))))))
           (unless a-arr (%add-adjoint a sa))
           (unless b-arr (%add-adjoint b sb)))))
      out)))

(defun %fused1 (rule-d a)
  "Fused elementwise function of an array of nodes; RULE-D maps a real number to
(values value derivative)."
  (declare (type function rule-d))
  (let* ((dims (array-dimensions a)) (n (array-total-size a))
         (out (make-array dims))
         (d (make-array n :element-type 'double-float)))
    (dotimes (i n)
      (multiple-value-bind (v dv) (funcall rule-d (float (%val (row-major-aref a i)) 1d0))
        (setf (aref d i) dv (row-major-aref out i) (%make-node v nil 0d0 nil 0d0))))
    (%on-tape
     (lambda ()
       (dotimes (i n)
         (let ((g (node-adjoint (row-major-aref out i))))
           (unless (zerop g) (%add-adjoint (row-major-aref a i) (* g (aref d i))))))))
    out))

(defun $sum (x)
  "Sum of all elements of an array or list (a number is returned unchanged)."
  (cond ((numberp x) x)
        ((node-p x) x)
        ((vnode-p x)
         (let* ((v (vnode-value x)) (s 0d0))
           (declare (type double-float s))
           (dotimes (i (length v)) (incf s (aref v i)))
           (let ((out (%make-node s nil 0d0 nil 0d0)))
             (%on-tape (lambda ()
                         (let ((g (node-adjoint out)) (adj (vnode-adjoint x)))
                           (unless (zerop g) (dotimes (i (length adj)) (incf (aref adj i) g))))))
             out)))
        ((%has-node-p x)
         (let* ((items (if (listp x) (coerce x 'simple-vector) x))
                (total 0d0))
           (dotimes (i (array-total-size items)) (incf total (%val (row-major-aref items i))))
           (let ((out (%make-node total nil 0d0 nil 0d0)))
             (%on-tape (lambda ()
                         (let ((g (node-adjoint out)))
                           (unless (zerop g)
                             (dotimes (i (array-total-size items))
                               (%add-adjoint (row-major-aref items i) g))))))
             out)))
        (t (%sum-plain x))))

(defun %vdot (a b)
  (multiple-value-bind (xa ca oa) (%operand a)
    (declare (ignore ca))
    (multiple-value-bind (xb cb ob) (%operand b)
      (declare (ignore cb))
      (unless (and xa xb (= (length xa) (length xb))) (error "$DOT needs two vectors of equal length"))
      (let ((s 0d0))
        (declare (type double-float s) (type (simple-array double-float (*)) xa xb))
        (dotimes (i (length xa)) (incf s (* (aref xa i) (aref xb i))))
        (let ((out (%make-node s nil 0d0 nil 0d0)))
          (%on-tape (lambda ()
                      (let ((g (node-adjoint out)))
                        (unless (zerop g)
                          (when (vnode-p oa)
                            (let ((adj (vnode-adjoint oa))) (dotimes (i (length xb)) (incf (aref adj i) (* g (aref xb i))))))
                          (when (vnode-p ob)
                            (let ((adj (vnode-adjoint ob))) (dotimes (i (length xa)) (incf (aref adj i) (* g (aref xa i))))))))))
          out)))))

(defun $dot (a b)
  "Inner product of two vectors of equal length."
  (when (%vector-path-p a b) (return-from $dot (%vdot a b)))
  (if (or (%has-node-p a) (%has-node-p b))
      (let* ((a (if (listp a) (coerce a 'simple-vector) a)) (b (if (listp b) (coerce b 'simple-vector) b))
             (va (%real-array a)) (vb (%real-array b))
             (out (%make-node (%dot-plain va vb) nil 0d0 nil 0d0)))
        (%on-tape (lambda ()
                    (let ((g (node-adjoint out)))
                      (unless (zerop g)
                        (dotimes (i (length a))
                          (%add-adjoint (aref a i) (* g (aref vb i)))
                          (%add-adjoint (aref b i) (* g (aref va i))))))))
        out)
      (%dot-plain a b)))

(defun %vmatvec (m v)
  (multiple-value-bind (xm cm om dm) (%operand m)
    (declare (ignore cm))
    (multiple-value-bind (xv cv ov dv) (%operand v)
      (declare (ignore cv))
      (unless (and xm xv (= (length dm) 2) (= (length dv) 1) (= (second dm) (first dv)))
        (error "$MATVEC needs a matrix and a vector with as many entries as the matrix has columns"))
      (destructuring-bind (r c) dm
        (declare (type fixnum r c) (type (simple-array double-float (*)) xm xv))
        (let ((y (make-array r :element-type 'double-float)))
          (dotimes (i r)
            (let ((s 0d0) (row (* i c)))
              (declare (type double-float s) (type fixnum row))
              (dotimes (j c) (incf s (* (aref xm (+ row j)) (aref xv j))))
              (setf (aref y i) s)))
          (let ((out (%new-vnode y (list r))))
            (%on-tape
             (lambda ()
               (let ((g (vnode-adjoint out)))
                 (when (vnode-p om)
                   (let ((adj (vnode-adjoint om)))
                     (dotimes (i r)
                       (let ((gi (aref g i)) (row (* i c)))
                         (unless (zerop gi) (dotimes (j c) (incf (aref adj (+ row j)) (* gi (aref xv j)))))))))
                 (when (vnode-p ov)
                   (let ((adj (vnode-adjoint ov)))
                     (dotimes (i r)
                       (let ((gi (aref g i)) (row (* i c)))
                         (unless (zerop gi) (dotimes (j c) (incf (aref adj j) (* gi (aref xm (+ row j)))))))))))))
            out))))))

(defun $matvec (m v)
  "Matrix times vector."
  (when (%vector-path-p m v) (return-from $matvec (%vmatvec m v)))
  (if (or (%has-node-p m) (%has-node-p v))
      (let* ((v (if (listp v) (coerce v 'simple-vector) v))
             (vm (%real-array m)) (vv (%real-array v))
             (y (%matvec-plain vm vv)) (out (%leaf-array y)))
        (destructuring-bind (r c) (array-dimensions vm)
          (%on-tape (lambda ()
                      (dotimes (i r)
                        (let ((g (node-adjoint (aref out i))))
                          (unless (zerop g)
                            (dotimes (j c)
                              (%add-adjoint (aref m i j) (* g (aref vv j)))
                              (%add-adjoint (aref v j) (* g (aref vm i j))))))))))
        out)
      (%matvec-plain m v)))

(defun %mm-nn (a b y r k c)
  "Y (R by C) += A (R by K) B (K by C), all row-major."
  (declare (type %dvec a b y) (type %dim r k c) (optimize (speed 3) (safety 0) (debug 0)))
  (dotimes (i r)
    (let ((yo (* i c)) (ao (* i k)) (l 0))
      (declare (type %dim yo ao l))
      (loop while (<= (+ l 4) k)
            do (let ((a0 (aref a (+ ao l))) (a1 (aref a (+ ao l 1)))
                     (a2 (aref a (+ ao l 2))) (a3 (aref a (+ ao l 3)))
                     (b0 (* l c)) (b1 (* (+ l 1) c)) (b2 (* (+ l 2) c)) (b3 (* (+ l 3) c)))
                 (declare (type double-float a0 a1 a2 a3) (type %dim b0 b1 b2 b3))
                 (dotimes (j c)
                   (setf (aref y (+ yo j))
                         (+ (aref y (+ yo j))
                            (* a0 (aref b (+ b0 j))) (* a1 (aref b (+ b1 j)))
                            (* a2 (aref b (+ b2 j))) (* a3 (aref b (+ b3 j))))))
                 (incf l 4)))
      (loop while (< l k)
            do (let ((a0 (aref a (+ ao l))) (b0 (* l c)))
                 (declare (type double-float a0) (type %dim b0))
                 (unless (zerop a0)
                   (dotimes (j c) (incf (aref y (+ yo j)) (* a0 (aref b (+ b0 j))))))
                 (incf l))))))

(defun %mm-nt (g b adj r k c)
  "ADJ (R by K) += G (R by C) B' where B is K by C: row dot products."
  (declare (type %dvec g b adj) (type %dim r k c) (optimize (speed 3) (safety 0) (debug 0)))
  (dotimes (i r)
    (let ((go (* i c)))
      (declare (type %dim go))
      (dotimes (l k)
        (let ((bo (* l c)) (s0 0d0) (s1 0d0) (j 0))
          (declare (type %dim bo j) (type double-float s0 s1))
          (loop while (<= (+ j 2) c)
                do (incf s0 (* (aref g (+ go j)) (aref b (+ bo j))))
                   (incf s1 (* (aref g (+ go j 1)) (aref b (+ bo j 1))))
                   (incf j 2))
          (when (< j c) (incf s0 (* (aref g (+ go j)) (aref b (+ bo j)))))
          (incf (aref adj (+ (* i k) l)) (+ s0 s1)))))))

(defun %mm-tn (a g adj r k c)
  "ADJ (K by C) += A' G where A is R by K and G is R by C."
  (declare (type %dvec a g adj) (type %dim r k c) (optimize (speed 3) (safety 0) (debug 0)))
  (dotimes (i r)
    (let ((go (* i c)) (ao (* i k)))
      (declare (type %dim go ao))
      (dotimes (l k)
        (let ((ail (aref a (+ ao l))) (jo (* l c)))
          (declare (type double-float ail) (type %dim jo))
          (unless (zerop ail)
            (dotimes (j c) (incf (aref adj (+ jo j)) (* ail (aref g (+ go j)))))))))))

(defun %vmatmul (a b)
  (multiple-value-bind (xa ca oa da) (%operand a)
    (declare (ignore ca))
    (multiple-value-bind (xb cb ob db) (%operand b)
      (declare (ignore cb))
      (unless (and xa xb (= (length da) 2) (= (length db) 2) (= (second da) (first db)))
        (error "$MATMUL needs two matrices with matching inner dimension"))
      (destructuring-bind (r k) da
        (let* ((c (second db))
               (y (make-array (* r c) :element-type 'double-float :initial-element 0d0)))
          (%mm-nn xa xb y r k c)
          (let ((out (%new-vnode y (list r c))))
            (%on-tape
             (lambda ()
               (let ((g (vnode-adjoint out)))
                 (when (vnode-p oa) (%mm-nt g xb (vnode-adjoint oa) r k c))
                 (when (vnode-p ob) (%mm-tn xa g (vnode-adjoint ob) r k c)))))
            out))))))

(defun $matmul (a b)
  "Matrix product of two matrices."
  (when (%vector-path-p a b) (return-from $matmul (%vmatmul a b)))
  (if (or (%has-node-p a) (%has-node-p b))
      (let* ((va (%real-array a)) (vb (%real-array b))
             (out (%leaf-array (%matmul-plain va vb))))
        (destructuring-bind (r k) (array-dimensions va)
          (let ((c (array-dimension vb 1)))
            (%on-tape (lambda ()
                        (dotimes (i r)
                          (dotimes (j c)
                            (let ((g (node-adjoint (aref out i j))))
                              (unless (zerop g)
                                (dotimes (l k)
                                  (%add-adjoint (aref a i l) (* g (aref vb l j)))
                                  (%add-adjoint (aref b l j) (* g (aref va i l))))))))))))
        out)
      (%matmul-plain a b)))

(defun $solve-lower (l b)
  "The vector x with L x = B, for a lower-triangular matrix L (forward substitution)."
  (when (%vector-path-p l b) (return-from $solve-lower (%vsolve-lower l b nil)))
  (if (or (%has-node-p l) (%has-node-p b))
      (let* ((b (%to-vector b)) (vl (%real-array l)) (vb (%real-array b))
             (x (%solve-lower-plain vl vb)) (out (%leaf-array x)) (n (length x)))
        (%on-tape (lambda ()
                    (let ((gb (%solve-lower-t-plain vl (%adjoint-array out))))
                      (dotimes (i n)
                        (%add-adjoint (aref b i) (aref gb i))
                        (dotimes (j (1+ i))
                          (%add-adjoint (aref l i j) (- (* (aref gb i) (aref x j)))))))))
        out)
      (%solve-lower-plain l b)))

(defun $solve-lower-t (l b)
  "The vector x with L' x = B, for a lower-triangular matrix L (back substitution).
With $SOLVE-LOWER it solves (L L') x = b."
  (when (%vector-path-p l b) (return-from $solve-lower-t (%vsolve-lower l b t)))
  (if (or (%has-node-p l) (%has-node-p b))
      (let* ((b (%to-vector b)) (vl (%real-array l)) (vb (%real-array b))
             (x (%solve-lower-t-plain vl vb)) (out (%leaf-array x)) (n (length x)))
        (%on-tape (lambda ()
                    (let ((gb (%solve-lower-plain vl (%adjoint-array out))))
                      (dotimes (i n)
                        (%add-adjoint (aref b i) (aref gb i))
                        (dotimes (j (1+ i))
                          (%add-adjoint (aref l i j) (- (* (aref gb j) (aref x i)))))))))
        out)
      (%solve-lower-t-plain l b)))

(defun $cholesky (m)
  "The lower-triangular L with L L' = M, for a symmetric positive-definite matrix
M (only the lower triangle is read).  Signals NOT-POSITIVE-DEFINITE if M is not
positive definite."
  (when (%vp1 m) (return-from $cholesky (%vcholesky m)))
  (if (%has-node-p m)
      (let* ((vm (%real-array m)) (l (%cholesky-plain vm)) (n (array-dimension l 0))
             (out (make-array (list n n) :initial-element 0d0)))
        (dotimes (i n) (dotimes (j (1+ i)) (setf (aref out i j) (%make-node (aref l i j) nil 0d0 nil 0d0))))
        (%on-tape
         (lambda ()
           (let ((lbar (make-array (list n n) :element-type 'double-float :initial-element 0d0)))
             (dotimes (i n) (dotimes (j (1+ i)) (setf (aref lbar i j) (node-adjoint (aref out i j)))))
             (let ((s (%cholesky-adjoint l lbar)))
               (dotimes (i n)
                 (%add-adjoint (aref m i i) (aref s i i))
                 (dotimes (j i)
                   (%add-adjoint (aref m i j) (+ (aref s i j) (aref s j i)))))))))
        out)
      (%cholesky-plain m)))

;;; ------------------------------------------------------------------
;;; A larger toolkit of vector and matrix operations, written with the $
;;; operations and so differentiable.

(defun $zeros (&rest dimensions)
  "A vector (one dimension) or matrix of double-float zeros."
  (make-array dimensions :element-type 'double-float :initial-element 0d0))

(defun $ones (&rest dimensions)
  "A vector or matrix of double-float ones."
  (make-array dimensions :element-type 'double-float :initial-element 1d0))

(defun $trace (m)
  "Sum of the diagonal of a square matrix."
  (when (%vp1 m) (return-from $trace (%vtrace m)))
  (let ((n (%square-size m "$TRACE")) (s 0))
    (dotimes (i n s) (setf s (%add2 s (aref m i i))))))

(defun $outer (a b)
  "The matrix a_i b_j of two vectors."
  (when (%vector-path-p a b) (return-from $outer (%vouter a b)))
  (let* ((a (%to-vector a)) (b (%to-vector b)) (out (make-array (list (length a) (length b)))))
    (dotimes (i (length a)) (dotimes (j (length b)) (setf (aref out i j) (%mul2 (aref a i) (aref b j)))))
    (%tighten out)))

(defun $subvector (v start &optional end)
  "Elements START (inclusive) to END (exclusive, default the end) of a vector."
  (when (%vp1 v) (return-from $subvector (%vsubvector v start end)))
  (%tighten (subseq (%to-vector v) start end)))

(defun $row (m i)
  "Row I of a matrix, as a vector."
  (when (%vp1 m) (return-from $row (%vrow m i)))
  (%check-matrix m "$ROW")
  (%tighten (let ((out (make-array (array-dimension m 1))))
              (dotimes (j (length out) out) (setf (aref out j) (aref m i j))))))

(defun $col (m j)
  "Column J of a matrix, as a vector."
  (when (%vp1 m) (return-from $col (%vcol m j)))
  (%check-matrix m "$COL")
  (%tighten (let ((out (make-array (array-dimension m 0))))
              (dotimes (i (length out) out) (setf (aref out i) (aref m i j))))))

(defun $concat (&rest items)
  "The vector of all the elements of the vectors, lists and numbers ITEMS, in order."
  (%tighten (coerce (loop for x in items
                          append (cond ((%scalar-p x) (list x))
                                       ((listp x) x)
                                       (t (coerce x 'list))))
                    'simple-vector)))

(defun $map (f x)
  "F applied to every element of the vector, matrix or list X (F may use $
operations).  The result is a vector or matrix."
  (cond ((listp x) (%tighten (map 'simple-vector f x)))
        (t (let ((out (make-array (array-dimensions x))))
             (dotimes (i (array-total-size x)) (setf (row-major-aref out i) (funcall f (row-major-aref x i))))
             (%tighten out)))))

(defun %max-real (v)
  "The largest real part among the elements of the vector (or vnode) V."
  (if (vnode-p v)
      (reduce #'max (vnode-value v))
      (loop for x across v maximize (realpart (%val x)))))

(defun $logsumexp (v)
  "log of the sum of exp of the elements of V, computed without overflow."
  (let* ((v (%to-vector v))
         (m (%max-real v)))
    ($+ m ($log ($sum ($exp ($- v m)))))))

(defun $softmax (v)
  "exp(v_i) / sum_j exp(v_j), a vector of probabilities."
  (let* ((v (%to-vector v))
         (m (%max-real v))
         (e ($exp ($- v m))))
    ($/ e ($sum e))))

(defun $solve (a b)
  "The solution X of A X = B for a square matrix A (Gaussian elimination with
partial pivoting); B is a vector or a matrix with as many rows as A.  Use
$SOLVE-SPD for a symmetric positive-definite A."
  (let* ((n (%square-size a "$SOLVE"))
         (vector-p (not (and (arrayp b) (= (array-rank b) 2))))
         (b (if vector-p (%to-vector b) b))
         (m (if vector-p 1 (array-dimension b 1)))
         (w (make-array (list n n))) (r (make-array (list n m))))
    (unless (= n (if vector-p (length b) (array-dimension b 0))) (error "$SOLVE: dimensions differ"))
    (dotimes (i n)
      (dotimes (j n) (setf (aref w i j) (aref a i j)))
      (dotimes (j m) (setf (aref r i j) (if vector-p (aref b i) (aref b i j)))))
    (dotimes (k n)
      (let ((p k))
        (loop for i from (1+ k) below n
              when (> (abs (realpart (%val (aref w i k)))) (abs (realpart (%val (aref w p k))))) do (setf p i))
        (when (zerop (%val (aref w p k))) (error "$SOLVE: the matrix is singular"))
        (unless (= p k)
          (dotimes (j n) (rotatef (aref w k j) (aref w p j)))
          (dotimes (j m) (rotatef (aref r k j) (aref r p j))))
        (loop for i from (1+ k) below n
              do (let ((f (%div2 (aref w i k) (aref w k k))))
                   (loop for j from k below n do (setf (aref w i j) (%sub2 (aref w i j) (%mul2 f (aref w k j)))))
                   (dotimes (j m) (setf (aref r i j) (%sub2 (aref r i j) (%mul2 f (aref r k j)))))))))
    (let ((x (make-array (list n m))))
      (loop for i from (1- n) downto 0
            do (dotimes (c m)
                 (let ((s (aref r i c)))
                   (loop for j from (1+ i) below n do (setf s (%sub2 s (%mul2 (aref w i j) (aref x j c)))))
                   (setf (aref x i c) (%div2 s (aref w i i))))))
      (if vector-p
          (%tighten (let ((v (make-array n))) (dotimes (i n v) (setf (aref v i) (aref x i 0)))))
          (%tighten x)))))

(defun $inverse (a)
  "The inverse of a square matrix."
  ($solve a ($identity (%square-size a "$INVERSE"))))

(defun $cholesky-solve (l b)
  "The solution of (L L') X = B from the Cholesky factor L; B a vector or matrix."
  (if (and (arrayp b) (= (array-rank b) 2))
      (let* ((n (array-dimension b 0)) (m (array-dimension b 1)) (out (make-array (list n m))))
        (dotimes (j m (%tighten out))
          (let ((x ($solve-lower-t l ($solve-lower l ($col b j)))))
            (dotimes (i n) (setf (aref out i j) (aref x i))))))
      ($solve-lower-t l ($solve-lower l b))))

(defun $solve-spd (a b)
  "The solution of A X = B for a symmetric positive-definite A, by its Cholesky factor."
  ($cholesky-solve ($cholesky a) b))

(defun $logdet (a)
  "log det A for a symmetric positive-definite matrix A."
  ($log-det-chol ($cholesky a)))

;;; ------------------------------------------------------------------
;;; Linear algebra on plain numbers: SVD, QR, symmetric eigendecomposition,
;;; pseudo-inverse, least squares, rank, norms, determinant and PCA.
;;; These work on matrices of real numbers (an array of rank 2, or a list of rows)
;;; and return (SIMPLE-ARRAY DOUBLE-FLOAT) matrices and vectors that the $
;;; operations accept.  They have no gradient: use them on data, or on values
;;; computed from data, not on sampled parameters (a gradient node is an error).

(defun %plain-matrix (a who)
  "A fresh (SIMPLE-ARRAY DOUBLE-FLOAT (* *)) holding the real matrix A (an array of
rank 2, or a non-empty list of rows)."
  (let ((m (if (consp a) ($matrix a) a)))
    (unless (and (arrayp m) (= (array-rank m) 2) (plusp (array-total-size m)))
      (error "~a needs a non-empty matrix, got ~s" who a))
    (when (%has-node-p m)
      (error "~a works on plain numbers and has no gradient; use it on data, not on sampled parameters" who))
    (%real-array m)))

(defun %plain-transpose (a)
  (declare (type (simple-array double-float (* *)) a)
           #+sbcl (sb-ext:muffle-conditions sb-ext:compiler-note))
  (let* ((m (array-dimension a 0)) (n (array-dimension a 1))
         (out (make-array (list n m) :element-type 'double-float)))
    (dotimes (i m out) (dotimes (j n) (setf (aref out j i) (aref a i j))))))

(defun %plain-identity (n)
  (let ((out (make-array (list n n) :element-type 'double-float :initial-element 0d0)))
    (dotimes (i n out) (setf (aref out i i) 1d0))))

(defun %complete-orthonormal (u valid)
  "Fill the columns k of the m x n matrix U for which VALID[k] is NIL with unit vectors
orthogonal to all the other columns (so that U has orthonormal columns)."
  (let ((m (array-dimension u 0)) (n (array-dimension u 1)))
    (dotimes (k n)
      (unless (aref valid k)
        (let ((best -1) (best-r -1d0))
          ;; the unit vector e_i with the largest part outside the span of the columns so far
          (dotimes (i m)
            (let ((r 1d0))
              (dotimes (c n) (when (aref valid c) (decf r (expt (aref u i c) 2))))
              (when (> r best-r) (setf best i best-r r))))
          (let ((w (make-array m :element-type 'double-float :initial-element 0d0)))
            (setf (aref w best) 1d0)
            (dotimes (pass 2)                          ; twice, for orthogonality to rounding error
              (dotimes (c n)
                (when (aref valid c)
                  (let ((d 0d0))
                    (dotimes (i m) (incf d (* (aref w i) (aref u i c))))
                    (dotimes (i m) (decf (aref w i) (* d (aref u i c))))))))
            (let ((nrm (sqrt (loop for i below m sum (expt (aref w i) 2)))))
              (dotimes (i m) (setf (aref u i k) (/ (aref w i) nrm))))
            (setf (aref valid k) t)))))
    u))

(defun %svd-tall (a)
  "SVD of the m x n double matrix A with m >= n by one-sided Jacobi (Hestenes): the columns
of A are rotated in pairs until they are orthogonal; their lengths are the singular
values.  Returns U (m x n), S (n, descending) and V (n x n) with A = U diag(S) V'."
  (declare (type (simple-array double-float (* *)) a)
           #+sbcl (sb-ext:muffle-conditions sb-ext:compiler-note))
  (let* ((m (array-dimension a 0)) (n (array-dimension a 1))
         (scale (let ((mx 0d0)) (dotimes (i (array-total-size a) mx) (setf mx (max mx (abs (row-major-aref a i)))))))
         (inv (if (zerop scale) 1d0 (/ 1d0 scale)))
         ;; the columns of A (scaled by its largest entry, against overflow) are the rows of WT
         (wt (make-array (list n m) :element-type 'double-float))
         (vt (%plain-identity n))
         (tol 1d-15)
         (converged nil))
    (declare (type fixnum m n) (type double-float scale inv tol)
             (type (simple-array double-float (* *)) wt vt))
    (dotimes (i m) (dotimes (j n) (setf (aref wt j i) (* inv (aref a i j)))))
    (dotimes (sweep 60)
      (let ((rotated nil))
        (dotimes (p (1- n))
          (loop for q from (1+ p) below n
                do (let ((alpha 0d0) (beta 0d0) (gamma 0d0))
                     (declare (type double-float alpha beta gamma))
                     (dotimes (i m)
                       (let ((x (aref wt p i)) (y (aref wt q i)))
                         (incf alpha (* x x)) (incf beta (* y y)) (incf gamma (* x y))))
                     (when (and (/= gamma 0d0) (> (abs gamma) (* tol (sqrt (* alpha beta)))))
                       (setf rotated t)
                       (let* ((zeta (/ (- beta alpha) (* 2d0 gamma)))
                              (tt (/ (if (>= zeta 0d0) 1d0 -1d0) (+ (abs zeta) (sqrt (+ 1d0 (* zeta zeta))))))
                              (c (/ 1d0 (sqrt (+ 1d0 (* tt tt)))))
                              (s (* c tt)))
                         (declare (type double-float zeta tt c s))
                         (dotimes (i m)
                           (let ((x (aref wt p i)) (y (aref wt q i)))
                             (setf (aref wt p i) (- (* c x) (* s y)) (aref wt q i) (+ (* s x) (* c y)))))
                         (dotimes (i n)
                           (let ((x (aref vt p i)) (y (aref vt q i)))
                             (setf (aref vt p i) (- (* c x) (* s y)) (aref vt q i) (+ (* s x) (* c y))))))))))
        (unless rotated (setf converged t) (return))))
    (unless converged (error "SVD: no convergence in 60 sweeps"))
    (let* ((nrm (make-array n :element-type 'double-float))
           (order (progn (dotimes (j n)
                           (setf (aref nrm j) (sqrt (loop for i below m sum (expt (aref wt j i) 2)))))
                         (sort (loop for j below n collect j) #'> :key (lambda (j) (aref nrm j)))))
           (smax (aref nrm (first order)))
           (u (make-array (list m n) :element-type 'double-float :initial-element 0d0))
           (s (make-array n :element-type 'double-float))
           (v (make-array (list n n) :element-type 'double-float))
           (valid (make-array n :initial-element nil)))
      (loop for j in order for k from 0
            do (setf (aref s k) (* scale (aref nrm j)))
               (dotimes (i n) (setf (aref v i k) (aref vt j i)))
               (when (> (aref nrm j) (* smax 1d-290))       ; a zero column has no direction
                 (setf (aref valid k) t)
                 (dotimes (i m) (setf (aref u i k) (/ (aref wt j i) (aref nrm j))))))
      (values (%complete-orthonormal u valid) s v))))

(defun svd (a)
  "The thin singular value decomposition of the real m x n matrix A (an array or a list
of rows): (values U S V) with A = U diag(S) V', k = min(m, n), U m x k and V n x k
with orthonormal columns, and S a vector of the k singular values, largest first.
The signs of a singular vector pair are arbitrary.  When some singular values are
zero the matching columns of U (or V) are any orthonormal completion.  Computed by
one-sided Jacobi rotations: accurate even for small singular values, and it cannot
fail to converge in practice (an error is signalled after 60 sweeps).  No gradient."
  (let* ((m (%plain-matrix a "SVD")))
    (if (>= (array-dimension m 0) (array-dimension m 1))
        (%svd-tall m)
        (multiple-value-bind (u s v) (%svd-tall (%plain-transpose m))
          (values v s u)))))                              ; A' = U S V'  gives  A = V S U'

(defun %sv-tolerance (s m n tolerance)
  (or tolerance (* (max m n) 2.220446049250313d-16 (if (plusp (length s)) (aref s 0) 0d0))))

(defun matrix-rank (a &key tolerance)
  "The numerical rank of A: the number of singular values above TOLERANCE (default
max(m, n) times the machine epsilon times the largest singular value)."
  (let ((m (%plain-matrix a "MATRIX-RANK")))
    (multiple-value-bind (u s v) (svd m)
      (declare (ignore u v))
      (let ((tol (%sv-tolerance s (array-dimension m 0) (array-dimension m 1) tolerance)))
        (count-if (lambda (x) (> x tol)) s)))))

(defun condition-number (a)
  "The 2-norm condition number of A, the largest singular value over the smallest, or
NIL when the smallest is zero (a singular matrix)."
  (let ((s (nth-value 1 (svd a))))
    (let ((hi (aref s 0)) (lo (aref s (1- (length s)))))
      (and (> lo 0d0) (/ hi lo)))))

(defun matrix-norm (a &optional (kind :frobenius))
  "A norm of the matrix A: :FROBENIUS (the default), :SPECTRAL (the largest singular
value), :NUCLEAR (the sum of the singular values), :ONE (the largest absolute
column sum) or :INFINITY (the largest absolute row sum)."
  (let* ((m (%plain-matrix a "MATRIX-NORM"))
         (r (array-dimension m 0)) (c (array-dimension m 1)))
    (ecase kind
      (:frobenius (sqrt (loop for i below (array-total-size m) sum (expt (row-major-aref m i) 2))))
      (:spectral (aref (nth-value 1 (svd m)) 0))
      (:nuclear (reduce #'+ (nth-value 1 (svd m))))
      (:one (loop for j below c maximize (loop for i below r sum (abs (aref m i j)))))
      (:infinity (loop for i below r maximize (loop for j below c sum (abs (aref m i j))))))))

(defun pinv (a &key tolerance)
  "The Moore-Penrose pseudo-inverse of A (n x m for an m x n matrix), V diag(1/S) U'
with the singular values below TOLERANCE (default as in MATRIX-RANK) left out.
For an invertible matrix it is the inverse."
  (let ((m (%plain-matrix a "PINV")))
    (multiple-value-bind (u s v) (svd m)
      (let* ((r (array-dimension m 0)) (c (array-dimension m 1))
             (tol (%sv-tolerance s r c tolerance))
             (out (make-array (list c r) :element-type 'double-float :initial-element 0d0)))
        (dotimes (k (length s) out)
          (when (> (aref s k) tol)
            (dotimes (i c)
              (let ((f (/ (aref v i k) (aref s k))))
                (dotimes (j r) (incf (aref out i j) (* f (aref u j k))))))))))))

(defun lstsq (a b &key tolerance)
  "The least-squares solution of A x = B with the smallest norm, through the SVD:
(values X RANK).  B is a vector (X is then a vector) or a matrix with one right-hand
side per column.  Singular values below TOLERANCE (default as in MATRIX-RANK) are
treated as zero, so a rank-deficient or under-determined system gets the minimum-norm
solution instead of an error."
  (let* ((m (%plain-matrix a "LSTSQ"))
         (r (array-dimension m 0)) (c (array-dimension m 1))
         (matrix-p (or (and (arrayp b) (= (array-rank b) 2)) (and (consp b) (consp (first b)))))
         (bm (if matrix-p
                 (%plain-matrix b "LSTSQ")
                 (let* ((v (%real-array (%to-vector b))) (o (make-array (list (length v) 1) :element-type 'double-float)))
                   (dotimes (i (length v) o) (setf (aref o i 0) (aref v i)))))))
    (unless (= r (array-dimension bm 0)) (error "LSTSQ: A has ~d rows but B has ~d" r (array-dimension bm 0)))
    (multiple-value-bind (u s v) (svd m)
      (let* ((tol (%sv-tolerance s r c tolerance)) (rank 0) (k (array-dimension bm 1))
             (x (make-array (list c k) :element-type 'double-float :initial-element 0d0)))
        (dotimes (q (length s))
          (when (> (aref s q) tol)
            (incf rank)
            (dotimes (col k)
              (let ((coef 0d0))
                (dotimes (i r) (incf coef (* (aref u i q) (aref bm i col))))
                (setf coef (/ coef (aref s q)))
                (dotimes (i c) (incf (aref x i col) (* coef (aref v i q))))))))
        (values (if matrix-p
                    x
                    (let ((o (make-array c :element-type 'double-float)))
                      (dotimes (i c o) (setf (aref o i) (aref x i 0)))))
                rank)))))

(defun qr (a &key full)
  "The QR decomposition of the real m x n matrix A by Householder reflections:
(values Q R) with A = Q R, Q with orthonormal columns and R upper triangular.
Thin by default: Q is m x k and R is k x n with k = min(m, n).  With :FULL T, Q is
m x m and R is m x n.  The diagonal of R may be negative."
  (let* ((r (%plain-matrix a "QR"))
         (m (array-dimension r 0)) (n (array-dimension r 1))
         (q (%plain-identity m))
         (w (make-array m :element-type 'double-float)))
    (dotimes (k (min n (1- m)))
      (let ((normx (sqrt (loop for i from k below m sum (expt (aref r i k) 2)))))
        (when (> normx 0d0)
          (let ((alpha (if (>= (aref r k k) 0d0) (- normx) normx)))   ; avoids cancellation
            (loop for i from k below m do (setf (aref w i) (aref r i k)))
            (decf (aref w k) alpha)
            (let ((vv (loop for i from k below m sum (expt (aref w i) 2))))
              (when (> vv 0d0)
                (loop for j from k below n
                      do (let ((d 0d0))
                           (loop for i from k below m do (incf d (* (aref w i) (aref r i j))))
                           (setf d (/ (* 2d0 d) vv))
                           (loop for i from k below m do (decf (aref r i j) (* d (aref w i))))))
                (dotimes (i m)                                         ; Q <- Q H
                  (let ((d 0d0))
                    (loop for l from k below m do (incf d (* (aref q i l) (aref w l))))
                    (setf d (/ (* 2d0 d) vv))
                    (loop for l from k below m do (decf (aref q i l) (* d (aref w l))))))))))
        (loop for i from (1+ k) below m do (setf (aref r i k) 0d0))))
    (if (or full (> n m))                           ; wide: k = m, so Q and R are already thin
        (values q r)
        (let ((qq (make-array (list m n) :element-type 'double-float))
              (rr (make-array (list n n) :element-type 'double-float)))
          (dotimes (i m) (dotimes (j n) (setf (aref qq i j) (aref q i j))))
          (dotimes (i n) (dotimes (j n) (setf (aref rr i j) (aref r i j))))
          (values qq rr)))))

(defun symmetric-eigen (a)
  "The eigendecomposition of a real symmetric matrix A by cyclic Jacobi rotations:
(values LAMBDA V), A = V diag(LAMBDA) V', the eigenvalues in a vector, largest first,
and V orthogonal with the eigenvectors as columns (their signs are arbitrary).  An
error if A is not symmetric."
  (let* ((a (%plain-matrix a "SYMMETRIC-EIGEN"))
         (n (array-dimension a 0)))
    (unless (= n (array-dimension a 1)) (error "SYMMETRIC-EIGEN needs a square matrix"))
    (let ((mx (loop for i below (array-total-size a) maximize (abs (row-major-aref a i)))))
      (dotimes (i n)
        (loop for j from (1+ i) below n
              do (when (> (abs (- (aref a i j) (aref a j i))) (* 1d-8 (max 1d0 mx)))
                   (error "SYMMETRIC-EIGEN: the matrix is not symmetric"))
                 (let ((avg (* 0.5d0 (+ (aref a i j) (aref a j i)))))
                   (setf (aref a i j) avg (aref a j i) avg)))))
    (let ((v (%plain-identity n)) (converged nil))
      (dotimes (sweep 100)
        (let ((rotated nil))
          (dotimes (p (1- n))
            (loop for q from (1+ p) below n
                  do (let ((apq (aref a p q)))
                       (when (and (/= apq 0d0)
                                  (> (abs apq) (* 1d-16 (sqrt (* (abs (aref a p p)) (abs (aref a q q)))))))
                         (setf rotated t)
                         (let* ((theta (/ (- (aref a q q) (aref a p p)) (* 2d0 apq)))
                                (tt (/ (if (>= theta 0d0) 1d0 -1d0) (+ (abs theta) (sqrt (+ 1d0 (* theta theta))))))
                                (c (/ 1d0 (sqrt (+ 1d0 (* tt tt)))))
                                (s (* c tt)))
                           (decf (aref a p p) (* tt apq))
                           (incf (aref a q q) (* tt apq))
                           (setf (aref a p q) 0d0 (aref a q p) 0d0)
                           (dotimes (r n)
                             (unless (or (= r p) (= r q))
                               (let ((arp (aref a r p)) (arq (aref a r q)))
                                 (setf (aref a r p) (- (* c arp) (* s arq)) (aref a p r) (aref a r p)
                                       (aref a r q) (+ (* s arp) (* c arq)) (aref a q r) (aref a r q)))))
                           (dotimes (r n)
                             (let ((vrp (aref v r p)) (vrq (aref v r q)))
                               (setf (aref v r p) (- (* c vrp) (* s vrq)) (aref v r q) (+ (* s vrp) (* c vrq))))))))))
          (unless rotated (setf converged t) (return))))
      (unless converged (error "SYMMETRIC-EIGEN: no convergence in 100 sweeps"))
      (let* ((order (sort (loop for i below n collect i) #'> :key (lambda (i) (aref a i i))))
             (lam (make-array n :element-type 'double-float))
             (vec (make-array (list n n) :element-type 'double-float)))
        (loop for j in order for k from 0
              do (setf (aref lam k) (aref a j j))
                 (dotimes (i n) (setf (aref vec i k) (aref v i j))))
        (values lam vec)))))

(defun slogdet (a)
  "The sign and the logarithm of the absolute value of the determinant of a square
matrix, by LU decomposition with partial pivoting: (values SIGN LOG-ABS-DET).  A
singular matrix gives (values 0 NIL).  Unlike $LOGDET, A need not be positive definite."
  (let* ((w (%plain-matrix a "SLOGDET")) (n (array-dimension w 0)) (sign 1) (logabs 0d0))
    (unless (= n (array-dimension w 1)) (error "SLOGDET needs a square matrix"))
    (dotimes (k n)
      (let ((p k))
        (loop for i from (1+ k) below n when (> (abs (aref w i k)) (abs (aref w p k))) do (setf p i))
        (when (zerop (aref w p k)) (return-from slogdet (values 0 nil)))
        (unless (= p k) (dotimes (j n) (rotatef (aref w k j) (aref w p j))) (setf sign (- sign)))
        (let ((d (aref w k k)))
          (when (minusp d) (setf sign (- sign)))
          (incf logabs (log (abs d)))
          (loop for i from (1+ k) below n
                do (let ((f (/ (aref w i k) d)))
                     (loop for j from k below n do (decf (aref w i j) (* f (aref w k j)))))))))
    (values sign logabs)))

(defun determinant (a)
  "The determinant of a square matrix (by LU; use SLOGDET when it may over- or underflow)."
  (multiple-value-bind (sign logabs) (slogdet a)
    (if (zerop sign) 0d0 (* sign (exp logabs)))))

(defun pca (x &key components (center t))
  "Principal component analysis of the n x p data matrix X, one observation per row,
through the SVD of the centred data.  Returns (values SCORES LOADINGS VARIANCES RATIOS MEAN):
LOADINGS (p x k) are the principal axes, the columns of V; SCORES (n x k) are the data
projected on them; VARIANCES is the vector of the variances along them (s^2 / (n - 1)),
RATIOS the fractions of the total variance they explain, and MEAN the column means that
were subtracted.  COMPONENTS is k, the number to keep (default all, min(n, p)); CENTER
NIL leaves the data uncentred (the mean is then zero)."
  (let* ((x (%plain-matrix x "PCA")) (n (array-dimension x 0)) (p (array-dimension x 1))
         (mean (make-array p :element-type 'double-float :initial-element 0d0)))
    (when (< n 2) (error "PCA needs at least two observations"))
    (when center
      (dotimes (j p) (setf (aref mean j) (/ (loop for i below n sum (aref x i j)) n)))
      (dotimes (i n) (dotimes (j p) (decf (aref x i j) (aref mean j)))))
    (multiple-value-bind (u s v) (svd x)
      (let* ((kmax (length s)) (k (or components kmax))
             (total (loop for q below kmax sum (expt (aref s q) 2)))
             (scores (make-array (list n k) :element-type 'double-float))
             (loadings (make-array (list p k) :element-type 'double-float))
             (variances (make-array k :element-type 'double-float))
             (ratios (make-array k :element-type 'double-float)))
        (unless (and (integerp k) (<= 1 k kmax)) (error "PCA: COMPONENTS must be an integer from 1 to ~d" kmax))
        (dotimes (q k)
          (setf (aref variances q) (/ (expt (aref s q) 2) (- n 1d0))
                (aref ratios q) (if (plusp total) (/ (expt (aref s q) 2) total) 0d0))
          (dotimes (i n) (setf (aref scores i q) (* (aref u i q) (aref s q))))
          (dotimes (j p) (setf (aref loadings j q) (aref v j q))))
        (values scores loadings variances ratios mean)))))


;;; Linear programming, quadratic programming (Frank-Wolfe) and the critical line
;;; algorithm.  Like the linear algebra above, these work on plain numbers and have
;;; no gradient.
;;;
;;; A linear constraint is a list  (a1 ... an RELATION rhs)  with RELATION one of
;;; :<  :>  :=  (also :<= :>= :==), meaning  a1 x1 + ... + an xn  RELATION  rhs.
;;; By default every variable is non-negative; SIGNS (a list with :> for x >= 0,
;;; :< for x <= 0 and := for a free variable) changes that.

(defun %lp-vector (x who)
  "A fresh (SIMPLE-ARRAY DOUBLE-FLOAT (*)) from a list, a vector or any array of reals."
  (let* ((flat (typecase x
                 (list x)
                 (string (error "~a: expected numbers, got ~s" who x))
                 (vector (coerce x 'list))
                 (array (loop for i below (array-total-size x) collect (row-major-aref x i)))
                 (t (error "~a: expected a list or vector of numbers, got ~s" who x))))
         (out (make-array (length flat) :element-type 'double-float)))
    (loop for v in flat for i from 0
          do (unless (realp v) (error "~a: ~s is not a real number" who v))
             (setf (aref out i) (coerce v 'double-float)))
    out))

(defun %bound-vector (b n who)
  "N doubles from the number or the sequence B."
  (if (realp b)
      (make-array n :element-type 'double-float :initial-element (coerce b 'double-float))
      (let ((v (%lp-vector b who)))
        (unless (= (length v) n) (error "~a: a bound has ~d entries, expected ~d" who (length v) n))
        v)))

(defun %lp-relation (op who)
  (case op
    ((:< :<=) :<)
    ((:> :>=) :>)
    ((:= :==) :=)
    (t (error "~a: unknown constraint relation ~s (use :<, :> or :=)" who op))))

(defun %lp-rows (constraints n who)
  "A list of (A-ROW RELATION RHS) from constraints (a1 ... an RELATION rhs)."
  (mapcar (lambda (con)
            (unless (and (consp con) (= (length con) (+ n 2)))
              (error "~a: a constraint needs ~d coefficients, a relation and a right-hand side; got ~s" who n con))
            (let ((rhs (nth (1+ n) con)))
              (unless (realp rhs) (error "~a: the right-hand side ~s is not a real number" who rhs))
              (list (%lp-vector (subseq con 0 n) who)
                    (%lp-relation (nth n con) who)
                    (coerce rhs 'double-float))))
          constraints))

(defun %lp-signs (signs n who)
  (if (null signs)
      (make-list n :initial-element :>)
      (progn
        (unless (= (length signs) n) (error "~a: SIGNS has ~d entries, expected ~d" who (length signs) n))
        (mapcar (lambda (s) (case s
                              ((:> :>=) :>) ((:< :<=) :<) ((:= :free) :=)
                              (t (error "~a: unknown sign ~s (use :>, :< or :=)" who s))))
                signs))))

(defun %simplex-pivot (tab z row col ncols)
  (declare (type (simple-array double-float (* *)) tab) (type (simple-array double-float (*)) z)
           (type fixnum row col ncols))
  (let ((m (array-dimension tab 0)) (p (aref tab row col)))
    (dotimes (j (1+ ncols)) (setf (aref tab row j) (/ (aref tab row j) p)))
    (dotimes (i m)
      (unless (= i row)
        (let ((f (aref tab i col)))
          (unless (zerop f)
            (dotimes (j (1+ ncols)) (decf (aref tab i j) (* f (aref tab row j))))
            (setf (aref tab i col) 0d0)))))
    (let ((f (aref z col)))
      (unless (zerop f)
        (dotimes (j (1+ ncols)) (decf (aref z j) (* f (aref tab row j))))
        (setf (aref z col) 0d0)))))

(defun %simplex-run (tab z basis ncols allowed)
  "Simplex iterations with Bland's rule (no cycling) on the tableau TAB, m x (NCOLS + 1)
with the right-hand side last, the reduced costs Z (Z[NCOLS] is minus the objective) and the
basic column of each row in BASIS.  Only columns below ALLOWED may enter the basis.
Returns :OPTIMAL or :UNBOUNDED."
  (declare (type (simple-array double-float (* *)) tab) (type (simple-array double-float (*)) z)
           (type (simple-array fixnum (*)) basis) (type fixnum ncols allowed))
  (let ((m (array-dimension tab 0)) (tol 1d-9))
    (loop repeat 200000
          do (let ((enter (loop for j below allowed when (< (aref z j) (- tol)) return j)))
               (unless enter (return-from %simplex-run :optimal))
               (let ((row -1) (best 0d0))
                 (dotimes (i m)
                   (let ((p (aref tab i enter)))
                     (when (> p tol)
                       (let ((r (/ (max 0d0 (aref tab i ncols)) p)))
                         (when (or (< row 0)
                                   (< r (- best (* 1d-12 (+ 1d0 (abs best)))))
                                   (and (<= r (+ best (* 1d-12 (+ 1d0 (abs best)))))
                                        (< (aref basis i) (aref basis row))))
                           (setf row i best r))))))
                 (when (< row 0) (return-from %simplex-run :unbounded))
                 (%simplex-pivot tab z row enter ncols)
                 (setf (aref basis row) enter))))
    (error "LINEAR-PROGRAM: too many simplex iterations")))

(defun %simplex (c rows signs maximize)
  "Two-phase simplex.  C is the objective vector, ROWS the parsed constraints and SIGNS the
parsed signs.  Returns (values X OBJECTIVE STATUS)."
  (let* ((n (length c))
         ;; each structural column k is  coef * x_j  (a free variable has two)
         (cols (loop for j below n for s in signs
                     append (ecase s
                              (:> (list (cons j 1d0)))
                              (:< (list (cons j -1d0)))
                              (:= (list (cons j 1d0) (cons j -1d0))))))
         (ny (length cols))
         (m (length rows))
         (ops (mapcar (lambda (r) (if (< (third r) 0d0)
                                      (case (second r) (:< :>) (:> :<) (t (second r)))
                                      (second r)))
                      rows))
         (ns (count-if (lambda (o) (member o '(:< :>))) ops))
         (na (count-if (lambda (o) (member o '(:> :=))) ops))
         (ncols (+ ny ns na))
         (real-cols (+ ny ns))
         (bnorm (loop for r in rows sum (abs (third r))))
         (tab (make-array (list m (1+ ncols)) :element-type 'double-float :initial-element 0d0))
         (basis (make-array m :element-type 'fixnum :initial-element 0))
         (slack ny) (art real-cols))
    (loop for r in rows for op in ops for i from 0
          do (let ((sg (if (< (third r) 0d0) -1d0 1d0)))
               (loop for (j . coef) in cols for k from 0
                     do (setf (aref tab i k) (* sg coef (aref (first r) j))))
               (setf (aref tab i ncols) (* sg (third r)))
               (ecase op
                 (:< (setf (aref tab i slack) 1d0 (aref basis i) slack) (incf slack))
                 (:> (setf (aref tab i slack) -1d0) (incf slack)
                  (setf (aref tab i art) 1d0 (aref basis i) art) (incf art))
                 (:= (setf (aref tab i art) 1d0 (aref basis i) art) (incf art)))))
    ;; phase 1: minimise the sum of the artificial variables
    (when (plusp na)
      (let ((z (make-array (1+ ncols) :element-type 'double-float :initial-element 0d0)))
        (loop for j from real-cols below ncols do (setf (aref z j) 1d0))
        (dotimes (i m)
          (when (>= (aref basis i) real-cols)
            (dotimes (j (1+ ncols)) (decf (aref z j) (aref tab i j)))))
        (%simplex-run tab z basis ncols ncols)
        (when (> (- (aref z ncols)) (* 1d-7 (+ 1d0 bnorm)))
          (return-from %simplex (values nil nil :infeasible)))
        ;; artificial variables still basic sit at zero: pivot them out where a row allows it;
        ;; a row with no real entry is redundant and stays inert
        (dotimes (i m)
          (when (>= (aref basis i) real-cols)
            (let ((j nil) (big 1d-9))
              (dotimes (k real-cols) (when (> (abs (aref tab i k)) big) (setf big (abs (aref tab i k)) j k)))
              (when j
                (%simplex-pivot tab z i j ncols)
                (setf (aref basis i) j)))))))
    ;; phase 2: the real objective
    (let ((z (make-array (1+ ncols) :element-type 'double-float :initial-element 0d0))
          (cost (make-array ncols :element-type 'double-float :initial-element 0d0)))
      (loop for (j . coef) in cols for k from 0
            do (setf (aref cost k) (* (if maximize -1d0 1d0) coef (aref c j))))
      (dotimes (j ncols) (setf (aref z j) (aref cost j)))
      (dotimes (i m)
        (let ((cb (aref cost (aref basis i))))
          (unless (zerop cb)
            (dotimes (j (1+ ncols)) (decf (aref z j) (* cb (aref tab i j)))))))
      (when (eq (%simplex-run tab z basis ncols real-cols) :unbounded)
        (return-from %simplex (values nil nil :unbounded)))
      (let ((y (make-array ncols :element-type 'double-float :initial-element 0d0))
            (x (make-array n :element-type 'double-float :initial-element 0d0)))
        (dotimes (i m) (setf (aref y (aref basis i)) (max 0d0 (aref tab i ncols))))
        (loop for (j . coef) in cols for k from 0 do (incf (aref x j) (* coef (aref y k))))
        (values x (loop for j below n sum (* (aref c j) (aref x j))) :optimal)))))

(defun linear-program (c constraints &key (optimize :minimize) signs)
  "Solve the linear program  optimise c.x  subject to the CONSTRAINTS by the two-phase
simplex method (Bland's rule, so it cannot cycle).  C is a list or vector of the n
objective coefficients; CONSTRAINTS is a list of (a1 ... an RELATION rhs) with RELATION
one of :<  :>  :=; OPTIMIZE is :MINIMIZE (default) or :MAXIMIZE.  Variables are
non-negative unless SIGNS (a list of :> for x >= 0, :< for x <= 0, := for a free
variable) says otherwise.
Returns (values X OBJECTIVE STATUS).  STATUS is :OPTIMAL (X is a vertex of the feasible
region, a vector of doubles, and OBJECTIVE is c.x), :INFEASIBLE or :UNBOUNDED (X and
OBJECTIVE are then NIL).  Dense tableau: meant for problems of up to a few hundred
variables and constraints."
  (let* ((c (%lp-vector c "LINEAR-PROGRAM")) (n (length c)))
    (unless (member optimize '(:minimize :maximize))
      (error "LINEAR-PROGRAM: OPTIMIZE must be :MINIMIZE or :MAXIMIZE, got ~s" optimize))
    (%simplex c (%lp-rows constraints n "LINEAR-PROGRAM") (%lp-signs signs n "LINEAR-PROGRAM")
              (eq optimize :maximize))))

(defun box-constraints (n &key lower upper sum)
  "The constraints of a box and a budget on N variables, in the form LINEAR-PROGRAM takes:
x_i >= LOWER_i, x_i <= UPPER_i (each a number or a sequence of N numbers, NIL for none)
and sum x_i = SUM (NIL for none)."
  (let ((lo (and lower (%bound-vector lower n "BOX-CONSTRAINTS")))
        (hi (and upper (%bound-vector upper n "BOX-CONSTRAINTS"))))
    (flet ((unit (i) (loop for j below n collect (if (= i j) 1d0 0d0))))
      (append (when sum (list (append (make-list n :initial-element 1d0) (list := sum))))
              (when lo (loop for i below n collect (append (unit i) (list :> (aref lo i)))))
              (when hi (loop for i below n collect (append (unit i) (list :< (aref hi i)))))))))

(defun quadratic-program (q c constraints &key signs x0 (tolerance 1d-7) (max-iterations 20000))
  "Minimise  1/2 x'Qx + c'x  over the polytope given by the linear CONSTRAINTS (as in
LINEAR-PROGRAM, with the same SIGNS) by the Frank-Wolfe method: each step solves the linear
program that minimises the current gradient Qx + c over the polytope and moves towards its
solution by an exact line search.  Q must be positive semi-definite (it is symmetrised
first; an indefinite Q is an error), C a vector or NIL, and the polytope bounded and
non-empty.  X0 is an optional feasible starting point (the default is a vertex found by the
simplex method).  The iteration stops when the duality gap g.(x - s) falls below TOLERANCE
(an absolute number: it bounds the distance of the objective from its minimum), or after MAX-ITERATIONS, with a
warning.  Frank-Wolfe converges slowly (the gap falls like 1/k), so for the budget-and-bounds
problems of portfolio selection CLA is exact and much faster.
Returns (values X OBJECTIVE GAP ITERATIONS)."
  (let* ((q (%plain-matrix q "QUADRATIC-PROGRAM")) (n (array-dimension q 0))
         (c (if c (%lp-vector c "QUADRATIC-PROGRAM")
                (make-array n :element-type 'double-float :initial-element 0d0))))
    (unless (and (= n (array-dimension q 1)) (= n (length c)))
      (error "QUADRATIC-PROGRAM: Q must be n x n and C of length n"))
    (dotimes (i n)
      (dotimes (j i)
        (let ((s (* 0.5d0 (+ (aref q i j) (aref q j i)))))
          (setf (aref q i j) s (aref q j i) s))))
    (let ((lam (symmetric-eigen q)))
      (when (< (aref lam (1- n)) (- (* 1d-9 (max 1d0 (abs (aref lam 0))))))
        (error "QUADRATIC-PROGRAM: Q is not positive semi-definite (smallest eigenvalue ~,3e); Frank-Wolfe needs a convex objective"
               (aref lam (1- n)))))
    (let* ((x (if x0
                  (let ((v (%lp-vector x0 "QUADRATIC-PROGRAM")))
                    (unless (= (length v) n) (error "QUADRATIC-PROGRAM: X0 must have ~d entries" n))
                    v)
                  (multiple-value-bind (v obj status)
                      (linear-program (make-list n :initial-element 0) constraints :signs signs)
                    (declare (ignore obj))
                    (unless (eq status :optimal)
                      (error "QUADRATIC-PROGRAM: the constraints are ~(~a~)" status))
                    v)))
           (g (make-array n :element-type 'double-float))
           (gap 0d0) (iter 0))
      (loop
        (dotimes (i n)
          (setf (aref g i) (+ (aref c i) (loop for j below n sum (* (aref q i j) (aref x j))))))
        (multiple-value-bind (v obj status) (linear-program g constraints :signs signs)
          (declare (ignore obj))
          (unless (eq status :optimal)
            (error "QUADRATIC-PROGRAM: a linear subproblem is ~(~a~); the feasible set must be bounded and non-empty"
                   status))
          (setf gap (loop for i below n sum (* (aref g i) (- (aref x i) (aref v i)))))
          (when (or (<= gap tolerance) (>= iter max-iterations)) (return))
          (let* ((dqd (loop for i below n
                            sum (* (- (aref v i) (aref x i))
                                   (loop for j below n sum (* (aref q i j) (- (aref v j) (aref x j)))))))
                 (gamma (if (> dqd 0d0) (min 1d0 (/ gap dqd)) 1d0)))
            (dotimes (i n) (incf (aref x i) (* gamma (- (aref v i) (aref x i)))))
            (incf iter))))
      (when (> gap tolerance)
        (warn "QUADRATIC-PROGRAM: stopped after ~d iterations with duality gap ~,3e (tolerance ~,3e)"
              iter gap tolerance))
      (values x
              (+ (loop for i below n sum (* (aref c i) (aref x i)))
                 (* 0.5d0 (loop for i below n sum (* (aref x i) (loop for j below n sum (* (aref q i j) (aref x j)))))))
              gap iter))))

(defun mean-variance-portfolio (mu cov &key target-return (lower 0) (upper 1) (sum 1) constraints
                                         (tolerance 1d-7) (max-iterations 20000))
  "The minimum-variance portfolio w for expected returns MU and covariance COV, by
Frank-Wolfe (see QUADRATIC-PROGRAM): minimise w'Cw subject to LOWER <= w_i <= UPPER (numbers
or sequences; NIL for no bound), sum w = SUM (NIL for none), mu.w >= TARGET-RETURN (if given)
and any further linear CONSTRAINTS (lists  (a1 ... an RELATION rhs)).  Weights are free
variables, so a negative LOWER allows short positions.  A target above the largest
attainable return is an error.
Returns (values WEIGHTS RETURN VARIANCE GAP)."
  (let* ((mu (%lp-vector mu "MEAN-VARIANCE-PORTFOLIO")) (n (length mu))
         (cov (%plain-matrix cov "MEAN-VARIANCE-PORTFOLIO"))
         (free (make-list n :initial-element :=))
         (base (append (box-constraints n :lower lower :upper upper :sum sum) constraints)))
    (unless (and (= n (array-dimension cov 0)) (= n (array-dimension cov 1)))
      (error "MEAN-VARIANCE-PORTFOLIO: COV must be ~d x ~d" n n))
    (when target-return
      (multiple-value-bind (x best status) (linear-program mu base :optimize :maximize :signs free)
        (declare (ignore x))
        (unless (eq status :optimal) (error "MEAN-VARIANCE-PORTFOLIO: the constraints are ~(~a~)" status))
        (when (> target-return (+ best (* 1d-9 (max 1d0 (abs best)))))
          (error "MEAN-VARIANCE-PORTFOLIO: target return ~f exceeds the largest attainable return ~f"
                 target-return best))))
    (multiple-value-bind (w obj gap)
        (quadratic-program cov nil
                           (if target-return
                               (append base (list (append (coerce mu 'list) (list :> target-return))))
                               base)
                           :signs free :tolerance tolerance :max-iterations max-iterations)
      (declare (ignore obj))
      (values w
              (loop for i below n sum (* (aref mu i) (aref w i)))
              (loop for i below n sum (* (aref w i) (loop for j below n sum (* (aref cov i j) (aref w j)))))
              gap))))

;;; The critical line algorithm (Markowitz) for  max  lambda mu.x - 1/2 x'Cx
;;; subject to  A x = b  and  lower <= x <= upper.  The solution x(lambda) is
;;; piecewise linear in lambda; the "corner portfolios" are the points where a
;;; variable reaches a bound or leaves one.  Between two corners every portfolio on
;;; the efficient frontier is a convex combination of them.

(defstruct (efficient-frontier (:conc-name frontier-))
  "The distinct corner portfolios of an efficient frontier, from the largest return down to
the minimum-variance portfolio.  PORTFOLIOS is a k x n matrix with one portfolio per row;
RETURNS, VARIANCES and LAMBDAS are vectors of length k.  Each lambda is the value, falling
from infinity (stored as MOST-POSITIVE-DOUBLE-FLOAT for the largest-return portfolio) to 0,
at which the frontier reaches that portfolio; it stays there until the next lambda."
  portfolios returns variances lambdas mu covariance)

(defun %dense-solve (m rhs)
  "Solve M X = RHS by Gaussian elimination with partial pivoting.  M (s x s) and RHS (s x k)
are overwritten; RHS comes back holding X, or NIL if M is singular."
  (declare (type (simple-array double-float (* *)) m rhs))
  (let* ((s (array-dimension m 0)) (k (array-dimension rhs 1))
         (scale (max 1d-300 (loop for i below s maximize (loop for j below s maximize (abs (aref m i j)))))))
    (dotimes (c s)
      (let ((p c))
        (loop for i from (1+ c) below s when (> (abs (aref m i c)) (abs (aref m p c))) do (setf p i))
        (when (< (abs (aref m p c)) (* 1d-13 scale)) (return-from %dense-solve nil))
        (unless (= p c)
          (dotimes (j s) (rotatef (aref m c j) (aref m p j)))
          (dotimes (j k) (rotatef (aref rhs c j) (aref rhs p j))))
        (loop for i from (1+ c) below s
              do (let ((f (/ (aref m i c) (aref m c c))))
                   (unless (zerop f)
                     (loop for j from c below s do (decf (aref m i j) (* f (aref m c j))))
                     (dotimes (j k) (decf (aref rhs i j) (* f (aref rhs c j)))))))))
    (loop for i from (1- s) downto 0
          do (dotimes (j k)
               (let ((sum (aref rhs i j)))
                 (loop for q from (1+ i) below s do (decf sum (* (aref m i q) (aref rhs q j))))
                 (setf (aref rhs i j) (/ sum (aref m i i))))))
    rhs))

(defun %cla-system (c a b mu state lb ub)
  "Solve the KKT system of the CLA for the variables' STATE (+1 at the upper bound, -1 at the
lower bound, 0 free).  The solution is  alpha + lambda beta  in the unknowns (x, multipliers):
returns (values ALPHA BETA), vectors of length n + m, or NIL if the system is singular."
  (let* ((n (length mu)) (m (array-dimension a 0)) (s (+ n m))
         (mat (make-array (list s s) :element-type 'double-float :initial-element 0d0))
         (rhs (make-array (list s 2) :element-type 'double-float :initial-element 0d0))
         (kv (make-array n :element-type 'double-float :initial-element 0d0)))
    (dotimes (i n)
      (let ((st (aref state i)))
        (setf (aref kv i) (cond ((> st 0) (aref ub i)) ((< st 0) (aref lb i)) (t 0d0)))
        (if (zerop st)
            (progn
              (dotimes (j n) (setf (aref mat i j) (aref c i j)))
              (dotimes (r m)
                (setf (aref mat i (+ n r)) (aref a r i)
                      (aref mat (+ n r) i) (aref a r i)))
              (setf (aref rhs i 1) (aref mu i)))
            (setf (aref mat i i) 1d0 (aref rhs i 0) (aref kv i)))))
    (dotimes (r m)
      (setf (aref rhs (+ n r) 0)
            (- (aref b r) (loop for i below n sum (* (aref a r i) (aref kv i))))))
    (let ((sol (%dense-solve mat rhs)))
      (when sol
        (values (let ((v (make-array s :element-type 'double-float)))
                  (dotimes (i s v) (setf (aref v i) (aref sol i 0))))
                (let ((v (make-array s :element-type 'double-float)))
                  (dotimes (i s v) (setf (aref v i) (aref sol i 1)))))))))

(defun %cla-p-times (c a v n m j)
  "Component J of  [C A'] v  for the vector V of length n + m."
  (+ (loop for k below n sum (* (aref c j k) (aref v k)))
     (loop for r below m sum (* (aref a r j) (aref v (+ n r))))))

(defun %cla-start-valid-p (c a b mu state lb ub x0)
  "True if STATE is a valid starting basis at lambda = infinity for the corner X0: the free
variables do not move (beta = 0) and every variable at a bound is held there strictly (a
multiplier of zero would mean another portfolio has the same, largest, return)."
  (let ((n (length mu)) (m (array-dimension a 0)))
    (multiple-value-bind (alpha beta) (%cla-system c a b mu state lb ub)
      (when alpha
        (let ((tol 1d-7) (scale (max 1d0 (loop for i below n maximize (abs (aref mu i))))))
          (and (loop for i below n always (< (abs (- (aref alpha i) (aref x0 i))) tol))
               (loop for i below n always (or (/= (aref state i) 0) (< (abs (aref beta i)) tol)))
               (loop for j below n
                     always (let ((delta (- (%cla-p-times c a beta n m j) (aref mu j))))
                              (cond ((> (aref state j) 0) (< delta (- (* 1d-9 scale))))
                                    ((< (aref state j) 0) (> delta (* 1d-9 scale)))
                                    (t t))))))))))

(defun cla (mu cov &key a b lower upper)
  "The critical line algorithm: the whole mean-variance efficient frontier, exactly, of the
problem  maximise lambda mu.x - 1/2 x'Cov x  subject to  A x = b  and  LOWER <= x <= UPPER
for every lambda >= 0.  MU is the vector of expected returns, COV the covariance matrix.
A (m x n, default one row of ones) and B (a vector of m numbers, or a number if m = 1;
default 1) are the equality constraints, i.e. the budget; LOWER and UPPER are numbers or
sequences (defaults 0 and 1, i.e. long-only, fully invested).  A must have full row rank.
The start is the portfolio of largest return, found by the simplex method.  If several
portfolios tie for the largest return (assets with equal expected returns at the margin) the
frontier is not determined by this algorithm and CLA signals an error; separate the returns
by a negligible amount.
Returns an EFFICIENT-FRONTIER; query it with FRONTIER-PORTFOLIO and the accessors
FRONTIER-PORTFOLIOS, FRONTIER-RETURNS, FRONTIER-VARIANCES and FRONTIER-LAMBDAS."
  (let* ((a-given a)
         (mu (%lp-vector mu "CLA")) (n (length mu))
         (c (%plain-matrix cov "CLA"))
         (a (if a (%plain-matrix a "CLA")
                (make-array (list 1 n) :element-type 'double-float :initial-element 1d0)))
         (m (array-dimension a 0))
         (b (cond ((and (null b) a-given) (error "CLA: A is given, so B is needed"))
                  ((null b) (%lp-vector (list 1) "CLA"))
                  ((realp b) (%lp-vector (list b) "CLA"))
                  (t (%lp-vector b "CLA"))))
         (lb (%bound-vector (or lower 0) n "CLA"))
         (ub (%bound-vector (or upper 1) n "CLA"))
         (tol 1d-9))
    (unless (and (= n (array-dimension c 0)) (= n (array-dimension c 1)) (= n (array-dimension a 1)) (= m (length b)))
      (error "CLA: MU has ~d entries, so COV must be ~d x ~d, A m x ~d and B of length m" n n n n))
    (let ((cmax (max 1d0 (loop for i below (* n n) maximize (abs (row-major-aref c i))))))
      (dotimes (i n)
        (dotimes (j i)
          (when (> (abs (- (aref c i j) (aref c j i))) (* 1d-8 cmax))
            (error "CLA: the covariance matrix is not symmetric"))
          (let ((s (* 0.5d0 (+ (aref c i j) (aref c j i)))))
            (setf (aref c i j) s (aref c j i) s)))))
    (dotimes (i n)
      (when (> (aref lb i) (aref ub i)) (error "CLA: LOWER exceeds UPPER for variable ~d" i)))
    (unless (= (matrix-rank a) m) (error "CLA: the rows of A are linearly dependent"))
    ;; starting corner: the portfolio of largest return
    (let ((x0 (multiple-value-bind (x ret status)
                  (linear-program mu
                                  (append (loop for r below m
                                                collect (append (loop for j below n collect (aref a r j))
                                                                (list := (aref b r))))
                                          (box-constraints n :lower lb :upper ub))
                                  :optimize :maximize :signs (make-list n :initial-element :=))
                (declare (ignore ret))
                (unless (eq status :optimal) (error "CLA: the constraints are ~(~a~)" status))
                x))
          (state (make-array n :element-type 'fixnum :initial-element 0))
          (fixed (make-array n :initial-element nil)))
      (dotimes (i n)
        (cond ((<= (- (aref ub i) (aref lb i)) tol)
               (setf (aref fixed i) t (aref state i) -1 (aref x0 i) (aref lb i)))
              ((< (abs (- (aref x0 i) (aref ub i))) tol) (setf (aref state i) 1 (aref x0 i) (aref ub i)))
              ((< (abs (- (aref x0 i) (aref lb i))) tol) (setf (aref state i) -1 (aref x0 i) (aref lb i)))))
      ;; the free variables must form a basis of size m; at a degenerate corner some variables
      ;; sitting at a bound have to be freed, and only some choices satisfy the optimality conditions
      (let* ((free-now (count 0 state))
             (need (- m free-now)))
        (when (< need 0) (error "CLA: the starting portfolio has more free variables than constraints"))
        (let ((candidates (sort (loop for i below n unless (or (zerop (aref state i)) (aref fixed i)) collect i)
                                #'> :key (lambda (i) (aref mu i))))
              (trials 0))
          (labels ((attempt (cands k chosen)
                     (cond ((zerop k)
                            (when (> (incf trials) 20000) (error "CLA: cannot find a starting basis (degenerate start)"))
                            (let ((st (copy-seq state)))
                              (dolist (i chosen) (setf (aref st i) 0))
                              (when (%cla-start-valid-p c a b mu st lb ub x0)
                                (replace state st)
                                t)))
                           ((< (length cands) k) nil)
                           (t (or (attempt (cdr cands) (1- k) (cons (car cands) chosen))
                                  (attempt (cdr cands) k chosen))))))
            (unless (attempt candidates need nil)
              (error "CLA: no valid starting basis: the largest return is attained by several portfolios (for instance two assets with the same expected return at the margin), or the constraints leave a single portfolio; make the expected returns distinct, e.g. by adding a tiny different amount to each")))))
      ;; the critical lines
      (let ((corners (list (copy-seq x0))) (lams (list most-positive-double-float))
            (lam-cur nil) (last nil) (iter 0)
            (btol 1d-9)
            (dtol (* 1d-9 (max 1d0 (loop for i below n maximize (abs (aref mu i)))))))
        (loop
          (when (> (incf iter) (+ 1000 (* 100 n))) (error "CLA: too many iterations"))
          (multiple-value-bind (alpha beta) (%cla-system c a b mu state lb ub)
            (unless alpha (error "CLA: the KKT system is singular (dependent constraints or a degenerate corner)"))
            (let ((best nil) (best-lam 0d0) (best-kind nil))
              (flet ((consider (lam i kind)
                       (when (and (> lam 0d0)
                                  (or (null lam-cur) (<= lam (+ lam-cur (* 1d-9 (+ 1d0 (abs lam-cur))))))
                                  (not (eql i last))
                                  (or (null best) (> lam best-lam)))
                         (setf best i best-lam lam best-kind kind))))
                (dotimes (i n)
                  (unless (aref fixed i)
                    (if (zerop (aref state i))
                        (let ((bi (aref beta i)) (ai (aref alpha i)))
                          (cond ((< bi (- btol)) (consider (/ (- (aref ub i) ai) bi) i :to-upper))
                                ((> bi btol) (consider (/ (- (aref lb i) ai) bi) i :to-lower))))
                        (let ((g (%cla-p-times c a alpha n m i))
                              (d (- (%cla-p-times c a beta n m i) (aref mu i))))
                          (cond ((and (> (aref state i) 0) (< d (- dtol))) (consider (/ (- g) d) i :enter))
                                ((and (< (aref state i) 0) (> d dtol)) (consider (/ (- g) d) i :enter))))))))
              (let ((x (make-array n :element-type 'double-float)))
                (cond
                  ((null best)
                   ;; no more events with positive lambda: lambda = 0, the minimum-variance portfolio
                   (dotimes (i n) (setf (aref x i) (aref alpha i)))
                   (push x corners) (push 0d0 lams)
                   (return))
                  (t
                   (dotimes (i n) (setf (aref x i) (+ (aref alpha i) (* best-lam (aref beta i)))))
                   (ecase best-kind
                     (:to-upper (setf (aref x best) (aref ub best) (aref state best) 1))
                     (:to-lower (setf (aref x best) (aref lb best) (aref state best) -1))
                     (:enter (setf (aref state best) 0)))
                   (push x corners) (push best-lam lams)
                   (setf lam-cur best-lam last best)))))))
        (setf corners (nreverse corners) lams (nreverse lams))
        ;; an entering variable does not move the portfolio, so some corners repeat the one
        ;; before them (the portfolio stays put while lambda falls from one to the other);
        ;; keep the first, the lambda at which the portfolio is reached
        (let ((keep-c (list (first corners))) (keep-l (list (first lams))))
          (loop for x in (rest corners) for l in (rest lams)
                do (unless (loop for i below n always (< (abs (- (aref x i) (aref (first keep-c) i))) 1d-10))
                     (push x keep-c) (push l keep-l)))
          (setf corners (nreverse keep-c) lams (nreverse keep-l)))
        (let* ((k (length corners))
               (port (make-array (list k n) :element-type 'double-float))
               (rets (make-array k :element-type 'double-float))
               (vars (make-array k :element-type 'double-float)))
          (loop for x in corners for r from 0
                do (dotimes (i n) (setf (aref port r i) (aref x i)))
                   (setf (aref rets r) (loop for i below n sum (* (aref mu i) (aref x i)))
                         (aref vars r) (loop for i below n
                                             sum (* (aref x i) (loop for j below n sum (* (aref c i j) (aref x j)))))))
          (make-efficient-frontier :portfolios port :returns rets :variances vars
                                   :lambdas (coerce lams '(simple-array double-float (*)))
                                   :mu mu :covariance c))))))

(defun frontier-portfolio (frontier target-return)
  "The efficient portfolio of FRONTIER (from CLA) whose expected return is TARGET-RETURN: the
convex combination of the two neighbouring corner portfolios, which is exact because the
frontier is linear in the weights between corners.  Returns (values WEIGHTS RETURN VARIANCE).
The return must lie between that of the minimum-variance portfolio and the largest return."
  (let* ((rets (frontier-returns frontier)) (port (frontier-portfolios frontier))
         (k (length rets)) (n (array-dimension port 1))
         (hi (aref rets 0)) (lo (aref rets (1- k)))
         (w (make-array n :element-type 'double-float)))
    (when (or (> target-return (+ hi (* 1d-9 (max 1d0 (abs hi)))))
              (< target-return (- lo (* 1d-9 (max 1d0 (abs lo))))))
      (error "FRONTIER-PORTFOLIO: target return ~f is outside the frontier [~f, ~f]" target-return lo hi))
    (let ((r (max lo (min hi target-return))))
      (if (= k 1)
          (dotimes (i n) (setf (aref w i) (aref port 0 i)))
          (let ((seg (or (loop for s from 0 below (1- k) when (>= r (aref rets (1+ s))) return s) (- k 2))))
            (let* ((r0 (aref rets seg)) (r1 (aref rets (1+ seg)))
                   (tt (if (= r0 r1) 0d0 (/ (- r r1) (- r0 r1)))))
              (dotimes (i n) (setf (aref w i) (+ (* tt (aref port seg i)) (* (- 1d0 tt) (aref port (1+ seg) i)))))))))
    (let ((c (frontier-covariance frontier)) (mu (frontier-mu frontier)))
      (values w
              (loop for i below n sum (* (aref mu i) (aref w i)))
              (loop for i below n sum (* (aref w i) (loop for j below n sum (* (aref c i j) (aref w j)))))))))

(defun mean-covariance (data &key (scale 1))
  "The sample mean vector and covariance matrix (divisor n - 1) of DATA, an n x p matrix with
one observation per row, e.g. periodic returns; both are multiplied by SCALE (12 turns monthly
returns into annual ones).  Returns (values MEAN COVARIANCE), ready for CLA."
  (let* ((x (%plain-matrix data "MEAN-COVARIANCE")) (n (array-dimension x 0)) (p (array-dimension x 1))
         (mean (make-array p :element-type 'double-float))
         (cov (make-array (list p p) :element-type 'double-float)))
    (when (< n 2) (error "MEAN-COVARIANCE needs at least two observations"))
    (dotimes (j p) (setf (aref mean j) (/ (loop for i below n sum (aref x i j)) n)))
    (dotimes (j p)
      (dotimes (k (1+ j))
        (let ((s (/ (loop for i below n sum (* (- (aref x i j) (aref mean j)) (- (aref x i k) (aref mean k))))
                    (- n 1d0))))
          (setf (aref cov j k) (* scale s) (aref cov k j) (* scale s)))))
    (dotimes (j p) (setf (aref mean j) (* scale (aref mean j))))
    (values mean cov)))


;;; More vector rules: indexing operations, the outer product, log det from a
;;; Cholesky factor, the triangular solves and the Cholesky factorisation.

(defun %vp1 (x)
  "True if the one-argument operation on X should use vnodes."
  (or (vnode-p x)
      (and *vector-nodes* (arrayp x) (%simple-array-p x) (%has-node-p x))))

(defun %mat-from-flat (flat dims)
  (let ((m (make-array dims :element-type 'double-float)))
    (replace (%storage m) (the (simple-array double-float (*)) flat))
    m))

(defun %vindex (x dims idx)
  "The vnode of shape DIMS whose element k is element IDX[k] of the vnode X."
  (declare (type (simple-array fixnum (*)) idx))
  (let* ((n (length idx)) (xv (vnode-value x))
         (y (make-array n :element-type 'double-float)))
    (dotimes (k n) (setf (aref y k) (aref xv (aref idx k))))
    (let ((r (%new-vnode y dims)))
      (%on-tape (lambda ()
                  (let ((g (vnode-adjoint r)) (adj (vnode-adjoint x)))
                    (dotimes (k n) (incf (aref adj (aref idx k)) (aref g k))))))
      r)))

(defun %index-vector (n fn)
  (let ((idx (make-array n :element-type 'fixnum)))
    (dotimes (k n idx) (setf (aref idx k) (funcall fn k)))))

(defun %vtranspose (m)
  (let* ((x (%vnode-of m)) (dims (vnode-dims x)))
    (unless (= (length dims) 2) (error "$TRANSPOSE needs a matrix"))
    (destructuring-bind (r c) dims
      (declare (type %dim r c))
      (let* ((xv (vnode-value x)) (y (make-array (* r c) :element-type 'double-float))
             (out (%new-vnode y (list c r))))
        (declare (type %dvec xv y) (optimize (speed 3) (safety 0)))
        (dotimes (i r) (dotimes (j c) (setf (aref y (+ (* j r) i)) (aref xv (+ (* i c) j)))))
        (%on-tape
         (lambda ()
           (let ((g (vnode-adjoint out)) (adj (vnode-adjoint x)))
             (declare (type %dvec g adj) (optimize (speed 3) (safety 0)))
             (dotimes (i r) (dotimes (j c) (incf (aref adj (+ (* i c) j)) (aref g (+ (* j r) i))))))))
        out))))

(defun %vrow (m i)
  (let* ((x (%vnode-of m)) (c (second (vnode-dims x))))
    (%vindex x (list c) (%index-vector c (lambda (j) (+ (* i c) j))))))

(defun %vcol (m j)
  (let* ((x (%vnode-of m)) (r (first (vnode-dims x))) (c (second (vnode-dims x))))
    (%vindex x (list r) (%index-vector r (lambda (i) (+ (* i c) j))))))

(defun %vsubvector (v start end)
  (let* ((x (%vnode-of v)) (end (or end (length (vnode-value x)))))
    (%vindex x (list (- end start)) (%index-vector (- end start) (lambda (k) (+ start k))))))

(defun %vdiag (v)
  (let* ((x (%vnode-of v)) (n (length (vnode-value x)))
         (y (make-array (* n n) :element-type 'double-float :initial-element 0d0)))
    (dotimes (i n) (setf (aref y (+ (* i n) i)) (aref (vnode-value x) i)))
    (let ((r (%new-vnode y (list n n))))
      (%on-tape (lambda ()
                  (let ((g (vnode-adjoint r)) (adj (vnode-adjoint x)))
                    (dotimes (i n) (incf (aref adj i) (aref g (+ (* i n) i)))))))
      r)))

(defun %vtrace (m)
  (let* ((x (%vnode-of m)) (n (first (vnode-dims x))) (s 0d0))
    (declare (type double-float s))
    (dotimes (i n) (incf s (aref (vnode-value x) (+ (* i n) i))))
    (let ((out (%make-node s nil 0d0 nil 0d0)))
      (%on-tape (lambda ()
                  (let ((g (node-adjoint out)) (adj (vnode-adjoint x)))
                    (dotimes (i n) (incf (aref adj (+ (* i n) i)) g)))))
      out)))

(defun %vouter (a b)
  (multiple-value-bind (xa ca oa) (%operand a)
    (declare (ignore ca))
    (multiple-value-bind (xb cb ob) (%operand b)
      (declare (ignore cb))
      (let* ((n (length xa)) (m (length xb))
             (y (make-array (* n m) :element-type 'double-float)))
        (declare (type (simple-array double-float (*)) xa xb))
        (dotimes (i n) (dotimes (j m) (setf (aref y (+ (* i m) j)) (* (aref xa i) (aref xb j)))))
        (let ((r (%new-vnode y (list n m))))
          (%on-tape
           (lambda ()
             (let ((g (vnode-adjoint r)))
               (when (vnode-p oa)
                 (dotimes (i n)
                   (let ((s 0d0)) (dotimes (j m) (incf s (* (aref g (+ (* i m) j)) (aref xb j))))
                     (incf (aref (vnode-adjoint oa) i) s))))
               (when (vnode-p ob)
                 (dotimes (j m)
                   (let ((s 0d0)) (dotimes (i n) (incf s (* (aref g (+ (* i m) j)) (aref xa i))))
                     (incf (aref (vnode-adjoint ob) j) s)))))))
          r)))))

(defun %vlogdet (l)
  (let* ((x (%vnode-of l)) (n (first (vnode-dims x))) (s 0d0))
    (declare (type double-float s))
    (dotimes (i n) (incf s (log (aref (vnode-value x) (+ (* i n) i)))))
    (let ((out (%make-node (* 2d0 s) nil 0d0 nil 0d0)))
      (%on-tape (lambda ()
                  (let ((g (node-adjoint out)) (adj (vnode-adjoint x)))
                    (dotimes (i n)
                      (incf (aref adj (+ (* i n) i)) (/ (* 2d0 g) (aref (vnode-value x) (+ (* i n) i))))))))
      out)))

(defun %vsolve-lower (l b transposed)
  "L x = B (or L' x = B when TRANSPOSED) with L lower triangular, as vnodes."
  (multiple-value-bind (xl cl ol dl) (%operand l)
    (declare (ignore cl))
    (multiple-value-bind (xb cb ob) (%operand (if (listp b) (coerce b 'simple-vector) b))
      (declare (ignore cb))
      (let* ((n (first dl)) (vl (%mat-from-flat xl dl))
             (x (if transposed (%solve-lower-t-plain vl xb) (%solve-lower-plain vl xb)))
             (r (%new-vnode (%storage x) (list n))))
        (%on-tape
         (lambda ()
           (let* ((g (vnode-adjoint r)) (xv (vnode-value r))
                  (gb (if transposed (%solve-lower-plain vl g) (%solve-lower-t-plain vl g))))
             (when (vnode-p ob)
               (dotimes (i n) (incf (aref (vnode-adjoint ob) i) (aref gb i))))
             (when (vnode-p ol)
               (let ((adj (vnode-adjoint ol)))
                 (dotimes (i n)
                   (dotimes (j (1+ i))
                     (decf (aref adj (+ (* i n) j))
                           (if transposed (* (aref gb j) (aref xv i)) (* (aref gb i) (aref xv j)))))))))))
        r))))

(defun %vcholesky (m)
  (multiple-value-bind (xm cm om dm) (%operand m)
    (declare (ignore cm))
    (let* ((n (first dm)) (l (%cholesky-plain (%mat-from-flat xm dm)))
           (y (make-array (* n n) :element-type 'double-float :initial-element 0d0)))
      (dotimes (i n) (dotimes (j (1+ i)) (setf (aref y (+ (* i n) j)) (aref l i j))))
      (let ((r (%new-vnode y (list n n))))
        (%on-tape
         (lambda ()
           (let ((lbar (make-array (list n n) :element-type 'double-float :initial-element 0d0))
                 (g (vnode-adjoint r)))
             (dotimes (i n) (dotimes (j (1+ i)) (setf (aref lbar i j) (aref g (+ (* i n) j)))))
             (let ((s (%cholesky-adjoint l lbar)) (adj (vnode-adjoint om)))
               (dotimes (i n)
                 (incf (aref adj (+ (* i n) i)) (aref s i i))
                 (dotimes (j i)
                   (incf (aref adj (+ (* i n) j)) (+ (aref s i j) (aref s j i)))))))))
        r))))

;;; $CONCAT, $SOLVE and $MAP.  $CONCAT and $SOLVE have vector rules; $MAP, whose
;;; function is arbitrary code, runs it on ordinary nodes (the vnode argument is
;;; first turned into an array of them, its adjoint passed back on the tape) and
;;; gathers the results into a vnode, except for the built-in elementwise
;;; functions, which are applied to the vnode directly.

(defun %lu-factor (a n)
  "LU factorisation with partial pivoting of the N by N row-major matrix A (a
copy is factored).  Returns (values LU PERM); row I of P A is row PERM[I] of A."
  (declare (type (simple-array double-float (*)) a) (type fixnum n))
  (let ((lu (copy-seq a)) (perm (make-array n :element-type 'fixnum)))
    (declare (type (simple-array double-float (*)) lu) (type (simple-array fixnum (*)) perm))
    (dotimes (i n) (setf (aref perm i) i))
    (dotimes (k n)
      (let ((p k) (big (abs (aref lu (+ (* k n) k)))))
        (declare (type fixnum p) (type double-float big))
        (loop for i of-type fixnum from (1+ k) below n
              do (let ((v (abs (aref lu (+ (* i n) k))))) (when (> v big) (setf big v p i))))
        (when (zerop big) (error "$SOLVE: the matrix is singular"))
        (unless (= p k)
          (dotimes (j n) (rotatef (aref lu (+ (* k n) j)) (aref lu (+ (* p n) j))))
          (rotatef (aref perm k) (aref perm p)))
        (let ((pivot (aref lu (+ (* k n) k))))
          (declare (type double-float pivot))
          (loop for i of-type fixnum from (1+ k) below n
                do (let ((f (/ (aref lu (+ (* i n) k)) pivot)))
                     (declare (type double-float f))
                     (setf (aref lu (+ (* i n) k)) f)
                     (unless (zerop f)
                       (loop for j of-type fixnum from (1+ k) below n
                             do (decf (aref lu (+ (* i n) j)) (* f (aref lu (+ (* k n) j)))))))))))
    (values lu perm)))

(defun %lu-solve (lu perm n b m transpose)
  "Solve A X = B (or A' X = B if TRANSPOSE) from the factors of %LU-FACTOR; B is N by M."
  (declare (type (simple-array double-float (*)) lu b) (type (simple-array fixnum (*)) perm)
           (type fixnum n m))
  (let ((x (make-array (* n m) :element-type 'double-float)))
    (declare (type (simple-array double-float (*)) x))
    (dotimes (c m)
      (if (not transpose)
          (progn
            ;; L y = P b
            (dotimes (i n)
              (let ((sum (aref b (+ (* (aref perm i) m) c))))
                (declare (type double-float sum))
                (dotimes (k i) (decf sum (* (aref lu (+ (* i n) k)) (aref x (+ (* k m) c)))))
                (setf (aref x (+ (* i m) c)) sum)))
            ;; U x = y
            (loop for i of-type fixnum from (1- n) downto 0
                  do (let ((sum (aref x (+ (* i m) c))))
                       (declare (type double-float sum))
                       (loop for k of-type fixnum from (1+ i) below n
                             do (decf sum (* (aref lu (+ (* i n) k)) (aref x (+ (* k m) c)))))
                       (setf (aref x (+ (* i m) c)) (/ sum (aref lu (+ (* i n) i)))))))
          (let ((w (make-array n :element-type 'double-float)))
            (declare (type (simple-array double-float (*)) w))
            ;; U' w = b
            (dotimes (i n)
              (let ((sum (aref b (+ (* i m) c))))
                (declare (type double-float sum))
                (dotimes (k i) (decf sum (* (aref lu (+ (* k n) i)) (aref w k))))
                (setf (aref w i) (/ sum (aref lu (+ (* i n) i))))))
            ;; L' v = w
            (loop for i of-type fixnum from (1- n) downto 0
                  do (let ((sum (aref w i)))
                       (declare (type double-float sum))
                       (loop for k of-type fixnum from (1+ i) below n
                             do (decf sum (* (aref lu (+ (* k n) i)) (aref w k))))
                       (setf (aref w i) sum)))
            ;; x = P' v
            (dotimes (i n) (setf (aref x (+ (* (aref perm i) m) c)) (aref w i))))))
    x))

(defun %vsolve (a b)
  (multiple-value-bind (xa ca oa da) (%operand a)
    (declare (ignore ca))
    (multiple-value-bind (xb cb ob db) (%operand b)
      (declare (ignore cb))
      (unless (and xa xb (= (length da) 2) (= (first da) (second da))
                   (member (length db) '(1 2)) (= (first db) (first da)))
        (error "$SOLVE needs a square matrix and a vector or matrix with as many rows"))
      (let* ((n (first da)) (m (if (= (length db) 2) (second db) 1)))
        (declare (type fixnum n m))
        (multiple-value-bind (lu perm) (%lu-factor xa n)
          (let* ((x (%lu-solve lu perm n xb m nil))
                 (out (%new-vnode x (copy-list db))))
            (%on-tape
             (lambda ()
               (let* ((gx (vnode-adjoint out))
                      (gb (%lu-solve lu perm n gx m t)))
                 (declare (type (simple-array double-float (*)) gx gb x))
                 (when (vnode-p ob)
                   (let ((adj (vnode-adjoint ob)))
                     (dotimes (i (* n m)) (incf (aref adj i) (aref gb i)))))
                 (when (vnode-p oa)
                   (let ((adj (vnode-adjoint oa)))
                     (dotimes (i n)
                       (dotimes (j n)
                         (let ((sum 0d0))
                           (declare (type double-float sum))
                           (dotimes (c m) (incf sum (* (aref gb (+ (* i m) c)) (aref x (+ (* j m) c)))))
                           (decf (aref adj (+ (* i n) j)) sum)))))))))
            out))))))

(defun %concat-item-p (x)
  (or (node-p x) (vnode-p x)
      (and (arrayp x) (= (array-rank x) 1) (%simple-array-p x) (%has-node-p x))))

(defun %vconcat (items)
  (let* ((parts (mapcar (lambda (x)
                          (cond ((or (numberp x) (node-p x)) (list :scalar x))
                                ((listp x) (list :array (coerce x 'simple-vector)))
                                (t (list :array x))))
                        items))
         (segments '()) (total 0))
    (dolist (p parts)
      (if (eq (first p) :scalar)
          (progn (push (list total 1 nil (second p)) segments) (incf total))
          (multiple-value-bind (data c owner dims) (%operand (second p))
            (declare (ignore c))
            (unless (and data (= (length dims) 1)) (error "$CONCAT: expected vectors, got ~s" (second p)))
            (push (list total (first dims) owner data) segments)
            (incf total (first dims)))))
    (setf segments (nreverse segments))
    (let ((y (make-array total :element-type 'double-float)))
      (dolist (sg segments)
        (destructuring-bind (start len owner data) sg
          (declare (ignore owner))
          (if (typep data '(simple-array double-float (*)))
              (dotimes (i len) (setf (aref y (+ start i)) (aref data i)))
              (setf (aref y start) (%dv data)))))
      (let ((out (%new-vnode y (list total))))
        (%on-tape
         (lambda ()
           (let ((g (vnode-adjoint out)))
             (dolist (sg segments)
               (destructuring-bind (start len owner data) sg
                 (cond ((vnode-p owner)
                        (let ((adj (vnode-adjoint owner)))
                          (dotimes (i len) (incf (aref adj i) (aref g (+ start i))))))
                       ((and (null owner) (node-p data)) (%add-adjoint data (aref g start)))))))))
        out))))

(let ((concat (fdefinition '$concat)) (solve (fdefinition '$solve)) (map-fn (fdefinition '$map)))
  (setf (fdefinition '$concat)
        (lambda (&rest items)
          (cond ((and (or (some #'vnode-p items)
                          (and *vector-nodes* (some #'%concat-item-p items)))
                      (every (lambda (x) (or (numberp x) (node-p x) (listp x)
                                             (and (vnode-p x) (= (length (vnode-dims x)) 1))
                                             (and (arrayp x) (= (array-rank x) 1))))
                             items))
                 (%vconcat items))
                (t (apply concat (mapcar (lambda (x) (if (vnode-p x) (%scalarize x) x)) items))))))
  (setf (fdefinition '$solve)
        (lambda (a b)
          (if (and (%vector-path-p a b)
                   (or (vnode-p a) (and (arrayp a) (= (array-rank a) 2)))
                   (or (vnode-p b) (and (arrayp b) (<= 1 (array-rank b) 2))))
              (%vsolve a b)
              (funcall solve (if (vnode-p a) (%scalarize a) a) (if (vnode-p b) (%scalarize b) b)))))
  (setf (fdefinition '$map)
        (lambda (f x)
          (cond ((vnode-p x)
                 (if (member f (mapcar #'fdefinition '($exp $log $sqrt $sin $cos $tan $tanh $abs $log1p
                                                       $sigmoid $log-gamma)))
                     (funcall f x)
                     (%gather (funcall map-fn f (%scalarize x)))))
                (t (funcall map-fn f x))))))

;;; ------------------------------------------------------------------
;;; Reverse-mode gradients

(defun %backward (out)
  "Propagate adjoints from the node OUT back along *TAPE*."
  (setf (node-adjoint out) 1d0)
  (dolist (n *tape*)
    (if (functionp n)
        (funcall n)
        (let ((g (node-adjoint n)))
          (unless (zerop g)
            (let ((a (node-a n))) (when a (incf (node-adjoint a) (* g (node-da n)))))
            (let ((b (node-b n))) (when b (incf (node-adjoint b) (* g (node-db n))))))))))

(defun vad-gradient (f q)
  "Like AD-GRADIENT, but array operations on nodes make vector nodes (see
VNODE), so the work per operation is one loop over unboxed numbers.  F must use
$AREF and $LENGTH, not AREF and LENGTH, on anything that may be a vector node;
HMC passes the value of a vector-valued site as one."
  (let ((*vector-nodes* t)) (ad-gradient f q)))

(defun ad-gradient (f q)
  "Gradient of F at the vector Q by reverse-mode automatic differentiation: F is
called once, with a vector of nodes standing for Q, and must compute its result
with $ operations (or with plain CL operations on constants only); the result
is a node.  Returns the gradient as a vector, or NIL if F returns NIL."
  (let* ((*tape* '())
         (vars (map 'simple-vector (lambda (x) (%make-node (float x 1d0) nil 0d0 nil 0d0)) q))
         (out (funcall f vars)))
    (cond ((null out) nil)
          ((node-p out) (%backward out) (map 'simple-vector #'node-adjoint vars))
          (t (make-array (length q) :initial-element 0d0)))))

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
                   :entries (loop for (v . w) in alist
                                  unless (zerop w) collect (cons v (/ w total))))))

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
  (loop repeat (trials d) count (< (random 1d0) (p d))))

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
  (loop for k from 0 to (trials d)
        for q = (density d k)
        when (> q 0) collect (cons k q)))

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

;;; ------------------------------------------------------------------
;;; Multivariate distributions.  Values are vectors (arrays of numbers); lists
;;; are accepted wherever a vector is expected.  Their LOG-PDF methods are written
;;; with the $ operations.  A vector-valued site works with every algorithm.
;;; Enumerated outcomes that are vectors are not merged by value (EQUAL does not
;;; compare arrays); use (COLLECT d :TEST 'EQUALP) to merge them.

;; Multivariate normal, from the mean vector and the Cholesky factor L of the
;; covariance (covariance = L L').
(defclass mvn-dist (distribution)
  ((mean :initarg :mean :reader mvn-mean)
   (chol :initarg :chol :reader mvn-chol)))

(defun mvn-from-cholesky (mean chol)
  "Multivariate normal with mean vector MEAN and covariance L L', given the
lower-triangular factor CHOL."
  (let ((mean (%to-vector mean)))
    (unless (and (or (arrayp chol) (vnode-p chol))
                 (equal (if (vnode-p chol) (vnode-dims chol) (array-dimensions chol))
                        (list (length mean) (length mean))))
      (error "MVN: the Cholesky factor must be ~d by ~d" (length mean) (length mean)))
    (make-instance 'mvn-dist :mean mean :chol chol)))

(defun mvn (mean covariance)
  "Multivariate normal with mean vector MEAN (a vector or list) and a symmetric
positive-definite COVARIANCE matrix."
  (mvn-from-cholesky mean ($cholesky covariance)))

(defmethod draw ((d mvn-dist))
  (let* ((k (length (mvn-mean d)))
         (z (make-array k)))
    (dotimes (i k) (setf (aref z i) (standard-normal)))
    ($+ (mvn-mean d) ($matvec (mvn-chol d) (%tighten z)))))

(defmethod log-pdf ((d mvn-dist) x)
  (let ((x (cond ((vnode-p x) x)
                 ((or (consp x) (and (vectorp x) (not (stringp x)))) (%to-vector x))))
        (k (length (mvn-mean d))))
    (when (and x (= (%size x) k) (or (vnode-p x) (every #'%scalar-p x)))
      (let* ((y ($solve-lower (mvn-chol d) ($- x (mvn-mean d)))))
        ($- ($* -0.5d0 ($dot y y))
            ($* 0.5d0 ($log-det-chol (mvn-chol d)))
            (* 0.5d0 k (log (* 2d0 pi))))))))

(defmethod propose ((d mvn-dist) old scale)
  ;; Random walk shaped by the covariance: old + scale * 2.38/sqrt(k) * L z.
  ;; The kernel is symmetric.  (:LMH adapts SCALE toward its one-dimensional
  ;; target acceptance rate, which is higher than the optimum for large k.)
  (let* ((k (length (mvn-mean d)))
         (z (make-array k)))
    (dotimes (i k) (setf (aref z i) (standard-normal)))
    (values ($+ (%to-vector old)
                ($* (* scale (/ 2.38d0 (sqrt (dbl k)))) ($matvec (mvn-chol d) (%tighten z))))
            t)))

;; N independent draws from one distribution: the value is a vector.
(defclass iid-dist (distribution)
  ((base :initarg :base :reader iid-base)
   (n :initarg :n :reader iid-n)))

(defun iid (dist n)
  "The vector of N independent draws from DIST."
  (unless (typep dist 'distribution) (error "IID needs a distribution, got ~s" dist))
  (unless (and (integerp n) (> n 0)) (error "IID needs a positive integer count, got ~s" n))
  (make-instance 'iid-dist :base dist :n n))

(defmacro noncentered (mu sigma &optional n)
  "Non-centred normal: MU + SIGMA * Z with Z a standard-normal sample (a vector
of N of them when N is given).  Same distribution as (sample (normal MU SIGMA))
but the sampler works on Z, whose scale does not depend on SIGMA; this removes
the funnel in hierarchical models.  A macro, like SAMPLE, so each use is its
own site; call it inside a query."
  `($+ ,mu ($* ,sigma (sample ,(if n `(iid (normal 0 1) ,n) '(normal 0 1))))))

(defmethod draw ((d iid-dist))
  (let ((v (make-array (iid-n d))))
    (dotimes (i (iid-n d)) (setf (aref v i) (draw (iid-base d))))
    (%tighten v)))

(defmethod log-pdf ((d iid-dist) x)
  (when (vnode-p x)
    (let ((base (iid-base d)) (n (iid-n d)))
      (if (typep base 'normal-dist)
          (return-from log-pdf
            (when (= (%size x) n)
              (let ((z ($/ ($- x (mu base)) (sigma base))))
                ($- ($* -0.5d0 ($dot z z))
                    (* n (+ (log (sigma base)) (* 0.5d0 (log (* 2d0 pi)))))))))
          (setf x (%scalarize x)))))
  (when (and (or (consp x) (and (vectorp x) (not (stringp x))))
             (= (length x) (iid-n d)))
    (let ((total 0))
      (map nil (lambda (xi)
                 (let ((lp (log-pdf (iid-base d) xi)))
                   (unless lp (return-from log-pdf nil))
                   (setf total ($+ total lp))))
           x)
      total)))

(defmethod propose ((d iid-dist) old scale)
  ;; Move one uniformly chosen coordinate with the base distribution's kernel.
  (let* ((old (if (listp old) (coerce old 'simple-vector) old))
         (i (random (iid-n d))))
    (multiple-value-bind (v ok) (propose (iid-base d) (aref old i) scale)
      (if ok
          (let ((new (make-array (iid-n d))))
            (dotimes (j (iid-n d)) (setf (aref new j) (aref old j)))
            (setf (aref new i) v)
            (values (%tighten new) t))
          (values nil nil)))))

(defmethod support ((d iid-dist))
  (let ((s (support (iid-base d))))
    (labels ((rec (k)
               (if (zerop k)
                   (list (cons '() 1))
                   (let ((rest (rec (1- k))))
                     (loop for (v . p) in s
                           nconc (loop for (vs . ps) in rest
                                       collect (cons (cons v vs) (* p ps))))))))
      (mapcar (lambda (e) (cons (%tighten (coerce (car e) 'simple-vector)) (cdr e)))
              (rec (iid-n d))))))

;; Multinomial: the counts in N trials over categories with the given
;; probabilities.  A value is a vector of non-negative integers that sum to N.
(defclass multinomial-dist (distribution)
  ((n :initarg :n :reader multinomial-n)
   (probs :initarg :probs :reader multinomial-probs)))

(defun multinomial (n probs)
  "Counts in N trials over categories with probabilities PROBS (a list or vector of
non-negative weights, normalised)."
  (unless (and (integerp n) (>= n 0)) (error "MULTINOMIAL needs a non-negative integer n, got ~s" n))
  (let* ((p (%to-vector probs))
         (total ($sum p)))
    (when (and (realp total) (<= total 0)) (error "MULTINOMIAL needs a positive total weight"))
    (when (some (lambda (w) (and (realp w) (< w 0))) p) (error "MULTINOMIAL needs non-negative weights"))
    (make-instance 'multinomial-dist :n n :probs ($/ p total))))

(defmethod draw ((d multinomial-dist))
  (let* ((p (multinomial-probs d)) (k (length p))
         (remaining (multinomial-n d)) (mass 1d0)
         (out (make-array k)))
    (dotimes (i k)
      (if (= i (1- k))
          (setf (aref out i) remaining)
          (let* ((q (if (<= mass 0d0) 0d0 (min 1d0 (max 0d0 (/ (aref p i) mass)))))
                 (c (draw (binomial remaining q))))
            (setf (aref out i) c)
            (decf remaining c)
            (decf mass (aref p i)))))
    out))

(defmethod log-pdf ((d multinomial-dist) x)
  (let ((x (and (or (consp x) (and (vectorp x) (not (stringp x)))) (coerce x 'simple-vector)))
        (p (multinomial-probs d)))
    (when (and x (= (length x) (length p))
               (every (lambda (c) (and (integerp c) (>= c 0))) x)
               (= (reduce #'+ x) (multinomial-n d)))
      (let ((acc (log-gamma (+ (multinomial-n d) 1))))
        (dotimes (i (length x))
          (let ((c (aref x i)))
            (setf acc ($- acc (log-gamma (+ c 1))))
            (when (> c 0)
              (when (and (realp (aref p i)) (<= (aref p i) 0)) (return-from log-pdf nil))
              (setf acc ($+ acc ($* c ($log (aref p i))))))))
        acc))))

(defmethod support ((d multinomial-dist))
  (let ((k (length (multinomial-probs d))) (out '()))
    (labels ((rec (i remaining acc)
               (if (= i (1- k))
                   (let* ((v (coerce (reverse (cons remaining acc)) 'simple-vector))
                          (lp (log-pdf d v)))
                     (when lp (push (cons v (exp lp)) out)))
                   (loop for c from 0 to remaining
                         do (rec (1+ i) (- remaining c) (cons c acc))))))
      (rec 0 (multinomial-n d) '()))
    (nreverse out)))

;;; ------------------------------------------------------------------
;;; Independent components, and matrix-valued distributions
;;; INDEPENDENT is the vector of independent components with their own
;;; distributions.  Every univariate constructor (NORMAL, GAMMA, ...) returns
;;; one when a parameter is a vector, the other parameters being repeated: the
;;; vectorised form of a model, (OBSERVE (NORMAL MEANS SIGMA) YS), is then the
;;; whole of a regression.  LKJ-CHOLESKY, WISHART and INVERSE-WISHART have matrix
;;; values.

(defun %vector-arg-p (x) (and (vectorp x) (not (stringp x))))

(defclass independent-dist (distribution)
  ((dists :initarg :dists :reader independent-dists)))

(defun independent (dists)
  "The vector whose component i is distributed as the i-th of DISTS (a list or
vector of distributions), independently of the others."
  (let ((v (coerce dists 'simple-vector)))
    (unless (and (plusp (length v)) (every (lambda (d) (typep d 'distribution)) v))
      (error "INDEPENDENT needs a non-empty sequence of distributions, got ~s" dists))
    (make-instance 'independent-dist :dists v)))

(defun %broadcast-constructor (constructor args)
  "INDEPENDENT of CONSTRUCTOR applied to the elements of the vector arguments."
  (let ((n nil))
    (dolist (a args)
      (when (%vector-arg-p a)
        (if (and n (/= n (length a)))
            (error "Parameter vectors of different lengths: ~d and ~d" n (length a))
            (setf n (length a)))))
    (independent (loop for i below n
                       collect (apply constructor
                                      (mapcar (lambda (a) (if (%vector-arg-p a) (aref a i) a))
                                              args))))))

;; The vector of independent normals that (NORMAL MU SIGMA) makes when MU or
;; SIGMA is a vector (or a vector node).  It is an INDEPENDENT-DIST whose
;; component distributions are made only when something asks for them; its
;; LOG-PDF and DRAW work on the parameter vectors directly, so a likelihood with
;; thousands of observations is one loop, and with vector nodes one fused rule.
(defclass normal-vec-dist (independent-dist)
  ((mu :initarg :mu :reader nv-mu)
   (sigma :initarg :sigma :reader nv-sigma)
   (components :initform nil)))

(defun %make-normal-vec (mu sigma)
  (let ((n nil))
    (dolist (a (list mu sigma))
      (when (or (vnode-p a) (%vector-arg-p a))
        (let ((k (%size a)))
          (when (and n (/= n k)) (error "Parameter vectors of different lengths: ~d and ~d" n k))
          (setf n k))))
    (flet ((param (a) (cond ((vnode-p a) a)
                            ((%vector-arg-p a) (if (%has-node-p a) a (%to-vector a)))
                            (t (dbl a)))))
      (make-instance 'normal-vec-dist :mu (param mu) :sigma (param sigma)))))

(defmethod independent-dists ((d normal-vec-dist))
  (or (slot-value d 'components)
      (setf (slot-value d 'components)
            (let* ((mu (nv-mu d)) (sg (nv-sigma d))
                   (mu (if (vnode-p mu) (%scalarize mu) mu))
                   (sg (if (vnode-p sg) (%scalarize sg) sg))
                   (n (if (arrayp mu) (length mu) (length sg)))
                   (out (make-array n)))
              (dotimes (i n out)
                (setf (svref out i)
                      (make-instance 'normal-dist :mu (if (arrayp mu) (aref mu i) mu)
                                                  :sigma (if (arrayp sg) (aref sg i) sg))))))))

(defun %values-of (x)
  "The values of X (a vnode, array, list, number or node) as a vector of
double-floats or a double-float."
  (cond ((vnode-p x) (copy-seq (vnode-value x)))
        ((listp x) (%real-array (coerce x 'simple-vector)))
        ((arrayp x) (%real-array x))
        (t (%dv x))))

(defmethod draw ((d normal-vec-dist))
  (let* ((mu (%values-of (nv-mu d))) (sg (%values-of (nv-sigma d)))
         (n (if (arrayp mu) (length mu) (length sg)))
         (out (make-array n :element-type 'double-float)))
    (dotimes (i n out)
      (setf (aref out i) (+ (if (arrayp mu) (aref mu i) mu)
                            (* (if (arrayp sg) (aref sg i) sg) (standard-normal)))))))

(defun %normal-vec-plain (n x mu sigma)
  "Log-density of the double-float vector X (length N) under independent
normals with parameters MU and SIGMA, each a double-float vector or a number."
  (declare (type fixnum n) (type (simple-array double-float (*)) x) (optimize speed (safety 0))
           #+sbcl (sb-ext:muffle-conditions sb-ext:compiler-note))   ; the boxed result is inherent
  (let ((mu-v (and (arrayp mu) mu)) (sg-v (and (arrayp sigma) sigma))
        (mu-c (if (arrayp mu) 0d0 mu)) (sg-c (if (arrayp sigma) 0d0 sigma))
        (s 0d0) (ls 0d0))
    (declare (type double-float mu-c sg-c s ls))
    (dotimes (i n)
      (let* ((sg (if sg-v (aref (the (simple-array double-float (*)) sg-v) i) sg-c))
             (m (if mu-v (aref (the (simple-array double-float (*)) mu-v) i) mu-c))
             (z (/ (- (aref x i) m) sg)))
        (incf s (* z z))
        ;; SIGMA > 0: say so, or SBCL allows a complex logarithm and uses generic arithmetic
        (incf ls (log (the (double-float 0d0) sg)))))
    (- (* -0.5d0 s) ls (* 0.5d0 n (log (* 2d0 pi))))))

(defmethod log-pdf ((d normal-vec-dist) x)
  (let ((x (if (listp x) (%to-vector x) x)))
    (when (or (vnode-p x) (and (vectorp x) (not (stringp x))))
      (let* ((n (%size x)) (mu (nv-mu d)) (sigma (nv-sigma d)))
        (when (and (arrayp mu) (/= (%size mu) n)) (return-from log-pdf nil))
        (when (and (arrayp sigma) (/= (%size sigma) n)) (return-from log-pdf nil))
        (if (and (typep x '(simple-array double-float (*)))
                 (typep mu '(or double-float (simple-array double-float (*))))
                 (typep sigma '(or double-float (simple-array double-float (*)))))
            (%normal-vec-plain n x mu sigma)
            (let ((z ($/ ($- x mu) sigma)))
              ($- ($* -0.5d0 ($dot z z))
                  (if (or (vnode-p sigma) (arrayp sigma)) ($sum ($log sigma)) ($* n ($log sigma)))
                  (* 0.5d0 n (log (* 2d0 pi))))))))))

;; ------------------------------------------------------------------
;; Vectorised families.  BETA, FLIP, BINOMIAL, POISSON and STUDENT-T, like
;; NORMAL, accept a vector, or a vector node, for a parameter and then make one
;; VEC-DIST: the vector of independent components, whose components are made only
;; if something asks for them.  LOG-PDF works on the parameter vectors with
;; vector operations (so with vnodes it is a few fused rules, not one node per
;; component), which makes a hierarchical model with a parameter per subject, or
;; a regression likelihood with thousands of rows, cheap to differentiate.

(defclass vec-dist (independent-dist)
  ((params :initarg :params :reader vd-params)
   (n :initarg :n :reader vd-n)
   (ctor :initarg :ctor :reader vd-ctor)
   (raw :initarg :raw :reader vd-raw)
   (components :initform nil)))

(defclass beta-vec-dist (vec-dist) ())
(defclass binomial-vec-dist (vec-dist) ())
(defclass flip-vec-dist (vec-dist) ())
(defclass poisson-vec-dist (vec-dist) ())
(defclass student-t-vec-dist (vec-dist) ())

(defun %vec-arg-p (a) (or (vnode-p a) (%vector-arg-p a)))

(defun %make-vec-dist (class ctor &rest args)
  (let ((n nil))
    (dolist (a args)
      (when (%vec-arg-p a)
        (let ((k (%size a)))
          (when (and n (/= n k)) (error "Parameter vectors of different lengths: ~d and ~d" n k))
          (setf n k))))
    (make-instance class :ctor ctor :n n :raw args
                         :params (mapcar (lambda (a)
                                           (cond ((vnode-p a) a)
                                                 ((%vector-arg-p a) (if (%has-node-p a) a (%to-vector a)))
                                                 (t a)))
                                         args))))

(defmethod independent-dists ((d vec-dist))
  (or (slot-value d 'components)
      (setf (slot-value d 'components)
            (let* ((ps (mapcar (lambda (a) (if (vnode-p a) (%scalarize a) a)) (vd-params d)))
                   (out (make-array (vd-n d))))
              (dotimes (i (vd-n d) out)
                (setf (svref out i)
                      (apply (vd-ctor d) (mapcar (lambda (a) (if (arrayp a) (aref a i) a)) ps))))))))

(defun %vec-values (x)
  "X (a vnode, array or list) as a double-float vector of its values; booleans as 0 and 1."
  (cond ((vnode-p x) (vnode-value x))
        ((listp x) (%vec-values (coerce x 'simple-vector)))
        (t (let ((out (make-array (length x) :element-type 'double-float)))
             (dotimes (i (length x) out)
               (let ((e (aref x i)))
                 (setf (aref out i) (cond ((eq e t) 1d0) ((null e) 0d0) (t (float (%val e) 1d0))))))))))

(defun %vec-term (p n)
  "N times P if P is a scalar, else the sum of P (a vector or vector node)."
  (if (%vec-arg-p p) ($sum p) ($* n p)))

(let ((beta-1 (fdefinition 'beta)) (flip-1 (fdefinition 'flip)) (binomial-1 (fdefinition 'binomial))
      (poisson-1 (fdefinition 'poisson)) (student-t-1 (fdefinition 'student-t)))
  (setf (fdefinition 'beta)
        (lambda (a b) (if (or (%vec-arg-p a) (%vec-arg-p b))
                          (%make-vec-dist 'beta-vec-dist beta-1 a b)
                          (funcall beta-1 a b))))
  (setf (fdefinition 'flip)
        (lambda (p) (if (%vec-arg-p p) (%make-vec-dist 'flip-vec-dist flip-1 p) (funcall flip-1 p))))
  (setf (fdefinition 'binomial)
        (lambda (n p) (if (or (%vec-arg-p n) (%vec-arg-p p))
                          (%make-vec-dist 'binomial-vec-dist binomial-1 n p)
                          (funcall binomial-1 n p))))
  (setf (fdefinition 'poisson)
        (lambda (lam) (if (%vec-arg-p lam) (%make-vec-dist 'poisson-vec-dist poisson-1 lam) (funcall poisson-1 lam))))
  (setf (fdefinition 'student-t)
        (lambda (nu mu sigma) (if (or (%vec-arg-p nu) (%vec-arg-p mu) (%vec-arg-p sigma))
                                  (%make-vec-dist 'student-t-vec-dist student-t-1 nu mu sigma)
                                  (funcall student-t-1 nu mu sigma)))))

(defun %vec-observed (d x)
  "X as a vector of the right length for the vec-dist D, or NIL."
  (let ((x (if (listp x) (coerce x 'simple-vector) x)))
    (and (or (vnode-p x) (%vector-arg-p x)) (= (%size x) (vd-n d)) x)))

(defmethod log-pdf ((d beta-vec-dist) x)
  (let ((x (%vec-observed d x)))
    (when (and x (every (lambda (v) (< 0d0 v 1d0)) (%vec-values x)))
      (destructuring-bind (a b) (vd-params d)
        (let ((n (vd-n d)))
          ($+ ($sum ($+ ($* ($- a 1d0) ($log x)) ($* ($- b 1d0) ($log ($- 1d0 x)))))
              ($- ($%vec-sum-lgamma ($+ a b) n) ($%vec-sum-lgamma a n) ($%vec-sum-lgamma b n))))))))

(defun $%vec-sum-lgamma (a n)
  (if (%vec-arg-p a) ($sum ($log-gamma a)) ($* n ($log-gamma a))))

(defvar *binomial-const-cache* nil
  "(trials-key z-key . const) of the last binomial vector likelihood: the data
are the same on every gradient evaluation, so the constant is worked out once.")

(defun %binomial-const (ns ns-raw nv z n key)
  "The sum over the data of log C(n_i, z_i), or NIL if some z_i is not a count in 0..n_i."
  (let ((c *binomial-const-cache*))
    (if (and c (eq (first c) ns-raw) (eq (second c) key))
        (cddr c)
        (let ((const 0d0))
          (dotimes (i n)
            (let ((ni (if nv (aref nv i) (float ns 1d0))) (zi (aref z i)))
              (unless (and (= zi (ffloor zi)) (<= 0d0 zi ni)) (return-from %binomial-const nil))
              (incf const (log-choose (round ni) (round zi)))))
          (setf *binomial-const-cache* (list* ns-raw key const))
          const))))

(defmethod log-pdf ((d binomial-vec-dist) x)
  (let ((x (%vec-observed d x)))
    (when x
      (destructuring-bind (ns p) (vd-params d)
        (let* ((n (vd-n d)) (z (%vec-values x)) (ns-raw (first (vd-raw d)))
               (nv (if (%vec-arg-p ns) (%vec-values ns) nil))
               (const (%binomial-const ns ns-raw nv z n x)))
          (unless const (return-from log-pdf nil))
          (when (%vec-impossible-p z (if (%vec-arg-p p) (%vec-values p) (float (%val p) 1d0)) (or nv (float ns 1d0))) (return-from log-pdf nil))
          (when (%vec-boundary-p p)
            (return-from log-pdf
              (+ const (loop for i below n
                             for zi = (aref z i) for ni = (if nv (aref nv i) (float ns 1d0))
                             for pi- = (if (%vec-arg-p p) (aref (%vec-values p) i) (float (%val p) 1d0))
                             sum (+ (if (> zi 0d0) (* zi (log pi-)) 0d0) (if (< zi ni) (* (- ni zi) (log (- 1d0 pi-))) 0d0))))))
          (let ((nz (if nv ($- nv z) ($- (float ns 1d0) z))))
            ($+ const ($sum ($+ ($* z ($log p)) ($* nz ($log ($- 1d0 p))))))))))))

(defun %vec-impossible-p (z p trials)
  "True if, for some i, the binomial/flip probability P[i] (a number or vector) is outside
(0, 1) and the data Z[i] out of TRIALS needs it to be (z > 0 needs p > 0, z < trials needs p < 1)."
  (dotimes (i (length z) nil)
    (let ((pi- (if (arrayp p) (aref p i) p)) (zi (aref z i)))
      (when (or (and (> zi 0d0) (<= pi- 0d0)) (and (< zi (if (arrayp trials) (aref trials i) trials)) (>= pi- 1d0)) (/= pi- pi-)) (return t)))))

(defun %vec-boundary-p (p)
  "True if some value of P (a vector, vector node or number) is 0 or 1 (or outside)."
  (let ((v (if (%vec-arg-p p) (%vec-values p) (float (%val p) 1d0))))
    (if (arrayp v) (some (lambda (e) (or (<= e 0d0) (>= e 1d0))) v) (or (<= v 0d0) (>= v 1d0)))))

(defmethod log-pdf ((d flip-vec-dist) x)
  (let ((x (%vec-observed d x)))
    (when x
      (let ((z (%vec-values x)) (p (first (vd-params d))))
        ;; zero density, as for a scalar FLIP, if some observation has probability 0
        (when (%vec-impossible-p z (%vec-values p) 1d0) (return-from log-pdf nil))
        (when (%vec-boundary-p p)       ; consistent data at p = 0 or 1: the terms with z = 0 and p = 0 vanish
          (return-from log-pdf
            (loop for zi across z for pi- across (%vec-values p)
                  sum (cond ((and (= zi 1d0) (> pi- 0d0)) (log pi-)) ((and (= zi 0d0) (< pi- 1d0)) (log (- 1d0 pi-))) (t 0d0)))))
        ($sum ($+ ($* z ($log p)) ($* ($- 1d0 z) ($log ($- 1d0 p)))))))))

(defmethod log-pdf ((d poisson-vec-dist) x)
  (let ((x (%vec-observed d x)))
    (when x
      (let ((z (%vec-values x)) (lam (first (vd-params d))) (const 0d0))
        (dotimes (i (length z))
          (unless (and (= (aref z i) (ffloor (aref z i))) (>= (aref z i) 0d0)) (return-from log-pdf nil))
          (decf const (log-gamma (+ (aref z i) 1d0))))
        ($+ const ($sum ($- ($* z ($log lam)) lam)))))))

(defmethod log-pdf ((d student-t-vec-dist) x)
  (let ((x (%vec-observed d x)))
    (when x
      (destructuring-bind (nu mu sigma) (vd-params d)
        (let* ((n (vd-n d))
               (z ($/ ($- x mu) sigma))
               (core ($sum ($* ($/ ($+ nu 1d0) -2d0) ($log1p ($/ ($* z z) nu))))))
          ($+ core
              (%vec-term ($- ($log-gamma ($/ ($+ nu 1d0) 2d0)) ($log-gamma ($/ nu 2d0))
                             ($* 0.5d0 ($log ($* nu pi))))
                         n)
              ($- (%vec-term ($log sigma) n))))))))

(defun $gather (v idx)
  "The vector whose element k is element IDX[k] (0-based) of V."
  (let* ((idx (map '(simple-array fixnum (*)) #'identity idx)))
    (if (%vp1 v)
        (let ((x (%vnode-of v)))
          (%vindex x (list (length idx)) idx))
        (let ((vv (%to-vector v)))
          (%tighten (map 'simple-vector (lambda (i) (aref vv i)) idx))))))

(defmethod draw ((d independent-dist))
  (let* ((ds (independent-dists d)) (v (make-array (length ds))))
    (dotimes (i (length ds)) (setf (aref v i) (draw (svref ds i))))
    (%tighten v)))

(defmethod log-pdf ((d independent-dist) x)
  (let ((ds (independent-dists d)))
    (when (and (or (consp x) (%vector-arg-p x)) (= (length x) (length ds)))
      (let ((total 0) (i 0))
        (map nil (lambda (xi)
                   (let ((lp (log-pdf (svref ds i) xi)))
                     (unless lp (return-from log-pdf nil))
                     (setf total ($+ total lp))
                     (incf i)))
             x)
        total))))

(defmethod support ((d independent-dist))
  (labels ((rec (ds)
             (if (null ds)
                 (list (cons '() 1))
                 (let ((rest (rec (cdr ds))))
                   (loop for (v . p) in (support (car ds))
                         nconc (loop for (vs . ps) in rest
                                     collect (cons (cons v vs) (* p ps))))))))
    (mapcar (lambda (e) (cons (%tighten (coerce (car e) 'simple-vector)) (cdr e)))
            (rec (coerce (independent-dists d) 'list)))))

(defmethod propose ((d independent-dist) old scale)
  ;; Move one uniformly chosen component with its own kernel.
  (let* ((ds (independent-dists d)) (old (coerce old 'simple-vector)) (i (random (length ds))))
    (multiple-value-bind (v ok) (propose (svref ds i) (aref old i) scale)
      (if ok
          (let ((new (copy-seq old)))
            (setf (aref new i) v)
            (values (%tighten new) t))
          (values nil nil)))))

;; LKJ distribution of correlation matrices, on their Cholesky factors.  A
;; value is the lower-triangular L with L L' = R, unit-length rows and positive
;; diagonal.  Row i of L is built from partial correlations z_ij:
;;   L_ij = z_ij sqrt(1 - sum_{k<j} L_ik^2),  j < i,
;; and under LKJ(eta) in dimension n the z_ij of column j are independent with
;; (1+z)/2 ~ Beta(b_j, b_j), b_j = eta + (n-2-j)/2 (columns from 0)
;; (Lewandowski, Kurowicka and Joe 2009).  The density is with respect to
;; Lebesgue measure on the strictly lower entries of L.
(defclass lkj-cholesky-dist (distribution)
  ((n :initarg :n :reader lkj-n) (eta :initarg :eta :reader lkj-eta)))

(defun lkj-cholesky (n eta)
  "The LKJ(ETA) distribution of N by N correlation matrices, as Cholesky factors.
ETA = 1 is uniform over correlation matrices; larger ETA favours identity.  Build
a covariance factor with (MVN-FROM-CHOLESKY mean ($MATMUL ($DIAG sds) L))."
  (unless (and (integerp n) (>= n 2)) (error "LKJ-CHOLESKY needs an integer n >= 2, got ~s" n))
  (make-instance 'lkj-cholesky-dist :n n :eta (require-positive "lkj eta" eta)))

(defun %lkj-beta (d j) ($+ (lkj-eta d) (/ (- (lkj-n d) 2 j) 2d0)))

(defmethod draw ((d lkj-cholesky-dist))
  (let* ((n (lkj-n d)) (l (make-array (list n n) :element-type 'double-float :initial-element 0d0)))
    (setf (aref l 0 0) 1d0)
    (loop for i from 1 below n
          do (let ((cum 0d0))
               (dotimes (j i)
                 (let* ((b (%lkj-beta d j))
                        (g1 (gamma-sample b)) (g2 (gamma-sample b))
                        (z (- (* 2d0 (/ g1 (+ g1 g2))) 1d0))
                        (v (* z (sqrt (- 1d0 cum)))))
                   (setf (aref l i j) v)
                   (incf cum (* v v))))
               (setf (aref l i i) (sqrt (- 1d0 cum)))))
    l))

(defmethod log-pdf ((d lkj-cholesky-dist) l)
  (let ((n (lkj-n d)))
    (when (and (arrayp l) (= (array-rank l) 2) (equal (array-dimensions l) (list n n))
               (loop for k below (* n n) always (%scalar-p (row-major-aref l k))))
      (let ((total 0))
        (loop for i from 1 below n
              do (let ((cum 0))
                   (dotimes (j i)
                     (let ((s2 ($- 1 cum)))
                       (unless ($> s2 0) (return-from log-pdf nil))
                       (let* ((s ($sqrt s2)) (z ($/ (aref l i j) s)) (b (%lkj-beta d j)))
                         (unless ($< -1 z 1) (return-from log-pdf nil))
                         (setf total ($+ total
                                         ($* ($- b 1) ($log1p ($- ($* z z))))
                                         ($- ($* ($- ($* 2 b) 1) (log 2d0)))
                                         ($- (log-beta b b))
                                         ($- ($log s))))
                         (setf cum ($+ cum ($* (aref l i j) (aref l i j)))))))))
        total))))

;; Wishart and inverse-Wishart distributions of symmetric positive-definite
;; matrices.  Only the lower triangle of a value is read.
(defun %matrix-argument (m what)
  (let ((m (if (listp m) ($matrix m) m)))
    (%square-size m what)
    m))

(defun %column (m j)
  (let ((v (make-array (array-dimension m 0))))
    (dotimes (i (length v) v) (setf (aref v i) (aref m i j)))))

(defun %spd-inverse (m)
  "The inverse of the symmetric positive-definite matrix M, from its Cholesky factor."
  (let* ((l ($cholesky m)) (n (array-dimension m 0)) (out (make-array (list n n))))
    (dotimes (j n)
      (let ((e (make-array n :element-type 'double-float :initial-element 0d0)))
        (setf (aref e j) 1d0)
        (let ((x ($solve-lower-t l ($solve-lower l e))))
          (dotimes (i n) (setf (aref out i j) (aref x i))))))
    (%tighten out)))

(defun %log-multi-gamma (a n)
  "log of the multivariate gamma function of dimension N at A."
  ($+ (* 0.25d0 n (- n 1) (log pi))
      (let ((s 0)) (loop for j from 1 to n do (setf s ($+ s ($log-gamma ($+ a (/ (- 1 j) 2d0)))))) s)))

(defun %solved-frobenius (l b)
  "The sum of squares of the entries of L^-1 B, for a lower-triangular L."
  (let ((s 0))
    (dotimes (j (array-dimension b 1) s)
      (let ((y ($solve-lower l (%column b j)))) (setf s ($+ s ($dot y y)))))))

(defun %matrix-value-p (x n)
  (and (arrayp x) (= (array-rank x) 2) (equal (array-dimensions x) (list n n))
       (loop for k below (* n n) always (%scalar-p (row-major-aref x k)))))

(defclass wishart-dist (distribution)
  ((nu :initarg :nu :reader wishart-nu) (n :initarg :n :reader matrix-dist-size)
   (chol :initarg :chol :reader wishart-chol)))

(defun wishart (nu scale)
  "The Wishart distribution with NU degrees of freedom (NU > n - 1) and an n by n
positive-definite SCALE matrix, whose mean is NU SCALE."
  (let* ((scale (%matrix-argument scale "WISHART")) (n (array-dimension scale 0)))
    (unless (and (%scalar-p nu) ($> nu (- n 1))) (error "WISHART needs nu > ~d, got ~a" (- n 1) nu))
    (make-instance 'wishart-dist :nu (dbl nu) :n n :chol ($cholesky scale))))

(defun %bartlett (nu n)
  "The lower-triangular Bartlett factor of a Wishart(NU, I) matrix."
  (let ((a (make-array (list n n) :element-type 'double-float :initial-element 0d0)))
    (dotimes (i n a)
      (setf (aref a i i) (sqrt (* 2d0 (gamma-sample (/ (- nu i) 2d0)))))
      (dotimes (j i) (setf (aref a i j) (standard-normal))))))

(defmethod draw ((d wishart-dist))
  (let ((b ($matmul (wishart-chol d) (%bartlett (wishart-nu d) (matrix-dist-size d)))))
    ($matmul b ($transpose b))))

(defmethod log-pdf ((d wishart-dist) x)
  (let ((n (matrix-dist-size d)) (nu (wishart-nu d)))
    (when (%matrix-value-p x n)
      (handler-case
          (let* ((lx ($cholesky x)) (ls (wishart-chol d)))
            ($- ($* (/ (- nu n 1) 2d0) ($log-det-chol lx))
                ($* 0.5d0 (%solved-frobenius ls lx))
                (* 0.5d0 nu n (log 2d0))
                ($* 0.5d0 nu ($log-det-chol ls))
                (%log-multi-gamma (/ nu 2d0) n)))
        (not-positive-definite () nil)))))

(defclass inverse-wishart-dist (distribution)
  ((nu :initarg :nu :reader wishart-nu) (n :initarg :n :reader matrix-dist-size)
   (chol :initarg :chol :reader wishart-chol)
   (inverse-chol :initarg :inverse-chol :reader inverse-wishart-inverse-chol)))

(defun inverse-wishart (nu scale)
  "The inverse-Wishart distribution with NU degrees of freedom (NU > n - 1) and an
n by n positive-definite SCALE matrix; its mean is SCALE / (NU - n - 1)."
  (let* ((scale (%matrix-argument scale "INVERSE-WISHART")) (n (array-dimension scale 0)))
    (unless (and (%scalar-p nu) ($> nu (- n 1))) (error "INVERSE-WISHART needs nu > ~d, got ~a" (- n 1) nu))
    (make-instance 'inverse-wishart-dist :nu (dbl nu) :n n :chol ($cholesky scale)
                                         :inverse-chol ($cholesky (%spd-inverse scale)))))

(defmethod draw ((d inverse-wishart-dist))
  (let* ((b ($matmul (inverse-wishart-inverse-chol d) (%bartlett (wishart-nu d) (matrix-dist-size d))))
         (w ($matmul b ($transpose b))))
    (%spd-inverse w)))

(defmethod log-pdf ((d inverse-wishart-dist) x)
  (let ((n (matrix-dist-size d)) (nu (wishart-nu d)))
    (when (%matrix-value-p x n)
      (handler-case
          (let* ((lx ($cholesky x)) (lp (wishart-chol d)))
            ($- ($* 0.5d0 nu ($log-det-chol lp))
                (* 0.5d0 nu n (log 2d0))
                (%log-multi-gamma (/ nu 2d0) n)
                ($* (/ (+ nu n 1) 2d0) ($log-det-chol lx))
                ($* 0.5d0 (%solved-frobenius lx lp))))
        (not-positive-definite () nil)))))


;;; ------------------------------------------------------------------
;;; Unconstrained parametrisation, for :HMC
;;; Hamiltonian Monte Carlo moves in R^d, so every continuous site is mapped
;;; to the real line.  HMC-KIND says how: :REAL (identity), :POSITIVE (log),
;;; (:INTERVAL lo hi) (logit), and NIL for a distribution that HMC does not
;;; move (discrete distributions, DIRICHLET): such a site is held fixed during
;;; an HMC trajectory and moved by Metropolis-Hastings instead.  The density in
;;; the unconstrained space includes the log-Jacobian of the map.  Everything
;;; here is written with the $ operations, so it is ready for automatic
;;; differentiation.

(defgeneric hmc-kind (dist)
  (:documentation "How DIST is mapped to the real line for :HMC, or NIL.")
  (:method ((d distribution)) nil))

(defmethod hmc-kind ((d normal-dist)) :real)
(defmethod hmc-kind ((d student-t-dist)) :real)
(defmethod hmc-kind ((d uniform-cont-dist)) (list :interval (lo d) (hi d)))
(defmethod hmc-kind ((d beta-dist)) (list :interval 0d0 1d0))
(defmethod hmc-kind ((d gamma-dist)) :positive)
(defmethod hmc-kind ((d exponential-dist)) :positive)
(defmethod hmc-kind ((d inverse-gamma-dist)) :positive)
(defmethod hmc-kind ((d lognormal-dist)) :positive)
(defmethod hmc-kind ((d half-normal-dist)) :positive)
(defmethod hmc-kind ((d half-cauchy-dist)) :positive)

(defun hmc-dim (dist)
  "The number of unconstrained coordinates of a site with distribution DIST, or
NIL if :HMC does not move it."
  (typecase dist
    (mvn-dist (length (mvn-mean dist)))
    (iid-dist (let ((b (hmc-dim (iid-base dist)))) (and b (* b (iid-n dist)))))
    (beta-vec-dist (vd-n dist))
    (independent-dist (let ((total 0))
                        (loop for e across (independent-dists dist)
                              do (let ((k (hmc-dim e)))
                                   (if k (incf total k) (return-from hmc-dim nil))))
                        total))
    (dirichlet-dist (1- (length (alphas dist))))
    (lkj-cholesky-dist (let ((n (lkj-n dist))) (/ (* n (- n 1)) 2)))
    ((or wishart-dist inverse-wishart-dist)
     (let ((n (matrix-dist-size dist))) (/ (* n (+ n 1)) 2)))
    (t (and (hmc-kind dist) 1))))

(defun %softplus (x)
  (if ($> x 0)
      ($+ x ($log1p ($exp ($- x))))
      ($log1p ($exp x))))

(defun %from-u1 (kind u)
  "Constrained value and log-Jacobian for the scalar U."
  (cond ((eq kind :real) (values u 0d0))
        ((eq kind :positive) (values ($exp u) u))
        (t (let* ((lo (second kind)) (w (- (third kind) lo)))
             (values ($+ lo ($* w ($sigmoid u)))
                     ($- ($log w) ($+ (%softplus ($- u)) (%softplus u))))))))

(defun %to-u1 (kind x)
  (cond ((eq kind :real) (dbl x))
        ((eq kind :positive) (log (max (dbl x) 1d-300)))
        (t (let* ((lo (second kind)) (w (- (third kind) lo))
                  (p (max 1d-12 (min (- 1d0 1d-12) (/ (- x lo) w)))))
             (log (/ p (- 1d0 p)))))))

;; Simplex, by stick-breaking: x_k = z_k (1 - x_1 - ... - x_{k-1}) with
;; z_k = sigmoid(y_k - log(K - k)), so that y = 0 is the centre of the simplex.
(defun %simplex-from-u (u start k)
  (let ((x (make-array k)) (remaining 1) (lj 0))
    (dotimes (i (1- k))
      (let* ((y ($- (aref u (+ start i)) (log (dbl (- k i 1)))))
             (z ($sigmoid y))
             (xi ($* z remaining)))
        (setf lj ($+ lj ($log remaining) ($- (%softplus ($- y))) ($- (%softplus y))))
        (setf (aref x i) xi remaining ($- remaining xi))))
    (setf (aref x (1- k)) remaining)
    (values x lj)))

(defun %simplex-to-u (x u start k)
  (let ((remaining 1d0))
    (dotimes (i (1- k))
      (let* ((xi (dbl (elt x i)))
             (z (max 1d-12 (min (- 1d0 1d-12) (/ xi remaining)))))
        (setf (aref u (+ start i)) (+ (log (/ z (- 1d0 z))) (log (dbl (- k i 1)))))
        (decf remaining xi)))))

;; Cholesky factor of a correlation matrix: z_ij = tanh(y), L_ij = z_ij s_ij
;; with s_ij = sqrt(1 - sum_{k<j} L_ik^2).
(defun %corr-from-u (u start n)
  (let ((l (make-array (list n n) :initial-element 0d0)) (k start) (lj 0))
    (setf (aref l 0 0) 1d0)
    (loop for i from 1 below n
          do (let ((cum 0))
               (dotimes (j i)
                 (let* ((z ($tanh (aref u k)))
                        (s ($sqrt ($- 1 cum)))
                        (v ($* z s)))
                   (setf (aref l i j) v)
                   (setf lj ($+ lj ($log1p ($- ($* z z))) ($log s)))
                   (setf cum ($+ cum ($* v v)))
                   (incf k)))
               (setf (aref l i i) ($sqrt ($- 1 cum)))))
    (values l lj)))

(defun %corr-to-u (l u start n)
  (let ((k start))
    (loop for i from 1 below n
          do (let ((cum 0d0))
               (dotimes (j i)
                 (let* ((v (dbl (aref l i j)))
                        (z (max (- 1d-12 1d0) (min (- 1d0 1d-12) (/ v (sqrt (- 1d0 cum)))))))
                   (setf (aref u k) (* 0.5d0 (log (/ (+ 1d0 z) (- 1d0 z)))))
                   (incf cum (* v v))
                   (incf k)))))))

;; Covariance matrix: Sigma = L L' with the diagonal of L = exp(y).  The
;; log-Jacobian is n log 2 + sum_i (n - i + 2) log L_ii (i from 1).
(defun %cov-from-u (u start n)
  (let* ((k start) (lj (* n (log 2d0)))
         (l (make-array (list n n) :initial-element 0d0)))
    (dotimes (i n)
      (dotimes (j (1+ i))
        (let ((y (aref u k)))
          (incf k)
          (if (= i j)
              (setf (aref l i i) ($exp y)
                    lj ($+ lj ($* (+ (- n i) 1) y)))
              (setf (aref l i j) y)))))
    (values ($matmul l ($transpose l)) lj)))

(defun %vtransform (kind v)
  "The constrained vector node and the log-Jacobian for the vector node V of
unconstrained coordinates, all with the same KIND (see HMC-KIND)."
  (cond ((eq kind :real) (values v 0d0))
        ((eq kind :positive) (values ($exp v) ($sum v)))
        (t (let* ((lo (second kind)) (w (- (third kind) lo)) (n ($length v))
                  (a ($abs v)))
             (values ($+ lo ($* w ($sigmoid v)))
                     ($- (* n (log w))
                         ($sum ($+ a ($* 2d0 ($log1p ($exp ($- a))))))))))))

(defun hmc-from-u (dist u start)
  "The value of a site with distribution DIST whose unconstrained coordinates
are U[START ...], and the log-Jacobian of the map: (values value log-jacobian)."
  (typecase dist
    (mvn-dist (let* ((k (length (mvn-mean dist))) (v (make-array k)))
                (when (and *vector-nodes* (simple-vector-p u))
                  (return-from hmc-from-u (values (%gather-range u start k) 0d0)))
                (dotimes (i k) (setf (aref v i) (aref u (+ start i))))
                (values (%tighten v) 0d0)))
    (iid-dist (let* ((n (iid-n dist)) (b (hmc-dim (iid-base dist)))
                     (v (make-array n)) (lj 0d0))
                (when (and *vector-nodes* (simple-vector-p u) (eql b 1))
                  (return-from hmc-from-u
                    (%vtransform (hmc-kind (iid-base dist)) (%gather-range u start n))))
                (dotimes (i n)
                  (multiple-value-bind (x j) (hmc-from-u (iid-base dist) u (+ start (* i b)))
                    (setf (aref v i) x lj ($+ lj j))))
                (values (%tighten v) lj)))
    (beta-vec-dist (let ((n (vd-n dist)))
                     (if (and *vector-nodes* (simple-vector-p u))
                         (%vtransform (list :interval 0d0 1d0) (%gather-range u start n))
                         (let ((v (make-array n)) (lj 0d0))
                           (dotimes (i n)
                             (multiple-value-bind (x j) (%from-u1 (list :interval 0d0 1d0) (aref u (+ start i)))
                               (setf (aref v i) x lj ($+ lj j))))
                           (values (%tighten v) lj)))))
    (independent-dist (let* ((ds (independent-dists dist)) (v (make-array (length ds)))
                             (lj 0d0) (k start))
                        (when (and *vector-nodes* (simple-vector-p u)
                                   (let ((kind (hmc-kind (svref ds 0))))
                                     (and kind (every (lambda (e) (and (eql (hmc-dim e) 1) (equal (hmc-kind e) kind))) ds))))
                          (return-from hmc-from-u
                            (%vtransform (hmc-kind (svref ds 0)) (%gather-range u start (length ds)))))
                        (dotimes (i (length ds))
                          (multiple-value-bind (x j) (hmc-from-u (svref ds i) u k)
                            (setf (aref v i) x lj ($+ lj j))
                            (incf k (hmc-dim (svref ds i)))))
                        (values (%tighten v) lj)))
    (dirichlet-dist (multiple-value-bind (x lj)
                        (%simplex-from-u u start (length (alphas dist)))
                      (values (if (dirichlet-vector-p dist) (%tighten x) (coerce x 'list)) lj)))
    (lkj-cholesky-dist (%corr-from-u u start (lkj-n dist)))
    ((or wishart-dist inverse-wishart-dist) (%cov-from-u u start (matrix-dist-size dist)))
    (t (%from-u1 (hmc-kind dist) (aref u start)))))

(defun hmc-to-u (dist value u start)
  "Write the unconstrained coordinates of VALUE into U[START ...]."
  (typecase dist
    (mvn-dist (dotimes (i (length (mvn-mean dist)))
                (setf (aref u (+ start i)) (dbl (elt value i)))))
    (iid-dist (let ((b (hmc-dim (iid-base dist))))
                (dotimes (i (iid-n dist))
                  (hmc-to-u (iid-base dist) (elt value i) u (+ start (* i b))))))
    (independent-dist (let ((k start))
                        (dotimes (i (length (independent-dists dist)))
                          (hmc-to-u (svref (independent-dists dist) i) (elt value i) u k)
                          (incf k (hmc-dim (svref (independent-dists dist) i))))))
    (dirichlet-dist (%simplex-to-u value u start (length (alphas dist))))
    (lkj-cholesky-dist (%corr-to-u value u start (lkj-n dist)))
    ((or wishart-dist inverse-wishart-dist)
     (let* ((n (matrix-dist-size dist)) (l ($cholesky value)) (k start))
       (dotimes (i n)
         (dotimes (j (1+ i))
           (setf (aref u k) (if (= i j) (log (aref l i i)) (dbl (aref l i j))))
           (incf k)))))
    (t (setf (aref u start) (%to-u1 (hmc-kind dist) value)))))

;;; ------------------------------------------------------------------
;;; Runtime: special variables, SAMPLE, OBSERVE

(defvar *algorithm* nil
  "NIL (run the query forward, ignoring OBSERVE), :ENUMERATE, :IMPORTANCE, :LMH or
:SMC.  :PIMH and :PGIBBS run their SMC passes under :SMC.  :HMC is used
internally by the Hamiltonian Monte Carlo sampler.")

;; :enumerate
(defvar *script* '())    ; choice indices still to replay
(defvar *trace* '())     ; choices made in this run, latest first: (index . count)
(defvar *weight* 1)      ; probability of this run so far

;; :importance and :lmh
(defvar *sites*)         ; address -> SITE, trace under construction
(defvar *force* nil)     ; (address . value): the site Gibbs sets by hand
(defvar *pointwise* nil) ; vector collecting the log-likelihood of each datum, or NIL
(defvar *beta* 1d0)        ; likelihood temperature of :TSMC's moves
(defvar *omit* nil)         ; index of the datum DOQUERY :OMIT leaves out
(defvar *obs-counter* 0)
(defvar *collect-pointwise* nil) ; true if DOQUERY :POINTWISE T
(defvar *reuse*)         ; address -> SITE, previous trace
(defvar *proposal*)      ; address being re-drawn, or NIL
(defvar *site-counts*)   ; site-id -> occurrences so far in this run
(defvar *log-lik*)       ; sum of OBSERVE log-densities
;; :smc
(defvar *replay* '())        ; recorded choices still to replay
(defvar *choices* '())       ; choices of this run, latest first
(defvar *passed* 0)          ; observes this particle has already accounted for
(defvar *observe-count* 0)   ; observes executed so far in this run

;; :hmc
(defvar *hmc-mode*)       ; :SETUP, :EVAL or :FINAL, see HMC-RUN
(defvar *hmc-ref*)        ; address -> SITE of the reference trace
(defvar *hmc-u*)          ; unconstrained coordinates being evaluated
(defvar *hmc-layout*)     ; vector of (address start dimension)
(defvar *hmc-pos*)        ; next entry of the layout
(defvar *hmc-lj*)         ; log-density in the unconstrained space
(defvar *hmc-ll*)         ; log-likelihood part of it
(defvar *hmc-new-u*)      ; coordinates collected in :SETUP
(defvar *hmc-new-layout*)
(defvar *hmc-sites*)      ; sites collected in :FINAL

(defvar *proposal-kind* :prior) ; requested move at *PROPOSAL*: :PRIOR or :RW
(defvar *proposal-used* nil)    ; what the move at *PROPOSAL* actually was
(defvar *rw-scale* 1d0)         ; step multiplier of random-walk moves
(defvar *log-ratio* 0d0)        ; prior-ratio terms of the acceptance probability

(defun enumerate-site (dist)
  (let* ((options (support dist))
         (i (if *script* (pop *script*) 0)))
    (when (null options) (throw 'zero-probability nil))
    (let ((option (nth i options)))
      (push (cons i (length options)) *trace*)
      (setf *weight* (* *weight* (cdr option)))
      (car option))))

(defclass site ()
  ((value    :initarg :value    :reader site-value)
   (kind     :initarg :kind     :reader site-kind)      ; distribution class
   (log-prob :initarg :log-prob :reader site-log-prob)
   ;; true if :HMC does not move the site (see HMC-DIM)
   (discrete :initarg :discrete :initform nil :reader site-discrete)
   ;; the distribution the value was drawn from (used by the Gibbs update)
   (dist     :initarg :dist     :initform nil :reader site-dist)))

;;; ------------------------------------------------------------------
;;; More multivariate and structured distributions

;; Multivariate Student-t.  A subclass of MVN-DIST, so it shares the mean, the
;; Cholesky factor, the random-walk kernel and the (identity) HMC map.
(defclass mvt-dist (mvn-dist)
  ((nu :initarg :nu :reader mvt-nu)))

(defun mvt-from-cholesky (nu mean chol)
  "Multivariate Student-t with NU degrees of freedom, location MEAN and scale
matrix L L' (CHOL = L, lower triangular).  The covariance is NU/(NU-2) L L' for NU > 2."
  (let ((mean (%to-vector mean)))
    (unless (and (%scalar-p nu) ($> nu 0)) (error "MVT: the degrees of freedom must be positive, got ~a" nu))
    (unless (and (arrayp chol) (equal (array-dimensions chol) (list (length mean) (length mean))))
      (error "MVT: the Cholesky factor must be ~d by ~d" (length mean) (length mean)))
    (make-instance 'mvt-dist :nu nu :mean mean :chol chol)))

(defun mvt (nu mean scale)
  "Multivariate Student-t with NU degrees of freedom, location vector MEAN and a
symmetric positive-definite SCALE matrix."
  (mvt-from-cholesky nu mean ($cholesky scale)))

(defmethod draw ((d mvt-dist))
  (let* ((k (length (mvn-mean d))) (nu (dbl (%val (mvt-nu d))))
         (z (make-array k))
         (w (/ (* 2d0 (gamma-sample (/ nu 2d0))) nu)))
    (dotimes (i k) (setf (aref z i) (standard-normal)))
    ($+ (mvn-mean d) ($* (/ 1d0 (sqrt w)) ($matvec (mvn-chol d) (%tighten z))))))

(defmethod log-pdf ((d mvt-dist) x)
  (let ((x (and (or (consp x) (and (vectorp x) (not (stringp x)))) (%to-vector x)))
        (k (length (mvn-mean d))) (nu (mvt-nu d)))
    (when (and x (= (length x) k) (every #'%scalar-p x))
      (let* ((y ($solve-lower (mvn-chol d) ($- x (mvn-mean d)))) (q ($dot y y)))
        ($- ($+ ($log-gamma ($* 0.5d0 ($+ nu k))) ($* -1d0 ($log-gamma ($* 0.5d0 nu))))
            ($* 0.5d0 k ($log ($* nu pi)))
            ($* 0.5d0 ($log-det-chol (mvn-chol d)))
            ($* 0.5d0 ($+ nu k) ($log1p ($/ q nu))))))))

;; Finite mixture of distributions with one value type.
(defclass mixture-dist (distribution)
  ((weights :initarg :weights :reader mixture-weights)   ; vector of probabilities (numbers or nodes)
   (dists :initarg :dists :reader mixture-dists)))       ; simple-vector of distributions

(defun mixture (weights dists)
  "The mixture sum_i w_i DIST_i.  WEIGHTS are non-negative numbers (or $-computed
values, so they can depend on sampled parameters); they are normalised to sum to
one.  Its density is differentiable, so :HMC works when every component has the
same HMC-KIND (univariate components only).  Draws pick a component, so the
mixture has no local :LMH kernel and is redrawn from the prior."
  (let* ((ws (%to-vector weights)) (ds (coerce dists 'simple-vector)))
    (unless (= (length ws) (length ds)) (error "MIXTURE: ~d weights for ~d distributions" (length ws) (length ds)))
    (unless (and (plusp (length ds)) (every (lambda (w) (and (%scalar-p w) ($>= w 0))) ws))
      (error "MIXTURE: needs at least one component and non-negative weights"))
    (let ((total ($sum ws)))
      (unless ($> total 0) (error "MIXTURE: the weights sum to zero"))
      (make-instance 'mixture-dist :weights ($/ ws total) :dists ds))))

(defmethod draw ((d mixture-dist))
  (let ((u (random 1d0)) (acc 0d0) (ws (mixture-weights d)))
    (dotimes (i (length ws) (draw (svref (mixture-dists d) (1- (length ws)))))
      (incf acc (dbl (%val (aref ws i))))
      (when (< u acc) (return (draw (svref (mixture-dists d) i)))))))

(defmethod log-pdf ((d mixture-dist) x)
  (let ((terms '()) (ws (mixture-weights d)))
    (dotimes (i (length ws))
      (unless (zerop (%val (aref ws i)))
        (let ((lp (log-pdf (svref (mixture-dists d) i) x)))
          (when lp (push ($+ ($log (aref ws i)) lp) terms)))))
    (when terms ($logsumexp (%tighten (coerce (nreverse terms) 'simple-vector))))))

(defmethod support ((d mixture-dist))
  (let ((entries '()) (ws (mixture-weights d)))
    (dotimes (i (length ws))
      (let ((w (dbl (%val (aref ws i)))))
        (when (> w 0)
          (dolist (e (support (svref (mixture-dists d) i)))
            (let ((old (assoc (car e) entries :test #'equalp)))
              (if old (incf (cdr old) (* w (cdr e))) (push (cons (car e) (* w (cdr e))) entries)))))))
    (nreverse entries)))

(defmethod hmc-kind ((d mixture-dist))
  (let ((kinds (map 'list #'hmc-kind (mixture-dists d))))
    (and (every (lambda (k) (and k (equal k (first kinds)))) kinds) (first kinds))))

;;; ------------------------------------------------------------------
;;; Distributions built from a list of values: EMPIRICAL, HISTOGRAM and KDE.
;;; The typical use is to turn the samples of one analysis into the prior of the
;;; next, or to resample a data set inside a model.  They are univariate.

(defun %real-values (values who)
  (let ((v (map 'list (lambda (x)
                        (if (realp x) (dbl x) (error "~a: the values must be real numbers, got ~s" who x)))
                values)))
    (when (null v) (error "~a: needs at least one value" who))
    v))

(defun %lower-bound (vec x)
  "The first index of the sorted vector VEC whose element is >= X (length if none)."
  (let ((lo 0) (hi (length vec)))
    (loop while (< lo hi)
          do (let ((mid (ash (+ lo hi) -1)))
               (if (< (aref vec mid) x) (setf lo (1+ mid)) (setf hi mid))))
    lo))

(defun %upper-bound (vec x)
  "The first index of the sorted vector VEC whose element is > X (length if none)."
  (let ((lo 0) (hi (length vec)))
    (loop while (< lo hi)
          do (let ((mid (ash (+ lo hi) -1)))
               (if (<= (aref vec mid) x) (setf lo (1+ mid)) (setf hi mid))))
    lo))

(defun %sample-sd (xs)
  "The sample standard deviation of the list XS (0 for fewer than two values)."
  (let ((n (length xs)))
    (if (< n 2)
        0d0
        (let ((m (/ (reduce #'+ xs) n)))
          (sqrt (/ (reduce #'+ xs :key (lambda (x) (expt (- x m) 2))) (- n 1d0)))))))

;; EMPIRICAL: the values themselves, each with its frequency.
(defun empirical (values)
  "The distribution that puts probability k/n on a value that occurs k times among
the n VALUES.  Values are compared with EQUAL and may be any Lisp objects, not
only numbers.  It is a CATEGORICAL, so the probabilities are exact rationals and
:ENUMERATE, SUPPORT and DENSITY work; draws resample the values (the bootstrap)."
  (let ((table (make-hash-table :test 'equal)) (order '()) (n 0))
    (map nil (lambda (v)
               (incf n)
               (unless (gethash v table) (push v order))
               (incf (gethash v table 0)))
         values)
    (when (zerop n) (error "EMPIRICAL: needs at least one value"))
    (categorical (mapcar (lambda (v) (cons v (/ (gethash v table) n))) (nreverse order)))))

;; HISTOGRAM: a piecewise-constant density.
(defclass histogram-dist (distribution)
  ((edges :initarg :edges :reader histogram-edges)            ; k+1 increasing edges
   (probs :initarg :probs :reader histogram-probabilities)    ; k bin probabilities
   (cum :initarg :cum :reader %histogram-cum)))               ; their running sums

(defun %histogram-bin (edges x)
  "The index of the bin of X: bins are [e_k, e_k+1), the last one is closed."
  (min (- (length edges) 2) (max 0 (1- (%upper-bound edges x)))))

(defun %histogram-rule-bins (sorted lo hi rule)
  (let* ((n (length sorted))
         (iqr (- (quantile-of-sorted sorted 0.75d0) (quantile-of-sorted sorted 0.25d0)))
         (k (ecase rule
              (:sturges (+ 1 (ceiling (log n 2))))
              (:sqrt (ceiling (sqrt n)))
              ((:fd :auto)
               (if (> iqr 0)
                   (ceiling (- hi lo) (* 2 iqr (expt n -1/3)))
                   (+ 1 (ceiling (log n 2))))))))
    (max 1 (min 1000 k))))

(defun histogram (values &key (bins :auto) range)
  "A histogram density estimate of the list VALUES, as a distribution.  The density
is constant on each bin, equal to the fraction of the values in it divided by its
width; it is NIL (zero probability) outside the bins and on empty bins.

BINS is a number of equal-width bins, one of the rules :AUTO (the default;
Freedman-Diaconis, or Sturges when the quartiles coincide), :FD, :STURGES and
:SQRT, or a list of increasing bin edges.  RANGE is (LO HI), the extent of the
equal-width bins (default: the smallest and largest value); values outside the
range, or outside explicit edges, are left out.  Bins are [e_k, e_k+1) and the
last one includes its right edge.

It is a density you can draw from and score, not a smooth one: use it for
:LMH, :IMPORTANCE and :SMC.  :HMC and :NUTS keep a histogram site fixed during
a trajectory and move it with Metropolis-Hastings steps; use KDE when the gradient is needed.  HISTOGRAM-EDGES and HISTOGRAM-PROBABILITIES
read the result."
  (let* ((xs (%real-values values "HISTOGRAM"))
         (edges
           (cond ((and (consp bins) (not range))
                  (coerce (mapcar #'dbl bins) '(simple-array double-float (*))))
                 ((and (vectorp bins) (not range))
                  (map '(simple-array double-float (*)) #'dbl bins))
                 ((or (and (consp bins) range) (and (vectorp bins) range))
                  (error "HISTOGRAM: give either explicit bin edges or a RANGE, not both"))
                 (t
                  (let* ((sorted (sort (coerce xs 'vector) #'<))
                         (lo (if range (dbl (first range)) (aref sorted 0)))
                         (hi (if range (dbl (second range)) (aref sorted (1- (length sorted))))))
                    (when (= lo hi) (setf lo (- lo 0.5d0) hi (+ hi 0.5d0)))
                    (unless (< lo hi) (error "HISTOGRAM: needs RANGE = (lo hi) with lo < hi"))
                    (let ((k (if (integerp bins)
                                 bins
                                 (progn
                                   (unless (member bins '(:auto :fd :sturges :sqrt))
                                     (error "HISTOGRAM: BINS must be a number, :AUTO, :FD, :STURGES, :SQRT or a list of edges, got ~s" bins))
                                   (%histogram-rule-bins sorted lo hi bins)))))
                      (unless (and (integerp k) (>= k 1)) (error "HISTOGRAM: the number of bins must be a positive integer, got ~s" k))
                      (let ((e (make-array (1+ k) :element-type 'double-float)))
                        (dotimes (i (1+ k) e)
                          (setf (aref e i) (+ lo (* (- hi lo) (/ (dbl i) k)))))
                        (setf (aref e k) hi)
                        e)))))))
    (let ((k (1- (length edges))))
      (when (< k 1) (error "HISTOGRAM: needs at least two edges"))
      (loop for i below k
            unless (< (aref edges i) (aref edges (1+ i)))
              do (error "HISTOGRAM: the bin edges must be strictly increasing"))
      (let ((counts (make-array k :initial-element 0)) (total 0))
        (dolist (x xs)
          (when (and (>= x (aref edges 0)) (<= x (aref edges k)))
            (incf (aref counts (%histogram-bin edges x)))
            (incf total)))
        (when (zerop total) (error "HISTOGRAM: no value falls inside the bins"))
        (let ((probs (make-array k :element-type 'double-float))
              (cum (make-array k :element-type 'double-float))
              (acc 0))
          (dotimes (i k)
            (setf (aref probs i) (/ (dbl (aref counts i)) total))
            (incf acc (aref counts i))
            (setf (aref cum i) (/ (dbl acc) total)))
          (setf (aref cum (1- k)) 1d0)
          (make-instance 'histogram-dist :edges edges :probs probs :cum cum))))))

(defmethod draw ((d histogram-dist))
  (let* ((u (random 1d0)) (cum (%histogram-cum d)) (e (histogram-edges d))
         (k (min (1- (length cum)) (%upper-bound cum u))))
    ;; the first bin whose running sum exceeds U, so a bin of probability 0 is never chosen
    (+ (aref e k) (* (- (aref e (1+ k)) (aref e k)) (random 1d0)))))

(defmethod log-pdf ((d histogram-dist) x)
  (when (node-p x)
    (error "HISTOGRAM is piecewise constant and has no gradient; use KDE where :HMC or :NUTS need one."))
  (when (realp x)
    (let ((e (histogram-edges d)))
      (when (and (>= x (aref e 0)) (<= x (aref e (1- (length e)))))
        (let* ((k (%histogram-bin e x)) (p (aref (histogram-probabilities d) k)))
          (when (> p 0)
            (log (/ p (- (aref e (1+ k)) (aref e k))))))))))

(defmethod propose ((d histogram-dist) old scale)
  (let* ((e (histogram-edges d)) (lo (aref e 0)) (hi (aref e (1- (length e)))))
    (values (reflect-interval (+ old (* scale 0.25d0 (- hi lo) (standard-normal))) lo hi) t)))

;; KDE: a Gaussian kernel density estimate, smooth and differentiable.
(defclass kde-dist (distribution)
  ((data :initarg :data :reader %kde-data)                    ; the values, sorted
   (points :initarg :points :reader %kde-points)              ; the values and their reflections, sorted
   (h :initarg :bandwidth :reader kde-bandwidth)
   (lower :initarg :lower :reader kde-lower)
   (upper :initarg :upper :reader kde-upper)
   (spread :initarg :spread :reader %kde-spread)))

(defun %kde-rule-bandwidth (sorted rule)
  (let* ((n (length sorted))
         (sd (%sample-sd (coerce sorted 'list)))
         (iqr (- (quantile-of-sorted sorted 0.75d0) (quantile-of-sorted sorted 0.25d0)))
         (lo (min sd (/ iqr 1.34d0))))
    (when (or (< n 2) (<= sd 0))
      (error "KDE: the values have no spread to choose a bandwidth from; give :BANDWIDTH"))
    (when (<= lo 0) (setf lo sd))
    (* (ecase rule (:silverman 0.9d0) (:scott 1.06d0)) lo (expt n -0.2d0))))

(defun kde (values &key (bandwidth :silverman) lower upper)
  "A Gaussian kernel density estimate of the list VALUES, as a distribution: the
equal-weight mixture of a normal with standard deviation BANDWIDTH around each
value.  Its log-density is differentiable, so it works as a prior or likelihood
under :HMC, :NUTS and :ADVI (:REAL transform, or the transform of the bounds).

BANDWIDTH is a positive number, or a rule: :SILVERMAN (the default, 0.9 min(sd,
IQR/1.34) n^-1/5) or :SCOTT (1.06 times the same).  Rules need at least two
different values.  LOWER and UPPER bound the support, for data that cannot go
beyond them (a probability, a positive scale): the density is then corrected at
the boundary by reflecting every value in it, so that no mass leaks out and the
total stays one.  Only the first reflection is used, so keep the bandwidth small
next to UPPER - LOWER.  All values must lie inside the bounds.  Outside them the
density is NIL.  KDE-BANDWIDTH reads the bandwidth.

A draw picks one of the values and adds normal noise of the bandwidth (folded
back into the bounds).  The cost of one density evaluation is the number of
values within 10 bandwidths of the point, found by binary search."
  (let* ((xs (%real-values values "KDE"))
         (sorted (sort (coerce xs 'vector) #'<))
         (lo (and lower (dbl lower))) (hi (and upper (dbl upper))))
    (when (and lo hi (>= lo hi)) (error "KDE: needs LOWER < UPPER, got ~a ~a" lower upper))
    (when (or (and lo (< (aref sorted 0) lo)) (and hi (> (aref sorted (1- (length sorted))) hi)))
      (error "KDE: some values lie outside the bounds ~a ~a" lower upper))
    (let* ((h (cond ((realp bandwidth)
                     (unless (> bandwidth 0) (error "KDE: the bandwidth must be positive, got ~a" bandwidth))
                     (dbl bandwidth))
                    ((member bandwidth '(:silverman :scott)) (%kde-rule-bandwidth sorted bandwidth))
                    (t (error "KDE: BANDWIDTH must be a positive number, :SILVERMAN or :SCOTT, got ~s" bandwidth))))
           (images (loop for x across sorted
                         collect x
                         when lo collect (- (* 2 lo) x)
                         when hi collect (- (* 2 hi) x)))
           (points (sort (coerce images 'vector) #'<))
           (sd (%sample-sd xs)))
      (make-instance 'kde-dist :data sorted :points points :bandwidth h :lower lo :upper hi
                               :spread (if (> sd 0) sd h)))))

(defun %kde-fold (d x)
  (let ((lo (kde-lower d)) (hi (kde-upper d)))
    (cond ((and lo hi) (reflect-interval x lo hi))
          (lo (if (< x lo) (- (* 2 lo) x) x))
          (hi (if (> x hi) (- (* 2 hi) x) x))
          (t x))))

(defmethod draw ((d kde-dist))
  (let ((data (%kde-data d)))
    (%kde-fold d (+ (aref data (random (length data))) (* (kde-bandwidth d) (standard-normal))))))

(defmethod log-pdf ((d kde-dist) x)
  (when (%scalar-p x)
    (let ((xv (dbl (%val x))) (h (kde-bandwidth d))
          (lo (kde-lower d)) (hi (kde-upper d)) (pts (%kde-points d)))
      (when (and (or (null lo) (>= xv lo)) (or (null hi) (<= xv hi)))
        (let* ((from (%lower-bound pts (- xv (* 10 h))))
               (to (%upper-bound pts (+ xv (* 10 h)))))
          (when (>= from to) (setf from 0 to (length pts)))      ; far from every value: use them all
          (let ((terms (make-array (- to from))))
            (loop for i from from below to
                  do (let ((z ($/ ($- x (aref pts i)) h)))
                       (setf (aref terms (- i from)) ($* -0.5d0 z z))))
            ($- ($logsumexp (%tighten terms))
                (log (* (length (%kde-data d)) h (sqrt (* 2 pi)))))))))))

(defmethod propose ((d kde-dist) old scale)
  (values (%kde-fold d (+ old (* scale (%kde-spread d) (standard-normal)))) t))

(defmethod hmc-kind ((d kde-dist))
  (let ((lo (kde-lower d)) (hi (kde-upper d)))
    (cond ((and (null lo) (null hi)) :real)
          ((and lo hi) (list :interval lo hi))
          ((and lo (zerop lo)) :positive)
          (t nil))))

;; Categorical distribution over 0 ... K-1 given a probability vector.
(defclass categorical-vector-dist (distribution)
  ((probs :initarg :probs :reader categorical-probs)))

(defun categorical-vector (weights)
  "A categorical distribution on the integers 0 ... K-1 with probabilities
proportional to the vector (or list) WEIGHTS, which may be $-computed from sampled
values, as from $SOFTMAX or a Dirichlet draw.  Discrete: :HMC holds it fixed
during a trajectory and moves it with Metropolis-Hastings."
  (let ((ws (%to-vector weights)))
    (unless (and (plusp (length ws)) (every (lambda (w) (and (%scalar-p w) ($>= w 0))) ws))
      (error "CATEGORICAL-VECTOR: needs non-negative weights"))
    (let ((total ($sum ws)))
      (unless ($> total 0) (error "CATEGORICAL-VECTOR: the weights sum to zero"))
      (make-instance 'categorical-vector-dist :probs ($/ ws total)))))

(defmethod draw ((d categorical-vector-dist))
  (let ((u (random 1d0)) (acc 0d0) (ps (categorical-probs d)))
    (dotimes (i (length ps) (1- (length ps)))
      (incf acc (dbl (%val (aref ps i))))
      (when (< u acc) (return i)))))

(defmethod log-pdf ((d categorical-vector-dist) x)
  (let ((ps (categorical-probs d)))
    (when (and (integerp x) (< -1 x (length ps)) (> (%val (aref ps x)) 0))
      ($log (aref ps x)))))

(defmethod support ((d categorical-vector-dist))
  (let ((ps (categorical-probs d)))
    (loop for i below (length ps)
          for p = (dbl (%val (aref ps i)))
          when (> p 0) collect (cons i p))))

;;; Gaussian-process helpers: covariance matrices of one-dimensional inputs.

(defun %kernel-matrix (xs variance fn)
  "The matrix with entries FN(|xi - xj|^2) for i /= j and VARIANCE on the diagonal."
  (let* ((xs (%to-vector xs)) (n (length xs)) (k (make-array (list n n))))
    (dotimes (i n)
      (setf (aref k i i) variance)
      (dotimes (j i)
        (let* ((d ($- (aref xs i) (aref xs j))) (v (funcall fn ($* d d))))
          (setf (aref k i j) v (aref k j i) v))))
    (%tighten k)))

(defun $se-kernel (xs lengthscale variance)
  "The squared-exponential covariance matrix variance * exp(-(xi-xj)^2 / (2 l^2))."
  (%kernel-matrix xs variance (lambda (d2) ($* variance ($exp ($/ d2 ($* -2 lengthscale lengthscale)))))))

(defun $matern32-kernel (xs lengthscale variance)
  "The Matern 3/2 covariance matrix.  The inputs must be distinct, so that the
distances are positive and differentiable."
  (%kernel-matrix xs variance
                  (lambda (d2) (let ((s ($/ ($* (sqrt 3d0) ($sqrt d2)) lengthscale)))
                                 ($* variance ($+ 1 s) ($exp ($- s)))))))

(defun $matern52-kernel (xs lengthscale variance)
  "The Matern 5/2 covariance matrix.  The inputs must be distinct."
  (%kernel-matrix xs variance
                  (lambda (d2) (let ((s ($/ ($* (sqrt 5d0) ($sqrt d2)) lengthscale)))
                                 ($* variance ($+ 1 s ($/ ($* s s) 3)) ($exp ($- s)))))))

(defun gp (xs &key (lengthscale 1d0) (variance 1d0) (noise 0d0) (mean 0d0) (kernel :se) (jitter 1d-9))
  "The Gaussian-process prior at the one-dimensional inputs XS as a multivariate
normal: mean MEAN (a number or vector), covariance K(xs, xs) + (NOISE^2 + JITTER) I.
KERNEL is :se, :matern32 or :matern52.  NOISE is a standard deviation; with
NOISE > 0 this is the marginal distribution of noisy observations.  All the
parameters may be sampled values, so lengthscale and variance can be inferred."
  (let* ((xs (%to-vector xs)) (n (length xs))
         (k (ecase kernel
              (:se ($se-kernel xs lengthscale variance))
              (:matern32 ($matern32-kernel xs lengthscale variance))
              (:matern52 ($matern52-kernel xs lengthscale variance))))
         (add ($+ ($* noise noise) jitter))
         (cov (make-array (list n n))))
    (dotimes (i n) (dotimes (j n) (setf (aref cov i j) (if (= i j) ($+ (aref k i j) add) (aref k i j)))))
    (mvn (if (%scalar-p mean) ($* mean ($ones n)) (%to-vector mean)) (%tighten cov))))

;;; Local kernels for matrix-valued and constrained sites.  A random-walk step
;;; on one unconstrained coordinate is symmetric in the unconstrained space;
;;; in the constrained space the kernel density changes by the Jacobian, which is
;;; returned as the third value (the log Hastings correction) of PROPOSE.

(defun %propose-unconstrained (dist old scale)
  (let* ((d (hmc-dim dist)) (u (make-array d :element-type 'double-float :initial-element 0d0)))
    (hmc-to-u dist old u 0)
    (multiple-value-bind (x0 lj0) (hmc-from-u dist u 0)
      (declare (ignore x0))
      (let ((i (random d)))
        (incf (aref u i) (* scale 0.5d0 (standard-normal)))
        (multiple-value-bind (new lj1) (hmc-from-u dist u 0)
          (values new t (dbl (- (%val lj1) (%val lj0)))))))))

(defmethod propose ((d lkj-cholesky-dist) old scale) (%propose-unconstrained d old scale))
(defmethod propose ((d wishart-dist) old scale) (%propose-unconstrained d old scale))
(defmethod propose ((d inverse-wishart-dist) old scale) (%propose-unconstrained d old scale))
(defmethod propose ((d dirichlet-dist) old scale) (%propose-unconstrained d old scale))

(defun lmh-site (site-id dist)
  "A site under :LMH.  Other sites reuse their old value; the proposed site is
redrawn from its prior, or moved locally with PROPOSE.  Reused and moved sites
add (new log-prob - old log-prob) to *LOG-RATIO*; freshly drawn sites cancel in
the acceptance probability and add nothing."
  (let* ((addr (cons site-id (incf (gethash site-id *site-counts* 0))))
         (old (gethash addr *reuse*))
         (kind (class-of dist))
         (same-kind (and old (eq (site-kind old) kind)))
         (proposed (equal addr *proposal*))
         (value nil)
         (correction 0d0)
         (how :fresh))
    (cond ((and same-kind *force* (equal addr (car *force*)))
           (setf value (cdr *force*) how :forced))
          ((and same-kind (not proposed))
           (setf value (site-value old) how :reused))
          ((and same-kind proposed (eq *proposal-kind* :rw))
           (multiple-value-bind (v ok corr) (propose dist (site-value old) *rw-scale*)
             (when ok (setf value v how :moved correction (or corr 0d0))))))
    (when (eq how :fresh)
      (setf value (draw dist)))
    (when proposed
      (setf *proposal-used* (if (eq how :moved) :rw :prior)))
    (let ((lp (log-pdf dist value)))
      (unless lp (throw 'zero-probability nil))
      (unless (eq how :fresh)
        (incf *log-ratio* (+ (- lp (site-log-prob old)) correction)))
      (setf (gethash addr *sites*)
            (make-instance 'site :value value :kind kind :log-prob lp
                                 :discrete (null (hmc-dim dist)) :dist dist))
      value)))

(defun smc-site (dist)
  "A choice under :SMC: replay the recorded value, or draw a new one."
  (let ((value (if *replay* (pop *replay*) (draw dist))))
    (push value *choices*)
    value))

(defun smc-observe (dist value)
  "An observation under :SMC.  Observations the particle has already accounted
for are skipped while replaying; the next new one ends the run, reporting the
log-density of VALUE under DIST (or :DEAD if it has probability zero)."
  (incf *observe-count*)
  (when (> *observe-count* *passed*)
    (throw 'smc-pause (list :paused (reverse *choices*)
                            (or (log-pdf dist value) :dead))))
  value)

(defun sample-at (site-id dist)
  (ecase *algorithm*
    ((nil :importance) (draw dist))
    (:enumerate (enumerate-site dist))
    (:lmh (lmh-site site-id dist))
    (:hmc (hmc-site site-id dist))
    (:smc (smc-site dist))))

(defmacro sample (dist)
  "Draw from DIST at a unique lexical site."
  `(sample-at ',(gensym "SITE") ,dist))

(defun %record-pointwise (dist value lp)
  "Push the log-likelihood of each datum of the observation onto *POINTWISE*: one
entry per component for a vector of independent observations, else one entry."
  (flet ((push-lp (x) (vector-push-extend (float (realpart (%dv x)) 1d0) *pointwise*)))
    (cond ((and (typep dist 'independent-dist) (vectorp value) (not (stringp value))
                (= (length value) (length (independent-dists dist))))
           (let ((ds (independent-dists dist)))
             (dotimes (i (length ds)) (push-lp (log-pdf (svref ds i) (elt value i))))))
          ((and (typep dist 'iid-dist) (vectorp value) (not (stringp value)))
           (map nil (lambda (x) (push-lp (log-pdf (iid-base dist) x))) value))
          (t (push-lp lp)))))

(defun %omit-lp (dist value)
  "With DOQUERY :OMIT, the summed log-likelihood of the omitted data that this
observation holds, else 0; advances the datum counter either way.  The caller
subtracts it, so the data are recorded (for LOO) but not conditioned on."
  (let* ((vec (and (vectorp value) (not (stringp value))
                   (or (typep dist 'iid-dist)
                       (and (typep dist 'independent-dist)
                            (= (length value) (length (independent-dists dist)))))))
         (n (if vec (length value) 1))
         (start *obs-counter*)
         (total 0d0))
    (incf *obs-counter* n)
    (dolist (o *omit*)
      (let ((k (- o start)))
        (when (and (>= k 0) (< k n))
          (setf total
                ($+ total
                    (cond ((not vec) (%log-pdf-vn dist value))
                          ((typep dist 'iid-dist) (%log-pdf-vn (iid-base dist) (elt value k)))
                          (t (%log-pdf-vn (svref (independent-dists dist) k) (elt value k)))))))))
    total))

(defun observe (dist value)
  "Condition on VALUE having been observed from DIST."
  (ecase *algorithm*
    ((nil) value)
    (:enumerate
     (let ((w (density dist value)))
       (when (zerop w) (throw 'zero-probability nil))
       (setf *weight* (* *weight* w))
       value))
    ((:importance :lmh)
     (let ((lp (log-pdf dist value)))
       (unless lp (throw 'zero-probability nil))
       (incf *log-lik* (if *omit* (- lp (%omit-lp dist value)) lp))
       (when *pointwise* (%record-pointwise dist value lp))
       value))
    (:hmc (hmc-observe dist value))
    (:smc (smc-observe dist value))))

(defun constrain (test)
  "Hard condition: runs where TEST is false are discarded."
  (observe (flip (if test 1 0)) t))

(defmacro defquery (name lambda-list &body body)
  "A query is an ordinary function whose body uses SAMPLE and OBSERVE."
  `(defun ,name ,lambda-list ,@body))

;;; ------------------------------------------------------------------
;;; Distribution utilities: a distribution is an alist (value . probability)

(defun total (d) (reduce #'+ d :key #'cdr))

(defun normalize (d)
  (let ((s (total d)))
    (if (zerop s)
        nil
        (mapcar (lambda (e) (cons (car e) (/ (cdr e) s))) d))))

(defun collect (d &key (test 'equal))
  "Merge equal outcomes, adding probabilities; keeps first-seen order."
  (let ((h (make-hash-table :test test))
        (keys '()))
    (dolist (e d)
      (unless (nth-value 1 (gethash (car e) h))
        (push (car e) keys))
      (incf (gethash (car e) h 0) (cdr e)))
    (mapcar (lambda (k) (cons k (gethash k h))) (nreverse keys))))

(defun prob (pred d)
  (/ (reduce #'+ (remove-if-not (lambda (e) (funcall pred (car e))) d)
             :key #'cdr :initial-value 0)
     (total d)))

(defun expect (f d)
  (/ (reduce #'+ d :key (lambda (e) (* (funcall f (car e)) (cdr e))))
     (total d)))

(defun show (d &key sort-by)
  (let ((es (collect d)))
    (when sort-by (setf es (sort es sort-by :key #'car)))
    (dolist (e es)
      (format t "  ~14a ~10a ~6,2f%~%" (car e) (cdr e) (* 100 (float (cdr e)))))))

;;; ------------------------------------------------------------------
;;; :ENUMERATE -- exact inference by replay

(defun next-script (trace)
  "Odometer successor of a run's choices (TRACE is latest first), or :DONE."
  (loop for rest on trace
        for (i . n) = (car rest)
        when (< (1+ i) n)
          do (return (append (reverse (mapcar #'car (cdr rest)))
                             (list (1+ i))))
        finally (return :done)))

(defun enumerate-query (thunk)
  "Run THUNK once per path through its SAMPLE choices.  Returns (values
distribution evidence runs): the distribution is normalised over the runs that
survive OBSERVE, EVIDENCE is their total probability, RUNS counts replays."
  (let ((leaves '())
        (script '())
        (runs 0))
    (loop
      (incf runs)
      (let ((*algorithm* :enumerate) (*script* script) (*trace* '()) (*weight* 1))
        (let ((result (catch 'zero-probability
                        (handler-case (list (funcall thunk))
                          (not-positive-definite () nil)))))
          (when result
            (push (cons (car result) *weight*) leaves)))
        (setf script (next-script *trace*)))
      (when (eq script :done) (return)))
    (let* ((merged (collect (nreverse leaves)))
           (evidence (if merged (total merged) 0)))
      (values (normalize merged) evidence runs))))

;;; ------------------------------------------------------------------
;;; :IMPORTANCE -- likelihood weighting with the prior as proposal

(defun importance-query (thunk n)
  (let ((runs '()))
    (dotimes (i n)
      (declare (ignorable i))
      (let ((*algorithm* :importance) (*log-lik* 0d0))
        (let ((result (catch 'zero-probability
                        (handler-case (list (funcall thunk))
                          (not-positive-definite () nil)))))
          (when result
            (push (cons (car result) *log-lik*) runs)))))
    (when (null runs)
      (error "Every importance run had zero probability."))
    (let* ((m (reduce #'max runs :key #'cdr))
           (weighted (mapcar (lambda (r) (cons (car r) (exp (- (cdr r) m)))) runs)))
      (normalize (collect weighted)))))

;;; ------------------------------------------------------------------
;;; :LMH -- lightweight Metropolis-Hastings (Wingate, Stuhlmueller & Goodman
;;; 2011), as in mini-anglican.lisp

(defclass ptrace ()
  ((result    :initarg :result    :reader ptrace-result)
   (sites     :initarg :sites     :reader ptrace-sites)      ; address -> SITE
   (log-lik   :initarg :log-lik   :reader ptrace-log-lik)
   (log-ratio :initarg :log-ratio :reader ptrace-log-ratio)  ; prior ratios, see LMH-SITE
   (addresses :initform nil :accessor ptrace-addresses)     ; cached vector of addresses
   (pointwise :initarg :pointwise :initform nil :reader ptrace-pointwise))) ; log-lik of each datum, or NIL

(defun run-program (thunk reuse proposal kind scale &optional force)
  "Execute THUNK once.  Returns (values trace used): TRACE is NIL if the run has
zero probability; USED is :RW or :PRIOR, how the proposed site was changed."
  (let ((*algorithm* :lmh)
        (*sites* (make-hash-table :test #'equal))
        (*reuse* reuse)
        (*proposal* proposal)
        (*proposal-kind* kind)
        (*proposal-used* nil)
        (*force* force)
        (*pointwise* (and *collect-pointwise* (make-array 0 :adjustable t :fill-pointer t)))
        (*rw-scale* scale)
        (*site-counts* (make-hash-table :test #'eq))
        (*log-lik* 0d0)
        (*obs-counter* 0)
        (*log-ratio* 0d0))
    (let ((trace (catch 'zero-probability
                   (handler-case
                       (let ((result (funcall thunk)))
                         (make-instance 'ptrace :result result :sites *sites*
                                                :log-lik *log-lik*
                                                :log-ratio *log-ratio*
                                                :pointwise (and *pointwise* (copy-seq *pointwise*))))
                     (not-positive-definite () nil)))))
      (values trace *proposal-used*))))

(defun random-address (trace)
  "A uniformly chosen address of TRACE in constant time (the vector of
addresses is built once per trace that stays current)."
  (let ((addresses (or (ptrace-addresses trace)
                       (setf (ptrace-addresses trace)
                             (coerce (loop for a being the hash-keys of (ptrace-sites trace)
                                           collect a)
                                     'vector)))))
    (aref addresses (random (length addresses)))))

(defun lmh-step (thunk current rw-prob scale)
  "One Metropolis-Hastings step.  Picks an address uniformly, then moves it
locally with probability RW-PROB (if its distribution has a PROPOSE method) or
redraws it from its prior.  Returns (values next acceptance-probability
move-kind).  The acceptance probability is
  min(1, exp(LL' - LL + log|D| - log|D'| + LOG-RATIO'))
where LL is the log-likelihood, |D| the number of sites and LOG-RATIO' the
prior ratios of all reused and moved sites."
  (let ((n (hash-table-count (ptrace-sites current))))
    (when (zerop n)
      (return-from lmh-step (values current 1d0 nil)))
    (let ((kind (if (< (random 1d0) rw-prob) :rw :prior)))
      (multiple-value-bind (new used)
          (run-program thunk (ptrace-sites current) (random-address current) kind scale)
        (if (null new)
            (values current 0d0 used)
            (let* ((log-alpha (+ (* *beta* (- (ptrace-log-lik new) (ptrace-log-lik current)))
                                 (log (dbl n))
                                 (- (log (dbl (hash-table-count (ptrace-sites new)))))
                                 (ptrace-log-ratio new)))
                   (accept (if (>= log-alpha 0) 1d0 (exp log-alpha))))
              (values (if (< (random 1d0) accept) new current) accept used)))))))

(defun lmh-query (thunk samples burn-in thin init-tries rw-prob adapt target)
  "Returns (values samples statistics).  During burn-in, when ADAPT is true, the
random-walk step multiplier is tuned by stochastic approximation so that the
mean acceptance probability of random-walk moves approaches TARGET.  It is then
frozen, so the sampling phase is an ordinary fixed Markov chain."
  (let ((current (loop repeat init-tries
                       thereis (run-program thunk (make-hash-table :test #'equal)
                                            nil :prior 1d0)
                       finally (error "No initial trace with nonzero probability.")))
        (log-scale 0d0)
        (rw-n 0)
        (steps 0) (accepts 0d0)
        (rw-steps 0) (rw-accepts 0d0)
        (prior-steps 0) (prior-accepts 0d0) (pw '()))
    (labels ((advance (adapting counting)
               (multiple-value-bind (next accept used)
                   (lmh-step thunk current rw-prob (exp log-scale))
                 (setf current next)
                 (when (and adapting (eq used :rw))
                   (incf rw-n)
                   (incf log-scale (* (/ 1d0 (expt (+ rw-n 1) 0.6d0))
                                      (- accept target)))
                   (setf log-scale (max -7d0 (min 7d0 log-scale))))
                 (when counting
                   (incf steps)
                   (incf accepts accept)
                   (case used
                     (:rw    (incf rw-steps)    (incf rw-accepts accept))
                     (:prior (incf prior-steps) (incf prior-accepts accept)))))))
      (loop repeat burn-in do (advance adapt nil))
      (let ((results (loop repeat samples
                           do (loop repeat thin do (advance nil t))
                           collect (progn (when *collect-pointwise* (push (ptrace-pointwise current) pw))
                                          (ptrace-result current)))))
        (values results
                (list :acceptance (if (plusp steps) (/ accepts steps) 0d0)
                      :rw-steps rw-steps
                      :rw-acceptance (and (plusp rw-steps) (/ rw-accepts rw-steps))
                      :prior-steps prior-steps
                      :prior-acceptance (and (plusp prior-steps)
                                             (/ prior-accepts prior-steps))
                      :rw-scale (exp log-scale)
                      :pointwise (and *collect-pointwise* (reverse pw))))))))

;;; ------------------------------------------------------------------
;;; :HMC -- Hamiltonian Monte Carlo (Neal 2011; Hoffman & Gelman 2014)
;;; The query is run with every continuous site (see HMC-KIND) read from a
;;; vector Q of unconstrained coordinates.  The log-density of Q is the sum of
;;; the prior log-densities of all sites, the log-likelihood and the
;;; log-Jacobians.  Discrete sites and sites that HMC cannot move keep their
;;; current values during a trajectory.  A trajectory is the leapfrog
;;; integrator for a fixed number of steps from a momentum drawn from N(0, M),
;;; followed by a Metropolis accept/reject on the change in total energy.  So
;;; the chain is exact even though the gradient is only approximate; an
;;; inaccurate gradient lowers the acceptance rate and nothing else.
;;; The gradient is a function (LOG-DENSITY Q) -> vector; the default is central
;;; differences (FD-GRADIENT), so no model needs to be rewritten.
;;; After each trajectory the discrete sites are updated by single-site
;;; Metropolis-Hastings (DISCRETE-STEP); the two kernels both leave the target
;;; invariant, so their composition does too.
;;; A trajectory that changes the set of sites (a branch on a continuous value)
;;; is rejected like a divergence; that is exact but mixes poorly, so models for
;;; HMC should have a fixed set of continuous sites.
;;; Warm-up follows Stan: dual-averaging step-size adaptation and a diagonal
;;; mass matrix estimated in doubling windows.

(defun hmc-run (thunk mode ref &key u layout)
  "Run THUNK for HMC.  REF is the reference trace's sites (discrete values and
the structure come from it).  MODE is :SETUP (read the unconstrained
coordinates from REF; returns (values log-density (cons Q LAYOUT))), :EVAL (use
the coordinates U with the given LAYOUT; returns the log-density) or :FINAL
(like :EVAL, and returns the new trace as the second value).  The result is NIL
if the point is outside the support or the structure differs from LAYOUT."
  (let ((*algorithm* :hmc) (*hmc-mode* mode) (*hmc-ref* ref) (*hmc-u* u)
        (*hmc-layout* layout) (*hmc-pos* 0) (*hmc-lj* 0d0) (*hmc-ll* 0d0) (*obs-counter* 0)
        (*hmc-new-u* (make-array 0 :adjustable t :fill-pointer t))
        (*hmc-new-layout* '())
        (*hmc-sites* (and (eq mode :final) (make-hash-table :test #'equal)))
        (*pointwise* (and (eq mode :final) *collect-pointwise* (make-array 0 :adjustable t :fill-pointer t)))
        (*site-counts* (make-hash-table :test #'eq)))
    (let ((out (handler-case (catch 'hmc-bad (list (funcall thunk)))
                 (arithmetic-error () nil))))
      (cond ((null out) nil)
            ((and layout (/= *hmc-pos* (length layout))) nil)
            (t (values *hmc-lj*
                       (ecase mode
                         (:setup (cons (coerce *hmc-new-u* 'simple-vector)
                                       (coerce (reverse *hmc-new-layout*) 'simple-vector)))
                         (:eval nil)
                         (:final (make-instance 'ptrace :result (first out)
                                                        :sites *hmc-sites*
                                                        :log-lik *hmc-ll*
                                                        :log-ratio 0d0
                                                        :pointwise (and *pointwise* (copy-seq *pointwise*)))))))))))

(defun %log-pdf-vn (dist value)
  "LOG-PDF of DIST at VALUE; a vector node is turned into an array of nodes for a
distribution with no vector rule."
  (if (and (vnode-p value) (not (typep dist '(or mvn-dist iid-dist normal-vec-dist vec-dist))))
      (log-pdf dist (%scalarize value))
      (log-pdf dist value)))

(defun hmc-site (site-id dist)
  (let* ((addr (cons site-id (incf (gethash site-id *site-counts* 0))))
         (dim (hmc-dim dist))
         (old (gethash addr *hmc-ref*))
         (value nil))
    (when (and (or (null dim) (eq *hmc-mode* :setup))
               (not (and old (eq (site-kind old) (class-of dist)))))
      (throw 'hmc-bad nil))
    (cond ((null dim) (setf value (site-value old)))
          ((eq *hmc-mode* :setup)
           (setf value (site-value old))
           (let ((start (length *hmc-new-u*)))
             (dotimes (i dim) (vector-push-extend 0d0 *hmc-new-u*))
             (hmc-to-u dist value *hmc-new-u* start)
             (setf *hmc-lj* ($+ *hmc-lj* (nth-value 1 (hmc-from-u dist *hmc-new-u* start))))
             (push (list addr start dim) *hmc-new-layout*)))
          (t (let ((entry (and (< *hmc-pos* (length *hmc-layout*))
                               (svref *hmc-layout* *hmc-pos*))))
               (unless (and entry (equal (first entry) addr) (= (third entry) dim))
                 (throw 'hmc-bad nil))
               (incf *hmc-pos*)
               (multiple-value-bind (v jac) (hmc-from-u dist *hmc-u* (second entry))
                 (setf value v)
                 (setf *hmc-lj* ($+ *hmc-lj* jac))))))
    (let ((lp (%log-pdf-vn dist value)))
      (unless lp (throw 'hmc-bad nil))
      (setf *hmc-lj* ($+ *hmc-lj* lp))
      (when *hmc-sites*
        (setf (gethash addr *hmc-sites*)
              (make-instance 'site :value value :kind (class-of dist) :dist dist
                                   :log-prob lp :discrete (null dim))))
      value)))

(defun hmc-observe (dist value)
  (let ((lp (%log-pdf-vn dist value)))
    (unless lp (throw 'hmc-bad nil))
    (when *pointwise* (%record-pointwise dist value lp))
    (let ((lp* (if *omit* ($- lp (%omit-lp dist value)) lp)))
      (setf *hmc-ll* ($+ *hmc-ll* lp*)
            *hmc-lj* ($+ *hmc-lj* (if (= *beta* 1d0) lp* ($* *beta* lp*)))))
    value))

(defun fd-gradient (f q)
  "Central-difference gradient of F at the vector Q, step 1e-5 (1 + |q_i|), or
NIL if F is undefined at one of the points."
  (let* ((n (length q)) (g (make-array n)) (q (copy-seq q)))
    (dotimes (i n g)
      (let* ((qi (aref q i)) (h (* 1d-5 (max 1d0 (abs qi)))))
        (setf (aref q i) (+ qi h))
        (let ((fp (funcall f q)))
          (setf (aref q i) (- qi h))
          (let ((fm (funcall f q)))
            (setf (aref q i) qi)
            (unless (and fp fm) (return nil))
            (setf (aref g i) (/ (- fp fm) (* 2d0 h)))))))))

;;; Complex-step differentiation (Lyness and Moler 1967; Squire and Trapp 1998):
;;; for f analytic and real on the real axis, f'(x) = Im f(x + ih) / h up to
;;; O(h^2), with no subtraction, so h = 1e-20 gives the derivative to machine
;;; precision.  It needs a model written with functions that are analytic
;;; and complex-safe: arithmetic, EXP, LOG, SIN, ... and the $ operations,
;;; which compare and take ABS by real part.  CL's ABS, MAX, MIN, ZEROP and
;;; the comparison operators are not, on complex numbers.

(defun cs-gradient (f q)
  "Complex-step gradient of F at the vector Q: one evaluation of F per
coordinate.  F is given Q with one coordinate made complex and may return a
complex number, or NIL if it is undefined there."
  (let* ((n (length q)) (g (make-array n)) (q (copy-seq q)) (h 1d-20))
    (dotimes (i n g)
      (let ((qi (aref q i)))
        (setf (aref q i) (complex qi h))
        (let ((v (funcall f q)))
          (setf (aref q i) qi)
          (unless v (return nil))
          (setf (aref g i) (/ (imagpart v) h)))))))

(defun hmc-resolve-gradient (spec thunk trace)
  "The gradient function for SPEC: :VECTOR-REVERSE-MODE, :REVERSE-MODE,
:COMPLEX-STEP, :FINITE-DIFFERENCE, a function, or :AUTO.  :AUTO takes the first
of vector reverse-mode, reverse-mode and complex-step that runs and agrees with finite differences at
the initial point and at a perturbed point, and falls back to finite differences
(with a warning) if neither does."
  (case spec
    (:finite-difference #'fd-gradient)
    (:complex-step #'cs-gradient)
    (:reverse-mode #'ad-gradient)
    (:vector-reverse-mode #'vad-gradient)
    (:auto
     (multiple-value-bind (q lj-fn) (hmc-problem thunk trace)
       (if (or (null q) (zerop (length q)))
           #'vad-gradient
           (let ((points (list q (map 'simple-vector
                                      (lambda (x) (+ x (* 0.3d0 (standard-normal)))) q))))
             (flet ((agrees (engine)
                      (every (lambda (point)
                               (let ((g (handler-case (funcall engine lj-fn point) (error () nil)))
                                     (fd (fd-gradient lj-fn point)))
                                 (or (null fd)
                                     (and g (every (lambda (a b) (<= (abs (- a b)) (* 1d-4 (max 1d0 (abs b)))))
                                                   g fd)))))
                             points)))
               (cond ((agrees #'vad-gradient) #'vad-gradient)
                     ((agrees #'ad-gradient) #'ad-gradient)
                     ((agrees #'cs-gradient) #'cs-gradient)
                     (t (warn "HMC: neither reverse-mode nor complex-step differentiation works for ~
this model (does it use plain CL operations, ABS, MAX or comparisons on sampled values?  use the $ ~
operations: $+, $*, $exp, $abs, $<, ...); using finite differences.")
                        #'fd-gradient)))))))
    (t spec)))

(defun hmc-leapfrog (lj-fn grad-fn q p eps steps inv-mass)
  "STEPS leapfrog steps of size EPS.  Returns (values q p log-density), or NIL
if the trajectory leaves the support or the gradient fails."
  (let* ((d (length q)) (q (copy-seq q)) (p (copy-seq p))
         (g (funcall grad-fn q)))
    (unless g (return-from hmc-leapfrog nil))
    (dotimes (i d) (incf (aref p i) (* 0.5d0 eps (aref g i))))
    (dotimes (s steps)
      (dotimes (i d) (incf (aref q i) (* eps (aref inv-mass i) (aref p i))))
      (setf g (funcall grad-fn q))
      (unless g (return-from hmc-leapfrog nil))
      (let ((w (if (= s (1- steps)) (* 0.5d0 eps) eps)))
        (dotimes (i d) (incf (aref p i) (* w (aref g i))))))
    (let ((lj (funcall lj-fn q)))
      (and lj (values q p lj)))))

(defun hmc-kinetic (p inv-mass)
  (let ((k 0d0))
    (dotimes (i (length p) (* 0.5d0 k)) (incf k (* (aref inv-mass i) (square (aref p i)))))))

(defun square (x) (* x x))

(defun hmc-momentum (inv-mass)
  (let ((p (make-array (length inv-mass))))
    (dotimes (i (length p) p)
      (setf (aref p i) (/ (standard-normal) (sqrt (aref inv-mass i)))))))

(defun hmc-problem (thunk trace)
  "(values Q LOG-DENSITY-FUNCTION LOG-DENSITY LAYOUT) for the sites of TRACE,
or NIL if TRACE has zero density."
  (multiple-value-bind (lj0 aux) (hmc-run thunk :setup (ptrace-sites trace))
    (when lj0
      (let ((layout (cdr aux)) (ref (ptrace-sites trace)))
        (values (car aux)
                (lambda (q) (values (hmc-run thunk :eval ref :u q :layout layout)))
                lj0 layout)))))

(defun hmc-step (thunk current eps traj-len inv-mass gradient)
  "One HMC trajectory from the trace CURRENT.  Returns (values next
acceptance-statistic divergent-p leapfrog-steps q-after)."
  (multiple-value-bind (q0 lj-fn lj0 layout) (hmc-problem thunk current)
    (cond
      ((null q0) (values current 0d0 t 0 nil))
      ((zerop (length q0)) (values current 1d0 nil 0 q0))
      (t
       (let* ((p0 (hmc-momentum inv-mass))
              (steps (max 1 (min 256 (round (* (+ 0.8d0 (random 0.4d0)) traj-len) eps))))
              (grad (lambda (q) (funcall gradient lj-fn q))))
         (multiple-value-bind (q1 p1 lj1 h0 h1)
             (handler-case
                 (multiple-value-bind (q1 p1 lj1)
                     (hmc-leapfrog lj-fn grad q0 p0 eps steps inv-mass)
                   (if q1
                       (values q1 p1 lj1 (- (hmc-kinetic p0 inv-mass) lj0)
                               (- (hmc-kinetic p1 inv-mass) lj1))
                       nil))
               (arithmetic-error () nil))
           (declare (ignore p1 lj1))
           (if (null q1)
               (values current 0d0 t steps q0)
               (let* ((log-a (- h0 h1))
                      (accept (if (>= log-a 0d0) 1d0 (exp log-a))))
                 (if (and (< (random 1d0) accept)
                          (< (- h1 h0) 1000d0))
                     (multiple-value-bind (lj new)
                         (hmc-run thunk :final (ptrace-sites current) :u q1 :layout layout)
                       (if lj
                           (values new accept nil steps q1)
                           (values current 0d0 t steps q0)))
                     (values current accept (>= (- h1 h0) 1000d0) steps q0))))))))))

;;; ------------------------------------------------------------------
;;; :NUTS -- the No-U-Turn sampler (Hoffman and Gelman 2014), in the multinomial
;;; form of Betancourt (2017) that Stan uses.  A trajectory doubles in a random
;;; direction until the path starts to turn back on itself (the generalised
;;; no-U-turn criterion with the diagonal mass matrix) or reaches the maximum
;;; depth; the next state is drawn from all the points of the trajectory in
;;; proportion to exp(-energy), by biased progressive sampling at the top level
;;; and uniform progressive sampling inside subtrees.  It shares everything
;;; else with :HMC: the transforms, the gradient engines, the dual-averaging step
;;; size and the windowed mass matrix; only the trajectory differs.

(defstruct (nuts-state (:conc-name ns-))
  (q nil) (p nil) (g nil) (lj 0d0))

(defun %logaddexp (a b)
  (let ((m (max a b)))
    (if (= m most-negative-double-float) m (+ m (log (+ (exp (- a m)) (exp (- b m))))))))

(defun nuts-energy (st inv-mass)
  "log joint density of the state: log-density minus kinetic energy."
  (- (ns-lj st) (hmc-kinetic (ns-p st) inv-mass)))

(defun nuts-leapfrog (lj-fn grad-fn st eps inv-mass)
  "One leapfrog step of (signed) size EPS from ST, or NIL if it fails."
  (handler-case
      (let* ((d (length (ns-q st))) (p (copy-seq (ns-p st))) (q (copy-seq (ns-q st))))
        (dotimes (i d) (incf (aref p i) (* 0.5d0 eps (aref (ns-g st) i))))
        (dotimes (i d) (incf (aref q i) (* eps (aref inv-mass i) (aref p i))))
        (let ((g (funcall grad-fn q)) (lj (funcall lj-fn q)))
          (when (and g lj)
            (dotimes (i d) (incf (aref p i) (* 0.5d0 eps (aref g i))))
            (make-nuts-state :q q :p p :g g :lj lj))))
    (arithmetic-error () nil)))

(defun nuts-turning-p (p-left p-right rho inv-mass)
  "True if the trajectory with end momenta P-LEFT and P-RIGHT and total momentum
RHO has started to turn: a velocity at an end points against the sum."
  (let ((a 0d0) (b 0d0))
    (dotimes (i (length rho))
      (incf a (* (aref inv-mass i) (aref p-left i) (aref rho i)))
      (incf b (* (aref inv-mass i) (aref p-right i) (aref rho i))))
    (not (and (> a 0d0) (> b 0d0)))))

(defun nuts-add (a b) (map 'simple-vector #'+ a b))

(defun nuts-subtree-turning-p (direction init-l init-r rho-init final-l final-r rho-final inv-mass)
  "Stan's extra criteria when two subtrees are merged: the trajectory made of
the first subtree and the first point of the second must not turn, nor the
second subtree with the last point of the first.  INIT is the subtree (or the
whole trajectory so far) built first, FINAL the one added in DIRECTION; both
are given by their end states in time order and their total momenta."
  (let* ((plus (plusp direction))
         (far-init (if plus init-l init-r)) (near-init (if plus init-r init-l))
         (near-final (if plus final-l final-r)) (far-final (if plus final-r final-l)))
    (or (nuts-turning-p (ns-p far-init) (ns-p near-final)
                        (nuts-add rho-init (ns-p near-final)) inv-mass)
        (nuts-turning-p (ns-p near-init) (ns-p far-final)
                        (nuts-add rho-final (ns-p near-init)) inv-mass))))

(defun nuts-build-tree (lj-fn grad-fn st direction depth eps h0 inv-mass)
  "A subtree of 2^DEPTH points continuing from ST in DIRECTION (+1 or -1).
Returns (values left right proposal log-weight rho valid accept-sum n divergent),
where LEFT and RIGHT are the end states in time order and PROPOSAL a point drawn
from the subtree in proportion to its weight."
  (if (zerop depth)
      (let ((new (nuts-leapfrog lj-fn grad-fn st (* direction eps) inv-mass)))
        (if (null new)
            (values st st st most-negative-double-float (ns-p st) nil 0d0 1 t)
            (let* ((h (handler-case (nuts-energy new inv-mass) (arithmetic-error () nil)))
                   (dh (and h (- h h0))))
              (if (or (null dh) (/= dh dh) (< dh -1000d0))
                  (values new new new most-negative-double-float (ns-p new) nil 0d0 1 t)
                  (values new new new dh (ns-p new) t (if (>= dh 0d0) 1d0 (exp dh)) 1 nil)))))
      (multiple-value-bind (l1 r1 prop1 w1 rho1 valid1 acc1 n1 div1)
          (nuts-build-tree lj-fn grad-fn st direction (1- depth) eps h0 inv-mass)
        (if (not valid1)
            (values l1 r1 prop1 w1 rho1 nil acc1 n1 div1)
            (multiple-value-bind (l2 r2 prop2 w2 rho2 valid2 acc2 n2 div2)
                (nuts-build-tree lj-fn grad-fn (if (plusp direction) r1 l1) direction
                                 (1- depth) eps h0 inv-mass)
              (let* ((acc (+ acc1 acc2)) (n (+ n1 n2)) (div (or div1 div2)))
                (if (not valid2)
                    (values l1 r2 prop1 w1 rho1 nil acc n div)
                    (let* ((w (%logaddexp w1 w2))
                           (prop (if (< (log (random 1d0)) (- w2 w)) prop2 prop1))
                           (rho (nuts-add rho1 rho2))
                           (left (if (plusp direction) l1 l2)) (right (if (plusp direction) r2 r1))
                           (rho-left (if (plusp direction) rho1 rho2))
                           (rho-right (if (plusp direction) rho2 rho1)))
                      (declare (ignorable rho-left rho-right))
                      (values left right prop w rho
                              (not (or (nuts-turning-p (ns-p left) (ns-p right) rho inv-mass)
                                       (nuts-subtree-turning-p direction l1 r1 rho1 l2 r2 rho2 inv-mass)))
                              acc n div)))))))))

(defun nuts-step (thunk current eps max-depth inv-mass gradient)
  "One NUTS transition from the trace CURRENT.  Returns (values next
acceptance-statistic divergent-p leapfrog-steps q-after), like HMC-STEP."
  (multiple-value-bind (q0 lj-fn lj0 layout) (hmc-problem thunk current)
    (cond
      ((null q0) (values current 0d0 t 0 nil))
      ((zerop (length q0)) (values current 1d0 nil 0 q0))
      (t
       (let* ((grad (lambda (q) (funcall gradient lj-fn q)))
              (g0 (handler-case (funcall grad q0) (arithmetic-error () nil))))
         (if (null g0)
             (values current 0d0 t 0 q0)
             (let* ((s0 (make-nuts-state :q q0 :p (hmc-momentum inv-mass) :g g0 :lj lj0))
                    (h0 (nuts-energy s0 inv-mass))
                    (left s0) (right s0) (proposal s0)
                    (log-w 0d0) (rho (copy-seq (ns-p s0)))
                    (acc 0d0) (n 0) (divergent nil))
               (dotimes (depth max-depth)
                 (let ((direction (if (< (random 1d0) 0.5d0) 1 -1)))
                   (multiple-value-bind (l r prop w rho2 valid a k div)
                       (nuts-build-tree lj-fn grad (if (plusp direction) right left)
                                        direction depth eps h0 inv-mass)
                     (incf acc a) (incf n k) (when div (setf divergent t))
                     (unless valid (return))
                     (let ((old-left left) (old-right right) (old-rho rho))
                       (if (plusp direction) (setf right r) (setf left l))
                       (when (< (log (random 1d0)) (- w log-w)) (setf proposal prop))
                       (setf log-w (%logaddexp log-w w)
                             rho (nuts-add rho rho2))
                       (when (or (nuts-turning-p (ns-p left) (ns-p right) rho inv-mass)
                                 (nuts-subtree-turning-p direction old-left old-right old-rho l r rho2 inv-mass))
                         (return))))))
               (let ((stat (if (plusp n) (/ acc n) 0d0)))
                 (if (eq proposal s0)
                     (values current stat divergent n q0)
                     (multiple-value-bind (lj new)
                         (hmc-run thunk :final (ptrace-sites current) :u (ns-q proposal) :layout layout)
                       (if lj
                           (values new stat divergent n (ns-q proposal))
                           (values current 0d0 t n q0))))))))))))

(defun hmc-trial-ratio (thunk current eps inv-mass gradient)
  (handler-case (hmc-trial-ratio-1 thunk current eps inv-mass gradient)
    (arithmetic-error () 0d0)))

(defun hmc-trial-ratio-1 (thunk current eps inv-mass gradient)
  "Acceptance probability of a single leapfrog step of size EPS from CURRENT,
used to find a starting step size."
  (multiple-value-bind (q0 lj-fn lj0) (hmc-problem thunk current)
    (if (or (null q0) (zerop (length q0)))
        1d0
        (let ((p0 (hmc-momentum inv-mass)))
          (multiple-value-bind (q1 p1 lj1)
              (handler-case
                  (hmc-leapfrog lj-fn (lambda (q) (funcall gradient lj-fn q)) q0 p0 eps 1 inv-mass)
                (arithmetic-error () nil))
            (if q1
                (let ((log-a (- (- (hmc-kinetic p0 inv-mass) lj0)
                                (- (hmc-kinetic p1 inv-mass) lj1))))
                  (if (>= log-a 0d0) 1d0 (exp log-a)))
                0d0))))))

(defun hmc-find-step-size (thunk current inv-mass gradient)
  "Double or halve EPS until one leapfrog step's acceptance crosses 1/2
(Hoffman and Gelman 2014, Algorithm 4)."
  (let* ((eps 0.1d0)
         (a (if (> (hmc-trial-ratio thunk current eps inv-mass gradient) 0.5d0) 1 -1)))
    (loop repeat 40
          do (let ((r (hmc-trial-ratio thunk current eps inv-mass gradient)))
               (unless (if (plusp a) (> r 0.5d0) (< r 0.5d0)) (return))
               (setf eps (if (plusp a) (* eps 2d0) (/ eps 2d0)))))
    (max 1d-6 (min 5d0 eps))))

(defun hmc-window-ends (burn-in)
  "Ends of the doubling windows in which the mass matrix is estimated."
  (when (>= burn-in 20)
    (let* ((init (floor (* 0.15d0 burn-in))) (term (floor (* 0.1d0 burn-in)))
           (limit (- burn-in term)) (w (max 10 (floor burn-in 40))) (pos init) (ends '()))
      (loop while (< pos limit)
            do (let ((end (+ pos w)))
                 (when (> (+ end (* 2 w)) limit) (setf end limit))
                 (push end ends)
                 (setf pos end w (* 2 w))))
      (nreverse ends))))

(defun hmc-discrete-addresses (trace)
  (loop for a being the hash-keys of (ptrace-sites trace) using (hash-value s)
        when (site-discrete s) collect a))

(defun %same-structure-p (a b)
  (let ((sa (ptrace-sites a)) (sb (ptrace-sites b)))
    (and (= (hash-table-count sa) (hash-table-count sb))
         (loop for k being the hash-keys of sa using (hash-value s)
               always (let ((o (gethash k sb))) (and o (eq (site-kind o) (site-kind s))))))))

(defun gibbs-site-step (thunk current addr)
  "A Gibbs update of the discrete site ADDR of the trace CURRENT: its value is
drawn from the exact conditional distribution given every other site, found by
running the query once for each value in the site's finite support with the
other sites held.  Returns the new trace, or NIL if the update does not apply (the
distribution has no finite support, or changing the value changes which sites
exist), in which case the caller does a Metropolis-Hastings step instead."
  (let* ((site (gethash addr (ptrace-sites current)))
         (dist (and site (site-dist site)))
         (sup (and dist (handler-case (support dist) (error () nil)))))
    (when (and sup (null (cdr sup)))
      (return-from gibbs-site-step current))
    (when (and sup (cdr sup))
      (let ((candidates '()))
        (dolist (e sup)
          (let ((tr (run-program thunk (ptrace-sites current) nil :prior 1d0 (cons addr (car e)))))
            (when tr
              (unless (%same-structure-p tr current) (return-from gibbs-site-step nil))
              (push (cons tr (+ (* *beta* (- (ptrace-log-lik tr) (ptrace-log-lik current)))
                                (ptrace-log-ratio tr)))
                    candidates))))
        (when candidates
          (let* ((m (reduce #'max candidates :key #'cdr))
                 (ws (mapcar (lambda (c) (exp (- (cdr c) m))) candidates))
                 (u (* (random 1d0) (reduce #'+ ws))))
            (loop for c in candidates for w in ws
                  do (decf u w)
                     (when (<= u 0d0) (return-from gibbs-site-step (car c))))
            (car (first candidates))))))))

;;; ------------------------------------------------------------------
;;; Gibbs update of a continuous site with a conjugate full conditional.
;;; The full conditional of a site, as a function of its value x, is the log
;;; joint density: the site's prior, the priors of the sites that depend on it
;;; and the likelihood.  GIBBS-SITE-STEP gets such values by replay (forcing x),
;;; and for a continuous site the same replay recognises a conjugate model
;;; without looking at the program: if the prior is normal and the log
;;; conditional is a quadratic in x, the conditional is normal; if the prior is
;;; gamma (or exponential) and it is a*log x + b*x, the conditional is gamma;
;;; inverse-gamma with a*log x + b/x; beta with a*log x + b*log(1-x).  The two
;;; coefficients are fitted from two replays and checked at two more points, so
;;; a model that is not conjugate in this site is not mistaken for one (it is
;;; left to Metropolis-Hastings, and not tried again in the same run).

(defvar *conjugate-failures* nil)  ; hash table: addresses that were not conjugate

(defun %conjugate-family (dist)
  (typecase dist
    (normal-dist :normal)
    (gamma-dist :gamma)
    (exponential-dist :gamma)
    (inverse-gamma-dist :inverse-gamma)
    (beta-dist :beta)
    (t nil)))

(defun %conjugate-basis (family x0 dist)
  "(values fit-points check-points basis) for FAMILY around the current value X0.
BASIS maps a value to the two features whose coefficients are fitted."
  (ecase family
    (:normal (let ((sg (sigma dist)))
               (values (list (- x0 sg) (+ x0 sg)) (list (+ x0 (* 2.5d0 sg)) (- x0 (* 1.7d0 sg)))
                       (lambda (x) (let ((u (- x x0))) (list u (* u u)))))))
    (:gamma (values (list (* 2d0 x0) (* 0.5d0 x0)) (list (* 3.1d0 x0) (* 0.37d0 x0))
                    (lambda (x) (list (- (log x) (log x0)) (- x x0)))))
    (:inverse-gamma (values (list (* 2d0 x0) (* 0.5d0 x0)) (list (* 3.1d0 x0) (* 0.37d0 x0))
                            (lambda (x) (list (- (log x) (log x0)) (- (/ 1d0 x) (/ 1d0 x0))))))
    (:beta (values (list (+ x0 (* 0.5d0 (- 1d0 x0))) (* 0.5d0 x0))
                   (list (+ x0 (* 0.8d0 (- 1d0 x0))) (* 0.3d0 x0))
                   (lambda (x) (list (- (log x) (log x0)) (- (log (- 1d0 x)) (log (- 1d0 x0)))))))))

(defun conjugate-site-step (thunk current addr)
  "A Gibbs update of the continuous site ADDR of CURRENT from its full
conditional, if the site is conjugate in the sense above; NIL otherwise."
  (let* ((site (gethash addr (ptrace-sites current)))
         (dist (and site (not (site-discrete site)) (site-dist site)))
         (family (and dist (%conjugate-family dist)))
         (x0 (and family (site-value site))))
    (when (or (null family) (not (realp x0))
              (and *conjugate-failures* (gethash addr *conjugate-failures*)))
      (return-from conjugate-site-step nil))
    (flet ((fail () (when *conjugate-failures* (setf (gethash addr *conjugate-failures*) t))
             (return-from conjugate-site-step nil))
           (f-at (x)
             (let ((tr (run-program thunk (ptrace-sites current) nil :prior 1d0 (cons addr x))))
               (and tr (%same-structure-p tr current)
                    (+ (* *beta* (- (ptrace-log-lik tr) (ptrace-log-lik current))) (ptrace-log-ratio tr))))))
      (when (or (and (eq family :beta) (not (< 0d0 x0 1d0)))
                (and (member family '(:gamma :inverse-gamma)) (not (> x0 0d0))))
        (return-from conjugate-site-step nil))
      (multiple-value-bind (fit-pts check-pts basis) (%conjugate-basis family x0 dist)
        (let* ((fs (mapcar #'f-at fit-pts)))
          (when (some #'null fs) (fail))
          (let* ((r1 (funcall basis (first fit-pts))) (r2 (funcall basis (second fit-pts)))
                 (det (- (* (first r1) (second r2)) (* (second r1) (first r2)))))
            (when (< (abs det) 1d-300) (fail))
            (let* ((c1 (/ (- (* (first fs) (second r2)) (* (second fs) (second r1))) det))
                   (c2 (/ (- (* (second fs) (first r1)) (* (first fs) (first r2))) det)))
              (dolist (x check-pts)
                (let ((f (f-at x)))
                  (unless f (fail))
                  (let* ((r (funcall basis x)) (pred (+ (* c1 (first r)) (* c2 (second r)))))
                    (unless (<= (abs (- f pred)) (* 1d-6 (+ 1d0 (abs f) (abs pred))))
                      (fail)))))
              (let ((new-x
                      (ecase family
                        (:normal (let ((prec (* -2d0 c2)))
                                   (unless (> prec 0d0) (fail))
                                   (+ x0 (/ c1 prec) (/ (standard-normal) (sqrt prec)))))
                        (:gamma (let ((a (+ c1 1d0)) (b (- c2)))
                                  (unless (and (> a 0d0) (> b 0d0)) (fail))
                                  (draw (gamma a b))))
                        (:inverse-gamma (let ((a (- (+ c1 1d0))) (b (- c2)))
                                          (unless (and (> a 0d0) (> b 0d0)) (fail))
                                          (draw (inverse-gamma a b))))
                        (:beta (let ((a (+ c1 1d0)) (b (+ c2 1d0)))
                                 (unless (and (> a 0d0) (> b 0d0)) (fail))
                                 (draw (beta a b)))))))
                (let ((tr (run-program thunk (ptrace-sites current) nil :prior 1d0 (cons addr new-x))))
                  (if (and tr (%same-structure-p tr current)) tr (fail)))))))))))

(defun discrete-step (thunk current rw-prob)
  "A Metropolis-Hastings step on one uniformly chosen discrete site."
  (let ((addrs (hmc-discrete-addresses current)))
    (if (null addrs)
        current
        (let* ((nd (length addrs)) (addr (nth (random nd) addrs))
               (kind (if (< (random 1d0) rw-prob) :rw :prior))
               (gibbs (gibbs-site-step thunk current addr)))
          (when gibbs (return-from discrete-step gibbs))
          (let ((new (run-program thunk (ptrace-sites current) addr kind 1d0)))
            (if (or (null new)
                    (not (let ((s (gethash addr (ptrace-sites new)))) (and s (site-discrete s)))))
                current
                (let* ((nd2 (length (hmc-discrete-addresses new)))
                       (log-alpha (+ (* *beta* (- (ptrace-log-lik new) (ptrace-log-lik current)))
                                     (log (dbl nd)) (- (log (dbl nd2)))
                                     (ptrace-log-ratio new))))
                  (if (or (>= log-alpha 0d0) (< (random 1d0) (exp log-alpha)))
                      new
                      current))))))))

(defun gibbs-query (thunk samples burn-in thin init-tries rw-prob &optional (conjugate t))
  "Returns (values samples statistics).  One iteration is a Gibbs update of every
discrete site with a finite support and, if CONJUGATE, of every continuous site
whose full conditional is recognised as normal, gamma, inverse-gamma or beta
(see CONJUGATE-SITE-STEP); the sites for which that does not apply get a
Metropolis-Hastings step each."
  (let ((current (loop repeat init-tries
                       thereis (run-program thunk (make-hash-table :test #'equal) nil :prior 1d0)
                       finally (error "No initial trace with nonzero probability.")))
        (*conjugate-failures* (make-hash-table :test #'equal))
        (gibbs-updates 0) (conjugate-updates 0) (fallbacks 0) (pw '()))
    (flet ((sweep ()
             (let ((others 0))
               (loop for addr in (hmc-discrete-addresses current)
                     do (when (gethash addr (ptrace-sites current))
                          (let ((g (gibbs-site-step thunk current addr)))
                            (cond (g (setf current g) (incf gibbs-updates))
                                  (t (incf fallbacks) (incf others))))))
               (loop for addr in (loop for a being the hash-keys of (ptrace-sites current)
                                         using (hash-value st)
                                       unless (site-discrete st) collect a)
                     do (let ((g (and conjugate (gethash addr (ptrace-sites current))
                                      (conjugate-site-step thunk current addr))))
                          (cond (g (setf current g) (incf conjugate-updates))
                                (t (incf others)))))
               (dotimes (i others)
                 (setf current (lmh-step thunk current rw-prob 1d0))))))
      (loop repeat burn-in do (sweep))
      (let ((results (loop repeat samples
                           do (loop repeat thin do (sweep))
                           collect (progn (when *collect-pointwise* (push (ptrace-pointwise current) pw))
                                          (ptrace-result current)))))
        (values results
                (append (list :gibbs-updates gibbs-updates :conjugate-updates conjugate-updates
                              :fallback-updates fallbacks)
                        (when *collect-pointwise* (list :pointwise (reverse pw)))))))))

(defun hmc-query (thunk samples burn-in thin init-tries delta traj-len gradient-spec adapt
                  &optional (sampler :hmc) (max-depth 10) start)
  "Returns (values samples statistics).  See the comment at the top of this
section.  DELTA is the target acceptance statistic of the step-size adaptation.
START, if given, is (list TRACE INVERSE-MASS), as from ADVI-START."
  (let* ((current (or (first start)
                      (loop repeat init-tries
                        thereis (let ((tr (run-program thunk (make-hash-table :test #'equal)
                                                       nil :prior 1d0)))
                                  (and tr (hmc-problem thunk tr) tr))
                        finally (error "No initial trace with nonzero probability."))))
         (gradient (hmc-resolve-gradient gradient-spec thunk current))
         (q-init (hmc-problem thunk current))
         (d (length q-init))
         (inv-mass (if (and (second start) (= (length (second start)) d))
                       (copy-seq (second start))
                       (make-array d :initial-element 1d0)))
         (eps (if (and adapt (plusp d)) (hmc-find-step-size thunk current inv-mass gradient) 0.1d0))
         (windows (and adapt (plusp d) (hmc-window-ends burn-in)))
         (window-start (floor (* 0.15d0 burn-in)))
         (collected '())
         ;; dual averaging
         (mu (log (* 10d0 eps))) (hbar 0d0) (log-eps (log eps)) (log-eps-bar 0d0) (m 0)
         (iteration 0)
         (accept-sum 0d0) (steps-sum 0) (n-count 0) (divergences 0) (pw '()))
    (labels ((take-step (e)
               (if (eq sampler :nuts)
                   (nuts-step thunk current e max-depth inv-mass gradient)
                   (hmc-step thunk current e traj-len inv-mass gradient)))
             (discrete-moves ()
               (let ((nd (length (hmc-discrete-addresses current))))
                 (dotimes (i nd) (setf current (discrete-step thunk current 0.5d0)))))
             (restart-dual-averaging ()
               (setf eps (hmc-find-step-size thunk current inv-mass gradient)
                     mu (log (* 10d0 eps)) hbar 0d0 log-eps (log eps)
                     log-eps-bar 0d0 m 0))
             (update-mass ()
               (let* ((qs (remove-if-not (lambda (q) (= (length q) d)) collected))
                      (n (length qs)))
                 (when (>= n 10)
                   (dotimes (i d)
                     (let* ((mean (/ (reduce #'+ qs :key (lambda (q) (aref q i))) n))
                            (var (/ (reduce #'+ qs :key (lambda (q) (square (- (aref q i) mean))))
                                    (1- n))))
                       (setf (aref inv-mass i)
                             (+ (* (/ n (+ n 5d0)) var) (* 1d-3 (/ 5d0 (+ n 5d0))))))))
                 (setf collected '())
                 (restart-dual-averaging)))
             (warmup-step ()
               (multiple-value-bind (next stat divergent steps qafter)
                   (take-step (max 1d-8 (min 10d0 (exp log-eps))))
                 (declare (ignore steps))
                 (setf current next)
                 (when (plusp d)
                   (when divergent (setf stat 0d0))
                   (incf m)
                   (setf hbar (+ (* (- 1d0 (/ 1d0 (+ m 10))) hbar)
                                 (/ (- delta (min 1d0 stat)) (+ m 10))))
                   (setf log-eps (- mu (* (/ (sqrt m) 0.05d0) hbar)))
                   (let ((eta (expt m -0.75d0)))
                     (setf log-eps-bar (+ (* eta log-eps) (* (- 1d0 eta) log-eps-bar)))))
                 (when (and windows qafter (>= iteration window-start)
                            (< iteration (car (last windows))))
                   (push qafter collected))
                 (discrete-moves)))
             (sampling-step ()
               (multiple-value-bind (next stat divergent steps)
                   (take-step eps)
                 (setf current next)
                 (incf n-count) (incf accept-sum stat) (incf steps-sum steps)
                 (when divergent (incf divergences))
                 (discrete-moves))))
      (dotimes (i burn-in)
        (setf iteration i)
        (if adapt (warmup-step) (sampling-step))
        (when (and windows (= (1+ i) (car windows)))
          (pop windows)
          (update-mass)))
      (when (and adapt (plusp d) (plusp burn-in))
        (setf eps (exp log-eps-bar)))
      (setf n-count 0 accept-sum 0d0 steps-sum 0 divergences 0)
      (let ((results (loop repeat samples
                           do (loop repeat thin do (sampling-step))
                           collect (progn (when *collect-pointwise* (push (ptrace-pointwise current) pw))
                                          (ptrace-result current)))))
        (values results
                (list :acceptance (if (plusp n-count) (/ accept-sum n-count) 0d0)
                      :step-size eps
                      :leapfrog-steps (if (plusp n-count) (/ steps-sum (dbl n-count)) 0d0)
                      :divergences divergences
                      :dimension d
                      :gradient (cond ((eq gradient #'vad-gradient) :vector-reverse-mode)
                                      ((eq gradient #'ad-gradient) :reverse-mode)
                                      ((eq gradient #'cs-gradient) :complex-step)
                                      ((eq gradient #'fd-gradient) :finite-difference)
                                      (t :custom))
                      :inverse-mass (copy-seq inv-mass)
                      :pointwise (and *collect-pointwise* (reverse pw))))))))


;;; ------------------------------------------------------------------
;;; :SMC -- sequential Monte Carlo
;;; N particles are advanced together from one OBSERVE to the next.  At each
;;; observation a particle's weight is multiplied by the likelihood of the data;
;;; when the effective sample size falls below a threshold the particles are
;;; resampled, so that effort concentrates on likely histories.  A particle is
;;; just the list of its choices so far: to advance it, the query is rerun, the
;;; recorded choices are replayed, and new choices are drawn after them.  This
;;; needs the same replay safety as :ENUMERATE, and every particle must make the
;;; same number of OBSERVE calls.

(defclass particle ()
  ((choices :initarg :choices :reader particle-choices)
   (passed  :initarg :passed  :reader particle-passed)   ; observes accounted for
   (weight  :initarg :weight  :accessor particle-weight) ; normalised, linear scale
   (result  :initarg :result  :initform nil :reader particle-result)))

(defun advance-particle (thunk p)
  "Run P to its next OBSERVE or to the end.  Returns (values new-particle status
increment): STATUS is :PAUSED, with INCREMENT the log-density of the
observation (or :DEAD), or :FINISHED."
  (let* ((*algorithm* :smc)
         (*replay* (particle-choices p))
         (*choices* '())
         (*passed* (particle-passed p))
         (*observe-count* 0)
         (outcome (catch 'smc-pause
                    ;; A run that fails with a non-positive-definite matrix has
                    ;; probability zero: the particle is dead.
                    (handler-case (list :finished (funcall thunk) (reverse *choices*))
                      (not-positive-definite ()
                        (list :dead (reverse *choices*)))))))
    (ecase (first outcome)
      (:dead
       (values (make-instance 'particle :choices (second outcome)
                                        :passed (1+ (particle-passed p))
                                        :weight 0d0)
               :paused :dead))
      (:paused
       (values (make-instance 'particle :choices (second outcome)
                                        :passed (1+ (particle-passed p))
                                        :weight (particle-weight p))
               :paused (third outcome)))
      (:finished
       (values (make-instance 'particle :choices (third outcome)
                                        :passed (particle-passed p)
                                        :weight (particle-weight p)
                                        :result (second outcome))
               :finished nil)))))

(defun systematic-resample (particles)
  "Low-variance resampling by weight.  Returns N particles of equal weight."
  (let* ((ps (coerce particles 'vector))
         (n (length ps))
         (u (/ (random 1d0) n))
         (i 0)
         (cumulative (particle-weight (aref ps 0)))
         (chosen '()))
    (dotimes (j n)
      (let ((target (+ u (/ j (dbl n)))))
        (loop while (and (< cumulative target) (< i (1- n)))
              do (incf i)
                 (incf cumulative (particle-weight (aref ps i))))
        (push (aref ps i) chosen)))
    (mapcar (lambda (p)
              (make-instance 'particle :choices (particle-choices p)
                                       :passed (particle-passed p)
                                       :weight (/ 1d0 n)
                                       :result (particle-result p)))
            (nreverse chosen))))

(defun count-observes (thunk)
  "The number of OBSERVE calls in one forward run of THUNK.  Every particle must
make this many, so the last observation can be recognised in advance."
  (dotimes (try 1000 (error "COUNT-OBSERVES: 1000 forward runs all failed with a non-positive-definite matrix"))
    (let ((*algorithm* :smc) (*replay* '()) (*choices* '())
          (*passed* most-positive-fixnum) (*observe-count* 0))
      (handler-case (progn (funcall thunk) (return *observe-count*))
        (not-positive-definite () nil)))))

(defun with-choices (p choices)
  (make-instance 'particle :choices choices :passed (particle-passed p)
                           :weight (particle-weight p)))

(defun reweight (advanced outcomes)
  "Multiply the weight of each particle by the likelihood of the observation it
has just reached and renormalise.  Returns the log of the mean incremental
weight, the evidence increment."
  (let* ((lps (mapcar (lambda (o) (let ((inc (third o))) (if (eq inc :dead) nil inc)))
                      outcomes))
         (live (loop for p in advanced for lp in lps
                     when (and lp (plusp (particle-weight p))) collect lp)))
    (when (null live)
      (error "Every particle has probability zero after an OBSERVE."))
    (let* ((m (reduce #'max live))
           (raw (mapcar (lambda (p lp)
                          (if (and lp (plusp (particle-weight p)))
                              (* (particle-weight p) (exp (- lp m)))
                              0d0))
                        advanced lps))
           (sum (reduce #'+ raw)))
      (loop for p in advanced for r in raw
            do (setf (particle-weight p) (/ r sum)))
      (+ m (log sum)))))

(defun conditional-resample (particles)
  "Conditional multinomial resampling for conditional SMC: slot 0, the
reference particle, is kept; the other N-1 slots are drawn by weight from all N."
  (let* ((ps (coerce particles 'vector))
         (n (length ps))
         (cumulative (let ((acc 0d0))
                       (map 'vector (lambda (p) (incf acc (particle-weight p))) ps))))
    (flet ((copy (p) (make-instance 'particle :choices (particle-choices p)
                                              :passed (particle-passed p)
                                              :weight (/ 1d0 n))))
      (cons (copy (aref ps 0))
            (loop repeat (1- n)
                  collect (let ((u (* (random 1d0) (aref cumulative (1- n)))))
                            (copy (aref ps (or (position-if (lambda (c) (< u c))
                                                            cumulative)
                                               (1- n))))))))))

(defun select-particle (particles)
  "Draw one particle with probability proportional to its weight."
  (let ((u (* (random 1d0) (reduce #'+ particles :key #'particle-weight)))
        (acc 0d0))
    (dolist (p particles (car (last particles)))
      (incf acc (particle-weight p))
      (when (< u acc) (return p)))))

(defun smc-run (thunk n threshold &key reference)
  "Run SMC with N particles, or conditional SMC if REFERENCE (a finished
particle) is given: then slot 0 follows the reference's recorded choices and
survives every resampling.  There is no resampling after the last observation.
Returns (values finished-particles log-evidence)."
  (let* ((k (count-observes thunk))
         (full (and reference (particle-choices reference)))
         (particles (loop repeat n
                          collect (make-instance 'particle :choices '() :passed 0
                                                           :weight (/ 1d0 n))))
         (log-z 0d0))
    (flet ((advance-all (ps)
             (loop for p in ps for i from 0
                   collect (multiple-value-list
                            (advance-particle
                             thunk (if (and reference (= i 0)) (with-choices p full) p))))))
      (dotimes (stage k)
        (let* ((outcomes (advance-all particles))
               (advanced (mapcar #'first outcomes)))
          (when (some (lambda (o) (eq (second o) :finished)) outcomes)
            (error "Particles disagree on the number of OBSERVE calls."))
          (incf log-z (reweight advanced outcomes))
          (setf particles
                (cond ((= stage (1- k)) advanced)
                      (reference (conditional-resample advanced))
                      ((< (/ 1d0 (reduce #'+ advanced
                                         :key (lambda (p) (expt (particle-weight p) 2))))
                          (* threshold n))
                       (systematic-resample advanced))
                      (t advanced)))))
      (let ((outcomes (advance-all particles)))
        ;; a particle whose run ended in a non-positive-definite matrix is dead
        (flet ((dead-p (o) (and (eq (second o) :paused) (eq (third o) :dead))))
          (unless (every (lambda (o) (or (eq (second o) :finished) (dead-p o))) outcomes)
            (error "Particles disagree on the number of OBSERVE calls."))
          (let ((finished (mapcar #'first outcomes)))
            (loop for o in outcomes for p in finished when (dead-p o) do (setf (particle-weight p) 0d0))
            (let ((total (reduce #'+ finished :key #'particle-weight)))
              (unless (plusp total) (error "Every particle has probability zero after an OBSERVE."))
              (unless (= total 1d0)
                (incf log-z (log total))
                (dolist (p finished) (setf (particle-weight p) (/ (particle-weight p) total)))))
            (values finished log-z)))))))

(defun smc-query (thunk n threshold)
  "Returns (values distribution log-evidence)."
  (multiple-value-bind (particles log-z) (smc-run thunk n threshold)
    (values (normalize (collect (mapcar (lambda (p)
                                          (cons (particle-result p) (particle-weight p)))
                                        particles)))
            log-z)))

;;; ------------------------------------------------------------------
;;; :TSMC -- tempered SMC (Del Moral, Doucet & Jasra 2006; Neal 2001)
;;; N whole executions start from the prior and are carried along the path of
;;; distributions  prior * likelihood^beta  from beta = 0 to beta = 1.  Each
;;; stage picks the next beta so that the effective sample size of the
;;; incremental weights is ESS-TARGET * N (by bisection), resamples, and moves
;;; every particle with a few single-site Metropolis-Hastings steps that leave
;;; the current tempered distribution invariant (LMH-STEP with *BETA*).  The
;;; product of the mean incremental weights estimates the marginal likelihood.
;;; Unlike :SMC it needs no particular order of OBSERVEs, handles static
;;; parameters (the moves rejuvenate them), and spreads over several modes that
;;; a single MCMC chain would not cross.  Hard constraints (zero-probability
;;; observations) are not tempered: they are enforced at every stage.

(defun %tsmc-ess (lls delta)
  (let* ((m (reduce #'max lls :key (lambda (l) (* delta l))))
         (s1 0d0) (s2 0d0))
    (dolist (l lls)
      (let ((w (exp (- (* delta l) m)))) (incf s1 w) (incf s2 (* w w))))
    (/ (* s1 s1) s2)))

(defun %systematic-indices (weights n)
  "N indices drawn by systematic resampling from the normalised WEIGHTS (a vector)."
  (let ((u (/ (random 1d0) n)) (c (aref weights 0)) (i 0) (out '()))
    (dotimes (j n)
      (let ((target (+ u (/ (dbl j) n))))
        (loop while (and (> target c) (< i (1- (length weights))))
              do (incf i) (incf c (aref weights i)))
        (push i out)))
    (nreverse out)))

(defun %tsmc-next-delta (lls room n ess-target)
  "The largest increase of beta, at most ROOM, for which the effective sample
size of the incremental weights stays at ESS-TARGET * N (bisection)."
  (if (>= (%tsmc-ess lls room) (* ess-target n))
      room
      (let ((lo 0d0) (hi room))
        (dotimes (k 60)
          (let ((mid (/ (+ lo hi) 2)))
            (if (>= (%tsmc-ess lls mid) (* ess-target n)) (setf lo mid) (setf hi mid))))
        (when (<= lo 0d0)
          (error "Tempered SMC cannot take a step: the likelihood varies too much between particles; use more particles."))
        lo)))

(defun %tsmc-move-lmh (thunk particles moves rw-prob scale)
  "MOVES single-site Metropolis-Hastings steps on every particle, at the current
*BETA*.  Returns (values total-acceptance number-of-steps)."
  (let ((acc 0d0) (count 0))
    (dotimes (i (length particles))
      (let ((cur (aref particles i)))
        (dotimes (k moves)
          (multiple-value-bind (next accept) (lmh-step thunk cur rw-prob scale)
            (setf cur next)
            (incf acc accept) (incf count)))
        (setf (aref particles i) cur)))
    (values acc count)))

(defun %tsmc-move-hamiltonian (thunk particles moves kernel gradient eps-scale max-depth)
  "MOVES HMC or NUTS transitions on every particle, on the tempered density.  The
diagonal mass matrix is the variance of the population in the unconstrained
coordinates; the step size is found by trial from the first particle and
multiplied by EPS-SCALE.  Discrete sites get their usual updates.  Returns
(values total-acceptance-statistic number-of-transitions)."
  (let* ((qs (loop for p across particles
                   for q = (hmc-problem thunk p)
                   when q collect q))
         (d (if qs (length (first qs)) 0))
         (qs (remove-if-not (lambda (q) (= (length q) d)) qs))
         (inv-mass (make-array d :initial-element 1d0))
         (acc 0d0) (count 0))
    (when (> (length qs) 10)
      (dotimes (i d)
        (let* ((m (/ (reduce #'+ qs :key (lambda (q) (aref q i))) (length qs)))
               (v (/ (reduce #'+ qs :key (lambda (q) (square (- (aref q i) m)))) (1- (length qs)))))
          (setf (aref inv-mass i) (max 1d-6 v)))))
    (let ((eps (max 1d-6 (min 5d0 (* eps-scale
                                     (if (plusp d)
                                         (hmc-find-step-size thunk (aref particles 0) inv-mass gradient)
                                         0.1d0))))))
      (dotimes (i (length particles))
        (let ((cur (aref particles i)))
          (dotimes (k moves)
            (multiple-value-bind (next stat)
                (if (eq kernel :nuts)
                    (nuts-step thunk cur eps max-depth inv-mass gradient)
                    (hmc-step thunk cur eps (* 8d0 eps) inv-mass gradient))
              (setf cur next)
              (incf acc (min 1d0 stat)) (incf count)))
          (dotimes (k (length (hmc-discrete-addresses cur)))
            (setf cur (discrete-step thunk cur 0.5d0)))
          (setf (aref particles i) cur))))
    (values acc count)))

(defun tsmc-query (thunk n init-tries rw-prob moves ess-target
                   &optional (kernel :lmh) (gradient-spec :auto) (max-depth 10))
  "Returns (values results statistics): the N results of equally weighted particles
and a property list with :LOG-EVIDENCE, :STAGES, :BETAS, :ACCEPTANCE, :RW-SCALE.
KERNEL is :LMH (single-site Metropolis-Hastings), or :HMC or :NUTS, which move
the continuous sites by Hamiltonian transitions on the tempered density, with
a diagonal mass matrix from the population and a step size set at each stage,
and the discrete sites as in HMC-QUERY."
  (let* ((particles
           (coerce (loop repeat n
                         collect (loop repeat init-tries
                                       thereis (run-program thunk (make-hash-table :test #'equal)
                                                            nil :prior 1d0)
                                       finally (error "No initial trace with nonzero probability.")))
                   'vector))
         (beta 0d0) (log-z 0d0) (betas '()) (log-scale 0d0)
         (acc-sum 0d0) (acc-n 0) (hmc-gradient nil) (eps-scale 1d0))
    (loop while (< beta 1d0)
          do (let* ((lls (map 'list #'ptrace-log-lik particles))
                    (room (- 1d0 beta))
                    (delta (%tsmc-next-delta lls room n ess-target))
                    (logw (map 'vector (lambda (l) (* delta l)) lls))
                    (lse (%logsumexp-seq logw))
                    (w (map 'vector (lambda (x) (exp (- x lse))) logw)))
               (incf log-z (- lse (log (dbl n))))
               (setf beta (if (>= delta room) 1d0 (+ beta delta)))
               (push beta betas)
               (let ((idx (%systematic-indices w n)))
                 (setf particles (map 'vector (lambda (i) (aref particles i)) idx)))
               (let ((*beta* beta))
                 (multiple-value-bind (stage-acc stage-n)
                     (if (eq kernel :lmh)
                         (%tsmc-move-lmh thunk particles moves rw-prob (exp log-scale))
                         (progn
                           (unless hmc-gradient
                             (setf hmc-gradient (hmc-resolve-gradient gradient-spec thunk (aref particles 0))))
                           (%tsmc-move-hamiltonian thunk particles moves kernel hmc-gradient
                                                   eps-scale max-depth)))
                   (incf acc-sum stage-acc) (incf acc-n stage-n)
                   (if (eq kernel :lmh)
                       (setf log-scale (max -7d0 (min 7d0 (+ log-scale (* 2d0 (- (/ stage-acc (max 1 stage-n)) 0.3d0))))))
                       (when (plusp stage-n)
                         (setf eps-scale
                               (max 0.05d0 (min 3d0 (* eps-scale
                                                       (exp (- (/ stage-acc stage-n)
                                                               (if (eq kernel :nuts) 0.8d0 0.65d0)))))))))))))
    (values (map 'list #'ptrace-result particles)
            (list :log-evidence log-z :stages (length betas) :betas (reverse betas)
                  :acceptance (if (plusp acc-n) (/ acc-sum acc-n) 0d0)
                  :rw-scale (exp log-scale)
                  :step-scale (and (not (eq kernel :lmh)) eps-scale)))))

;;; ------------------------------------------------------------------
;;; :PIMH and :PGIBBS -- particle MCMC (Andrieu, Doucet & Holenstein 2010)
;;; The chain's state is a whole execution (a finished particle).  Both
;;; algorithms are exact in the limit for any number of particles N >= 2 (>= 1
;;; for :PIMH), unlike SMC, whose results are only consistent as N grows, and
;;; they return complete, jointly correct samples of the query's result, so
;;; early parts of a long path are not hurt by the path degeneracy of SMC.

(defun pimh-query (thunk samples burn-in thin n threshold)
  "Particle independent Metropolis-Hastings: each iteration runs a fresh SMC and
replaces the current sample by a particle drawn from it with probability
min(1, Z'/Z), where Z and Z' are the evidence estimates.  Returns (values
samples statistics)."
  (multiple-value-bind (particles log-z) (smc-run thunk n threshold)
    (let ((current (select-particle particles))
          (current-log-z log-z)
          (steps 0)
          (accepts 0d0))
      (flet ((advance (counting)
               (multiple-value-bind (candidates candidate-log-z)
                   (smc-run thunk n threshold)
                 (let ((accept (if (>= candidate-log-z current-log-z)
                                   1d0
                                   (exp (- candidate-log-z current-log-z)))))
                   (when (< (random 1d0) accept)
                     (setf current (select-particle candidates)
                           current-log-z candidate-log-z))
                   (when counting
                     (incf steps)
                     (incf accepts accept))))))
        (loop repeat burn-in do (advance nil))
        (let ((results (loop repeat samples
                             do (loop repeat thin do (advance t))
                             collect (particle-result current))))
          (values results
                  (list :acceptance (if (plusp steps) (/ accepts steps) 0d0))))))))

(defun pgibbs-query (thunk samples burn-in thin n threshold)
  "Particle Gibbs (iterated conditional SMC): each sweep reruns SMC with the
current sample as a reference particle that survives every resampling, then
draws the next sample from the final weights.  N must be at least 2.  Returns
(values samples statistics); :REFRESH-RATE is the fraction of sweeps that
changed the sample."
  (when (< n 2) (error ":PGIBBS needs at least 2 particles."))
  (let ((reference (select-particle (smc-run thunk n threshold)))
        (steps 0)
        (refreshed 0))
    (flet ((sweep (counting)
             (let ((new (select-particle (smc-run thunk n threshold
                                                  :reference reference))))
               (when counting
                 (incf steps)
                 (unless (equal (particle-choices new) (particle-choices reference))
                   (incf refreshed)))
               (setf reference new))))
      (loop repeat burn-in do (sweep nil))
      (let ((results (loop repeat samples
                           do (loop repeat thin do (sweep t))
                           collect (particle-result reference))))
        (values results
                (list :refresh-rate (if (plusp steps) (/ refreshed (dbl steps)) 0d0)))))))

;;; ------------------------------------------------------------------
;;; :ADVI -- automatic differentiation variational inference
;;; (Kucukelbir et al. 2017).  The posterior over the unconstrained
;;; coordinates Z of the continuous sites (the space of :HMC and :NUTS, with
;;; the log-Jacobians included) is approximated by a Gaussian q(z) = N(mu, L L^T)
;;; whose parameters maximise the evidence lower bound
;;;     ELBO = E_q[log p(z, data)] + H[q].
;;; The expectation is estimated with the reparameterisation z = mu + L eps,
;;; eps ~ N(0, I), so the gradient of the ELBO needs only the gradient of the
;;; log-density at the drawn points, which is what the :HMC machinery already
;;; provides, by any of its GRADIENT methods:
;;;     d/d mu       = E[g]                    g = grad log p(z)
;;;     d/d L_ij     = E[g_i eps_j]  (i >= j)  plus 1/L_ii on the diagonal
;;; The diagonal of L is stored as its log, so it stays positive.  :MEAN-FIELD
;;; keeps L diagonal (independent coordinates); :FULL-RANK keeps all of it and
;;; so captures correlations.  The optimiser is Adam with a step size that
;;; decays linearly to a tenth of LEARNING-RATE; the returned parameters are the
;;; average of the last fifth of the iterations.
;;; Only continuous sites are supported: a query with a discrete site signals an
;;; error (use :NUTS, which updates those sites by Gibbs steps).  The result is
;;; an approximation: it is exact when the posterior is Gaussian in the
;;; unconstrained space and, for mean-field, has no correlations.  The
;;; coordinates are usually too narrow.  The ELBO is a lower bound on the log
;;; evidence (of the continuous sites, up to the sites HMC cannot move).

(defun %advi-finite-p (x)
  (and (realp x) (= x x) (< (abs x) 1d150)))

(defun %advi-tri-index (i j)
  "Position of L[i][j] (j < i) in the flat vector of off-diagonal entries."
  (+ (floor (* i (1- i)) 2) j))

(defun %advi-draw-z (full-rank d mu w l eps)
  (let ((z (make-array d :initial-element 0d0)))
    (dotimes (i d z)
      (let ((s (* (exp (aref w i)) (aref eps i))))
        (when full-rank
          (dotimes (j i) (incf s (* (aref l (%advi-tri-index i j)) (aref eps j)))))
        (setf (aref z i) (+ (aref mu i) s))))))

(defun %advi-standard-normals (d)
  (let ((e (make-array d :initial-element 0d0)))
    (dotimes (i d e) (setf (aref e i) (dbl (standard-normal))))))

(defun advi-fit (thunk iterations elbo-samples family learning-rate init-tries gradient-spec)
  "Fit the Gaussian approximation.  LEARNING-RATE NIL tries a few step sizes
for a short while and continues with the best.  Returns a plist: :MU and :SD
(the mean and standard deviation of each unconstrained coordinate), :ELBO,
:ELBO-TRACE (a vector of ELBO estimates, one every ten iterations),
:MEAN-TRACE (the trace at MU), :SAMPLER (a function that returns a new draw as
a trace), :LAYOUT, :REF, :GRADIENT, :LEARNING-RATE and :DIMENSION."
  (unless (member family '(:mean-field :full-rank))
    (error "ADVI: FAMILY must be :MEAN-FIELD or :FULL-RANK, not ~s" family))
  (let* ((full-rank (eq family :full-rank))
         (current (loop repeat init-tries
                        thereis (let ((tr (run-program thunk (make-hash-table :test #'equal)
                                                       nil :prior 1d0)))
                                  (and tr (hmc-problem thunk tr) tr))
                        finally (error "No initial trace with nonzero probability.")))
         (ref (ptrace-sites current)))
    (when (hmc-discrete-addresses current)
      (error "ADVI needs a model whose sites are all continuous (found a discrete site); ~
use :NUTS, which updates discrete sites by Gibbs steps."))
    (multiple-value-bind (q0 lj-fn lj0 layout) (hmc-problem thunk current)
      (declare (ignore lj0))
      (let* ((d (length q0))
             (gradient (hmc-resolve-gradient gradient-spec thunk current))
             (n-l (if full-rank (floor (* d (max 0 (1- d))) 2) 0))
             (n (+ d d n-l))
             (theta (make-array n :initial-element 0d0))
             (trace '())
             (used-rate learning-rate))
        (labels ((mu-of (th) (subseq th 0 d))
                 (w-of (th) (subseq th d (* 2 d)))
                 (l-of (th) (subseq th (* 2 d)))
                 (lj-at (z) (handler-case (let ((v (funcall lj-fn z))) (and (%advi-finite-p v) v))
                              (arithmetic-error () nil)))
                 (grad-at (z) (handler-case (let ((g (funcall gradient lj-fn z)))
                                              (and g (every #'%advi-finite-p g) g))
                                (arithmetic-error () nil)))
                 (entropy (w) (+ (* 0.5d0 d (+ 1d0 (log (* 2 pi))))
                                 (loop for i below d sum (aref w i))))
                 (elbo-of (th draws)
                   (let ((mu (mu-of th)) (w (w-of th)) (l (l-of th)) (sum 0d0) (cnt 0))
                     (dotimes (k draws)
                       (let ((lj (lj-at (%advi-draw-z full-rank d mu w l (%advi-standard-normals d)))))
                         (when lj (incf sum lj) (incf cnt))))
                     (and (plusp cnt) (+ (/ sum cnt) (entropy w)))))
                 (warm-start ()
                   ;; Gradient ascent with a backtracking line search on the
                   ;; log-density, so that the stochastic phase starts near the
                   ;; mode whatever the scale of the parameters.
                   (let ((z (copy-seq q0)) (lj (lj-at q0)) (step 1d0))
                     (when lj
                       (loop repeat 100
                             do (let* ((g (grad-at z))
                                       (norm (and g (sqrt (reduce #'+ g :key #'square)))))
                                  (unless (and norm (> norm 1d-8)) (return))
                                  (let ((moved nil))
                                    (loop repeat 40
                                          do (let* ((z2 (map 'simple-vector
                                                             (lambda (zi gi) (+ zi (* step (/ gi norm))))
                                                             z g))
                                                    (lj2 (lj-at z2)))
                                               (cond ((and lj2 (> lj2 lj))
                                                      (setf z z2 lj lj2 step (* step 2d0) moved t)
                                                      (return))
                                                     (t (setf step (* step 0.5d0))))))
                                    (unless (and moved (> step 1d-7)) (return)))))
                       (dotimes (i d) (setf (aref theta i) (aref z i))))))
                 (optimise (th0 lr0 iters record)
                   ;; Adam from TH0; returns the average of the last fifth.
                   (let ((th (copy-seq th0))
                         (m1 (make-array n :initial-element 0d0))
                         (m2 (make-array n :initial-element 0d0))
                         (avg (make-array n :initial-element 0d0)) (avg-count 0)
                         (avg-from (floor (* 0.8d0 iters))))
                     (dotimes (it iters)
                       (let* ((mu (mu-of th)) (w (w-of th)) (l (l-of th))
                              (grad (make-array n :initial-element 0d0))
                              (used 0) (lj-sum 0d0) (lj-n 0)
                              (report (and record (zerop (mod it 10)))))
                         (dotimes (k elbo-samples)
                           (let* ((eps (%advi-standard-normals d))
                                  (z (%advi-draw-z full-rank d mu w l eps))
                                  (g (grad-at z)))
                             (when g
                               (incf used)
                               (when report
                                 (let ((lj (lj-at z))) (when lj (incf lj-sum lj) (incf lj-n))))
                               (dotimes (i d)
                                 (incf (aref grad i) (aref g i))
                                 (incf (aref grad (+ d i))
                                       (* (aref g i) (aref eps i) (exp (aref w i)))))
                               (when full-rank
                                 (dotimes (i d)
                                   (dotimes (j i)
                                     (incf (aref grad (+ d d (%advi-tri-index i j)))
                                           (* (aref g i) (aref eps j)))))))))
                         (when (plusp used)
                           (dotimes (i n) (setf (aref grad i) (/ (aref grad i) used)))
                           (dotimes (i d) (incf (aref grad (+ d i)) 1d0)) ; entropy
                           (let* ((tt (1+ it))
                                  (lr (* lr0 (- 1d0 (* 0.9d0 (/ it (max 1 iters))))))
                                  (c1 (- 1d0 (expt 0.9d0 tt))) (c2 (- 1d0 (expt 0.999d0 tt))))
                             (dotimes (i n)
                               (let ((g (aref grad i)))
                                 (setf (aref m1 i) (+ (* 0.9d0 (aref m1 i)) (* 0.1d0 g))
                                       (aref m2 i) (+ (* 0.999d0 (aref m2 i)) (* 0.001d0 g g)))
                                 (incf (aref th i)
                                       (/ (* lr (/ (aref m1 i) c1))
                                          (+ (sqrt (/ (aref m2 i) c2)) 1d-8)))))
                             (dotimes (i d) ; keep the log scales in a sane range
                               (setf (aref th (+ d i)) (max -12d0 (min 8d0 (aref th (+ d i)))))))
                           (when (>= it avg-from)
                             (incf avg-count)
                             (dotimes (i n) (incf (aref avg i) (aref th i)))))
                         (when (and report (plusp lj-n))
                           (push (+ (/ lj-sum lj-n) (entropy w)) trace))))
                     (if (plusp avg-count)
                         (map 'simple-vector (lambda (x) (/ x avg-count)) avg)
                         th))))
          (dotimes (i d) (setf (aref theta i) (aref q0 i)
                               (aref theta (+ d i)) (log 0.1d0)))
          (when (plusp d)
            (warm-start)
            (cond (learning-rate
                   (setf theta (optimise theta learning-rate iterations t)))
                  (t ;; try several step sizes briefly and continue from the best
                   (let ((best nil) (best-elbo nil) (best-rate nil)
                         (trial (max 50 (min 200 (floor iterations 5)))))
                     (dolist (rate '(1d0 0.3d0 0.1d0 0.03d0 0.01d0))
                       (let* ((th (optimise theta rate trial nil))
                              (e (elbo-of th 100)))
                         (when (and e (or (null best-elbo) (> e best-elbo)))
                           (setf best th best-elbo e best-rate rate))))
                     ;; The long run can diverge where the short one did not (large
                     ;; steps, full rank): if it ends worse than the trial, retry with
                     ;; a third of the step size, and keep the best result.
                     (let ((rate (or best-rate 0.05d0)) (cand (or best theta))
                           (cand-elbo best-elbo) (cand-trace '()))
                       (setf used-rate rate)
                       (loop repeat 4
                             do (setf trace '())
                                (let* ((th (optimise (or best theta) rate
                                                     (max 1 (- iterations trial)) t))
                                       (e (elbo-of th 200)))
                                  (when (and e (or (null cand-elbo) (> e cand-elbo)
                                                   (eq cand (or best theta))))
                                    (setf cand th cand-elbo e used-rate rate
                                          cand-trace trace))
                                  (when (and e best-elbo (>= e (- best-elbo 2d0))) (return))
                                  (setf rate (/ rate 3d0))))
                       (setf theta cand trace cand-trace))))))
          (let* ((mu (mu-of theta)) (w (w-of theta)) (l (l-of theta))
                 (sd (make-array d :initial-element 0d0)))
            (dotimes (i d)
              (setf (aref sd i)
                    (sqrt (+ (square (exp (aref w i)))
                             (if full-rank
                                 (loop for j below i sum (square (aref l (%advi-tri-index i j))))
                                 0d0)))))
            (list :mu mu :sd sd :elbo (and (plusp d) (elbo-of theta 200))
                  :elbo-trace (coerce (reverse trace) 'simple-vector)
                  :dimension d :layout layout :ref ref :family family
                  :learning-rate used-rate
                  :gradient (cond ((eq gradient #'vad-gradient) :vector-reverse-mode)
                                  ((eq gradient #'ad-gradient) :reverse-mode)
                                  ((eq gradient #'cs-gradient) :complex-step)
                                  ((eq gradient #'fd-gradient) :finite-difference)
                                  (t :custom))
                  :mean-trace (nth-value 1 (hmc-run thunk :final ref :u mu :layout layout))
                  :sampler (lambda ()
                             (loop repeat 100
                                   do (multiple-value-bind (lj tr)
                                          (hmc-run thunk :final ref
                                                   :u (%advi-draw-z full-rank d mu w l
                                                                    (%advi-standard-normals d))
                                                   :layout layout)
                                        (when lj (return tr)))
                                   finally (error "ADVI: could not draw a point inside the support."))))))))))

(defun advi-query (thunk samples iterations elbo-samples family learning-rate init-tries
                   gradient-spec)
  "Returns (values samples statistics): SAMPLES return values of the query, each
run at an independent draw from the fitted approximation, and a plist with
:ELBO, :ELBO-TRACE, :FAMILY, :MU and :SD (on the unconstrained scale),
:DIMENSION, :ITERATIONS and :GRADIENT; with POINTWISE the log-likelihood of every
datum for every draw, as :POINTWISE."
  (let* ((fit (advi-fit thunk iterations elbo-samples family learning-rate init-tries
                        gradient-spec))
         (traces (if (zerop (getf fit :dimension))
                     (loop repeat samples collect (getf fit :mean-trace))
                     (loop repeat samples collect (funcall (getf fit :sampler))))))
    (values (mapcar #'ptrace-result traces)
            (append (list :elbo (getf fit :elbo) :elbo-trace (getf fit :elbo-trace)
                          :family family :mu (getf fit :mu) :sd (getf fit :sd)
                          :dimension (getf fit :dimension) :iterations iterations
                          :learning-rate (getf fit :learning-rate)
                          :gradient (getf fit :gradient))
                    (when *collect-pointwise*
                      (list :pointwise (mapcar #'ptrace-pointwise traces)))))))

(defun advi-start (thunk iterations elbo-samples family learning-rate init-tries gradient-spec)
  "A starting point for :HMC and :NUTS from a variational fit: (list TRACE
INVERSE-MASS), the trace at the mean of the approximation and the variances of
its unconstrained coordinates (the diagonal mass matrix)."
  (let ((fit (advi-fit thunk iterations elbo-samples family learning-rate init-tries
                       gradient-spec)))
    (list (getf fit :mean-trace)
          (map 'simple-vector (lambda (s) (max 1d-6 (square s))) (getf fit :sd)))))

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
  (let ((options (loop for (k v) on keys by #'cddr
                       unless (eq k :chains) append (list k v)))
        (results '()))
    (loop repeat chains
          do (push (multiple-value-list (apply #'doquery algorithm query args options))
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
      (setf d (loop for (s . p) in d
                    nconc (loop for (s2 . q) in (doquery :enumerate query (list s))
                                collect (cons s2 (* p q)))))
      (when merge (setf d (collect d)))
      (push d ds))))

(defun iterate-dist (n query x &key (merge t))
  (if (zerop n)
      (list (cons x 1))
      (car (last (trace-dists n query x :merge merge)))))

;;; ------------------------------------------------------------------
;;; Summaries of sample lists (:LMH)

(defun mean (xs) (/ (reduce #'+ xs) (length xs)))

(defun variance (xs)
  (let ((m (mean xs)))
    (/ (reduce #'+ xs :key (lambda (x) (expt (- x m) 2))) (length xs))))

(defun effective-sample-size (xs)
  "Effective sample size of a series of numbers: N / (1 + 2 sum of autocorrelations),
with the sum truncated by Geyer's initial monotone sequence rule."
  (let* ((v (map '(simple-array double-float (*)) #'dbl xs))
         (n (length v))
         (m (/ (reduce #'+ v) n))
         (c0 (/ (loop for x across v sum (expt (- x m) 2)) n)))
    (declare (type (simple-array double-float (*)) v) (type fixnum n)
             (type double-float m c0))
    (if (zerop c0)
        n
        (flet ((rho (lag)
                 (declare (type fixnum lag))
                 (let ((acc 0d0))
                   (declare (type double-float acc))
                   (loop for i of-type fixnum from 0 below (- n lag)
                         do (incf acc (* (- (aref v i) m) (- (aref v (+ i lag)) m))))
                   (/ (/ acc n) c0))))
          (let ((sum 0d0) (previous nil))
            (loop for k from 0
                  for lag = (* 2 k)
                  while (< (+ lag 1) (- n 1))
                  do (let ((pair (+ (if (zerop lag) 1d0 (rho lag)) (rho (1+ lag)))))
                       (when (<= pair 0) (return))
                       (when previous (setf pair (min pair previous)))
                       (setf previous pair)
                       (incf sum pair)))
            (/ n (max (- (* 2 sum) 1d0) 1d-12)))))))

(defun frequencies (xs)
  "Alist (value . fraction), most frequent first."
  (let ((table (make-hash-table :test #'equal)) (n (length xs)))
    (dolist (x xs) (incf (gethash x table 0)))
    (sort (loop for k being the hash-keys of table using (hash-value c)
                collect (cons k (/ c n 1d0)))
          #'> :key #'cdr)))

;;; ------------------------------------------------------------------
;;; Quantiles, intervals and convergence diagnostics

(defun sorted-vector (xs)
  (sort (map 'vector #'dbl xs) #'<))

(defun quantile-of-sorted (v p)
  (let* ((n (length v))
         (h (* (1- n) p))
         (i (floor h))
         (j (min (1- n) (1+ i))))
    (+ (aref v i) (* (- h i) (- (aref v j) (aref v i))))))

(defun quantile (xs p)
  "The P-quantile of a list of numbers, interpolating linearly between order
statistics (the default of R and NumPy)."
  (quantile-of-sorted (sorted-vector xs) p))

(defun quantiles (xs ps)
  "The list of quantiles of XS at the probabilities PS."
  (let ((v (sorted-vector xs)))
    (mapcar (lambda (p) (quantile-of-sorted v p)) ps)))

(defun credible-interval (xs &optional (mass 0.95d0))
  "The central posterior interval with probability MASS, as (values lo hi)."
  (let ((tail (/ (- 1 mass) 2)))
    (values-list (quantiles xs (list tail (- 1 tail))))))

(defun hpd-interval (xs &optional (mass 0.95d0))
  "The shortest interval containing a fraction MASS of the samples (highest
posterior density for a unimodal posterior), as (values lo hi)."
  (let* ((v (sorted-vector xs))
         (n (length v))
         (k (max 1 (ceiling (* mass n))))
         (best nil)
         (best-i 0))
    (loop for i from 0 to (- n k)
          for w = (- (aref v (+ i k -1)) (aref v i))
          when (or (null best) (< w best))
            do (setf best w best-i i))
    (values (aref v best-i) (aref v (+ best-i k -1)))))

(defun dist-quantile (d p)
  "The smallest value whose cumulative probability reaches P, for a weighted
distribution (a list of (value . probability), as returned by :ENUMERATE,
:IMPORTANCE and :SMC)."
  (let* ((es (sort (copy-list (collect d)) #'< :key #'car))
         (target (* p (total es)))
         (acc 0))
    (dolist (e es (car (car (last es))))
      (incf acc (cdr e))
      (when (>= acc target) (return (car e))))))

(defun dist-interval (d &optional (mass 0.95d0))
  "The central interval with probability MASS of a weighted distribution."
  (let ((tail (/ (- 1 mass) 2)))
    (values (dist-quantile d tail) (dist-quantile d (- 1 tail)))))

(defun split-sequences (chains)
  "Cut every chain to the shortest length, split it into two halves, and return
the 2m sequences as arrays of doubles (BDA3, section 11.4)."
  (let* ((n (reduce #'min chains :key #'length))
         (half (floor n 2)))
    (when (< half 2)
      (error "Chains are too short to split: need at least 4 samples each."))
    (loop for chain in chains
          for v = (map '(simple-array double-float (*)) #'dbl chain)
          collect (subseq v 0 half)
          collect (subseq v (- n half) n))))

(defun sequence-moments (seqs)
  "Returns (values m n W B var+): within- and between-sequence variances and
the pooled variance estimate."
  (let* ((m (length seqs))
         (n (length (first seqs)))
         (means (mapcar (lambda (s) (/ (reduce #'+ s) n)) seqs))
         (grand (/ (reduce #'+ means) m))
         (w (/ (reduce #'+ (mapcar (lambda (s mu)
                                     (/ (reduce #'+ s :key (lambda (x) (expt (- x mu) 2)))
                                        (- n 1)))
                                   seqs means))
               m))
         (b (* (/ n (- m 1d0))
               (reduce #'+ means :key (lambda (mu) (expt (- mu grand) 2)))))
         (var+ (+ (* (/ (- n 1d0) n) w) (/ b n))))
    (values m n w b var+)))

(defun split-r-hat (chains)
  "The split potential scale reduction factor of BDA3, section 11.4, for a list
of chains of numbers.  Values near 1 (below about 1.1) indicate that the chains
have mixed; splitting also catches a chain that drifts."
  (multiple-value-bind (m n w b var+) (sequence-moments (split-sequences chains))
    (declare (ignore m n b))
    (if (<= w 0d0) 1d0 (sqrt (/ var+ w)))))

(defun multi-chain-ess (chains)
  "Effective sample size from several chains (BDA3, section 11.5), using the
variogram estimate of the autocorrelations and Geyer's truncation of the sum."
  (let ((seqs (split-sequences chains)))
    (multiple-value-bind (m n w b var+) (sequence-moments seqs)
      (declare (ignore w b) (type fixnum m n) (type double-float var+))
      (if (<= var+ 0d0)
          (* m n)
          (flet ((rho (lag)
                   (declare (type fixnum lag))
                   (let ((acc 0d0))
                     (declare (type double-float acc))
                     (dolist (s seqs)
                       (let ((s s))
                         (declare (type (simple-array double-float (*)) s))
                         (loop for i of-type fixnum from lag below n
                               do (let ((d (- (aref s i) (aref s (- i lag)))))
                                    (incf acc (* d d))))))
                     (- 1d0 (/ (/ acc (* m (- n lag))) (* 2 var+))))))
            (let ((sum 0d0) (previous nil))
              (loop for k from 0
                    for lag = (* 2 k)
                    while (< (+ lag 1) n)
                    do (let ((pair (+ (if (zerop lag) 1d0 (rho lag)) (rho (1+ lag)))))
                         (when (<= pair 0) (return))
                         (when previous (setf pair (min pair previous)))
                         (setf previous pair)
                         (incf sum pair)))
              (/ (* m n) (max (- (* 2 sum) 1d0) 1d-12))))))))

(defun %component (sample i)
  "Component I of a sample that is a list, vector or matrix (matrices in row-major
order); a number is its own component 0."
  (cond ((listp sample) (nth i sample))
        ((and (arrayp sample) (not (stringp sample))) (row-major-aref sample i))
        (t sample)))

(defun %component-count (sample)
  (cond ((listp sample) (length sample))
        ((and (arrayp sample) (not (stringp sample))) (array-total-size sample))
        (t 1)))

(defun %component-name (sample i)
  "[i] for a vector and [r,c] for a matrix."
  (if (and (arrayp sample) (not (stringp sample)) (= (array-rank sample) 2))
      (multiple-value-bind (r c) (floor i (array-dimension sample 1)) (format nil "[~d,~d]" r c))
      (format nil "[~d]" i)))

(defun %component-selected-p (sample i triangle)
  "Whether component I of SAMPLE is wanted when TRIANGLE is :lower or :upper
(only matrices are filtered; the diagonal is kept)."
  (or (null triangle)
      (not (and (arrayp sample) (not (stringp sample)) (= (array-rank sample) 2)))
      (multiple-value-bind (r c) (floor i (array-dimension sample 1))
        (ecase triangle (:lower (>= r c)) (:upper (<= r c))))))

(defun parameter-chains (chains i)
  "The I-th component of every sample of every chain (a sample that is a number
counts as a one-component vector)."
  (mapcar (lambda (chain)
            (mapcar (lambda (s) (%component s i)) chain))
          chains))

(defun summarize-chains (chains &key names (stream t) triangle)
  "Print a table of posterior summaries, one row per component of the query's
result: mean, sd, quantiles, effective sample size and split R-hat.  CHAINS is a
list of chains, each a list of samples (numbers, or lists, vectors or matrices of
numbers; a matrix gives one row per element named [r,c]).  TRIANGLE :lower or :upper
keeps only that triangle of matrix samples, for symmetric or triangular results.  NAMES
overrides the row names.  Returns the rows as property lists."
  (let* ((first-sample (first (first chains)))
         (k (%component-count first-sample))
         (rows '()))
    (format stream "~%~12a ~10a ~9a ~9a ~9a ~9a ~9a ~9a ~8a ~6a~%"
            "" "mean" "sd" "2.5%" "25%" "50%" "75%" "97.5%" "n_eff" "R-hat")
    (dotimes (i k)
      (when (%component-selected-p first-sample i triangle)
        (let* ((cs (parameter-chains chains i))
               (pooled (reduce #'append cs))
               (n (length pooled))
               (qs (quantiles pooled '(0.025d0 0.25d0 0.5d0 0.75d0 0.975d0)))
               (m (mean pooled))
               (sd (sqrt (* (variance pooled) (/ n (- n 1d0)))))
               (ess (multi-chain-ess cs))
               (rhat (split-r-hat cs))
               (name (or (nth (length rows) names) (%component-name first-sample i))))
          (format stream "~12a ~10,3f ~9,3f ~9,3f ~9,3f ~9,3f ~9,3f ~9,3f ~8,0f ~6,3f~%"
                  name m sd (first qs) (second qs) (third qs) (fourth qs) (fifth qs) ess rhat)
          (push (list :name name :mean m :sd sd :q025 (first qs) :q25 (second qs)
                      :q50 (third qs) :q75 (fourth qs) :q975 (fifth qs)
                      :n-eff ess :r-hat rhat)
                rows))))
    (nreverse rows)))

(defun summarize-samples (samples &key names (stream t) triangle)
  "SUMMARIZE-CHAINS for a single chain, as returned by DOQUERY."
  (summarize-chains (list samples) :names names :stream stream :triangle triangle))

;;; ------------------------------------------------------------------
;;; Information criteria: WAIC and PSIS-LOO
;;; DOQUERY with :POINTWISE T returns, among the statistics, the log-likelihood
;;; of every observed datum for every retained sample.  From that matrix
;;; ll[s][i] of S draws and n data:
;;;   lppd_i = log mean_s exp ll[s][i]       p_waic_i = var_s ll[s][i]
;;;   elpd_waic_i = lppd_i - p_waic_i                        (Watanabe 2010)
;;; and for leave-one-out the importance weights 1/p(y_i | theta_s), whose
;;; upper tail is smoothed by fitting a generalised Pareto distribution
;;; (Vehtari, Gelman and Gabry 2017); the fitted shape k says how far the
;;; estimate can be trusted (k < 0.5 good, 0.5 to 0.7 acceptable, above 0.7 not).

(defun %pointwise-draws (source)
  "The list of pointwise log-likelihood vectors in SOURCE: the statistics of one
chain (a property list with :POINTWISE), a list of such lists, or the list of
vectors itself."
  (cond ((and (consp source) (keywordp (first source))) (getf source :pointwise))
        ((and (consp source) (consp (first source)) (keywordp (first (first source))))
         (loop for st in source append (getf st :pointwise)))
        (t source)))

(defun %pointwise-matrix (source)
  "(values MATRIX S N): the S by N double-float matrix of log-likelihoods."
  (let* ((draws (coerce (%pointwise-draws source) 'simple-vector))
         (s (length draws)))
    (when (< s 2) (error "WAIC/LOO need the :POINTWISE statistics of at least two draws (DOQUERY :POINTWISE T)."))
    (let* ((n (length (svref draws 0)))
           (m (make-array (list s n) :element-type 'double-float)))
      (when (zerop n) (error "The query made no OBSERVE calls: there is no likelihood to compare."))
      (dotimes (i s)
        (unless (= (length (svref draws i)) n)
          (error "The number of observed data differs between draws (~d and ~d)." n (length (svref draws i))))
        (dotimes (j n) (setf (aref m i j) (float (aref (svref draws i) j) 1d0))))
      (values m s n))))

(defun %logsumexp-seq (xs)
  (let ((m (reduce #'max xs)))
    (if (= m most-negative-double-float)
        m
        (+ m (log (reduce #'+ xs :key (lambda (x) (exp (- x m)))))))))

(defun %variance (v)
  (let* ((n (length v)) (m (/ (reduce #'+ v) n)))
    (/ (reduce #'+ v :key (lambda (x) (square (- x m)))) (max 1 (1- n)))))

(defun waic (source)
  "The widely applicable information criterion from the pointwise log-likelihoods
of DOQUERY :POINTWISE T (SOURCE is the statistics of one chain, the list of
statistics from DOQUERY-CHAINS, or a list of vectors).  Returns a property list:
:ELPD-WAIC (expected log pointwise predictive density, higher is better),
:P-WAIC (effective number of parameters), :WAIC (-2 elpd), :SE-ELPD,
:POINTWISE-ELPD, :N (data) and :DRAWS."
  (multiple-value-bind (ll s n) (%pointwise-matrix source)
    (let ((elpd (make-array n)) (pw (make-array n)) (lppd-total 0d0))
      (dotimes (j n)
        (let* ((col (loop for i below s collect (aref ll i j)))
               (lppd (- (%logsumexp-seq col) (log (dbl s))))
               (p (%variance col)))
          (incf lppd-total lppd)
          (setf (aref pw j) p (aref elpd j) (- lppd p))))
      (let ((total (reduce #'+ elpd)))
        (when (some (lambda (p) (> p 0.4d0)) pw)
          (warn "WAIC: ~d of ~d data have a posterior variance of the log-likelihood above 0.4, so WAIC may be unreliable; use LOO."
                (count-if (lambda (p) (> p 0.4d0)) pw) n))
        (list :elpd-waic total :p-waic (reduce #'+ pw) :waic (* -2d0 total)
              :se-elpd (sqrt (* n (%variance elpd))) :se-waic (* 2d0 (sqrt (* n (%variance elpd))))
              :pointwise-elpd elpd :n n :draws s)))))

(defun %gpd-fit (x)
  "Fit the generalised Pareto distribution to the ascending exceedances X by the
profile-likelihood estimate of Zhang and Stephens (2009), with the weakly
informative prior on the shape of Vehtari et al.  Returns (values K SIGMA), or
NIL if the fit is impossible."
  (let* ((n (length x)) (prior-bs 3d0) (prior-k 10d0)
         (m (+ 30 (floor (sqrt n))))
         (xstar (aref x (max 0 (1- (floor (+ (/ n 4d0) 0.5d0))))))
         (xmax (aref x (1- n))))
    (when (or (<= xstar 0d0) (<= xmax 0d0)) (return-from %gpd-fit nil))
    (let ((bs (make-array m)) (ls (make-array m)))
      (dotimes (j m)
        (let* ((b (+ (/ (- 1d0 (sqrt (/ m (- (1+ j) 0.5d0)))) (* prior-bs xstar)) (/ 1d0 xmax)))
               (k (/ (loop for xi across x sum (%log1p (- (* b xi)))) n))
               (ratio (and (/= k 0d0) (/ (- b) k))))
          (setf (aref bs j) b
                (aref ls j) (if (and ratio (> ratio 0d0))
                                (* n (- (log ratio) k 1d0))
                                most-negative-double-float))))
      (let* ((lmax (reduce #'max ls))
             (ws (map 'vector (lambda (l) (exp (- l lmax))) ls))
             (tot (reduce #'+ ws))
             (b (/ (loop for j below m sum (* (aref bs j) (aref ws j))) tot))
             (k (/ (loop for xi across x sum (%log1p (- (* b xi)))) n)))
        (when (or (zerop b) (/= k k)) (return-from %gpd-fit nil))
        (values (/ (+ (* k n) (* prior-k 0.5d0)) (+ n prior-k)) (/ (- k) b))))))

(defun %qgpd (p k sigma)
  (if (< (abs k) 1d-10)
      (* (- sigma) (%log1p (- p)))
      (* sigma (/ (- (exp (* (- k) (%log1p (- p)))) 1d0) k))))

(defun %psis-weights (log-ratios)
  "Pareto-smoothed importance weights for the vector of log importance ratios:
(values NORMALISED-LOG-WEIGHTS K)."
  (let* ((s (length log-ratios))
         (mx (reduce #'max log-ratios))
         (lr (map 'vector (lambda (x) (- x mx)) log-ratios))
         (tail (ceiling (min (* 0.2d0 s) (* 3d0 (sqrt s)))))
         (k most-positive-double-float))
    (when (>= tail 5)
      (let* ((order (sort (coerce (loop for i below s collect i) 'vector) #'< :key (lambda (i) (aref lr i))))
             (tail-ids (subseq order (- s tail)))
             (cutoff (aref lr (aref order (- s tail 1))))
             (excess (map 'vector (lambda (i) (- (exp (aref lr i)) (exp cutoff))) tail-ids)))
        (multiple-value-bind (kk sigma) (and (> (- (aref lr (aref tail-ids (1- tail)))
                                                   (aref lr (aref tail-ids 0))) 1d-12)
                                             (%gpd-fit excess))
          (when kk
            (setf k kk)
            (dotimes (j tail)
              (let ((smoothed (log (+ (%qgpd (/ (- (1+ j) 0.5d0) tail) kk sigma) (exp cutoff)))))
                (setf (aref lr (aref tail-ids j)) (min smoothed 0d0))))))))
    (let ((norm (%logsumexp-seq lr)))
      (values (map 'vector (lambda (x) (- x norm)) lr) k))))

(defun loo (source)
  "Pareto-smoothed importance-sampling leave-one-out cross-validation from the
pointwise log-likelihoods (see WAIC for SOURCE).  Returns a property list:
:ELPD-LOO (higher is better), :P-LOO (effective number of parameters), :LOOIC
(-2 elpd), :SE-ELPD, :POINTWISE-ELPD, :PARETO-K (one per datum), :N-BAD (data with
k above 0.7, for which the estimate is unreliable), :N-WARN (k above 0.5), :N
and :DRAWS."
  (multiple-value-bind (ll s n) (%pointwise-matrix source)
    (let ((elpd (make-array n)) (ks (make-array n)) (lppd-total 0d0))
      (dotimes (j n)
        (let* ((col (coerce (loop for i below s collect (aref ll i j)) 'vector)))
          (incf lppd-total (- (%logsumexp-seq col) (log (dbl s))))
          (multiple-value-bind (lw k) (%psis-weights (map 'vector #'- col))
            (setf (aref ks j) k
                  (aref elpd j) (%logsumexp-seq (map 'vector #'+ lw col))))))
      (let ((total (reduce #'+ elpd)))
        (when (some (lambda (k) (> k 0.7d0)) ks)
          (warn "LOO: ~d of ~d Pareto k estimates are above 0.7, so the leave-one-out estimate is unreliable for them; consider a different model or K-fold cross-validation."
                (count-if (lambda (k) (> k 0.7d0)) ks) n))
        (list :elpd-loo total :p-loo (- lppd-total total) :looic (* -2d0 total)
              :se-elpd (sqrt (* n (%variance elpd))) :pointwise-elpd elpd
              :pareto-k ks :n-bad (count-if (lambda (k) (> k 0.7d0)) ks)
              :n-warn (count-if (lambda (k) (> k 0.5d0)) ks) :n n :draws s)))))

(defun %refit-terms (algorithm query args omit-list keys)
  "Run with the data in OMIT-LIST left out; for each, the log of the mean
likelihood of the datum over the draws, as an alist (index . elpd)."
  (let ((stats (nth-value 1 (apply #'doquery algorithm query args :omit omit-list :pointwise t keys))))
    (multiple-value-bind (ll s) (%pointwise-matrix stats)
      (mapcar (lambda (j)
                (cons j (- (%logsumexp-seq (coerce (loop for i below s collect (aref ll i j)) 'vector))
                           (log (dbl s)))))
              omit-list))))

(defun %replace-elpd (loo-result elpd)
  "LOO-RESULT with the pointwise elpd ELPD and everything that follows from it."
  (let* ((n (getf loo-result :n))
         (lppd (+ (getf loo-result :elpd-loo) (getf loo-result :p-loo)))
         (total (reduce #'+ elpd))
         (out (copy-list loo-result)))
    (setf (getf out :elpd-loo) total
          (getf out :p-loo) (- lppd total)
          (getf out :looic) (* -2d0 total)
          (getf out :se-elpd) (sqrt (* n (%variance elpd)))
          (getf out :pointwise-elpd) elpd)
    out))

(defun loo-refit (loo-result algorithm query args &rest keys &key (threshold 0.7d0) groups
                  &allow-other-keys)
  "Replace the unreliable terms of a LOO result by exact leave-out terms.
For every datum whose Pareto k exceeds THRESHOLD (default 0.7) the query is run
again with that datum left out of the conditioning (DOQUERY :OMIT) and the
datum's elpd is the log of the mean likelihood of the datum over that run's
draws.  GROUPS, a list of lists of data indices, makes it leave out a whole
group at once (every group that holds a flagged datum is omitted as a unit and
all of its members are replaced); a flagged datum in no group is left out alone.
ALGORITHM, QUERY, ARGS and the remaining keywords go to DOQUERY (:POINTWISE is
added); use the settings of the original run.  Returns LOO-RESULT with
:ELPD-LOO, :P-LOO, :LOOIC, :SE-ELPD, :POINTWISE-ELPD and :N-BAD updated, and
:REFIT, the list of data that were refitted.  Costs one run per refitted datum
or group."
  (let* ((thr (dbl threshold))
         (ks (getf loo-result :pareto-k))
         (elpd (copy-seq (getf loo-result :pointwise-elpd)))
         (n (getf loo-result :n))
         (opts (let ((o (copy-list keys))) (remf o :threshold) (remf o :groups) o))
         (bad (loop for j below n when (> (aref ks j) thr) collect j))
         (units '()))
    (dolist (j bad)
      (let ((g (find j groups :test #'member)))
        (pushnew (or g (list j)) units :test #'equal)))
    (setf units (nreverse units))
    (dolist (u units)
      (dolist (e (%refit-terms algorithm query args u opts))
        (setf (aref elpd (car e)) (cdr e))))
    (let ((out (%replace-elpd loo-result elpd)))
      (setf (getf out :n-bad) 0
            (getf out :refit) (sort (copy-list (reduce #'union units :initial-value nil)) #'<))
      out)))

(defun kfold (algorithm query args &rest keys &key (k 10) folds (n nil) &allow-other-keys)
  "K-fold cross-validation.  The N data (counted as for :POINTWISE; by default
their number is found from a first run) are split into K folds of consecutive
data, or into the lists of indices in FOLDS (for example the data of each
group).  For each fold the query is run with the fold left out (DOQUERY :OMIT),
and each datum's elpd is the log of the mean likelihood of that datum over the
run's draws.  The other keywords go to DOQUERY.  Returns a property list in the
form of LOO: :ELPD-KFOLD, :ELPD-LOO (the same, so that ELPD-DIFFERENCE works),
:SE-ELPD, :POINTWISE-ELPD, :FOLDS, :N and :DRAWS.  Costs one run per fold."
  (let* ((opts (let ((o (copy-list keys))) (remf o :k) (remf o :folds) (remf o :n) o))
         (n (or n (let ((st (nth-value 1 (apply #'doquery algorithm query args :pointwise t opts))))
                    (nth-value 2 (%pointwise-matrix st)))))
         (folds (or folds
                    (let ((k (min k n)))
                      (loop for f below k
                            collect (loop for j from (floor (* f n) k) below (floor (* (1+ f) n) k)
                                          collect j)))))
         (elpd (make-array n :initial-element nil)))
    (dolist (fold folds)
      (dolist (e (%refit-terms algorithm query args fold opts))
        (setf (aref elpd (car e)) (cdr e))))
    (when (some #'null elpd) (error "The folds do not cover every datum."))
    (let ((total (reduce #'+ elpd)))
      (list :elpd-kfold total :elpd-loo total :looic (* -2d0 total)
            :se-elpd (sqrt (* n (%variance elpd))) :pointwise-elpd elpd
            :folds (length folds) :n n :draws (getf opts :samples 1000)))))

(defun elpd-difference (a b)
  "The difference in elpd, A minus B, of two WAIC or LOO results for the same data,
and its standard error: (values DIFFERENCE SE).  Positive means A predicts better."
  (let* ((ea (getf a :pointwise-elpd)) (eb (getf b :pointwise-elpd)) (n (length ea)))
    (unless (and ea eb (= n (length eb))) (error "ELPD-DIFFERENCE needs two results for the same data."))
    (let ((d (map 'vector #'- ea eb)))
      (values (reduce #'+ d) (sqrt (* n (%variance d)))))))
