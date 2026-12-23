;;;; src/hmc.lisp -- :HMC.

(in-package #:vipassana)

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
