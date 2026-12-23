;;;; src/runtime.lisp -- unconstrained parametrisation, the runtime, SAMPLE and OBSERVE.

(in-package #:vipassana)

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
                        (loop :for e :across (independent-dists dist)
                              :do (let ((k (hmc-dim e)))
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
    (loop :for i :from 1 :below n
          :do (let ((cum 0))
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
    (loop :for i :from 1 :below n
          :do (let ((cum 0d0))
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
