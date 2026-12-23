;;;; src/more-distributions.lisp -- more structured distributions; EMPIRICAL, HISTOGRAM and KDE.

(in-package #:vipassana)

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
    (loop :while (< lo hi)
          :do (let ((mid (ash (+ lo hi) -1)))
               (if (< (aref vec mid) x) (setf lo (1+ mid)) (setf hi mid))))
    lo))

(defun %upper-bound (vec x)
  "The first index of the sorted vector VEC whose element is > X (length if none)."
  (let ((lo 0) (hi (length vec)))
    (loop :while (< lo hi)
          :do (let ((mid (ash (+ lo hi) -1)))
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
      (loop :for i :below k
            :unless (< (aref edges i) (aref edges (1+ i)))
              :do (error "HISTOGRAM: the bin edges must be strictly increasing"))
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
           (images (loop :for x :across sorted
                         :collect x
                         :when lo :collect (- (* 2 lo) x)
                         :when hi :collect (- (* 2 hi) x)))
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
            (loop :for i :from from :below to
                  :do (let ((z ($/ ($- x (aref pts i)) h)))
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
    (loop :for i :below (length ps)
          :for p := (dbl (%val (aref ps i)))
          :when (> p 0) :collect (cons i p))))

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
