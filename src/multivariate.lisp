;;;; src/multivariate.lisp -- multivariate and matrix-valued distributions.

(in-package #:vipassana)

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
                     (loop :for (v . p) :in s
                           :nconc (loop :for (vs . ps) :in rest
                                       :collect (cons (cons v vs) (* p ps))))))))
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
                   (loop :for c :from 0 :to remaining
                         :do (rec (1+ i) (- remaining c) (cons c acc))))))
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
    (independent (loop :for i :below n
                       :collect (apply constructor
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
              (+ const (loop :for i :below n
                             :for zi := (aref z i) :for ni := (if nv (aref nv i) (float ns 1d0))
                             :for pi- := (if (%vec-arg-p p) (aref (%vec-values p) i) (float (%val p) 1d0))
                             :sum (+ (if (> zi 0d0) (* zi (log pi-)) 0d0) (if (< zi ni) (* (- ni zi) (log (- 1d0 pi-))) 0d0))))))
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
            (loop :for zi :across z :for pi- :across (%vec-values p)
                  :sum (cond ((and (= zi 1d0) (> pi- 0d0)) (log pi-)) ((and (= zi 0d0) (< pi- 1d0)) (log (- 1d0 pi-))) (t 0d0)))))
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
                   (loop :for (v . p) :in (support (car ds))
                         :nconc (loop :for (vs . ps) :in rest
                                     :collect (cons (cons v vs) (* p ps))))))))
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
    (loop :for i :from 1 :below n
          :do (let ((cum 0d0))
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
               (loop :for k :below (* n n) :always (%scalar-p (row-major-aref l k))))
      (let ((total 0))
        (loop :for i :from 1 :below n
              :do (let ((cum 0))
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
      (let ((s 0)) (loop :for j :from 1 :to n :do (setf s ($+ s ($log-gamma ($+ a (/ (- 1 j) 2d0)))))) s)))

(defun %solved-frobenius (l b)
  "The sum of squares of the entries of L^-1 B, for a lower-triangular L."
  (let ((s 0))
    (dotimes (j (array-dimension b 1) s)
      (let ((y ($solve-lower l (%column b j)))) (setf s ($+ s ($dot y y)))))))

(defun %matrix-value-p (x n)
  (and (arrayp x) (= (array-rank x) 2) (equal (array-dimensions x) (list n n))
       (loop :for k :below (* n n) :always (%scalar-p (row-major-aref x k)))))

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
