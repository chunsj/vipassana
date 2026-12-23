;;;; src/numerics.lisp -- reverse-mode automatic differentiation: nodes, the tape, scalar rules.

(in-package #:vipassana)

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
          (loop :for c :across *lanczos*
                :for i :from 1
                :do (incf a (/ c (+ x i))))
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
    (loop :for i :from 1 :to k :do (setf c (/ (* c (- (1+ n) i)) i)))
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
    (loop :while (> lam 0d0)
          :do (let* ((chunk (min lam 30d0))
                    (limit (exp (- chunk)))
                    (p 1d0)
                    (k -1))
               (loop :do (incf k)
                        (setf p (* p (random 1d0)))
                     :while (> p limit))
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
