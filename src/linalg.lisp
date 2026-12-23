;;;; src/linalg.lisp -- linear algebra on plain numbers: SVD, QR, eigendecomposition, PCA.

(in-package #:vipassana)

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
            (let ((nrm (sqrt (loop :for i :below m :sum (expt (aref w i) 2)))))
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
          (loop :for q :from (1+ p) :below n
                :do (let ((alpha 0d0) (beta 0d0) (gamma 0d0))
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
                           (setf (aref nrm j) (sqrt (loop :for i :below m :sum (expt (aref wt j i) 2)))))
                         (sort (loop :for j :below n :collect j) #'> :key (lambda (j) (aref nrm j)))))
           (smax (aref nrm (first order)))
           (u (make-array (list m n) :element-type 'double-float :initial-element 0d0))
           (s (make-array n :element-type 'double-float))
           (v (make-array (list n n) :element-type 'double-float))
           (valid (make-array n :initial-element nil)))
      (loop :for j :in order :for k :from 0
            :do (setf (aref s k) (* scale (aref nrm j)))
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
      (:frobenius (sqrt (loop :for i :below (array-total-size m) :sum (expt (row-major-aref m i) 2))))
      (:spectral (aref (nth-value 1 (svd m)) 0))
      (:nuclear (reduce #'+ (nth-value 1 (svd m))))
      (:one (loop :for j :below c :maximize (loop :for i :below r :sum (abs (aref m i j)))))
      (:infinity (loop :for i :below r :maximize (loop :for j :below c :sum (abs (aref m i j))))))))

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
      (let ((normx (sqrt (loop :for i :from k :below m :sum (expt (aref r i k) 2)))))
        (when (> normx 0d0)
          (let ((alpha (if (>= (aref r k k) 0d0) (- normx) normx)))   ; avoids cancellation
            (loop :for i :from k :below m :do (setf (aref w i) (aref r i k)))
            (decf (aref w k) alpha)
            (let ((vv (loop :for i :from k :below m :sum (expt (aref w i) 2))))
              (when (> vv 0d0)
                (loop :for j :from k :below n
                      :do (let ((d 0d0))
                           (loop :for i :from k :below m :do (incf d (* (aref w i) (aref r i j))))
                           (setf d (/ (* 2d0 d) vv))
                           (loop :for i :from k :below m :do (decf (aref r i j) (* d (aref w i))))))
                (dotimes (i m)                                         ; Q <- Q H
                  (let ((d 0d0))
                    (loop :for l :from k :below m :do (incf d (* (aref q i l) (aref w l))))
                    (setf d (/ (* 2d0 d) vv))
                    (loop :for l :from k :below m :do (decf (aref q i l) (* d (aref w l))))))))))
        (loop :for i :from (1+ k) :below m :do (setf (aref r i k) 0d0))))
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
    (let ((mx (loop :for i :below (array-total-size a) :maximize (abs (row-major-aref a i)))))
      (dotimes (i n)
        (loop :for j :from (1+ i) :below n
              :do (when (> (abs (- (aref a i j) (aref a j i))) (* 1d-8 (max 1d0 mx)))
                   (error "SYMMETRIC-EIGEN: the matrix is not symmetric"))
                 (let ((avg (* 0.5d0 (+ (aref a i j) (aref a j i)))))
                   (setf (aref a i j) avg (aref a j i) avg)))))
    (let ((v (%plain-identity n)) (converged nil))
      (dotimes (sweep 100)
        (let ((rotated nil))
          (dotimes (p (1- n))
            (loop :for q :from (1+ p) :below n
                  :do (let ((apq (aref a p q)))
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
      (let* ((order (sort (loop :for i :below n :collect i) #'> :key (lambda (i) (aref a i i))))
             (lam (make-array n :element-type 'double-float))
             (vec (make-array (list n n) :element-type 'double-float)))
        (loop :for j :in order :for k :from 0
              :do (setf (aref lam k) (aref a j j))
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
        (loop :for i :from (1+ k) :below n :when (> (abs (aref w i k)) (abs (aref w p k))) :do (setf p i))
        (when (zerop (aref w p k)) (return-from slogdet (values 0 nil)))
        (unless (= p k) (dotimes (j n) (rotatef (aref w k j) (aref w p j))) (setf sign (- sign)))
        (let ((d (aref w k k)))
          (when (minusp d) (setf sign (- sign)))
          (incf logabs (log (abs d)))
          (loop :for i :from (1+ k) :below n
                :do (let ((f (/ (aref w i k) d)))
                     (loop :for j :from k :below n :do (decf (aref w i j) (* f (aref w k j)))))))))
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
      (dotimes (j p) (setf (aref mean j) (/ (loop :for i :below n :sum (aref x i j)) n)))
      (dotimes (i n) (dotimes (j p) (decf (aref x i j) (aref mean j)))))
    (multiple-value-bind (u s v) (svd x)
      (let* ((kmax (length s)) (k (or components kmax))
             (total (loop :for q :below kmax :sum (expt (aref s q) 2)))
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
