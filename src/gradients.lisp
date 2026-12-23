;;;; src/gradients.lisp -- more vector rules, the Cholesky factorisation, the reverse-mode gradient functions.

(in-package #:vipassana)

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
        (loop :for i :of-type fixnum :from (1+ k) :below n
              :do (let ((v (abs (aref lu (+ (* i n) k))))) (when (> v big) (setf big v p i))))
        (when (zerop big) (error "$SOLVE: the matrix is singular"))
        (unless (= p k)
          (dotimes (j n) (rotatef (aref lu (+ (* k n) j)) (aref lu (+ (* p n) j))))
          (rotatef (aref perm k) (aref perm p)))
        (let ((pivot (aref lu (+ (* k n) k))))
          (declare (type double-float pivot))
          (loop :for i :of-type fixnum :from (1+ k) :below n
                :do (let ((f (/ (aref lu (+ (* i n) k)) pivot)))
                     (declare (type double-float f))
                     (setf (aref lu (+ (* i n) k)) f)
                     (unless (zerop f)
                       (loop :for j :of-type fixnum :from (1+ k) :below n
                             :do (decf (aref lu (+ (* i n) j)) (* f (aref lu (+ (* k n) j)))))))))))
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
            (loop :for i :of-type fixnum :from (1- n) :downto 0
                  :do (let ((sum (aref x (+ (* i m) c))))
                       (declare (type double-float sum))
                       (loop :for k :of-type fixnum :from (1+ i) :below n
                             :do (decf sum (* (aref lu (+ (* i n) k)) (aref x (+ (* k m) c)))))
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
            (loop :for i :of-type fixnum :from (1- n) :downto 0
                  :do (let ((sum (aref w i)))
                       (declare (type double-float sum))
                       (loop :for k :of-type fixnum :from (1+ i) :below n
                             :do (decf sum (* (aref lu (+ (* k n) i)) (aref w k))))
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
