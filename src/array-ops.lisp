;;;; src/array-ops.lisp -- array operations under automatic differentiation: vector nodes, matrices, the larger toolkit.

(in-package #:vipassana)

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
      (loop :for i :of-type fixnum :from (1+ j) :below n
            :do (let ((acc 0d0))
                 (declare (type double-float acc))
                 (loop :for k :of-type fixnum :from j :below i :do (incf acc (* (aref l i k) (aref linv k j))))
                 (setf (aref linv i j) (/ (- acc) (aref l i i))))))
    ;; P = Phi(L^T Lbar)
    (dotimes (i n)
      (dotimes (j (1+ i))
        (let ((acc 0d0))
          (declare (type double-float acc))
          (loop :for k :of-type fixnum :from i :below n :do (incf acc (* (aref l k i) (aref lbar k j))))
          (setf (aref p i j) (if (= i j) (* 0.5d0 acc) acc)))))
    ;; tmp = P Linv, S = Linv^T tmp (both factors lower triangular)
    (dotimes (i n)
      (dotimes (j (1+ i))
        (let ((acc 0d0))
          (declare (type double-float acc))
          (loop :for k :of-type fixnum :from j :to i :do (incf acc (* (aref p i k) (aref linv k j))))
          (setf (aref tmp i j) acc))))
    (dotimes (i n)
      (dotimes (j n)
        (let ((acc 0d0))
          (declare (type double-float acc))
          (loop :for k :of-type fixnum :from (max i j) :below n :do (incf acc (* (aref linv k i) (aref tmp k j))))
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

(defun %mm-nn-scalar (a b y r k c)
  "Y (R by C) += A (R by K) B (K by C), all row-major."
  (declare (type %dvec a b y) (type %dim r k c) (optimize (speed 3) (safety 0) (debug 0)))
  (dotimes (i r)
    (let ((yo (* i c)) (ao (* i k)) (l 0))
      (declare (type %dim yo ao l))
      (loop :while (<= (+ l 4) k)
            :do (let ((a0 (aref a (+ ao l))) (a1 (aref a (+ ao l 1)))
                     (a2 (aref a (+ ao l 2))) (a3 (aref a (+ ao l 3)))
                     (b0 (* l c)) (b1 (* (+ l 1) c)) (b2 (* (+ l 2) c)) (b3 (* (+ l 3) c)))
                 (declare (type double-float a0 a1 a2 a3) (type %dim b0 b1 b2 b3))
                 (dotimes (j c)
                   (setf (aref y (+ yo j))
                         (+ (aref y (+ yo j))
                            (* a0 (aref b (+ b0 j))) (* a1 (aref b (+ b1 j)))
                            (* a2 (aref b (+ b2 j))) (* a3 (aref b (+ b3 j))))))
                 (incf l 4)))
      (loop :while (< l k)
            :do (let ((a0 (aref a (+ ao l))) (b0 (* l c)))
                 (declare (type double-float a0) (type %dim b0))
                 (unless (zerop a0)
                   (dotimes (j c) (incf (aref y (+ yo j)) (* a0 (aref b (+ b0 j))))))
                 (incf l))))))

(defun %mm-nt-scalar (g b adj r k c)
  "ADJ (R by K) += G (R by C) B' where B is K by C: row dot products."
  (declare (type %dvec g b adj) (type %dim r k c) (optimize (speed 3) (safety 0) (debug 0)))
  (dotimes (i r)
    (let ((go (* i c)))
      (declare (type %dim go))
      (dotimes (l k)
        (let ((bo (* l c)) (s0 0d0) (s1 0d0) (j 0))
          (declare (type %dim bo j) (type double-float s0 s1))
          (loop :while (<= (+ j 2) c)
                :do (incf s0 (* (aref g (+ go j)) (aref b (+ bo j))))
                   (incf s1 (* (aref g (+ go j 1)) (aref b (+ bo j 1))))
                   (incf j 2))
          (when (< j c) (incf s0 (* (aref g (+ go j)) (aref b (+ bo j)))))
          (incf (aref adj (+ (* i k) l)) (+ s0 s1)))))))

(defun %mm-tn-scalar (a g adj r k c)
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

;;; The matrix-product kernels use the AVX2 and FMA versions of src/simd-avx2.lisp when this machine
;;; has them, otherwise the SSE2 versions of src/simd.lisp, otherwise the scalar loops above.  (%SIMD-LEVEL)
;;; tells which, from *USE-SIMD* and the CPU.  NT and TN run along the C dimension, so they stay on a
;;; narrower kernel, or scalar, when C is too small to fill a vector.
;;;
;;; The SIMD kernels read B in strips of 8 to 16 columns, a row of B apart.  When B is large each step
;;; lands on another page and another cache line, and the kernels are slower than the scalar loop.  So a
;;; large NN product is cut into panels of 256 rows of B by 64 columns (128 kilobytes, which stay in the
;;; cache for all the rows of A), copied into small arrays; the sums over the inner dimension are
;;; still taken in the same order.  A large TN product is the NN product with the transpose of A.

(defparameter *mm-panel-k* 256 "Rows of B in a panel of the blocked NN product.")
(defparameter *mm-panel-n* 64 "Columns of B in a panel of the blocked NN product.")
(defparameter *mm-block-threshold* 65536
  "The products with a matrix B (K by C) of more elements than this are cut into panels.")

(defun %mm-nn-direct (a b y r k c)
  "Y (R by C) += A (R by K) B (K by C), all row-major."
  #+vipassana-sse2
  (let ((level (%simd-level)))
    (cond #+vipassana-avx2 ((and (eq level :avx2) (%avx2-nn-fits-p r k c)) (%avx2-mm-nn a b y r k c))
          (level (%simd-mm-nn a b y r k c))
          (t (%mm-nn-scalar a b y r k c))))
  #-vipassana-sse2 (%mm-nn-scalar a b y r k c))

(defun %mm-nn-blocked (a b y r k c)
  "The same as %MM-NN-DIRECT, in panels of B (see above)."
  (declare (type %dvec a b y) (type %dim r k c) (optimize (speed 3) (safety 0) (debug 0)))
  (let* ((pk (min k (the %dim *mm-panel-k*))) (pn (min c (the %dim *mm-panel-n*)))
         (ap (make-array (* r pk) :element-type 'double-float))
         (bp (make-array (* pk pn) :element-type 'double-float))
         (yp (make-array (* r pn) :element-type 'double-float)))
    (declare (type %dim pk pn) (type %dvec ap bp yp))
    (loop :for l0 :of-type %dim :from 0 :below k :by pk
          :do (let ((kk (min pk (- k l0))))
                (declare (type %dim kk))
                ;; the columns l0 .. l0+kk-1 of A, as an R by KK array
                (dotimes (i r)
                  (let ((so (+ (the %dim (* i k)) l0)) (to (* i kk)))
                    (declare (type %dim so to))
                    (dotimes (l kk) (setf (aref ap (+ to l)) (aref a (+ so l))))))
                (loop :for j0 :of-type %dim :from 0 :below c :by pn
                      :do (let ((nn (min pn (- c j0))))
                            (declare (type %dim nn))
                            (dotimes (l kk)
                              (let ((so (+ (the %dim (* (+ l0 l) c)) j0)) (to (* l nn)))
                                (declare (type %dim so to))
                                (dotimes (j nn) (setf (aref bp (+ to j)) (aref b (+ so j))))))
                            (dotimes (i r)
                              (let ((so (+ (the %dim (* i c)) j0)) (to (* i nn)))
                                (declare (type %dim so to))
                                (dotimes (j nn) (setf (aref yp (+ to j)) (aref y (+ so j))))))
                            (%mm-nn-direct ap bp yp r kk nn)
                            (dotimes (i r)
                              (let ((to (+ (the %dim (* i c)) j0)) (so (* i nn)))
                                (declare (type %dim so to))
                                (dotimes (j nn) (setf (aref y (+ to j)) (aref yp (+ so j))))))))))
    nil))

(defun %mm-nn (a b y r k c)
  "Y (R by C) += A (R by K) B (K by C), all row-major."
  (if (and (%simd-level) (> (* k c) (the fixnum *mm-block-threshold*)))
      (%mm-nn-blocked a b y r k c)
      (%mm-nn-direct a b y r k c)))

(defun %mm-nt (g b adj r k c)
  "ADJ (R by K) += G (R by C) B' where B is K by C: row dot products."
  #+vipassana-sse2
  (let ((level (%simd-level)))
    (cond #+vipassana-avx2 ((and (eq level :avx2) (>= c 8) (zerop (mod c 4))) (%avx2-mm-nt g b adj r k c))
          ((and level (>= c 4)) (%simd-mm-nt g b adj r k c))
          (t (%mm-nt-scalar g b adj r k c))))
  #-vipassana-sse2 (%mm-nt-scalar g b adj r k c))

(defun %mm-tn-direct (a g adj r k c)
  "ADJ (K by C) += A' G where A is R by K and G is R by C."
  #+vipassana-sse2
  (let ((level (%simd-level)))
    (cond #+vipassana-avx2 ((and (eq level :avx2) (%avx2-tn-fits-p r k c)) (%avx2-mm-tn a g adj r k c))
          ((and level (>= c 4)) (%simd-mm-tn a g adj r k c))
          (t (%mm-tn-scalar a g adj r k c))))
  #-vipassana-sse2 (%mm-tn-scalar a g adj r k c))

(defun %mm-tn (a g adj r k c)
  "ADJ (K by C) += A' G where A is R by K and G is R by C."
  (if (and (%simd-level) (> (* k c) (the fixnum *mm-block-threshold*)))
      (let ((at (make-array (* k r) :element-type 'double-float)))
        (declare (type %dvec a g adj at) (type %dim r k c))
        ;; the transpose of A, K by R, and then ADJ += A' G as an NN product
        (let ((tr (lambda ()
                    (locally (declare (optimize (speed 3) (safety 0) (debug 0)))
                      (dotimes (i r)
                        (let ((so (* i k)))
                          (declare (type %dim so))
                          (dotimes (l k) (setf (aref at (+ (the %dim (* l r)) i)) (aref a (+ so l))))))))))
          (funcall tr))
        (%mm-nn at g adj k r c))
      (%mm-tn-direct a g adj r k c)))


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

(defun $rand (&rest dimensions)
  "A vector (one dimension) or matrix of independent uniform numbers in [0, 1), as double-floats.
The numbers come from *RANDOM-STATE*."
  (let ((a (make-array dimensions :element-type 'double-float)))
    (dotimes (i (array-total-size a) a) (setf (row-major-aref a i) (random 1d0)))))

(defun $randn (&rest dimensions)
  "A vector (one dimension) or matrix of independent standard normal numbers, as double-floats.
The numbers come from *RANDOM-STATE*."
  (let ((a (make-array dimensions :element-type 'double-float)))
    (dotimes (i (array-total-size a) a) (setf (row-major-aref a i) (standard-normal)))))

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

;;; Sub-matrices.  $SUBMATRIX returns a copy (it is differentiable); the SETF forms of $ROW, $COL
;;; and $SUBMATRIX write into a matrix in place.  A matrix of vector-mode nodes cannot be written to.

(defun %index-spec (spec n what)
  "A simple-vector of indices below N for SPEC: NIL (all of them), (:RANGE START END) with START
defaulting to 0 and END, exclusive, to N, or a list or vector of indices."
  (let ((idx (cond ((null spec) (loop :for i :below n :collect i))
                   ((and (consp spec) (eq (first spec) :range))
                    (destructuring-bind (&optional (start 0) end) (rest spec)
                      (loop :for i :from start :below (or end n) :collect i)))
                   ((or (listp spec) (vectorp spec)) (coerce spec 'list))
                   (t (error "~a: ~s is not NIL, (:RANGE start end) or a sequence of indices" what spec)))))
    (dolist (i idx)
      (unless (and (integerp i) (< -1 i n)) (error "~a: index ~s is outside 0..~d" what i (1- n))))
    (coerce idx 'simple-vector)))

(defun $submatrix (m rows cols)
  "A copy of the rows ROWS and columns COLS of the matrix M.  Each is NIL (all), (:RANGE start end)
(END exclusive and optional), or a list or vector of indices, which may repeat or reorder."
  (cond ((%vp1 m)
         (let* ((x (%vnode-of m)) (c (second (vnode-dims x)))
                (ri (%index-spec rows (first (vnode-dims x)) "$SUBMATRIX"))
                (ci (%index-spec cols c "$SUBMATRIX"))
                (nr (length ri)) (nc (length ci)))
           (%vindex x (list nr nc)
                    (%index-vector (* nr nc)
                                   (lambda (k) (+ (* (the fixnum (svref ri (floor k nc))) c)
                                                  (the fixnum (svref ci (mod k nc)))))))))
        (t (%check-matrix m "$SUBMATRIX")
           (let* ((ri (%index-spec rows (array-dimension m 0) "$SUBMATRIX"))
                  (ci (%index-spec cols (array-dimension m 1) "$SUBMATRIX"))
                  (out (make-array (list (length ri) (length ci)))))
             (dotimes (i (length ri))
               (dotimes (j (length ci))
                 (setf (aref out i j) (aref m (svref ri i) (svref ci j)))))
             (%tighten out)))))

(defun %settable-matrix (m what)
  (when (vnode-p m) (error "~a: a matrix of vector-mode nodes cannot be modified in place" what))
  (%check-matrix m what))

(defun %storable (m x what)
  "X as an element of the matrix M."
  (cond ((not (eq (array-element-type m) 'double-float)) x)
        ((node-p x) (error "~a: an AD node cannot be stored in a double-float matrix" what))
        (t (float x 1d0))))

(defun (setf $row) (v m i)
  "Store the vector (or list, or one number for every element) V into row I of the matrix M."
  (%settable-matrix m "(SETF $ROW)")
  (let ((c (array-dimension m 1)))
    (unless (< -1 i (array-dimension m 0)) (error "(SETF $ROW): row ~d of a matrix with ~d rows" i (array-dimension m 0)))
    (if (%scalar-p v)
        (dotimes (j c) (setf (aref m i j) (%storable m v "(SETF $ROW)")))
        (let ((x (coerce v 'simple-vector)))
          (unless (= (length x) c) (error "(SETF $ROW): ~d values for a row of ~d columns" (length x) c))
          (dotimes (j c) (setf (aref m i j) (%storable m (svref x j) "(SETF $ROW)")))))
    v))

(defun (setf $col) (v m j)
  "Store the vector (or list, or one number for every element) V into column J of the matrix M."
  (%settable-matrix m "(SETF $COL)")
  (let ((r (array-dimension m 0)))
    (unless (< -1 j (array-dimension m 1)) (error "(SETF $COL): column ~d of a matrix with ~d columns" j (array-dimension m 1)))
    (if (%scalar-p v)
        (dotimes (i r) (setf (aref m i j) (%storable m v "(SETF $COL)")))
        (let ((x (coerce v 'simple-vector)))
          (unless (= (length x) r) (error "(SETF $COL): ~d values for a column of ~d rows" (length x) r))
          (dotimes (i r) (setf (aref m i j) (%storable m (svref x i) "(SETF $COL)")))))
    v))

(defun (setf $submatrix) (x m rows cols)
  "Store X, a matrix with the shape of the selection or one number for every element, into the rows
ROWS and columns COLS of the matrix M (see $SUBMATRIX for the selections)."
  (%settable-matrix m "(SETF $SUBMATRIX)")
  (let* ((ri (%index-spec rows (array-dimension m 0) "(SETF $SUBMATRIX)"))
         (ci (%index-spec cols (array-dimension m 1) "(SETF $SUBMATRIX)"))
         (nr (length ri)) (nc (length ci)))
    (if (%scalar-p x)
        (dotimes (i nr) (dotimes (j nc) (setf (aref m (svref ri i) (svref ci j)) (%storable m x "(SETF $SUBMATRIX)"))))
        (progn
          (unless (and (arrayp x) (= (array-rank x) 2) (= (array-dimension x 0) nr) (= (array-dimension x 1) nc))
            (error "(SETF $SUBMATRIX): a ~d by ~d selection cannot take ~a" nr nc
                   (if (arrayp x) (format nil "an array of dimensions ~a" (array-dimensions x)) x)))
          ;; X is read completely first, so that it may be a part of M itself
          (let ((tmp (make-array (* nr nc))))
            (dotimes (k (* nr nc)) (setf (svref tmp k) (row-major-aref x k)))
            (dotimes (i nr)
              (dotimes (j nc)
                (setf (aref m (svref ri i) (svref ci j)) (%storable m (svref tmp (+ (* i nc) j)) "(SETF $SUBMATRIX)")))))))
    x))

(defun $cat (&rest items)
  "The vector of all the elements of the vectors, lists and numbers ITEMS, in order."
  (%tighten (coerce (loop :for x :in items
                          :append (cond ((%scalar-p x) (list x))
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
      (loop :for x :across v :maximize (realpart (%val x)))))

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
        (loop :for i :from (1+ k) :below n
              :when (> (abs (realpart (%val (aref w i k)))) (abs (realpart (%val (aref w p k))))) :do (setf p i))
        (when (zerop (%val (aref w p k))) (error "$SOLVE: the matrix is singular"))
        (unless (= p k)
          (dotimes (j n) (rotatef (aref w k j) (aref w p j)))
          (dotimes (j m) (rotatef (aref r k j) (aref r p j))))
        (loop :for i :from (1+ k) :below n
              :do (let ((f (%div2 (aref w i k) (aref w k k))))
                   (loop :for j :from k :below n :do (setf (aref w i j) (%sub2 (aref w i j) (%mul2 f (aref w k j)))))
                   (dotimes (j m) (setf (aref r i j) (%sub2 (aref r i j) (%mul2 f (aref r k j)))))))))
    (let ((x (make-array (list n m))))
      (loop :for i :from (1- n) :downto 0
            :do (dotimes (c m)
                 (let ((s (aref r i c)))
                   (loop :for j :from (1+ i) :below n :do (setf s (%sub2 s (%mul2 (aref w i j) (aref x j c)))))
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
