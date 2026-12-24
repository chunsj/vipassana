;;;; src/dollar-ops.lisp -- the $ operations: arithmetic for numbers, complex numbers and nodes.

(in-package #:vipassana)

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
    (if (loop :for i :below n :always (typep (row-major-aref a i) 'double-float))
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

(defmacro %define-node-fn (name (v) form &optional vector-rule)
  "NAME maps a node to a node.  FORM, with V bound to the node's value, returns
the value of the function and its derivative.  VECTOR-RULE, a form of the variable A, replaces the
generic vector-node rule."
  `(progn
     (defun ,(intern (format nil "~a-D" name) (symbol-package name)) (,v)
       ,form)
     (defun ,(intern (format nil "~a-F" name) (symbol-package name)) (a)
       (%fused1-loop a ,v ,form))
     (defun ,(intern (format nil "~a-V" name) (symbol-package name)) (a)
       ,(or vector-rule `(%vfused1-loop a ,v ,form)))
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
          (loop :while (< x 10d0) :do (decf acc (/ 1d0 x)) (incf x 1d0))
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
(defun %vtanh (a)
  "Elementwise tanh of a vnode or array of nodes.  The derivative 1 - tanh^2 is not stored: the
backward pass computes it, with the same arithmetic, from the values of the result."
  (let* ((in (%vnode-of a)) (x (vnode-value in)) (n (length x))
         (y (make-array n :element-type 'double-float)))
    (declare (type vnode in) (type fixnum n) (type (simple-array double-float (*)) x y)
             (optimize speed))
    (dotimes (i n) (setf (aref y i) (tanh (aref x i))))
    (let ((r (%new-vnode y (vnode-dims in))))
      (%on-tape (lambda ()
                  (let ((g (vnode-adjoint r)) (adj (vnode-adjoint in)))
                    (declare (type (simple-array double-float (*)) g adj) (optimize speed))
                    (dotimes (i n)
                      (let ((v (aref y i)))
                        (incf (aref adj i) (* (aref g i) (- 1d0 (* v v)))))))))
      r)))

(%define-node-fn %n-tanh (v) (let ((r (tanh v))) (values r (- 1d0 (* r r)))) (%vtanh a))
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
     (loop :for a := first :then b
           :for b :in rest
           :always (,test (realpart (%val a)) (realpart (%val b))))))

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
    (loop :for row :in rows :for i :from 0
          :do (unless (= (length row) c) (error "$MATRIX: rows of different lengths"))
             (loop :for x :in row :for j :from 0 :do (setf (aref m i j) (%float x))))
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
            (declare (type (simple-array double-float (* *)) a b out) (type fixnum r k c))
            (%mm-nn (%storage a) (%storage b) (%storage out) r k c)
            out)))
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
              (loop :while (<= (+ k 2) j)
                    :do (decf s (* (aref ls (+ io k)) (aref ls (+ jo k))))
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
    (loop :for i :from (1- n) :downto 0
          :do (let ((s (aref b i)))
               (loop :for k :from (1+ i) :below n :do (setf s (%sub2 s (%mul2 (aref l k i) (aref x k)))))
               (setf (aref x i) (%div2 s (aref l i i)))))
    (%tighten x)))

(defun $log-det-chol (l)
  "log det(L L') = 2 sum log L_ii, from the Cholesky factor L."
  (when (%vp1 l) (return-from $log-det-chol (%vlogdet l)))
  (let ((n (%square-size l "$LOG-DET-CHOL")) (s 0))
    (dotimes (i n) (setf s (%add2 s ($log (aref l i i)))))
    (%mul2 2 s)))
