;;;; src/neural-networks.lisp -- activations, array primitives, networks, optimizers, training, Bayesian networks.

(in-package #:vipassana)

;;; ------------------------------------------------------------------
;;; Neural networks
;;;
;;; Feed-forward networks on top of the vector reverse-mode gradients (VAD-GRADIENT).
;;; A network is a description (MAKE-NETWORK); its parameters live in ONE flat vector
;;; of double-floats, which is what the gradient code, the optimizers and the samplers
;;; (:NUTS, :HMC, :ADVI) all work with.  NETWORK-FORWARD takes that vector either as
;;; plain numbers or as a vector node, so the same function computes predictions and
;;; is differentiated, and a Bayesian neural network is a query that SAMPLEs the
;;; vector and calls it.  Data matrices have one row per example.

;;; Activations (elementwise; numbers, arrays and nodes).

(defun %relu-number (z) (if (> (realpart z) 0d0) z 0d0))
(defun %softplus-number (z)
  (if (complexp z)
      (log (+ 1 (exp z)))
      (let ((z (float z 1d0))) (+ (max z 0d0) (%log1p (exp (- (abs z))))))))

(%define-node-fn %n-relu (v) (if (> v 0d0) (values v 1d0) (values 0d0 0d0)))
(%define-node-fn %n-softplus (v) (values (%softplus-number v) (%sigmoid-number v)))

(%define-unary $relu %relu-number %n-relu "max(x, 0), elementwise.")
(%define-unary $softplus %softplus-number %n-softplus "log(1 + exp(x)), elementwise, stable for large |x|.")

(defun $leaky-relu (x &optional (alpha 0.01d0))
  "x for positive x and ALPHA x otherwise, elementwise."
  ($- ($relu x) ($* alpha ($relu ($- x)))))

(defun $swish (x) "x sigmoid(x), elementwise." ($* x ($sigmoid x)))

(defun $gelu (x)
  "The Gaussian error linear unit, in its tanh approximation, elementwise."
  ($* 0.5d0 ($* x ($+ 1d0 ($tanh ($* 0.7978845608028654d0 ($+ x ($* 0.044715d0 ($* x ($* x x))))))))))

;;; Array primitives that the network needs and the $ operations do not have.  Each
;;; accepts plain arrays or nodes and returns a plain array when no argument is a node.

(defun %plain-array (y dims)
  (if (= (length dims) 1)
      y
      (let ((a (make-array dims :element-type 'double-float)))
        (replace (%storage a) y)
        a)))

(defun $reshape (x dims)
  "The elements of the array or vector X, in row-major order, as an array of dimensions
DIMS (a list, or one number for a vector)."
  (let ((dims (if (listp dims) dims (list dims))))
    (multiple-value-bind (xv c owner) (%operand x)
      (declare (ignore c))
      (unless (and xv (= (length xv) (reduce #'* dims)))
        (error "$RESHAPE: ~a elements cannot have dimensions ~a" (and xv (length xv)) dims))
      (let ((y (copy-seq xv)))
        (if owner
            (let ((out (%new-vnode y dims)))
              (%on-tape (lambda ()
                          (let ((g (vnode-adjoint out)) (adj (vnode-adjoint owner)))
                            (dotimes (i (length g)) (incf (aref adj i) (aref g i))))))
              out)
            (%plain-array y dims))))))

;;; The loops of $ADD-BIAS, typed so that the arithmetic is not generic.

(defun %add-bias-rows (xm xb y r c)
  "Y (R by C) = XM (R by C) with the vector XB added to every row."
  (declare (type %dvec xm xb y) (type %dim r c) (optimize (speed 3) (safety 0) (debug 0)))
  (dotimes (i r)
    (let ((o (* i c)))
      (declare (type %dim o))
      (dotimes (j c) (setf (aref y (+ o j)) (+ (aref xm (+ o j)) (aref xb j)))))))

(defun %add-into (adj g n)
  "ADJ[k] += G[k] for k below N."
  (declare (type %dvec adj g) (type %dim n) (optimize (speed 3) (safety 0) (debug 0)))
  (dotimes (k n) (incf (aref adj k) (aref g k))))

(defun %add-column-sums (adj g r c)
  "ADJ[j] += the sum over the rows i of G[i, j], the rows taken in order."
  (declare (type %dvec adj g) (type %dim r c) (optimize (speed 3) (safety 0) (debug 0)))
  (dotimes (i r)
    (let ((o (* i c)))
      (declare (type %dim o))
      (dotimes (j c) (incf (aref adj j) (aref g (+ o j)))))))

(defun $add-bias (m b)
  "The matrix M (rows x columns) with the vector B (one number per column) added to every row."
  (multiple-value-bind (xm cm om dm) (%operand m)
    (declare (ignore cm))
    (multiple-value-bind (xb cb ob db) (%operand b)
      (declare (ignore cb))
      (unless (and xm xb (= (length dm) 2) (= (length db) 1) (= (second dm) (first db)))
        (error "$ADD-BIAS needs a matrix and a vector with one element per column"))
      (destructuring-bind (r c) dm
        (declare (type %dim r c))
        (let ((y (make-array (* r c) :element-type 'double-float)))
          (declare (type %dvec xm xb y))
          (%add-bias-rows xm xb y r c)
          (if (or om ob)
              (let ((out (%new-vnode y dm)))
                (%on-tape
                 (lambda ()
                   (let ((g (vnode-adjoint out)))
                     (when om
                       (let ((adj (vnode-adjoint om))) (%add-into adj g (* r c))))
                     (when ob
                       (%add-column-sums (vnode-adjoint ob) g r c)))))
                out)
              (%plain-array y dm)))))))

(defun %rows-softmax (xm r c)
  "(values LOG-SOFTMAX SOFTMAX) of every row of the r x c matrix with data XM."
  (declare (type %dvec xm) (type fixnum r c))
  (let ((ls (make-array (* r c) :element-type 'double-float))
        (p (make-array (* r c) :element-type 'double-float)))
    (dotimes (i r)
      (let* ((o (* i c)) (mx (aref xm o)) (s 0d0))
        (declare (type double-float mx s))
        (dotimes (j c) (setf mx (max mx (aref xm (+ o j)))))
        (dotimes (j c) (incf s (exp (- (aref xm (+ o j)) mx))))
        (let ((lse (+ mx (log s))))
          (dotimes (j c)
            (let ((v (- (aref xm (+ o j)) lse)))
              (setf (aref ls (+ o j)) v (aref p (+ o j)) (exp v)))))))
    (values ls p)))

(defun $log-softmax-rows (m)
  "log softmax of every row of the matrix M."
  (multiple-value-bind (xm cm om dm) (%operand m)
    (declare (ignore cm))
    (unless (and xm (= (length dm) 2)) (error "$LOG-SOFTMAX-ROWS needs a matrix"))
    (destructuring-bind (r c) dm
      (multiple-value-bind (ls p) (%rows-softmax xm r c)
        (declare (type %dvec p))
        (if om
            (let ((out (%new-vnode ls dm)))
              (%on-tape
               (lambda ()
                 (let ((g (vnode-adjoint out)) (adj (vnode-adjoint om)))
                   (dotimes (i r)
                     (let ((o (* i c)) (sg 0d0))
                       (declare (type double-float sg))
                       (dotimes (j c) (incf sg (aref g (+ o j))))
                       (dotimes (j c) (incf (aref adj (+ o j)) (- (aref g (+ o j)) (* (aref p (+ o j)) sg)))))))))
              out)
            (%plain-array ls dm))))))

(defun $softmax-rows (m)
  "softmax of every row of the matrix M."
  (multiple-value-bind (xm cm om dm) (%operand m)
    (declare (ignore cm))
    (unless (and xm (= (length dm) 2)) (error "$SOFTMAX-ROWS needs a matrix"))
    (destructuring-bind (r c) dm
      (multiple-value-bind (ls p) (%rows-softmax xm r c)
        (declare (ignore ls) (type %dvec p))
        (if om
            (let ((out (%new-vnode (copy-seq p) dm)))
              (%on-tape
               (lambda ()
                 (let ((g (vnode-adjoint out)) (adj (vnode-adjoint om)))
                   (dotimes (i r)
                     (let ((o (* i c)) (sg 0d0))
                       (declare (type double-float sg))
                       (dotimes (j c) (incf sg (* (aref g (+ o j)) (aref p (+ o j)))))
                       (dotimes (j c) (incf (aref adj (+ o j)) (* (aref p (+ o j)) (- (aref g (+ o j)) sg)))))))))
              out)
            (%plain-array p dm))))))

(defun %nn-scalar (value owner back)
  "VALUE as a node whose adjoint G is passed to BACK, if OWNER; else the number."
  (if owner
      (let ((out (%make-node (float value 1d0) nil 0d0 nil 0d0)))
        (%on-tape (lambda () (let ((g (node-adjoint out))) (unless (zerop g) (funcall back g)))))
        out)
      (float value 1d0)))

(defun $cross-entropy (logits labels &key (reduction :mean))
  "The cross entropy of the class LABELS (a vector of integers 0 ... c-1, one per row)
under the softmax of the rows of the matrix LOGITS: the mean over the rows, or with
REDUCTION :SUM the sum."
  (multiple-value-bind (xm cm om dm) (%operand logits)
    (declare (ignore cm))
    (unless (and xm (= (length dm) 2)) (error "$CROSS-ENTROPY needs a matrix of logits"))
    (destructuring-bind (r c) dm
      (let ((labels (coerce labels 'simple-vector)))
        (unless (= (length labels) r) (error "$CROSS-ENTROPY: ~d labels for ~d rows" (length labels) r))
        (multiple-value-bind (ls p) (%rows-softmax xm r c)
          (declare (type %dvec p))
          (let* ((total (- (loop :for i :below r
                                 :sum (let ((y (svref labels i)))
                                       (unless (and (integerp y) (< -1 y c)) (error "$CROSS-ENTROPY: bad label ~s" y))
                                       (aref ls (+ (* i c) y))))))
                 (scale (if (eq reduction :mean) (/ 1d0 r) 1d0)))
            (%nn-scalar (* total scale) om
                        (lambda (g)
                          (let ((adj (vnode-adjoint om)))
                            (dotimes (i r)
                              (dotimes (j c)
                                (incf (aref adj (+ (* i c) j))
                                      (* g scale (- (aref p (+ (* i c) j)) (if (= j (svref labels i)) 1d0 0d0)))))))))))))))

(defun $categorical-logit-lp (logits labels)
  "The log probability of the class LABELS under the softmax of the rows of LOGITS, summed over the rows."
  ($- ($cross-entropy logits labels :reduction :sum)))

(defun $bernoulli-logit-lp (logits ys)
  "The log probability of the 0/1 values YS when the probability of a 1 is sigmoid(LOGITS), summed."
  (multiple-value-bind (z cz oz) (%operand logits)
    (declare (ignore cz))
    (let ((ys (%as-vector ys)))
      (unless (and z (= (length z) (length ys))) (error "$BERNOULLI-LOGIT-LP: ~a logits for ~d values" (and z (length z)) (length ys)))
      (let ((total 0d0))
        (declare (type double-float total))
        (dotimes (i (length ys)) (incf total (- (* (aref ys i) (aref z i)) (%softplus-number (aref z i)))))
        (%nn-scalar total oz
                    (lambda (g)
                      (let ((adj (vnode-adjoint oz)))
                        (dotimes (i (length ys))
                          (incf (aref adj i) (* g (- (aref ys i) (%sigmoid-number (aref z i)))))))))))))

;;; A log-density term, as PyMC's pm.Potential: (potential lp) adds LP (a number or a node) to the log joint.

(defclass potential-dist (distribution) ((lp :initarg :lp :reader potential-dist-lp)))
(defmethod log-pdf ((d potential-dist) x) (declare (ignore x)) (potential-dist-lp d))
(defun potential (lp)
  "Add the log density LP to the log joint density of the running query."
  (observe (make-instance 'potential-dist :lp lp) 0))

;;; Network description.

(defstruct (network (:constructor %make-network) (:copier nil))
  (input-dim 0 :type fixnum)
  (layers nil :type list)               ; (:dense in out activation w-offset b-offset) or (:dropout rate)
  (count 0 :type fixnum)
  (output-dim 0 :type fixnum))

(defmethod print-object ((n network) stream)
  (print-unreadable-object (n stream :type t)
    (format stream "~d" (network-input-dim n))
    (dolist (l (network-layers n))
      (if (eq (first l) :dense)
          (format stream " -> ~d~@[ ~(~a~)~]" (third l) (fourth l))
          (format stream " dropout ~,2f" (second l))))
    (format stream ", ~d parameters" (network-count n))))

(defun dense (units &optional activation)
  "A fully connected layer with UNITS outputs and the ACTIVATION :RELU, :TANH, :SIGMOID,
:SOFTPLUS, :GELU, :SWISH, :LEAKY-RELU, or NIL for none, for MAKE-NETWORK."
  (list :dense units activation))

(defun dropout (rate)
  "A dropout layer that zeroes a fraction RATE of its inputs while training, for MAKE-NETWORK."
  (list :dropout rate))

(defun make-network (input-dim &rest layers)
  "A network for INPUT-DIM inputs with the LAYERS made by DENSE and DROPOUT.  The
parameters of a dense layer are its weights (inputs x units, row-major) and then its
biases, layer after layer, in one vector of NETWORK-PARAM-COUNT numbers."
  (let ((width input-dim) (offset 0) (out '()))
    (dolist (l layers)
      (ecase (first l)
        (:dense
         (destructuring-bind (units activation) (rest l)
           (%activation activation)
           (push (list :dense width units activation offset (+ offset (* width units))) out)
           (incf offset (+ (* width units) units))
           (setf width units)))
        (:dropout (push (list :dropout (second l)) out))))
    (%make-network :input-dim input-dim :layers (nreverse out) :count offset :output-dim width)))

(defun network-param-count (net) "The number of parameters of NET." (network-count net))

(defun %activation (kw)
  (ecase kw
    ((nil :linear :identity) #'identity)
    (:relu #'$relu) (:tanh #'$tanh) (:sigmoid #'$sigmoid) (:softplus #'$softplus)
    (:gelu #'$gelu) (:swish #'$swish) (:leaky-relu #'$leaky-relu)))

(defun network-init (net &key (scheme :glorot))
  "A random parameter vector for NET: weights from Normal(0, 2/(in + out)) for :GLOROT or
Normal(0, 2/in) for :HE, biases zero."
  (let ((p (make-array (network-count net) :element-type 'double-float :initial-element 0d0)))
    (dolist (l (network-layers net) p)
      (when (eq (first l) :dense)
        (destructuring-bind (in out act wo bo) (rest l)
          (declare (ignore act))
          (let ((sd (sqrt (/ 2d0 (ecase scheme (:glorot (+ in out)) (:he in))))))
            (loop :for k :from wo :below bo :do (setf (aref p k) (* sd (standard-normal))))))))))

(defun %as-matrix (x)
  "X as a matrix of double-floats: a 2-d array, a list of rows, or a list of numbers (one column)."
  (cond ((and (arrayp x) (= (array-rank x) 2))
         (if (typep x '(simple-array double-float (* *))) x
             (let ((a (make-array (array-dimensions x) :element-type 'double-float)))
               (dotimes (i (array-total-size x) a) (setf (row-major-aref a i) (float (row-major-aref x i) 1d0))))))
        ((and (listp x) (listp (first x)))
         (let* ((r (length x)) (c (length (first x))) (a (make-array (list r c) :element-type 'double-float)))
           (loop :for row :in x :for i :from 0 :do (loop :for v :in row :for j :from 0 :do (setf (aref a i j) (float v 1d0))))
           a))
        ((and (vectorp x) (not (stringp x)))
         (let ((a (make-array (list (length x) 1) :element-type 'double-float)))
           (dotimes (i (length x) a) (setf (aref a i 0) (float (aref x i) 1d0)))))
        ((listp x) (%as-matrix (coerce x 'vector)))
        (t (error "Not a matrix: ~s" x))))

(defun %as-vector (x)
  (cond ((typep x '(simple-array double-float (*))) x)
        ((listp x) (map '(simple-array double-float (*)) (lambda (v) (float v 1d0)) x))
        ((vectorp x) (map '(simple-array double-float (*)) (lambda (v) (float v 1d0)) x))
        (t (error "Not a vector: ~s" x))))

(defun network-forward (net params x &key training)
  "The outputs of NET for the inputs X (rows are examples) with the parameter vector PARAMS,
a matrix with one row per example.  PARAMS may be numbers or a vector node (so the result
can be differentiated); with TRAINING true the dropout layers drop units."
  (let ((h (%as-matrix x)))
    (unless (= (array-dimension h 1) (network-input-dim net))
      (error "NETWORK-FORWARD: the network takes ~d inputs, X has ~d columns" (network-input-dim net) (array-dimension h 1)))
    (dolist (l (network-layers net) h)
      (ecase (first l)
        (:dense
         (destructuring-bind (in out act wo bo) (rest l)
           (let ((w ($reshape ($subvector params wo bo) (list in out)))
                 (b ($subvector params bo (+ bo out))))
             (setf h (funcall (%activation act) ($add-bias ($matmul h w) b))))))
        (:dropout
         (when (and training (plusp (second l)))
           (let* ((keep (- 1d0 (second l)))
                  (mask (make-array (if (vnode-p h) (vnode-dims h) (array-dimensions h))
                                    :element-type 'double-float)))
             (dotimes (i (array-total-size mask))
               (setf (row-major-aref mask i) (if (< (random 1d0) keep) (/ 1d0 keep) 0d0)))
             (setf h ($* h mask)))))))))

(defun network-predict (net params x)
  "The outputs of NET at PARAMS for X as a plain matrix."
  (%as-matrix (network-forward net (%as-vector params) x)))

(defun network-predict-probabilities (net params x)
  "Class probabilities: the softmax of the rows of the outputs, or for a network with one
output the probability sigmoid(output) of class 1 (a matrix with one column)."
  (let ((out (network-predict net params x)))
    (if (= (array-dimension out 1) 1)
        ($sigmoid out)
        ($softmax-rows out))))

(defun network-classify (net params x)
  "The most probable class of each row of X, a vector of integers."
  (let* ((p (network-predict-probabilities net params x)) (r (array-dimension p 0)) (c (array-dimension p 1)))
    (if (= c 1)
        (coerce (loop :for i :below r :collect (if (> (aref p i 0) 0.5d0) 1 0)) 'simple-vector)
        (coerce (loop :for i :below r
                      :collect (let ((best 0)) (dotimes (j c best) (when (> (aref p i j) (aref p i best)) (setf best j)))))
                'simple-vector))))

;;; Losses.

(defun network-loss (net params x y &key (loss :mse) (l2 0d0) training)
  "The loss of NET at PARAMS on the examples X, Y: :MSE (mean of squared errors, Y a matrix
or vector), :CROSS-ENTROPY (Y the class numbers) or :BCE (binary cross entropy for one output
unit, Y of 0s and 1s), plus L2/2 times the sum of the squared parameters.  PARAMS may be
a vector node."
  (let* ((out (network-forward net params x :training training))
         (n (array-dimension (%as-matrix x) 0))
         (data (ecase loss
                 (:mse (let* ((k (network-output-dim net)) (ym (%as-matrix y)) (diff ($- out ym)))
                         ($/ ($sum ($* diff diff)) (float (* n k) 1d0))))
                 (:cross-entropy ($cross-entropy out y))
                 (:bce ($/ ($- ($bernoulli-logit-lp ($reshape out n) y)) (float n 1d0))))))
    (if (plusp l2)
        ($+ data ($* (* 0.5d0 l2) ($dot params params)))
        data)))

(defun network-gradient (net params x y &key (loss :mse) (l2 0d0) training)
  "(values GRADIENT LOSS-VALUE) of NETWORK-LOSS with respect to the parameter vector PARAMS."
  (let* ((n (network-count net)) (value 0d0)
         (g (vad-gradient (lambda (q)
                            (let ((l (network-loss net ($subvector q 0 n) x y :loss loss :l2 l2 :training training)))
                              (setf value (%dv l))
                              l))
                          (%as-vector params))))
    (values g value)))

;;; Optimizers.

(defstruct (optimizer (:constructor %make-optimizer) (:copier nil))
  kind lr beta1 beta2 epsilon momentum weight-decay m v (steps 0 :type fixnum))

(defun make-optimizer (kind n &key (lr 1d-2) (beta1 0.9d0) (beta2 0.999d0) (epsilon 1d-8) (momentum 0.9d0) (weight-decay 0d0))
  "An optimizer for N parameters: KIND is :SGD, :MOMENTUM, :ADAM or :ADAMW (Adam with
decoupled weight decay WEIGHT-DECAY)."
  (unless (member kind '(:sgd :momentum :adam :adamw)) (error "Unknown optimizer ~s" kind))
  (%make-optimizer :kind kind :lr (float lr 1d0) :beta1 beta1 :beta2 beta2 :epsilon epsilon :momentum momentum
                   :weight-decay weight-decay
                   :m (make-array n :element-type 'double-float :initial-element 0d0)
                   :v (make-array n :element-type 'double-float :initial-element 0d0)))

(defun optimizer-step (opt params grad &key clip)
  "One update of the parameter vector PARAMS (changed in place) from the gradient GRAD.  CLIP,
if given, is the largest allowed Euclidean norm of the gradient."
  (declare (type %dvec params))
  (let* ((n (length params)) (lr (optimizer-lr opt))
         (g (map '(simple-array double-float (*)) (lambda (v) (float v 1d0)) grad))
         (m (optimizer-m opt)) (v (optimizer-v opt)))
    (declare (type %dvec g m v) (type double-float lr))
    (when clip
      (let ((norm (sqrt (loop :for e :across g :sum (* e e)))))
        (when (> norm clip) (let ((s (/ clip norm))) (dotimes (i n) (setf (aref g i) (* s (aref g i))))))))
    (incf (optimizer-steps opt))
    (ecase (optimizer-kind opt)
      (:sgd (dotimes (i n) (decf (aref params i) (* lr (aref g i)))))
      (:momentum (let ((mu (optimizer-momentum opt)))
                   (dotimes (i n)
                     (setf (aref m i) (+ (* mu (aref m i)) (aref g i)))
                     (decf (aref params i) (* lr (aref m i))))))
      ((:adam :adamw)
       (let* ((b1 (optimizer-beta1 opt)) (b2 (optimizer-beta2 opt)) (eps (optimizer-epsilon opt))
              (tt (optimizer-steps opt))
              (c1 (- 1d0 (expt b1 tt))) (c2 (- 1d0 (expt b2 tt)))
              (wd (if (eq (optimizer-kind opt) :adamw) (optimizer-weight-decay opt) 0d0)))
         (dotimes (i n)
           (setf (aref m i) (+ (* b1 (aref m i)) (* (- 1d0 b1) (aref g i)))
                 (aref v i) (+ (* b2 (aref v i)) (* (- 1d0 b2) (aref g i) (aref g i))))
           (decf (aref params i)
                 (+ (* lr (/ (/ (aref m i) c1) (+ (sqrt (/ (aref v i) c2)) eps)))
                    (* lr wd (aref params i))))))))
    params))

;;; Training.

(defun %select-rows (a idx)
  (if (and (arrayp a) (= (array-rank a) 2))
      (let ((out (make-array (list (length idx) (array-dimension a 1)) :element-type 'double-float)))
        (loop :for i :in idx :for r :from 0
              :do (dotimes (j (array-dimension a 1)) (setf (aref out r j) (aref a i j))))
        out)
      (let ((out (make-array (length idx))))
        (loop :for i :in idx :for r :from 0 :do (setf (svref out r) (aref a i)))
        out)))

(defun %shuffle (list)
  (let ((v (coerce list 'simple-vector)))
    (loop :for i :from (1- (length v)) :downto 1
          :do (rotatef (svref v i) (svref v (random (1+ i)))))
    (coerce v 'list)))

(defun fit-network (net x y &key params (loss :mse) (optimizer :adam) (lr 1d-2) (epochs 100) batch-size
                              (l2 0d0) (weight-decay 0d0) (momentum 0.9d0) clip (lr-decay 1d0)
                              validation patience (shuffle t) verbose)
  "Train NET on the examples X (rows) and Y by minibatch gradient descent.  Returns
(values PARAMS HISTORY).
  LOSS         :MSE, :CROSS-ENTROPY (Y: class numbers 0 ...) or :BCE (one output, Y: 0s and 1s).
  OPTIMIZER    :ADAM (default), :ADAMW, :SGD or :MOMENTUM, with learning rate LR multiplied by
               LR-DECAY after each epoch; L2, a penalty L2/2 |params|^2 in the loss (a Gaussian
               prior with sd s corresponds to L2 = 2 sigma^2 / (N s^2) for Gaussian noise sd sigma); WEIGHT-DECAY for :ADAMW; CLIP, the largest gradient norm.
  PARAMS       the starting vector (default NETWORK-INIT); it is changed in place.
  BATCH-SIZE   examples per update (default all).
  VALIDATION   (x y) to monitor; with PATIENCE, training stops after that many epochs without
               an improvement and the best parameters are restored.
  VERBOSE      print the losses every VERBOSE epochs.
HISTORY is a plist (:TRAIN losses :VALIDATION losses :BEST-EPOCH k)."
  (let* ((xm (%as-matrix x)) (n (array-dimension xm 0))
         (ys (if (eq loss :mse) (%as-matrix y) (coerce y 'simple-vector)))
         (params (or params (network-init net)))
         (opt (make-optimizer optimizer (length params) :lr lr :momentum momentum :weight-decay weight-decay))
         (bs (min n (or batch-size n)))
         (train '()) (valid '()) (best nil) (best-params nil) (best-epoch 0) (stale 0))
    (when (and validation (not (eq loss :mse))) (setf validation (list (first validation) (coerce (second validation) 'simple-vector))))
    (when (and validation (eq loss :mse)) (setf validation (list (first validation) (%as-matrix (second validation)))))
    (dotimes (epoch epochs)
      (let ((order (if shuffle (%shuffle (loop :for i :below n :collect i)) (loop :for i :below n :collect i)))
            (total 0d0) (count 0))
        (loop :while order
              :do (let* ((idx (loop :repeat bs :while order :collect (pop order)))
                        (xb (%select-rows xm idx)) (yb (%select-rows ys idx)))
                   (multiple-value-bind (g value) (network-gradient net params xb yb :loss loss :l2 l2 :training t)
                     (optimizer-step opt params g :clip clip)
                     (incf total (* value (length idx))) (incf count (length idx)))))
        (push (/ total count) train)
        (setf (optimizer-lr opt) (* (optimizer-lr opt) lr-decay))
        (when validation
          (let ((v (%dv (network-loss net params (first validation) (second validation) :loss loss))))
            (push v valid)
            (when (or (null best) (< v best))
              (setf best v best-params (copy-seq params) best-epoch epoch stale 0))
            (when (and best (> v best)) (incf stale))
            (when (and patience (>= stale patience)) (return))))
        (when (and verbose (zerop (mod epoch verbose)))
          (format t "  epoch ~4d  train ~,5f~@[  validation ~,5f~]~%" epoch (first train) (first valid)))))
    (when (and validation patience best-params) (replace params best-params))
    (values params (list :train (nreverse train) :validation (nreverse valid) :best-epoch best-epoch))))

;;; Bayesian neural networks.  The weights are random variables; a query SAMPLEs the
;;; whole parameter vector from its prior and OBSERVEs the data through the network, and
;;; any algorithm that works with gradients (:NUTS, :HMC, :ADVI) draws from the posterior.
;;; With a Gaussian prior of standard deviation s on every parameter and Gaussian noise of sd
;;; sigma, the negative log posterior is  sum (y - f)^2 / (2 sigma^2) + |w|^2 / (2 s^2).  Dividing by
;;; N (the number of observed values) and multiplying by 2 sigma^2 gives  MSE + sigma^2 |w|^2 / (N s^2),
;;; which is NETWORK-LOSS with :L2 = 2 sigma^2 / (N s^2): an L2 penalty is a Gaussian prior, and
;;; FIT-NETWORK with that :L2 finds the posterior mode (the MAP estimate).

(defquery bnn-regression (net x y prior-sd noise-sd)
  "A Bayesian neural network for regression with one output: the parameters theta ~ Normal(0,
PRIOR-SD), y ~ Normal(network(x; theta), sigma) with sigma = NOISE-SD, or if NOISE-SD is NIL
sigma ~ HalfNormal(1).  Returns theta, followed by sigma if it is unknown."
  (let* ((n (array-dimension (%as-matrix x) 0))
         (theta (sample (iid (normal 0d0 prior-sd) (network-param-count net))))
         (sigma (or noise-sd (sample (half-normal 1d0)))))
    (observe (normal ($reshape (network-forward net theta x) n) sigma) (%as-vector y))
    (if noise-sd theta ($cat theta sigma))))

(defquery bnn-classification (net x labels prior-sd)
  "A Bayesian neural network for classification: theta ~ Normal(0, PRIOR-SD), the class of each
row of X is categorical with the softmax of the outputs as probabilities (labels 0 ... c-1), or,
for a network with one output, Bernoulli with probability sigmoid(output).  Returns theta."
  (let* ((n (array-dimension (%as-matrix x) 0))
         (theta (sample (iid (normal 0d0 prior-sd) (network-param-count net))))
         (out (network-forward net theta x)))
    (if (= (network-output-dim net) 1)
        (potential ($bernoulli-logit-lp ($reshape out n) labels))
        (potential ($categorical-logit-lp out labels)))
    theta))

(defun bnn-predict (net samples x &key (count 200) (type :regression))
  "The predictions of NET for X under COUNT parameter vectors taken evenly from SAMPLES (the
samples of BNN-REGRESSION or BNN-CLASSIFICATION): a list of matrices, one per draw, of the
network outputs (TYPE :REGRESSION) or of the class probabilities (TYPE :CLASSIFICATION)."
  (let* ((k (network-param-count net)) (total (length samples)) (count (min count total))
         (xm (%as-matrix x)))
    (loop :for i :below count
          :collect (let* ((s (elt samples (floor (* i total) count)))
                         (theta (%as-vector (subseq (coerce s 'vector) 0 k))))
                    (ecase type
                      (:regression (network-predict net theta xm))
                      (:classification (network-predict-probabilities net theta xm)))))))

(defun bnn-summary (draws)
  "(values MEAN SD) elementwise over the list DRAWS of equally sized matrices (from BNN-PREDICT)."
  (let* ((first (first draws)) (n (length draws))
         (mean (make-array (array-dimensions first) :element-type 'double-float :initial-element 0d0))
         (sd (make-array (array-dimensions first) :element-type 'double-float :initial-element 0d0)))
    (dolist (d draws) (dotimes (i (array-total-size mean)) (incf (row-major-aref mean i) (/ (row-major-aref d i) n))))
    (dolist (d draws)
      (dotimes (i (array-total-size sd))
        (incf (row-major-aref sd i) (/ (expt (- (row-major-aref d i) (row-major-aref mean i)) 2) (max 1 (1- n))))))
    (dotimes (i (array-total-size sd)) (setf (row-major-aref sd i) (sqrt (row-major-aref sd i))))
    (values mean sd)))
