;;;; neural-network-examples.lisp
;;;; Neural networks and Bayesian neural networks with #:vipassana.
;;;;
;;;;   (load "vipassana.lisp")                         ; or (asdf:load-system :vipassana)
;;;;   (load "examples/neural-network-examples.lisp")
;;;;   (vipassana-nn:run-all)                          ; everything
;;;;   (vipassana-nn:ex06-bnn-regression)              ; or one example at a time
;;;;
;;;; Every example is a function that prints a summary and some CHECKs and returns what it
;;;; computed.  RUN-ALL counts the failed checks.  All data are synthetic.
;;;;
;;;; THE PIECES (all in src/neural-networks.lisp)
;;;;   (make-network 2 (dense 16 :tanh) (dense 16 :tanh) (dense 1))      a description of a network
;;;;   (network-init net)                                                  one flat vector of parameters
;;;;   (fit-network net x y :loss :bce :optimizer :adam :epochs 300)       training: (values params history)
;;;;   (network-predict net params x)  (network-predict-probabilities ...)  (network-classify ...)
;;;;   (network-forward net params x)                                      works on numbers and on vector nodes
;;;;   (network-gradient net params x y :loss ...)                         (values gradient loss)
;;;;   (make-optimizer :adam n) (optimizer-step opt params gradient)       for training loops of your own
;;;;   bnn-regression, bnn-classification                                  queries: weights are sampled
;;;;   bnn-predict, bnn-summary                                            predictions from posterior samples
;;;; Rows of X are examples.  Because the parameters are one flat vector, the same NETWORK-FORWARD is
;;;; used to predict, to differentiate, and inside a DEFQUERY, where (sample (iid (normal 0 s) k)) is the
;;;; prior of the weights.
;;;;
;;;; WHAT TO EXPECT.  This is pure Lisp on unboxed double-float vectors, without BLAS or a GPU: a
;;;; 20-64-64-1 network on 1000 rows takes about 13 ms per gradient.  That is plenty for tabular
;;;; problems and small networks, and far too slow for images.  A posterior of a neural network has
;;;; many symmetric modes (permuting hidden units), so convergence is better judged on the predictions,
;;;; which do not depend on the permutation, than on single weights; EX06 prints both.

(defpackage #:vipassana-nn
  (:use #:common-lisp
        #:vipassana)
  (:export #:run-all
           #:ex01-xor
           #:ex02-regression
           #:ex03-classification
           #:ex04-regularization
           #:ex05-custom-loss
           #:ex06-bnn-regression
           #:ex07-bnn-classification
           #:ex08-map-is-a-prior
           #:ex09-advi-versus-nuts))

(in-package #:vipassana-nn)

(defvar *failed* 0 "The number of failed checks since the last RUN-ALL started.")

(defun %check (name ok &optional detail)
  (unless ok (incf *failed*))
  (format t "  ~:[CHECK FAILED~;ok~]: ~a~@[  (~a)~]~%" ok name detail)
  ok)

(defun %near (a b tol) (<= (abs (- a b)) tol))
(defun %seed (n) (setf *random-state* (sb-ext:seed-random-state n)))
(defun %banner (title) (format t "~%~%==== ~a~%" title))
(defun %randn () (draw (normal 0d0 1d0)))
(defun %dv (x) (vipassana::%dv x))
(defun %as-matrix (x) (vipassana::%as-matrix x))
(defun %as-vector (x) (vipassana::%as-vector x))
(defun %mean (xs) (/ (reduce #'+ xs) (length xs)))
(defun %sd (xs) (let ((m (%mean xs))) (sqrt (/ (reduce #'+ (mapcar (lambda (x) (expt (- x m) 2)) xs)) (max 1 (1- (length xs)))))))
(defun %rmse (a b) (sqrt (/ (loop :for x :in a :for y :in b :sum (expt (- x y) 2)) (length a))))

(defun %moons (n noise)
  "N points of the two-moons problem (class 0 above, class 1 below) with Gaussian noise of sd NOISE;
returns (values ROWS LABELS)."
  (let ((rows '()) (labels '()))
    (dotimes (i n)
      (let* ((class (mod i 2)) (a (* pi (random 1d0))))
        (push (if (= class 0)
                  (list (+ (cos a) (* noise (%randn))) (+ (sin a) (* noise (%randn))))
                  (list (+ 1d0 (- (cos a)) (* noise (%randn))) (+ 0.5d0 (- (sin a)) (* noise (%randn)))))
              rows)
        (push class labels)))
    (values (nreverse rows) (nreverse labels))))

(defun %accuracy (predicted labels)
  (/ (loop :for p :across predicted :for l :in labels :count (= p l)) (length labels) 1d0))

(defun %entropy (p) (if (or (<= p 1d-12) (>= p (- 1d0 1d-12))) 0d0 (- (+ (* p (log p)) (* (- 1d0 p) (log (- 1d0 p)))))))

;;; ------------------------------------------------------------------
;;; 1. XOR, the smallest problem that needs a hidden layer.  No linear model separates the four
;;;    points; a network with one hidden layer of tanh units does.

(defun ex01-xor ()
  (%seed 1)
  (%banner "1. XOR with a hidden layer")
  (let* ((x '((0 0) (0 1) (1 0) (1 1))) (y '(0 1 1 0))
         (net (make-network 2 (dense 8 :tanh) (dense 1))))
    (format t "  ~a~%" net)
    (multiple-value-bind (params history) (fit-network net x y :loss :bce :lr 0.05d0 :epochs 600)
      (let ((p (network-predict-probabilities net params x)))
        (format t "  probability of class 1:  (0 0) ~,3f   (0 1) ~,3f   (1 0) ~,3f   (1 1) ~,3f~%"
                (aref p 0 0) (aref p 1 0) (aref p 2 0) (aref p 3 0))
        (format t "  loss: first epoch ~,4f, last epoch ~,6f~%" (first (getf history :train)) (car (last (getf history :train))))
        (%check "all four points are classified correctly" (equalp (network-classify net params x) (vector 0 1 1 0)))
        (%check "and with confidence (probabilities within 0.05 of 0 or 1)"
                (loop :for i :below 4 :always (or (< (aref p i 0) 0.05d0) (> (aref p i 0) 0.95d0))))
        params))))

;;; ------------------------------------------------------------------
;;; 2. Regression.  y = sin(2x) + noise on [-2, 2], with a tanh network and with a straight line.

(defun ex02-regression ()
  (%seed 2)
  (%banner "2. Regression: y = sin(2x) + noise (sd 0.15)")
  (let* ((n 120) (xs (loop :for i :below n :collect (list (- (* 4d0 (random 1d0)) 2d0))))
         (ys (mapcar (lambda (r) (+ (sin (* 2 (first r))) (* 0.15d0 (%randn)))) xs))
         (grid (loop :for i :from 0 :to 80 :collect (list (- (* 4d0 (/ i 80d0)) 2d0))))
         (truth (mapcar (lambda (r) (sin (* 2 (first r)))) grid))
         (net (make-network 1 (dense 16 :tanh) (dense 16 :tanh) (dense 1)))
         (line (make-network 1 (dense 1))))
    (let ((p (fit-network net xs ys :lr 0.01d0 :epochs 600 :batch-size 32))
          (pl (fit-network line xs ys :lr 0.05d0 :epochs 300)))
      (let* ((fit (loop :for i :below (length grid) :collect (aref (network-predict net p grid) i 0)))
             (fit-line (loop :for i :below (length grid) :collect (aref (network-predict line pl grid) i 0)))
             (e-net (%rmse fit truth)) (e-line (%rmse fit-line truth)))
        (format t "  ~a:  RMSE to the true curve ~,3f~%  ~a:  RMSE ~,3f~%" net e-net line e-line)
        (%check "the network follows the true curve to within 0.15 (the noise sd)" (< e-net 0.15d0))
        (%check "much better than the straight line" (< e-net (* 0.5d0 e-line)))
        p))))

;;; ------------------------------------------------------------------
;;; 3. Classification: the two moons, minibatches and the softmax of two outputs.

(defun ex03-classification ()
  (%seed 3)
  (%banner "3. Classification: two moons (noise 0.12)")
  (multiple-value-bind (rows labels) (%moons 300 0.12d0)
    (multiple-value-bind (test-rows test-labels) (%moons 1000 0.12d0)
      (let ((net (make-network 2 (dense 16 :relu) (dense 16 :relu) (dense 2))))
        (multiple-value-bind (p history) (fit-network net rows labels :loss :cross-entropy :lr 0.01d0 :epochs 150 :batch-size 32)
          (let ((train (%accuracy (network-classify net p rows) labels))
                (test (%accuracy (network-classify net p test-rows) test-labels)))
            (format t "  ~a, cross-entropy ~,4f -> ~,4f~%" net (first (getf history :train)) (car (last (getf history :train))))
            (format t "  accuracy: training ~,3f, test ~,3f~%" train test)
            (format t "~%  class 1 probability on a grid (x from -1.5 to 2.5, y from 1.5 down to -1.2):~%")
            (loop :for y :from 1.5d0 :downto -1.2d0 :by 0.15d0
                  :do (format t "    ~{~a~}~%"
                             (loop :for x :from -1.5d0 :to 2.5d0 :by 0.075d0
                                   :collect (let ((pr (aref (network-predict-probabilities net p (list (list x y))) 0 1)))
                                             (cond ((< pr 0.1d0) " ") ((< pr 0.4d0) ".") ((< pr 0.6d0) "+") ((< pr 0.9d0) "o") (t "#"))))))
            (%check "the test accuracy is above 95%" (> test 0.95d0))
            p))))))

;;; ------------------------------------------------------------------
;;; 4. Regularization.  20 noisy points, a network with 2,700 parameters.  Three remedies for
;;;    overfitting: an L2 penalty (a Gaussian prior), early stopping on held-out data, and dropout.

(defun ex04-regularization ()
  (%seed 4)
  (%banner "4. Regularization: 20 points, a network with 2,700 parameters")
  (flet ((data (n) (let* ((xs (loop :repeat n :collect (list (- (* 6d0 (random 1d0)) 3d0))))
                          (ys (mapcar (lambda (r) (+ (sin (first r)) (* 0.3d0 (%randn)))) xs)))
                     (values xs ys))))
    (multiple-value-bind (xs ys) (data 20)
      (multiple-value-bind (vx vy) (data 40)
        (let* ((grid (loop :for i :from 0 :to 120 :collect (list (- (* 6d0 (/ i 120d0)) 3d0))))
               (truth (mapcar (lambda (r) (sin (first r))) grid))
               (net (make-network 1 (dense 50 :tanh) (dense 50 :tanh) (dense 1)))
               (net-dropout (make-network 1 (dense 50 :tanh) (dropout 0.3d0) (dense 50 :tanh) (dropout 0.3d0) (dense 1)))
               (start (network-init net))
               (results '()))
          (flet ((run (label which &rest args)
                   (let* ((p (apply #'fit-network which xs ys :params (copy-seq start) :lr 0.005d0 :shuffle nil args))
                          (fit (loop :for i :below (length grid) :collect (aref (network-predict which p grid) i 0)))
                          (train (%dv (network-loss which p xs (%as-matrix ys)))))
                     (format t "  ~32a training MSE ~,4f   RMSE to the true curve ~,3f~%" label train (%rmse fit truth))
                     (push (list label train (%rmse fit truth)) results))))
            (run "no regularization" net :epochs 3000)
            (run "L2 penalty 0.01" net :epochs 3000 :l2 0.01d0)
            (run "early stopping (40 val. points)" net :epochs 3000 :validation (list vx vy) :patience 100)
            (run "dropout 0.3" net-dropout :epochs 3000))
          (setf results (nreverse results))
          (%check "without regularization the network fits the noise (training MSE below the noise variance 0.09)"
                  (< (second (first results)) 0.09d0))
          (%check "the penalty trades some training error for a smoother function" (> (second (second results)) (second (first results))))
          (%check "the L2-penalized fit is closer to the true curve than the unregularized fit" (< (third (second results)) (third (first results))))
          results)))))

;;; ------------------------------------------------------------------
;;; 5. A loss of your own.  The library's losses are not the only ones: a training loop is
;;;    VAD-GRADIENT, a loss written with $ operations, and OPTIMIZER-STEP.  Here a heteroscedastic
;;;    regression: one network gives the mean, another the log of the standard deviation, and the
;;;    loss is the negative Gaussian log likelihood.  The noise grows with x.

(defun ex05-custom-loss ()
  (%seed 5)
  (%banner "5. A custom loss: heteroscedastic regression, y ~ Normal(f(x), g(x)), noise sd = 0.1 + 0.3 x on [0, 2]")
  (let* ((n 300) (xs (loop :repeat n :collect (list (* 2d0 (random 1d0)))))
         (ys (mapcar (lambda (r) (+ (* 1.5d0 (first r)) (* (+ 0.1d0 (* 0.3d0 (first r))) (%randn)))) xs))
         (xm (%as-matrix xs)) (ym (%as-vector ys))
         (mean-net (make-network 1 (dense 6 :tanh) (dense 1)))
         (sd-net (make-network 1 (dense 6 :tanh) (dense 1)))
         (k1 (network-param-count mean-net)) (k2 (network-param-count sd-net))
         (params (concatenate '(simple-array double-float (*)) (network-init mean-net) (network-init sd-net)))
         (opt (make-optimizer :adam (+ k1 k2) :lr 0.02d0)))
    (flet ((nll (q)
             (let* ((mu ($reshape (network-forward mean-net ($subvector q 0 k1) xm) n))
                    (sigma ($+ ($softplus ($reshape (network-forward sd-net ($subvector q k1 (+ k1 k2)) xm) n)) 1d-3))
                    (z ($/ ($- ym mu) sigma)))
               ($/ ($sum ($+ ($log sigma) ($* 0.5d0 ($* z z)))) (float n 1d0)))))
      (let ((first-loss nil) (last-loss nil))
        (dotimes (epoch 1500)
          (let* ((value 0d0)
                 (g (vad-gradient (lambda (q) (let ((l (nll q))) (setf value (%dv l)) l)) params)))
            (unless first-loss (setf first-loss value))
            (setf last-loss value)
            (optimizer-step opt params g)))
        (flet ((sd-at (x) (let ((out (network-predict sd-net (subseq params k1) (list (list x)))))
                            (+ (aref ($softplus out) 0 0) 1d-3)))
               (mean-at (x) (aref (network-predict mean-net (subseq params 0 k1) (list (list x))) 0 0)))
          (format t "  negative log likelihood per point: ~,3f -> ~,3f~%" first-loss last-loss)
          (format t "  x       true mean   fitted mean   true sd   fitted sd~%")
          (dolist (x '(0.25d0 0.75d0 1.25d0 1.75d0))
            (format t "  ~4,2f ~10,3f ~13,3f ~10,3f ~11,3f~%" x (* 1.5d0 x) (mean-at x) (+ 0.1d0 (* 0.3d0 x)) (sd-at x)))
          (%check "the fitted sd grows with x: it is at least twice as large at 1.75 as at 0.25" (> (sd-at 1.75d0) (* 2 (sd-at 0.25d0))))
          (%check "the fitted sd at 1.75 is within 40% of the true 0.625" (%near (sd-at 1.75d0) 0.625d0 0.25d0))
          (%check "the fitted mean follows 1.5 x (within 0.15)" (loop :for x :in '(0.25d0 0.75d0 1.25d0 1.75d0) :always (%near (mean-at x) (* 1.5d0 x) 0.15d0)))
          params)))))

;;; ------------------------------------------------------------------
;;; 6. A Bayesian neural network for regression.  The weights have a Normal(0, 1) prior, the noise
;;;    sd a half-normal, and NUTS draws from the posterior.  There are no data for -1 < x < 1, and the
;;;    posterior of the function should be most uncertain there (and outside [-3, 3]).

(defun %gap-data ()
  (let* ((xs (append (loop :repeat 15 :collect (list (- (+ 1d0 (* 2d0 (random 1d0))))))
                     (loop :repeat 15 :collect (list (+ 1d0 (* 2d0 (random 1d0)))))))
         (ys (mapcar (lambda (r) (+ (sin (first r)) (* 0.15d0 (%randn)))) xs)))
    (values xs ys)))

(defun ex06-bnn-regression (&key (samples 300))
  (%seed 6)
  (%banner "6. Bayesian neural network: sin(x) with no data between -1 and 1, NUTS")
  (multiple-value-bind (xs ys) (%gap-data)
    (let* ((net (make-network 1 (dense 10 :tanh) (dense 1))) (k (network-param-count net))
           (grid '((-2.5d0) (-2d0) (-1.5d0) (0d0) (1.5d0) (2d0) (2.5d0) (4d0))))
      (format t "  ~a, prior Normal(0, 1) on every parameter~%" net)
      (multiple-value-bind (chains stats) (doquery-chains :nuts #'bnn-regression (list net xs ys 1d0 nil)
                                                           :chains 3 :samples samples :burn-in 400)
        (let* ((all (apply #'append chains))
               (draws (bnn-predict net all grid :count 400))
               (preds (mapcar (lambda (d) (loop :for i :below (length grid) :collect (aref d i 0))) draws)))
          (multiple-value-bind (mean sd) (bnn-summary draws)
            (format t "~%    x     true sin(x)   posterior mean   posterior sd of the function~%")
            (loop :for g :in grid :for i :from 0
                  :do (format t "  ~5,1f ~11,3f ~15,3f ~16,3f~%" (first g) (sin (first g)) (aref mean i 0) (aref sd i 0)))
            ;; R-hat of weights and of predictions
            (let* ((weight-rhat (loop :for j :below k :collect (split-r-hat (mapcar (lambda (c) (mapcar (lambda (s) (aref s j)) c)) chains))))
                   (pred-rhat (loop :for gi :below (length grid)
                                    :collect (split-r-hat (mapcar (lambda (c)
                                                                    (mapcar (lambda (d) (aref d gi 0))
                                                                            (bnn-predict net c grid :count 150)))
                                                                  chains)))))
              (format t "~%  split R-hat: weights ~,2f to ~,2f (median ~,2f);  predictions ~,3f to ~,3f~%"
                      (reduce #'min weight-rhat) (reduce #'max weight-rhat) (nth (floor (length weight-rhat) 2) (sort (copy-list weight-rhat) #'<))
                      (reduce #'min pred-rhat) (reduce #'max pred-rhat))
              (format t "  (R-hat of the weights is not the right question for a network: hidden units can be permuted and~%   signs flipped without changing the function, so R-hat of the predictions is the one to trust)~%")
              (format t "  divergent transitions per chain: ~{~a~^ ~}~%" (mapcar (lambda (s) (getf s :divergences 0)) stats))
              (%check "the posterior mean follows sin(x) where there are data (within 0.25 at x = +-2)"
                      (and (%near (aref mean 1 0) (sin -2d0) 0.25d0) (%near (aref mean 5 0) (sin 2d0) 0.25d0)))
              (%check "the function is more uncertain in the gap (x = 0) than at x = +-2"
                      (> (aref sd 3 0) (* 1.5d0 (max (aref sd 1 0) (aref sd 5 0)))))
              (%check "and more uncertain still far from the data (x = 4) than where there are data"
                      (> (aref sd 7 0) (* 1.5d0 (max (aref sd 1 0) (aref sd 5 0)))))
              (%check "predictions agree between chains (R-hat below 1.1 at every grid point)" (< (reduce #'max pred-rhat) 1.1d0)
                      (format nil "max ~,3f" (reduce #'max pred-rhat))))
            (list :mean mean :sd sd :preds preds)))))))

;;; ------------------------------------------------------------------
;;; 7. A Bayesian neural network for classification.  Two moons, 60 points, one output unit.  Where
;;;    the classes overlap, the posterior predictive probability is uncertain.

(defun ex07-bnn-classification ()
  (%seed 7)
  (%banner "7. Bayesian neural network: two moons (60 points), NUTS")
  (multiple-value-bind (rows labels) (%moons 60 0.15d0)
    (let* ((net (make-network 2 (dense 6 :tanh) (dense 1)))
           (samples (doquery :nuts #'bnn-classification (list net rows labels 2d0) :samples 800 :burn-in 800))
           (test-points '((0d0 1d0) (1d0 -0.5d0) (0.5d0 0.25d0) (0.5d0 0.9d0) (0.5d0 -0.4d0) (0.5d0 3d0) (-3d0 -2d0)))
           (draws (bnn-predict net samples test-points :type :classification :count 400))
           (train-draws (bnn-predict net samples rows :type :classification :count 400)))
      (multiple-value-bind (mean sd) (bnn-summary draws)
        (format t "  ~a, prior Normal(0, 2)~%" net)
        (format t "~%    point            P(class 1)   sd over the posterior   what it is~%")
        (loop :for p :in test-points :for i :from 0
              :for what :in '("top of the upper moon" "bottom of the lower moon" "between the moons" "above the upper moon" "below the lower moon" "far away" "far away")
              :do (format t "  (~5,2f ~5,2f) ~11,3f ~21,3f   ~a~%" (first p) (second p) (aref mean i 0) (aref sd i 0) what))
        (multiple-value-bind (train-mean) (bnn-summary train-draws)
          (let ((acc (/ (loop :for l :in labels :for i :from 0 :count (= (if (> (aref train-mean i 0) 0.5d0) 1 0) l)) (length labels) 1d0)))
            (format t "~%  training accuracy of the posterior mean prediction ~,3f~%" acc)
            (%check "the posterior predictive classifies at least 90% of the training points" (>= acc 0.9d0))
            (%check "it is confident on the moons (probability below 0.15 or above 0.85)"
                    (and (< (aref mean 0 0) 0.15d0) (> (aref mean 1 0) 0.85d0)))
            (%check "and uncertain between them: the sd over the posterior is larger than on the moons"
                    (> (aref sd 2 0) (max (aref sd 0 0) (aref sd 1 0))))
            samples))))))

;;; ------------------------------------------------------------------
;;; 8. Weight decay is a prior.  With Gaussian noise sd sigma and a Normal(0, s) prior on every
;;;    parameter, the posterior mode is the minimum of  MSE + (2 sigma^2 / (N s^2)) / 2 |w|^2.
;;;    For a linear network the posterior is Gaussian, so the mode is also the exact posterior
;;;    mean, which we can compute with a 3 x 3 solve and compare with training and with NUTS.

(defun ex08-map-is-a-prior ()
  (%seed 8)
  (%banner "8. Weight decay is a Gaussian prior (a linear network: the posterior is known exactly)")
  (let* ((n 25) (sigma 0.5d0) (s 2d0)
         (xs (loop :for i :below n :collect (list (- (* 3d0 (/ i (1- n))) 1.5d0))))
         (ys (mapcar (lambda (r) (+ 0.7d0 (* 1.6d0 (first r)) (* sigma (%randn)))) xs))
         (sxx (loop :for r :in xs :sum (expt (first r) 2))) (sx (loop :for r :in xs :sum (first r)))
         (sy (reduce #'+ ys)) (sxy (loop :for r :in xs :for y :in ys :sum (* (first r) y)))
         (a11 (+ (/ sxx (* sigma sigma)) (/ 1 (* s s)))) (a12 (/ sx (* sigma sigma))) (a22 (+ (/ n (* sigma sigma)) (/ 1 (* s s))))
         (det (- (* a11 a22) (* a12 a12)))
         (slope (/ (- (* a22 (/ sxy (* sigma sigma))) (* a12 (/ sy (* sigma sigma)))) det))
         (intercept (/ (- (* a11 (/ sy (* sigma sigma))) (* a12 (/ sxy (* sigma sigma)))) det))
         (net (make-network 1 (dense 1)))
         (l2 (/ (* 2 sigma sigma) (* n s s))))
    (let* ((p-ml (fit-network net xs ys :lr 0.05d0 :epochs 1500 :lr-decay 0.997d0 :params (make-array 2 :element-type 'double-float :initial-element 0d0)))
           (p-map (fit-network net xs ys :lr 0.05d0 :epochs 1500 :lr-decay 0.997d0 :l2 l2 :params (make-array 2 :element-type 'double-float :initial-element 0d0)))
           (samples (doquery :nuts #'bnn-regression (list net xs ys s sigma) :samples 3000 :burn-in 500))
           (nuts-slope (%mean (mapcar (lambda (v) (aref v 0)) samples))) (nuts-int (%mean (mapcar (lambda (v) (aref v 1)) samples))))
      (format t "  penalty 2 sigma^2 / (N s^2) = ~,5f with sigma = ~,2f, s = ~,1f, N = ~d~%~%" l2 sigma s n)
      (format t "                              slope    intercept~%")
      (format t "  exact posterior mean     ~8,4f ~10,4f~%" slope intercept)
      (format t "  training with the penalty ~7,4f ~10,4f~%" (aref p-map 0) (aref p-map 1))
      (format t "  NUTS posterior mean      ~8,4f ~10,4f~%" nuts-slope nuts-int)
      (format t "  training without penalty ~8,4f ~10,4f   (least squares)~%" (aref p-ml 0) (aref p-ml 1))
      (%check "training with the penalty reaches the exact posterior mean (1e-3)" (and (%near (aref p-map 0) slope 1d-3) (%near (aref p-map 1) intercept 1d-3)))
      (%check "NUTS agrees with it (0.02)" (and (%near nuts-slope slope 0.02d0) (%near nuts-int intercept 0.02d0)))
      (%check "the penalty shrinks the slope towards zero compared with least squares" (< (abs (aref p-map 0)) (abs (aref p-ml 0))))
      (list slope intercept))))

;;; ------------------------------------------------------------------
;;; 9. Variational inference against NUTS on the network of example 6.  ADVI fits a Gaussian to the
;;;    weights, with independent weights (:mean-field) or with correlations (:full-rank).  It is far
;;;    faster; the table shows how its uncertainty about the function compares with NUTS's.
;;;    What I saw when I wrote this: at the data points ADVI's sd of the function is about 0.2-0.4 against
;;;    NUTS's 0.07, and its mean is a little further from sin(x).  Fifteen thousand iterations instead of
;;;    four thousand, a smaller step, and the full-rank family did not close the gap.  I do not know why,
;;;    so treat ADVI for a network as a quick approximation of the mean, not of the uncertainty.

(defun ex09-advi-versus-nuts ()
  "ADVI, mean-field and full-rank, against NUTS."
  (%seed 9)
  (%banner "9. ADVI against NUTS on the same Bayesian network (sin(x) with a gap)")
  (multiple-value-bind (xs ys) (%gap-data)
    (let* ((net (make-network 1 (dense 10 :tanh) (dense 1))) (grid '((-2d0) (0d0) (2d0) (4d0))) (args (list net xs ys 1d0 nil)))
      (flet ((summary (label algorithm &rest keys)
               (let* ((t0 (get-internal-real-time))
                      (s (apply #'doquery algorithm #'bnn-regression args keys))
                      (seconds (/ (- (get-internal-real-time) t0) internal-time-units-per-second 1d0)))
                 (multiple-value-bind (mean sd) (bnn-summary (bnn-predict net s grid :count 400))
                   (format t "  ~8a ~5,1f s    sd of the function at x = -2, 0, 2, 4:  ~{~6,3f~^ ~}     mean at -2 and 2: ~6,3f ~6,3f~%"
                           label seconds (loop :for i :below 4 :collect (aref sd i 0)) (aref mean 0 0) (aref mean 2 0))
                   (list mean sd seconds)))))
        (let ((nuts (summary "NUTS" :nuts :samples 600 :burn-in 400))
              (advi (summary "ADVI mf" :advi :samples 1500 :iterations 4000))
              (full (summary "ADVI fr" :advi :samples 1500 :iterations 4000 :family :full-rank)))
          (%check "ADVI also follows sin(x) where there are data (within 0.3)"
                  (and (%near (aref (first advi) 0 0) (sin -2d0) 0.3d0) (%near (aref (first advi) 2 0) (sin 2d0) 0.3d0)))
          (%check "ADVI reports the same pattern of uncertainty: larger at x = 4 than at x = 2"
                  (> (aref (second advi) 3 0) (aref (second advi) 2 0)))
          (%check "full-rank ADVI follows sin(x) where there are data (within 0.3)"
                  (and (%near (aref (first full) 0 0) (sin -2d0) 0.3d0) (%near (aref (first full) 2 0) (sin 2d0) 0.3d0)))
          (%check "both ADVI fits are faster than NUTS" (and (< (third advi) (third nuts)) (< (third full) (third nuts))))
          (list nuts advi full))))))

;;; ------------------------------------------------------------------

(defun run-all ()
  "Run every example in order; print how many checks failed."
  (setf *failed* 0)
  (let ((start (get-internal-real-time)))
    (dolist (f '(ex01-xor ex02-regression ex03-classification ex04-regularization ex05-custom-loss
                 ex06-bnn-regression ex07-bnn-classification ex08-map-is-a-prior ex09-advi-versus-nuts))
      (let ((t0 (get-internal-real-time)))
        (funcall f)
        (format t "~%  [~(~a~) took ~,1f s]~%" f (/ (- (get-internal-real-time) t0) (float internal-time-units-per-second 1d0)))))
    (format t "~%~%~d check~:p failed; ~,0f seconds~%" *failed*
            (/ (- (get-internal-real-time) start) internal-time-units-per-second)))
  *failed*)
