;;;; src/advi.lisp -- :ADVI.

(in-package #:vipassana)

;;; ------------------------------------------------------------------
;;; :ADVI -- automatic differentiation variational inference
;;; (Kucukelbir et al. 2017).  The posterior over the unconstrained
;;; coordinates Z of the continuous sites (the space of :HMC and :NUTS, with
;;; the log-Jacobians included) is approximated by a Gaussian q(z) = N(mu, L L^T)
;;; whose parameters maximise the evidence lower bound
;;;     ELBO = E_q[log p(z, data)] + H[q].
;;; The expectation is estimated with the reparameterisation z = mu + L eps,
;;; eps ~ N(0, I), so the gradient of the ELBO needs only the gradient of the
;;; log-density at the drawn points, which is what the :HMC machinery already
;;; provides, by any of its GRADIENT methods:
;;;     d/d mu       = E[g]                    g = grad log p(z)
;;;     d/d L_ij     = E[g_i eps_j]  (i >= j)  plus 1/L_ii on the diagonal
;;; The diagonal of L is stored as its log, so it stays positive.  :MEAN-FIELD
;;; keeps L diagonal (independent coordinates); :FULL-RANK keeps all of it and
;;; so captures correlations.  The optimiser is Adam with a step size that
;;; decays linearly to a tenth of LEARNING-RATE; the returned parameters are the
;;; average of the last fifth of the iterations.
;;; Only continuous sites are supported: a query with a discrete site signals an
;;; error (use :NUTS, which updates those sites by Gibbs steps).  The result is
;;; an approximation: it is exact when the posterior is Gaussian in the
;;; unconstrained space and, for mean-field, has no correlations.  The
;;; coordinates are usually too narrow.  The ELBO is a lower bound on the log
;;; evidence (of the continuous sites, up to the sites HMC cannot move).

(defun %advi-finite-p (x)
  (and (realp x) (= x x) (< (abs x) 1d150)))

(defun %advi-tri-index (i j)
  "Position of L[i][j] (j < i) in the flat vector of off-diagonal entries."
  (+ (floor (* i (1- i)) 2) j))

(defun %advi-draw-z (full-rank d mu w l eps)
  (let ((z (make-array d :initial-element 0d0)))
    (dotimes (i d z)
      (let ((s (* (exp (aref w i)) (aref eps i))))
        (when full-rank
          (dotimes (j i) (incf s (* (aref l (%advi-tri-index i j)) (aref eps j)))))
        (setf (aref z i) (+ (aref mu i) s))))))

(defun %advi-standard-normals (d)
  (let ((e (make-array d :initial-element 0d0)))
    (dotimes (i d e) (setf (aref e i) (dbl (standard-normal))))))

(defun advi-fit (thunk iterations elbo-samples family learning-rate init-tries gradient-spec)
  "Fit the Gaussian approximation.  LEARNING-RATE NIL tries a few step sizes
for a short while and continues with the best.  Returns a plist: :MU and :SD
(the mean and standard deviation of each unconstrained coordinate), :ELBO,
:ELBO-TRACE (a vector of ELBO estimates, one every ten iterations),
:MEAN-TRACE (the trace at MU), :SAMPLER (a function that returns a new draw as
a trace), :LAYOUT, :REF, :GRADIENT, :LEARNING-RATE and :DIMENSION."
  (unless (member family '(:mean-field :full-rank))
    (error "ADVI: FAMILY must be :MEAN-FIELD or :FULL-RANK, not ~s" family))
  (let* ((full-rank (eq family :full-rank))
         (current (loop :repeat init-tries
                        :thereis (let ((tr (run-program thunk (make-hash-table :test #'equal)
                                                       nil :prior 1d0)))
                                  (and tr (hmc-problem thunk tr) tr))
                        :finally (error "No initial trace with nonzero probability.")))
         (ref (ptrace-sites current)))
    (when (hmc-discrete-addresses current)
      (error "ADVI needs a model whose sites are all continuous (found a discrete site); ~
use :NUTS, which updates discrete sites by Gibbs steps."))
    (multiple-value-bind (q0 lj-fn lj0 layout) (hmc-problem thunk current)
      (declare (ignore lj0))
      (let* ((d (length q0))
             (gradient (hmc-resolve-gradient gradient-spec thunk current))
             (n-l (if full-rank (floor (* d (max 0 (1- d))) 2) 0))
             (n (+ d d n-l))
             (theta (make-array n :initial-element 0d0))
             (trace '())
             (used-rate learning-rate))
        (labels ((mu-of (th) (subseq th 0 d))
                 (w-of (th) (subseq th d (* 2 d)))
                 (l-of (th) (subseq th (* 2 d)))
                 (lj-at (z) (handler-case (let ((v (funcall lj-fn z))) (and (%advi-finite-p v) v))
                              (arithmetic-error () nil)))
                 (grad-at (z) (handler-case (let ((g (funcall gradient lj-fn z)))
                                              (and g (every #'%advi-finite-p g) g))
                                (arithmetic-error () nil)))
                 (entropy (w) (+ (* 0.5d0 d (+ 1d0 (log (* 2 pi))))
                                 (loop :for i :below d :sum (aref w i))))
                 (elbo-of (th draws)
                   (let ((mu (mu-of th)) (w (w-of th)) (l (l-of th)) (sum 0d0) (cnt 0))
                     (dotimes (k draws)
                       (let ((lj (lj-at (%advi-draw-z full-rank d mu w l (%advi-standard-normals d)))))
                         (when lj (incf sum lj) (incf cnt))))
                     (and (plusp cnt) (+ (/ sum cnt) (entropy w)))))
                 (warm-start ()
                   ;; Gradient ascent with a backtracking line search on the
                   ;; log-density, so that the stochastic phase starts near the
                   ;; mode whatever the scale of the parameters.
                   (let ((z (copy-seq q0)) (lj (lj-at q0)) (step 1d0))
                     (when lj
                       (loop :repeat 100
                             :do (let* ((g (grad-at z))
                                       (norm (and g (sqrt (reduce #'+ g :key #'square)))))
                                  (unless (and norm (> norm 1d-8)) (return))
                                  (let ((moved nil))
                                    (loop :repeat 40
                                          :do (let* ((z2 (map 'simple-vector
                                                             (lambda (zi gi) (+ zi (* step (/ gi norm))))
                                                             z g))
                                                    (lj2 (lj-at z2)))
                                               (cond ((and lj2 (> lj2 lj))
                                                      (setf z z2 lj lj2 step (* step 2d0) moved t)
                                                      (return))
                                                     (t (setf step (* step 0.5d0))))))
                                    (unless (and moved (> step 1d-7)) (return)))))
                       (dotimes (i d) (setf (aref theta i) (aref z i))))))
                 (optimise (th0 lr0 iters record)
                   ;; Adam from TH0; returns the average of the last fifth.
                   (let ((th (copy-seq th0))
                         (m1 (make-array n :initial-element 0d0))
                         (m2 (make-array n :initial-element 0d0))
                         (avg (make-array n :initial-element 0d0)) (avg-count 0)
                         (avg-from (floor (* 0.8d0 iters))))
                     (dotimes (it iters)
                       (let* ((mu (mu-of th)) (w (w-of th)) (l (l-of th))
                              (grad (make-array n :initial-element 0d0))
                              (used 0) (lj-sum 0d0) (lj-n 0)
                              (report (and record (zerop (mod it 10)))))
                         (dotimes (k elbo-samples)
                           (let* ((eps (%advi-standard-normals d))
                                  (z (%advi-draw-z full-rank d mu w l eps))
                                  (g (grad-at z)))
                             (when g
                               (incf used)
                               (when report
                                 (let ((lj (lj-at z))) (when lj (incf lj-sum lj) (incf lj-n))))
                               (dotimes (i d)
                                 (incf (aref grad i) (aref g i))
                                 (incf (aref grad (+ d i))
                                       (* (aref g i) (aref eps i) (exp (aref w i)))))
                               (when full-rank
                                 (dotimes (i d)
                                   (dotimes (j i)
                                     (incf (aref grad (+ d d (%advi-tri-index i j)))
                                           (* (aref g i) (aref eps j)))))))))
                         (when (plusp used)
                           (dotimes (i n) (setf (aref grad i) (/ (aref grad i) used)))
                           (dotimes (i d) (incf (aref grad (+ d i)) 1d0)) ; entropy
                           (let* ((tt (1+ it))
                                  (lr (* lr0 (- 1d0 (* 0.9d0 (/ it (max 1 iters))))))
                                  (c1 (- 1d0 (expt 0.9d0 tt))) (c2 (- 1d0 (expt 0.999d0 tt))))
                             (dotimes (i n)
                               (let ((g (aref grad i)))
                                 (setf (aref m1 i) (+ (* 0.9d0 (aref m1 i)) (* 0.1d0 g))
                                       (aref m2 i) (+ (* 0.999d0 (aref m2 i)) (* 0.001d0 g g)))
                                 (incf (aref th i)
                                       (/ (* lr (/ (aref m1 i) c1))
                                          (+ (sqrt (/ (aref m2 i) c2)) 1d-8)))))
                             (dotimes (i d) ; keep the log scales in a sane range
                               (setf (aref th (+ d i)) (max -12d0 (min 8d0 (aref th (+ d i)))))))
                           (when (>= it avg-from)
                             (incf avg-count)
                             (dotimes (i n) (incf (aref avg i) (aref th i)))))
                         (when (and report (plusp lj-n))
                           (push (+ (/ lj-sum lj-n) (entropy w)) trace))))
                     (if (plusp avg-count)
                         (map 'simple-vector (lambda (x) (/ x avg-count)) avg)
                         th))))
          (dotimes (i d) (setf (aref theta i) (aref q0 i)
                               (aref theta (+ d i)) (log 0.1d0)))
          (when (plusp d)
            (warm-start)
            (cond (learning-rate
                   (setf theta (optimise theta learning-rate iterations t)))
                  (t ;; try several step sizes briefly and continue from the best
                   (let ((best nil) (best-elbo nil) (best-rate nil)
                         (trial (max 50 (min 200 (floor iterations 5)))))
                     (dolist (rate '(1d0 0.3d0 0.1d0 0.03d0 0.01d0))
                       (let* ((th (optimise theta rate trial nil))
                              (e (elbo-of th 100)))
                         (when (and e (or (null best-elbo) (> e best-elbo)))
                           (setf best th best-elbo e best-rate rate))))
                     ;; The long run can diverge where the short one did not (large
                     ;; steps, full rank): if it ends worse than the trial, retry with
                     ;; a third of the step size, and keep the best result.
                     (let ((rate (or best-rate 0.05d0)) (cand (or best theta))
                           (cand-elbo best-elbo) (cand-trace '()))
                       (setf used-rate rate)
                       (loop :repeat 4
                             :do (setf trace '())
                                (let* ((th (optimise (or best theta) rate
                                                     (max 1 (- iterations trial)) t))
                                       (e (elbo-of th 200)))
                                  (when (and e (or (null cand-elbo) (> e cand-elbo)
                                                   (eq cand (or best theta))))
                                    (setf cand th cand-elbo e used-rate rate
                                          cand-trace trace))
                                  (when (and e best-elbo (>= e (- best-elbo 2d0))) (return))
                                  (setf rate (/ rate 3d0))))
                       (setf theta cand trace cand-trace))))))
          (let* ((mu (mu-of theta)) (w (w-of theta)) (l (l-of theta))
                 (sd (make-array d :initial-element 0d0)))
            (dotimes (i d)
              (setf (aref sd i)
                    (sqrt (+ (square (exp (aref w i)))
                             (if full-rank
                                 (loop :for j :below i :sum (square (aref l (%advi-tri-index i j))))
                                 0d0)))))
            (list :mu mu :sd sd :elbo (and (plusp d) (elbo-of theta 200))
                  :elbo-trace (coerce (reverse trace) 'simple-vector)
                  :dimension d :layout layout :ref ref :family family
                  :learning-rate used-rate
                  :gradient (cond ((eq gradient #'vad-gradient) :vector-reverse-mode)
                                  ((eq gradient #'ad-gradient) :reverse-mode)
                                  ((eq gradient #'cs-gradient) :complex-step)
                                  ((eq gradient #'fd-gradient) :finite-difference)
                                  (t :custom))
                  :mean-trace (nth-value 1 (hmc-run thunk :final ref :u mu :layout layout))
                  :sampler (lambda ()
                             (loop :repeat 100
                                   :do (multiple-value-bind (lj tr)
                                          (hmc-run thunk :final ref
                                                   :u (%advi-draw-z full-rank d mu w l
                                                                    (%advi-standard-normals d))
                                                   :layout layout)
                                        (when lj (return tr)))
                                   :finally (error "ADVI: could not draw a point inside the support."))))))))))

(defun advi-query (thunk samples iterations elbo-samples family learning-rate init-tries
                   gradient-spec)
  "Returns (values samples statistics): SAMPLES return values of the query, each
run at an independent draw from the fitted approximation, and a plist with
:ELBO, :ELBO-TRACE, :FAMILY, :MU and :SD (on the unconstrained scale),
:DIMENSION, :ITERATIONS and :GRADIENT; with POINTWISE the log-likelihood of every
datum for every draw, as :POINTWISE."
  (let* ((fit (advi-fit thunk iterations elbo-samples family learning-rate init-tries
                        gradient-spec))
         (traces (if (zerop (getf fit :dimension))
                     (loop :repeat samples :collect (getf fit :mean-trace))
                     (loop :repeat samples :collect (funcall (getf fit :sampler))))))
    (values (mapcar #'ptrace-result traces)
            (append (list :elbo (getf fit :elbo) :elbo-trace (getf fit :elbo-trace)
                          :family family :mu (getf fit :mu) :sd (getf fit :sd)
                          :dimension (getf fit :dimension) :iterations iterations
                          :learning-rate (getf fit :learning-rate)
                          :gradient (getf fit :gradient))
                    (when *collect-pointwise*
                      (list :pointwise (mapcar #'ptrace-pointwise traces)))))))

(defun advi-start (thunk iterations elbo-samples family learning-rate init-tries gradient-spec)
  "A starting point for :HMC and :NUTS from a variational fit: (list TRACE
INVERSE-MASS), the trace at the mean of the approximation and the variances of
its unconstrained coordinates (the diagonal mass matrix)."
  (let ((fit (advi-fit thunk iterations elbo-samples family learning-rate init-tries
                       gradient-spec)))
    (list (getf fit :mean-trace)
          (map 'simple-vector (lambda (s) (max 1d-6 (square s))) (getf fit :sd)))))
