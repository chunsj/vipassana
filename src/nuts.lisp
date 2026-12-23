;;;; src/nuts.lisp -- :NUTS.

(in-package #:vipassana)

;;; ------------------------------------------------------------------
;;; :NUTS -- the No-U-Turn sampler (Hoffman and Gelman 2014), in the multinomial
;;; form of Betancourt (2017) that Stan uses.  A trajectory doubles in a random
;;; direction until the path starts to turn back on itself (the generalised
;;; no-U-turn criterion with the diagonal mass matrix) or reaches the maximum
;;; depth; the next state is drawn from all the points of the trajectory in
;;; proportion to exp(-energy), by biased progressive sampling at the top level
;;; and uniform progressive sampling inside subtrees.  It shares everything
;;; else with :HMC: the transforms, the gradient engines, the dual-averaging step
;;; size and the windowed mass matrix; only the trajectory differs.

(defstruct (nuts-state (:conc-name ns-))
  (q nil) (p nil) (g nil) (lj 0d0))

(defun %logaddexp (a b)
  (let ((m (max a b)))
    (if (= m most-negative-double-float) m (+ m (log (+ (exp (- a m)) (exp (- b m))))))))

(defun nuts-energy (st inv-mass)
  "log joint density of the state: log-density minus kinetic energy."
  (- (ns-lj st) (hmc-kinetic (ns-p st) inv-mass)))

(defun nuts-leapfrog (lj-fn grad-fn st eps inv-mass)
  "One leapfrog step of (signed) size EPS from ST, or NIL if it fails."
  (handler-case
      (let* ((d (length (ns-q st))) (p (copy-seq (ns-p st))) (q (copy-seq (ns-q st))))
        (dotimes (i d) (incf (aref p i) (* 0.5d0 eps (aref (ns-g st) i))))
        (dotimes (i d) (incf (aref q i) (* eps (aref inv-mass i) (aref p i))))
        (let ((g (funcall grad-fn q)) (lj (funcall lj-fn q)))
          (when (and g lj)
            (dotimes (i d) (incf (aref p i) (* 0.5d0 eps (aref g i))))
            (make-nuts-state :q q :p p :g g :lj lj))))
    (arithmetic-error () nil)))

(defun nuts-turning-p (p-left p-right rho inv-mass)
  "True if the trajectory with end momenta P-LEFT and P-RIGHT and total momentum
RHO has started to turn: a velocity at an end points against the sum."
  (let ((a 0d0) (b 0d0))
    (dotimes (i (length rho))
      (incf a (* (aref inv-mass i) (aref p-left i) (aref rho i)))
      (incf b (* (aref inv-mass i) (aref p-right i) (aref rho i))))
    (not (and (> a 0d0) (> b 0d0)))))

(defun nuts-add (a b) (map 'simple-vector #'+ a b))

(defun nuts-subtree-turning-p (direction init-l init-r rho-init final-l final-r rho-final inv-mass)
  "Stan's extra criteria when two subtrees are merged: the trajectory made of
the first subtree and the first point of the second must not turn, nor the
second subtree with the last point of the first.  INIT is the subtree (or the
whole trajectory so far) built first, FINAL the one added in DIRECTION; both
are given by their end states in time order and their total momenta."
  (let* ((plus (plusp direction))
         (far-init (if plus init-l init-r)) (near-init (if plus init-r init-l))
         (near-final (if plus final-l final-r)) (far-final (if plus final-r final-l)))
    (or (nuts-turning-p (ns-p far-init) (ns-p near-final)
                        (nuts-add rho-init (ns-p near-final)) inv-mass)
        (nuts-turning-p (ns-p near-init) (ns-p far-final)
                        (nuts-add rho-final (ns-p near-init)) inv-mass))))

(defun nuts-build-tree (lj-fn grad-fn st direction depth eps h0 inv-mass)
  "A subtree of 2^DEPTH points continuing from ST in DIRECTION (+1 or -1).
Returns (values left right proposal log-weight rho valid accept-sum n divergent),
where LEFT and RIGHT are the end states in time order and PROPOSAL a point drawn
from the subtree in proportion to its weight."
  (if (zerop depth)
      (let ((new (nuts-leapfrog lj-fn grad-fn st (* direction eps) inv-mass)))
        (if (null new)
            (values st st st most-negative-double-float (ns-p st) nil 0d0 1 t)
            (let* ((h (handler-case (nuts-energy new inv-mass) (arithmetic-error () nil)))
                   (dh (and h (- h h0))))
              (if (or (null dh) (/= dh dh) (< dh -1000d0))
                  (values new new new most-negative-double-float (ns-p new) nil 0d0 1 t)
                  (values new new new dh (ns-p new) t (if (>= dh 0d0) 1d0 (exp dh)) 1 nil)))))
      (multiple-value-bind (l1 r1 prop1 w1 rho1 valid1 acc1 n1 div1)
          (nuts-build-tree lj-fn grad-fn st direction (1- depth) eps h0 inv-mass)
        (if (not valid1)
            (values l1 r1 prop1 w1 rho1 nil acc1 n1 div1)
            (multiple-value-bind (l2 r2 prop2 w2 rho2 valid2 acc2 n2 div2)
                (nuts-build-tree lj-fn grad-fn (if (plusp direction) r1 l1) direction
                                 (1- depth) eps h0 inv-mass)
              (let* ((acc (+ acc1 acc2)) (n (+ n1 n2)) (div (or div1 div2)))
                (if (not valid2)
                    (values l1 r2 prop1 w1 rho1 nil acc n div)
                    (let* ((w (%logaddexp w1 w2))
                           (prop (if (< (log (random 1d0)) (- w2 w)) prop2 prop1))
                           (rho (nuts-add rho1 rho2))
                           (left (if (plusp direction) l1 l2)) (right (if (plusp direction) r2 r1))
                           (rho-left (if (plusp direction) rho1 rho2))
                           (rho-right (if (plusp direction) rho2 rho1)))
                      (declare (ignorable rho-left rho-right))
                      (values left right prop w rho
                              (not (or (nuts-turning-p (ns-p left) (ns-p right) rho inv-mass)
                                       (nuts-subtree-turning-p direction l1 r1 rho1 l2 r2 rho2 inv-mass)))
                              acc n div)))))))))

(defun nuts-step (thunk current eps max-depth inv-mass gradient)
  "One NUTS transition from the trace CURRENT.  Returns (values next
acceptance-statistic divergent-p leapfrog-steps q-after), like HMC-STEP."
  (multiple-value-bind (q0 lj-fn lj0 layout) (hmc-problem thunk current)
    (cond
      ((null q0) (values current 0d0 t 0 nil))
      ((zerop (length q0)) (values current 1d0 nil 0 q0))
      (t
       (let* ((grad (lambda (q) (funcall gradient lj-fn q)))
              (g0 (handler-case (funcall grad q0) (arithmetic-error () nil))))
         (if (null g0)
             (values current 0d0 t 0 q0)
             (let* ((s0 (make-nuts-state :q q0 :p (hmc-momentum inv-mass) :g g0 :lj lj0))
                    (h0 (nuts-energy s0 inv-mass))
                    (left s0) (right s0) (proposal s0)
                    (log-w 0d0) (rho (copy-seq (ns-p s0)))
                    (acc 0d0) (n 0) (divergent nil))
               (dotimes (depth max-depth)
                 (let ((direction (if (< (random 1d0) 0.5d0) 1 -1)))
                   (multiple-value-bind (l r prop w rho2 valid a k div)
                       (nuts-build-tree lj-fn grad (if (plusp direction) right left)
                                        direction depth eps h0 inv-mass)
                     (incf acc a) (incf n k) (when div (setf divergent t))
                     (unless valid (return))
                     (let ((old-left left) (old-right right) (old-rho rho))
                       (if (plusp direction) (setf right r) (setf left l))
                       (when (< (log (random 1d0)) (- w log-w)) (setf proposal prop))
                       (setf log-w (%logaddexp log-w w)
                             rho (nuts-add rho rho2))
                       (when (or (nuts-turning-p (ns-p left) (ns-p right) rho inv-mass)
                                 (nuts-subtree-turning-p direction old-left old-right old-rho l r rho2 inv-mass))
                         (return))))))
               (let ((stat (if (plusp n) (/ acc n) 0d0)))
                 (if (eq proposal s0)
                     (values current stat divergent n q0)
                     (multiple-value-bind (lj new)
                         (hmc-run thunk :final (ptrace-sites current) :u (ns-q proposal) :layout layout)
                       (if lj
                           (values new stat divergent n (ns-q proposal))
                           (values current 0d0 t n q0))))))))))))

(defun hmc-trial-ratio (thunk current eps inv-mass gradient)
  (handler-case (hmc-trial-ratio-1 thunk current eps inv-mass gradient)
    (arithmetic-error () 0d0)))

(defun hmc-trial-ratio-1 (thunk current eps inv-mass gradient)
  "Acceptance probability of a single leapfrog step of size EPS from CURRENT,
used to find a starting step size."
  (multiple-value-bind (q0 lj-fn lj0) (hmc-problem thunk current)
    (if (or (null q0) (zerop (length q0)))
        1d0
        (let ((p0 (hmc-momentum inv-mass)))
          (multiple-value-bind (q1 p1 lj1)
              (handler-case
                  (hmc-leapfrog lj-fn (lambda (q) (funcall gradient lj-fn q)) q0 p0 eps 1 inv-mass)
                (arithmetic-error () nil))
            (if q1
                (let ((log-a (- (- (hmc-kinetic p0 inv-mass) lj0)
                                (- (hmc-kinetic p1 inv-mass) lj1))))
                  (if (>= log-a 0d0) 1d0 (exp log-a)))
                0d0))))))

(defun hmc-find-step-size (thunk current inv-mass gradient)
  "Double or halve EPS until one leapfrog step's acceptance crosses 1/2
(Hoffman and Gelman 2014, Algorithm 4)."
  (let* ((eps 0.1d0)
         (a (if (> (hmc-trial-ratio thunk current eps inv-mass gradient) 0.5d0) 1 -1)))
    (loop :repeat 40
          :do (let ((r (hmc-trial-ratio thunk current eps inv-mass gradient)))
               (unless (if (plusp a) (> r 0.5d0) (< r 0.5d0)) (return))
               (setf eps (if (plusp a) (* eps 2d0) (/ eps 2d0)))))
    (max 1d-6 (min 5d0 eps))))

(defun hmc-window-ends (burn-in)
  "Ends of the doubling windows in which the mass matrix is estimated."
  (when (>= burn-in 20)
    (let* ((init (floor (* 0.15d0 burn-in))) (term (floor (* 0.1d0 burn-in)))
           (limit (- burn-in term)) (w (max 10 (floor burn-in 40))) (pos init) (ends '()))
      (loop :while (< pos limit)
            :do (let ((end (+ pos w)))
                 (when (> (+ end (* 2 w)) limit) (setf end limit))
                 (push end ends)
                 (setf pos end w (* 2 w))))
      (nreverse ends))))

(defun hmc-discrete-addresses (trace)
  (loop :for a :being :the :hash-keys :of (ptrace-sites trace) :using (hash-value s)
        :when (site-discrete s) :collect a))

(defun %same-structure-p (a b)
  (let ((sa (ptrace-sites a)) (sb (ptrace-sites b)))
    (and (= (hash-table-count sa) (hash-table-count sb))
         (loop :for k :being :the :hash-keys :of sa :using (hash-value s)
               :always (let ((o (gethash k sb))) (and o (eq (site-kind o) (site-kind s))))))))

(defun gibbs-site-step (thunk current addr)
  "A Gibbs update of the discrete site ADDR of the trace CURRENT: its value is
drawn from the exact conditional distribution given every other site, found by
running the query once for each value in the site's finite support with the
other sites held.  Returns the new trace, or NIL if the update does not apply (the
distribution has no finite support, or changing the value changes which sites
exist), in which case the caller does a Metropolis-Hastings step instead."
  (let* ((site (gethash addr (ptrace-sites current)))
         (dist (and site (site-dist site)))
         (sup (and dist (handler-case (support dist) (error () nil)))))
    (when (and sup (null (cdr sup)))
      (return-from gibbs-site-step current))
    (when (and sup (cdr sup))
      (let ((candidates '()))
        (dolist (e sup)
          (let ((tr (run-program thunk (ptrace-sites current) nil :prior 1d0 (cons addr (car e)))))
            (when tr
              (unless (%same-structure-p tr current) (return-from gibbs-site-step nil))
              (push (cons tr (+ (* *beta* (- (ptrace-log-lik tr) (ptrace-log-lik current)))
                                (ptrace-log-ratio tr)))
                    candidates))))
        (when candidates
          (let* ((m (reduce #'max candidates :key #'cdr))
                 (ws (mapcar (lambda (c) (exp (- (cdr c) m))) candidates))
                 (u (* (random 1d0) (reduce #'+ ws))))
            (loop :for c :in candidates :for w :in ws
                  :do (decf u w)
                     (when (<= u 0d0) (return-from gibbs-site-step (car c))))
            (car (first candidates))))))))
