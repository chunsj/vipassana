;;;; src/gibbs.lisp -- :GIBBS with conjugate updates.

(in-package #:vipassana)

;;; ------------------------------------------------------------------
;;; Gibbs update of a continuous site with a conjugate full conditional.
;;; The full conditional of a site, as a function of its value x, is the log
;;; joint density: the site's prior, the priors of the sites that depend on it
;;; and the likelihood.  GIBBS-SITE-STEP gets such values by replay (forcing x),
;;; and for a continuous site the same replay recognises a conjugate model
;;; without looking at the program: if the prior is normal and the log
;;; conditional is a quadratic in x, the conditional is normal; if the prior is
;;; gamma (or exponential) and it is a*log x + b*x, the conditional is gamma;
;;; inverse-gamma with a*log x + b/x; beta with a*log x + b*log(1-x).  The two
;;; coefficients are fitted from two replays and checked at two more points, so
;;; a model that is not conjugate in this site is not mistaken for one (it is
;;; left to Metropolis-Hastings, and not tried again in the same run).

(defvar *conjugate-failures* nil)  ; hash table: addresses that were not conjugate

(defun %conjugate-family (dist)
  (typecase dist
    (normal-dist :normal)
    (gamma-dist :gamma)
    (exponential-dist :gamma)
    (inverse-gamma-dist :inverse-gamma)
    (beta-dist :beta)
    (t nil)))

(defun %conjugate-basis (family x0 dist)
  "(values fit-points check-points basis) for FAMILY around the current value X0.
BASIS maps a value to the two features whose coefficients are fitted."
  (ecase family
    (:normal (let ((sg (sigma dist)))
               (values (list (- x0 sg) (+ x0 sg)) (list (+ x0 (* 2.5d0 sg)) (- x0 (* 1.7d0 sg)))
                       (lambda (x) (let ((u (- x x0))) (list u (* u u)))))))
    (:gamma (values (list (* 2d0 x0) (* 0.5d0 x0)) (list (* 3.1d0 x0) (* 0.37d0 x0))
                    (lambda (x) (list (- (log x) (log x0)) (- x x0)))))
    (:inverse-gamma (values (list (* 2d0 x0) (* 0.5d0 x0)) (list (* 3.1d0 x0) (* 0.37d0 x0))
                            (lambda (x) (list (- (log x) (log x0)) (- (/ 1d0 x) (/ 1d0 x0))))))
    (:beta (values (list (+ x0 (* 0.5d0 (- 1d0 x0))) (* 0.5d0 x0))
                   (list (+ x0 (* 0.8d0 (- 1d0 x0))) (* 0.3d0 x0))
                   (lambda (x) (list (- (log x) (log x0)) (- (log (- 1d0 x)) (log (- 1d0 x0)))))))))

(defun conjugate-site-step (thunk current addr)
  "A Gibbs update of the continuous site ADDR of CURRENT from its full
conditional, if the site is conjugate in the sense above; NIL otherwise."
  (let* ((site (gethash addr (ptrace-sites current)))
         (dist (and site (not (site-discrete site)) (site-dist site)))
         (family (and dist (%conjugate-family dist)))
         (x0 (and family (site-value site))))
    (when (or (null family) (not (realp x0))
              (and *conjugate-failures* (gethash addr *conjugate-failures*)))
      (return-from conjugate-site-step nil))
    (flet ((fail () (when *conjugate-failures* (setf (gethash addr *conjugate-failures*) t))
             (return-from conjugate-site-step nil))
           (f-at (x)
             (let ((tr (run-program thunk (ptrace-sites current) nil :prior 1d0 (cons addr x))))
               (and tr (%same-structure-p tr current)
                    (+ (* *beta* (- (ptrace-log-lik tr) (ptrace-log-lik current))) (ptrace-log-ratio tr))))))
      (when (or (and (eq family :beta) (not (< 0d0 x0 1d0)))
                (and (member family '(:gamma :inverse-gamma)) (not (> x0 0d0))))
        (return-from conjugate-site-step nil))
      (multiple-value-bind (fit-pts check-pts basis) (%conjugate-basis family x0 dist)
        (let* ((fs (mapcar #'f-at fit-pts)))
          (when (some #'null fs) (fail))
          (let* ((r1 (funcall basis (first fit-pts))) (r2 (funcall basis (second fit-pts)))
                 (det (- (* (first r1) (second r2)) (* (second r1) (first r2)))))
            (when (< (abs det) 1d-300) (fail))
            (let* ((c1 (/ (- (* (first fs) (second r2)) (* (second fs) (second r1))) det))
                   (c2 (/ (- (* (second fs) (first r1)) (* (first fs) (first r2))) det)))
              (dolist (x check-pts)
                (let ((f (f-at x)))
                  (unless f (fail))
                  (let* ((r (funcall basis x)) (pred (+ (* c1 (first r)) (* c2 (second r)))))
                    (unless (<= (abs (- f pred)) (* 1d-6 (+ 1d0 (abs f) (abs pred))))
                      (fail)))))
              (let ((new-x
                      (ecase family
                        (:normal (let ((prec (* -2d0 c2)))
                                   (unless (> prec 0d0) (fail))
                                   (+ x0 (/ c1 prec) (/ (standard-normal) (sqrt prec)))))
                        (:gamma (let ((a (+ c1 1d0)) (b (- c2)))
                                  (unless (and (> a 0d0) (> b 0d0)) (fail))
                                  (draw (gamma a b))))
                        (:inverse-gamma (let ((a (- (+ c1 1d0))) (b (- c2)))
                                          (unless (and (> a 0d0) (> b 0d0)) (fail))
                                          (draw (inverse-gamma a b))))
                        (:beta (let ((a (+ c1 1d0)) (b (+ c2 1d0)))
                                 (unless (and (> a 0d0) (> b 0d0)) (fail))
                                 (draw (beta a b)))))))
                (let ((tr (run-program thunk (ptrace-sites current) nil :prior 1d0 (cons addr new-x))))
                  (if (and tr (%same-structure-p tr current)) tr (fail)))))))))))

(defun discrete-step (thunk current rw-prob)
  "A Metropolis-Hastings step on one uniformly chosen discrete site."
  (let ((addrs (hmc-discrete-addresses current)))
    (if (null addrs)
        current
        (let* ((nd (length addrs)) (addr (nth (random nd) addrs))
               (kind (if (< (random 1d0) rw-prob) :rw :prior))
               (gibbs (gibbs-site-step thunk current addr)))
          (when gibbs (return-from discrete-step gibbs))
          (let ((new (run-program thunk (ptrace-sites current) addr kind 1d0)))
            (if (or (null new)
                    (not (let ((s (gethash addr (ptrace-sites new)))) (and s (site-discrete s)))))
                current
                (let* ((nd2 (length (hmc-discrete-addresses new)))
                       (log-alpha (+ (* *beta* (- (ptrace-log-lik new) (ptrace-log-lik current)))
                                     (log (dbl nd)) (- (log (dbl nd2)))
                                     (ptrace-log-ratio new))))
                  (if (or (>= log-alpha 0d0) (< (random 1d0) (exp log-alpha)))
                      new
                      current))))))))

(defun gibbs-query (thunk samples burn-in thin init-tries rw-prob &optional (conjugate t))
  "Returns (values samples statistics).  One iteration is a Gibbs update of every
discrete site with a finite support and, if CONJUGATE, of every continuous site
whose full conditional is recognised as normal, gamma, inverse-gamma or beta
(see CONJUGATE-SITE-STEP); the sites for which that does not apply get a
Metropolis-Hastings step each."
  (let ((current (loop :repeat init-tries
                       :thereis (run-program thunk (make-hash-table :test #'equal) nil :prior 1d0)
                       :finally (error "No initial trace with nonzero probability.")))
        (*conjugate-failures* (make-hash-table :test #'equal))
        (gibbs-updates 0) (conjugate-updates 0) (fallbacks 0) (pw '()))
    (flet ((sweep ()
             (let ((others 0))
               (loop :for addr :in (hmc-discrete-addresses current)
                     :do (when (gethash addr (ptrace-sites current))
                          (let ((g (gibbs-site-step thunk current addr)))
                            (cond (g (setf current g) (incf gibbs-updates))
                                  (t (incf fallbacks) (incf others))))))
               (loop :for addr :in (loop :for a :being :the :hash-keys :of (ptrace-sites current)
                                         :using (hash-value st)
                                       :unless (site-discrete st) :collect a)
                     :do (let ((g (and conjugate (gethash addr (ptrace-sites current))
                                      (conjugate-site-step thunk current addr))))
                          (cond (g (setf current g) (incf conjugate-updates))
                                (t (incf others)))))
               (dotimes (i others)
                 (setf current (lmh-step thunk current rw-prob 1d0))))))
      (loop :repeat burn-in :do (sweep))
      (let ((results (loop :repeat samples
                           :do (loop :repeat thin :do (sweep))
                           :collect (progn (when *collect-pointwise* (push (ptrace-pointwise current) pw))
                                          (ptrace-result current)))))
        (values results
                (append (list :gibbs-updates gibbs-updates :conjugate-updates conjugate-updates
                              :fallback-updates fallbacks)
                        (when *collect-pointwise* (list :pointwise (reverse pw)))))))))

(defun hmc-query (thunk samples burn-in thin init-tries delta traj-len gradient-spec adapt
                  &optional (sampler :hmc) (max-depth 10) start)
  "Returns (values samples statistics).  See the comment at the top of this
section.  DELTA is the target acceptance statistic of the step-size adaptation.
START, if given, is (list TRACE INVERSE-MASS), as from ADVI-START."
  (let* ((current (or (first start)
                      (loop :repeat init-tries
                        :thereis (let ((tr (run-program thunk (make-hash-table :test #'equal)
                                                       nil :prior 1d0)))
                                  (and tr (hmc-problem thunk tr) tr))
                        :finally (error "No initial trace with nonzero probability."))))
         (gradient (hmc-resolve-gradient gradient-spec thunk current))
         (q-init (hmc-problem thunk current))
         (d (length q-init))
         (inv-mass (if (and (second start) (= (length (second start)) d))
                       (copy-seq (second start))
                       (make-array d :initial-element 1d0)))
         (eps (if (and adapt (plusp d)) (hmc-find-step-size thunk current inv-mass gradient) 0.1d0))
         (windows (and adapt (plusp d) (hmc-window-ends burn-in)))
         (window-start (floor (* 0.15d0 burn-in)))
         (collected '())
         ;; dual averaging
         (mu (log (* 10d0 eps))) (hbar 0d0) (log-eps (log eps)) (log-eps-bar 0d0) (m 0)
         (iteration 0)
         (accept-sum 0d0) (steps-sum 0) (n-count 0) (divergences 0) (pw '()))
    (labels ((take-step (e)
               (if (eq sampler :nuts)
                   (nuts-step thunk current e max-depth inv-mass gradient)
                   (hmc-step thunk current e traj-len inv-mass gradient)))
             (discrete-moves ()
               (let ((nd (length (hmc-discrete-addresses current))))
                 (dotimes (i nd) (setf current (discrete-step thunk current 0.5d0)))))
             (restart-dual-averaging ()
               (setf eps (hmc-find-step-size thunk current inv-mass gradient)
                     mu (log (* 10d0 eps)) hbar 0d0 log-eps (log eps)
                     log-eps-bar 0d0 m 0))
             (update-mass ()
               (let* ((qs (remove-if-not (lambda (q) (= (length q) d)) collected))
                      (n (length qs)))
                 (when (>= n 10)
                   (dotimes (i d)
                     (let* ((mean (/ (reduce #'+ qs :key (lambda (q) (aref q i))) n))
                            (var (/ (reduce #'+ qs :key (lambda (q) (square (- (aref q i) mean))))
                                    (1- n))))
                       (setf (aref inv-mass i)
                             (+ (* (/ n (+ n 5d0)) var) (* 1d-3 (/ 5d0 (+ n 5d0))))))))
                 (setf collected '())
                 (restart-dual-averaging)))
             (warmup-step ()
               (multiple-value-bind (next stat divergent steps qafter)
                   (take-step (max 1d-8 (min 10d0 (exp log-eps))))
                 (declare (ignore steps))
                 (setf current next)
                 (when (plusp d)
                   (when divergent (setf stat 0d0))
                   (incf m)
                   (setf hbar (+ (* (- 1d0 (/ 1d0 (+ m 10))) hbar)
                                 (/ (- delta (min 1d0 stat)) (+ m 10))))
                   (setf log-eps (- mu (* (/ (sqrt m) 0.05d0) hbar)))
                   (let ((eta (expt m -0.75d0)))
                     (setf log-eps-bar (+ (* eta log-eps) (* (- 1d0 eta) log-eps-bar)))))
                 (when (and windows qafter (>= iteration window-start)
                            (< iteration (car (last windows))))
                   (push qafter collected))
                 (discrete-moves)))
             (sampling-step ()
               (multiple-value-bind (next stat divergent steps)
                   (take-step eps)
                 (setf current next)
                 (incf n-count) (incf accept-sum stat) (incf steps-sum steps)
                 (when divergent (incf divergences))
                 (discrete-moves))))
      (dotimes (i burn-in)
        (setf iteration i)
        (if adapt (warmup-step) (sampling-step))
        (when (and windows (= (1+ i) (car windows)))
          (pop windows)
          (update-mass)))
      (when (and adapt (plusp d) (plusp burn-in))
        (setf eps (exp log-eps-bar)))
      (setf n-count 0 accept-sum 0d0 steps-sum 0 divergences 0)
      (let ((results (loop :repeat samples
                           :do (loop :repeat thin :do (sampling-step))
                           :collect (progn (when *collect-pointwise* (push (ptrace-pointwise current) pw))
                                          (ptrace-result current)))))
        (values results
                (list :acceptance (if (plusp n-count) (/ accept-sum n-count) 0d0)
                      :step-size eps
                      :leapfrog-steps (if (plusp n-count) (/ steps-sum (dbl n-count)) 0d0)
                      :divergences divergences
                      :dimension d
                      :gradient (cond ((eq gradient #'vad-gradient) :vector-reverse-mode)
                                      ((eq gradient #'ad-gradient) :reverse-mode)
                                      ((eq gradient #'cs-gradient) :complex-step)
                                      ((eq gradient #'fd-gradient) :finite-difference)
                                      (t :custom))
                      :inverse-mass (copy-seq inv-mass)
                      :pointwise (and *collect-pointwise* (reverse pw))))))))
