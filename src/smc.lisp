;;;; src/smc.lisp -- :SMC and :TSMC.

(in-package #:vipassana)

;;; ------------------------------------------------------------------
;;; :SMC -- sequential Monte Carlo
;;; N particles are advanced together from one OBSERVE to the next.  At each
;;; observation a particle's weight is multiplied by the likelihood of the data;
;;; when the effective sample size falls below a threshold the particles are
;;; resampled, so that effort concentrates on likely histories.  A particle is
;;; just the list of its choices so far: to advance it, the query is rerun, the
;;; recorded choices are replayed, and new choices are drawn after them.  This
;;; needs the same replay safety as :ENUMERATE, and every particle must make the
;;; same number of OBSERVE calls.

(defclass particle ()
  ((choices :initarg :choices :reader particle-choices)
   (passed  :initarg :passed  :reader particle-passed)   ; observes accounted for
   (weight  :initarg :weight  :accessor particle-weight) ; normalised, linear scale
   (result  :initarg :result  :initform nil :reader particle-result)))

(defun advance-particle (thunk p)
  "Run P to its next OBSERVE or to the end.  Returns (values new-particle status
increment): STATUS is :PAUSED, with INCREMENT the log-density of the
observation (or :DEAD), or :FINISHED."
  (let* ((*algorithm* :smc)
         (*replay* (particle-choices p))
         (*choices* '())
         (*passed* (particle-passed p))
         (*observe-count* 0)
         (outcome (catch 'smc-pause
                    ;; A run that fails with a non-positive-definite matrix has
                    ;; probability zero: the particle is dead.
                    (handler-case (list :finished (funcall thunk) (reverse *choices*))
                      (not-positive-definite ()
                        (list :dead (reverse *choices*)))))))
    (ecase (first outcome)
      (:dead
       (values (make-instance 'particle :choices (second outcome)
                                        :passed (1+ (particle-passed p))
                                        :weight 0d0)
               :paused :dead))
      (:paused
       (values (make-instance 'particle :choices (second outcome)
                                        :passed (1+ (particle-passed p))
                                        :weight (particle-weight p))
               :paused (third outcome)))
      (:finished
       (values (make-instance 'particle :choices (third outcome)
                                        :passed (particle-passed p)
                                        :weight (particle-weight p)
                                        :result (second outcome))
               :finished nil)))))

(defun systematic-resample (particles)
  "Low-variance resampling by weight.  Returns N particles of equal weight."
  (let* ((ps (coerce particles 'vector))
         (n (length ps))
         (u (/ (random 1d0) n))
         (i 0)
         (cumulative (particle-weight (aref ps 0)))
         (chosen '()))
    (dotimes (j n)
      (let ((target (+ u (/ j (dbl n)))))
        (loop :while (and (< cumulative target) (< i (1- n)))
              :do (incf i)
                 (incf cumulative (particle-weight (aref ps i))))
        (push (aref ps i) chosen)))
    (mapcar (lambda (p)
              (make-instance 'particle :choices (particle-choices p)
                                       :passed (particle-passed p)
                                       :weight (/ 1d0 n)
                                       :result (particle-result p)))
            (nreverse chosen))))

(defun count-observes (thunk)
  "The number of OBSERVE calls in one forward run of THUNK.  Every particle must
make this many, so the last observation can be recognised in advance."
  (dotimes (try 1000 (error "COUNT-OBSERVES: 1000 forward runs all failed with a non-positive-definite matrix"))
    (let ((*algorithm* :smc) (*replay* '()) (*choices* '())
          (*passed* most-positive-fixnum) (*observe-count* 0))
      (handler-case (progn (funcall thunk) (return *observe-count*))
        (not-positive-definite () nil)))))

(defun with-choices (p choices)
  (make-instance 'particle :choices choices :passed (particle-passed p)
                           :weight (particle-weight p)))

(defun reweight (advanced outcomes)
  "Multiply the weight of each particle by the likelihood of the observation it
has just reached and renormalise.  Returns the log of the mean incremental
weight, the evidence increment."
  (let* ((lps (mapcar (lambda (o) (let ((inc (third o))) (if (eq inc :dead) nil inc)))
                      outcomes))
         (live (loop :for p :in advanced :for lp :in lps
                     :when (and lp (plusp (particle-weight p))) :collect lp)))
    (when (null live)
      (error "Every particle has probability zero after an OBSERVE."))
    (let* ((m (reduce #'max live))
           (raw (mapcar (lambda (p lp)
                          (if (and lp (plusp (particle-weight p)))
                              (* (particle-weight p) (exp (- lp m)))
                              0d0))
                        advanced lps))
           (sum (reduce #'+ raw)))
      (loop :for p :in advanced :for r :in raw
            :do (setf (particle-weight p) (/ r sum)))
      (+ m (log sum)))))

(defun conditional-resample (particles)
  "Conditional multinomial resampling for conditional SMC: slot 0, the
reference particle, is kept; the other N-1 slots are drawn by weight from all N."
  (let* ((ps (coerce particles 'vector))
         (n (length ps))
         (cumulative (let ((acc 0d0))
                       (map 'vector (lambda (p) (incf acc (particle-weight p))) ps))))
    (flet ((copy (p) (make-instance 'particle :choices (particle-choices p)
                                              :passed (particle-passed p)
                                              :weight (/ 1d0 n))))
      (cons (copy (aref ps 0))
            (loop :repeat (1- n)
                  :collect (let ((u (* (random 1d0) (aref cumulative (1- n)))))
                            (copy (aref ps (or (position-if (lambda (c) (< u c))
                                                            cumulative)
                                               (1- n))))))))))

(defun select-particle (particles)
  "Draw one particle with probability proportional to its weight."
  (let ((u (* (random 1d0) (reduce #'+ particles :key #'particle-weight)))
        (acc 0d0))
    (dolist (p particles (car (last particles)))
      (incf acc (particle-weight p))
      (when (< u acc) (return p)))))

(defun smc-run (thunk n threshold &key reference)
  "Run SMC with N particles, or conditional SMC if REFERENCE (a finished
particle) is given: then slot 0 follows the reference's recorded choices and
survives every resampling.  There is no resampling after the last observation.
Returns (values finished-particles log-evidence)."
  (let* ((k (count-observes thunk))
         (full (and reference (particle-choices reference)))
         (particles (loop :repeat n
                          :collect (make-instance 'particle :choices '() :passed 0
                                                           :weight (/ 1d0 n))))
         (log-z 0d0))
    (flet ((advance-all (ps)
             (loop :for p :in ps :for i :from 0
                   :collect (multiple-value-list
                            (advance-particle
                             thunk (if (and reference (= i 0)) (with-choices p full) p))))))
      (dotimes (stage k)
        (let* ((outcomes (advance-all particles))
               (advanced (mapcar #'first outcomes)))
          (when (some (lambda (o) (eq (second o) :finished)) outcomes)
            (error "Particles disagree on the number of OBSERVE calls."))
          (incf log-z (reweight advanced outcomes))
          (setf particles
                (cond ((= stage (1- k)) advanced)
                      (reference (conditional-resample advanced))
                      ((< (/ 1d0 (reduce #'+ advanced
                                         :key (lambda (p) (expt (particle-weight p) 2))))
                          (* threshold n))
                       (systematic-resample advanced))
                      (t advanced)))))
      (let ((outcomes (advance-all particles)))
        ;; a particle whose run ended in a non-positive-definite matrix is dead
        (flet ((dead-p (o) (and (eq (second o) :paused) (eq (third o) :dead))))
          (unless (every (lambda (o) (or (eq (second o) :finished) (dead-p o))) outcomes)
            (error "Particles disagree on the number of OBSERVE calls."))
          (let ((finished (mapcar #'first outcomes)))
            (loop :for o :in outcomes :for p :in finished :when (dead-p o) :do (setf (particle-weight p) 0d0))
            (let ((total (reduce #'+ finished :key #'particle-weight)))
              (unless (plusp total) (error "Every particle has probability zero after an OBSERVE."))
              (unless (= total 1d0)
                (incf log-z (log total))
                (dolist (p finished) (setf (particle-weight p) (/ (particle-weight p) total)))))
            (values finished log-z)))))))

(defun smc-query (thunk n threshold)
  "Returns (values distribution log-evidence)."
  (multiple-value-bind (particles log-z) (smc-run thunk n threshold)
    (values (normalize (collect (mapcar (lambda (p)
                                          (cons (particle-result p) (particle-weight p)))
                                        particles)))
            log-z)))

;;; ------------------------------------------------------------------
;;; :TSMC -- tempered SMC (Del Moral, Doucet & Jasra 2006; Neal 2001)
;;; N whole executions start from the prior and are carried along the path of
;;; distributions  prior * likelihood^beta  from beta = 0 to beta = 1.  Each
;;; stage picks the next beta so that the effective sample size of the
;;; incremental weights is ESS-TARGET * N (by bisection), resamples, and moves
;;; every particle with a few single-site Metropolis-Hastings steps that leave
;;; the current tempered distribution invariant (LMH-STEP with *BETA*).  The
;;; product of the mean incremental weights estimates the marginal likelihood.
;;; Unlike :SMC it needs no particular order of OBSERVEs, handles static
;;; parameters (the moves rejuvenate them), and spreads over several modes that
;;; a single MCMC chain would not cross.  Hard constraints (zero-probability
;;; observations) are not tempered: they are enforced at every stage.

(defun %tsmc-ess (lls delta)
  (let* ((m (reduce #'max lls :key (lambda (l) (* delta l))))
         (s1 0d0) (s2 0d0))
    (dolist (l lls)
      (let ((w (exp (- (* delta l) m)))) (incf s1 w) (incf s2 (* w w))))
    (/ (* s1 s1) s2)))

(defun %systematic-indices (weights n)
  "N indices drawn by systematic resampling from the normalised WEIGHTS (a vector)."
  (let ((u (/ (random 1d0) n)) (c (aref weights 0)) (i 0) (out '()))
    (dotimes (j n)
      (let ((target (+ u (/ (dbl j) n))))
        (loop :while (and (> target c) (< i (1- (length weights))))
              :do (incf i) (incf c (aref weights i)))
        (push i out)))
    (nreverse out)))

(defun %tsmc-next-delta (lls room n ess-target)
  "The largest increase of beta, at most ROOM, for which the effective sample
size of the incremental weights stays at ESS-TARGET * N (bisection)."
  (if (>= (%tsmc-ess lls room) (* ess-target n))
      room
      (let ((lo 0d0) (hi room))
        (dotimes (k 60)
          (let ((mid (/ (+ lo hi) 2)))
            (if (>= (%tsmc-ess lls mid) (* ess-target n)) (setf lo mid) (setf hi mid))))
        (when (<= lo 0d0)
          (error "Tempered SMC cannot take a step: the likelihood varies too much between particles; use more particles."))
        lo)))

(defun %tsmc-move-lmh (thunk particles moves rw-prob scale)
  "MOVES single-site Metropolis-Hastings steps on every particle, at the current
*BETA*.  Returns (values total-acceptance number-of-steps)."
  (let ((acc 0d0) (count 0))
    (dotimes (i (length particles))
      (let ((cur (aref particles i)))
        (dotimes (k moves)
          (multiple-value-bind (next accept) (lmh-step thunk cur rw-prob scale)
            (setf cur next)
            (incf acc accept) (incf count)))
        (setf (aref particles i) cur)))
    (values acc count)))

(defun %tsmc-move-hamiltonian (thunk particles moves kernel gradient eps-scale max-depth)
  "MOVES HMC or NUTS transitions on every particle, on the tempered density.  The
diagonal mass matrix is the variance of the population in the unconstrained
coordinates; the step size is found by trial from the first particle and
multiplied by EPS-SCALE.  Discrete sites get their usual updates.  Returns
(values total-acceptance-statistic number-of-transitions)."
  (let* ((qs (loop :for p :across particles
                   :for q := (hmc-problem thunk p)
                   :when q :collect q))
         (d (if qs (length (first qs)) 0))
         (qs (remove-if-not (lambda (q) (= (length q) d)) qs))
         (inv-mass (make-array d :initial-element 1d0))
         (acc 0d0) (count 0))
    (when (> (length qs) 10)
      (dotimes (i d)
        (let* ((m (/ (reduce #'+ qs :key (lambda (q) (aref q i))) (length qs)))
               (v (/ (reduce #'+ qs :key (lambda (q) (square (- (aref q i) m)))) (1- (length qs)))))
          (setf (aref inv-mass i) (max 1d-6 v)))))
    (let ((eps (max 1d-6 (min 5d0 (* eps-scale
                                     (if (plusp d)
                                         (hmc-find-step-size thunk (aref particles 0) inv-mass gradient)
                                         0.1d0))))))
      (dotimes (i (length particles))
        (let ((cur (aref particles i)))
          (dotimes (k moves)
            (multiple-value-bind (next stat)
                (if (eq kernel :nuts)
                    (nuts-step thunk cur eps max-depth inv-mass gradient)
                    (hmc-step thunk cur eps (* 8d0 eps) inv-mass gradient))
              (setf cur next)
              (incf acc (min 1d0 stat)) (incf count)))
          (dotimes (k (length (hmc-discrete-addresses cur)))
            (setf cur (discrete-step thunk cur 0.5d0)))
          (setf (aref particles i) cur))))
    (values acc count)))

(defun tsmc-query (thunk n init-tries rw-prob moves ess-target
                   &optional (kernel :lmh) (gradient-spec :auto) (max-depth 10))
  "Returns (values results statistics): the N results of equally weighted particles
and a property list with :LOG-EVIDENCE, :STAGES, :BETAS, :ACCEPTANCE, :RW-SCALE.
KERNEL is :LMH (single-site Metropolis-Hastings), or :HMC or :NUTS, which move
the continuous sites by Hamiltonian transitions on the tempered density, with
a diagonal mass matrix from the population and a step size set at each stage,
and the discrete sites as in HMC-QUERY."
  (let* ((particles
           (coerce (loop :repeat n
                         :collect (loop :repeat init-tries
                                       :thereis (run-program thunk (make-hash-table :test #'equal)
                                                            nil :prior 1d0)
                                       :finally (error "No initial trace with nonzero probability.")))
                   'vector))
         (beta 0d0) (log-z 0d0) (betas '()) (log-scale 0d0)
         (acc-sum 0d0) (acc-n 0) (hmc-gradient nil) (eps-scale 1d0))
    (loop :while (< beta 1d0)
          :do (let* ((lls (map 'list #'ptrace-log-lik particles))
                    (room (- 1d0 beta))
                    (delta (%tsmc-next-delta lls room n ess-target))
                    (logw (map 'vector (lambda (l) (* delta l)) lls))
                    (lse (%logsumexp-seq logw))
                    (w (map 'vector (lambda (x) (exp (- x lse))) logw)))
               (incf log-z (- lse (log (dbl n))))
               (setf beta (if (>= delta room) 1d0 (+ beta delta)))
               (push beta betas)
               (let ((idx (%systematic-indices w n)))
                 (setf particles (map 'vector (lambda (i) (aref particles i)) idx)))
               (let ((*beta* beta))
                 (multiple-value-bind (stage-acc stage-n)
                     (if (eq kernel :lmh)
                         (%tsmc-move-lmh thunk particles moves rw-prob (exp log-scale))
                         (progn
                           (unless hmc-gradient
                             (setf hmc-gradient (hmc-resolve-gradient gradient-spec thunk (aref particles 0))))
                           (%tsmc-move-hamiltonian thunk particles moves kernel hmc-gradient
                                                   eps-scale max-depth)))
                   (incf acc-sum stage-acc) (incf acc-n stage-n)
                   (if (eq kernel :lmh)
                       (setf log-scale (max -7d0 (min 7d0 (+ log-scale (* 2d0 (- (/ stage-acc (max 1 stage-n)) 0.3d0))))))
                       (when (plusp stage-n)
                         (setf eps-scale
                               (max 0.05d0 (min 3d0 (* eps-scale
                                                       (exp (- (/ stage-acc stage-n)
                                                               (if (eq kernel :nuts) 0.8d0 0.65d0)))))))))))))
    (values (map 'list #'ptrace-result particles)
            (list :log-evidence log-z :stages (length betas) :betas (reverse betas)
                  :acceptance (if (plusp acc-n) (/ acc-sum acc-n) 0d0)
                  :rw-scale (exp log-scale)
                  :step-scale (and (not (eq kernel :lmh)) eps-scale)))))
