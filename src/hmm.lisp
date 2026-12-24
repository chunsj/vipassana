;;;; src/hmm.lisp -- hidden Markov models: the forward-backward algorithm, a differentiable log
;;;; likelihood, fitting by EM, the Viterbi path, simulation.
;;;;
;;;; A hidden Markov model has K states.  The state at time t depends on the state at t-1 through the
;;;; transition matrix A (K by K, rows add to one) and the first state has the probabilities PI.  The
;;;; observation at time t depends on the state only, through the emission density B(t, k).
;;;;
;;;; THE LAYOUT.  The functions that work on the logarithms of the densities take LOG-B as a K by T
;;;; row-major array, one row per state, because that is what $CAT of K vectors of T numbers makes.
;;;; The results that are handed to the user (HMM-FILTER, HMM-SMOOTH, HMM-VITERBI) are T by K arrays,
;;;; one row per time.
;;;;
;;;;   ($hmm-loglik log-b log-a log-pi)       the log likelihood of the observations as a number or a node:
;;;;                                           it can be used in a query, with POTENTIAL.  Its gradient is
;;;;                                           the expected counts of the forward-backward algorithm, so a
;;;;                                           gradient costs O(T K^2) numbers and puts one node on the tape.
;;;;   (hmm-fit obs k)                        EM for a model with independent Gaussian emissions
;;;;   (hmm-filter model obs)                 P(state at t | observations up to t)
;;;;   (hmm-smooth model obs)                 P(state at t | all observations)
;;;;   (hmm-viterbi model obs)                the most probable sequence of states
;;;;   (hmm-simulate model n)                 a sequence of states and observations
;;;;   (hmm-stationary model)  (hmm-durations model)

(in-package #:vipassana)

;;; The forward-backward algorithm on flat double-float vectors.  The densities of one time are
;;; divided by their largest, and the forward probabilities of every time are normalized, so nothing
;;; underflows however long the series.

(defun %hmm-posteriors (logb loga logpi n k)
  "(values LOGLIK ALPHA GAMMA XI) for the K by N array LOGB of log emission densities, the K by K array
LOGA of log transition probabilities and the K vector LOGPI.  ALPHA is the filtered probabilities and
GAMMA the smoothed ones, both K by N; XI is the K by K matrix of the expected numbers of transitions."
  (declare (type (simple-array double-float (*)) logb loga logpi) (type fixnum n k)
           (optimize (speed 3) (safety 0) (debug 0)))
  (let ((a (make-array (* k k) :element-type 'double-float))
        (e (make-array (* k n) :element-type 'double-float))
        (alpha (make-array (* k n) :element-type 'double-float))
        (gamma (make-array (* k n) :element-type 'double-float))
        (xi (make-array (* k k) :element-type 'double-float :initial-element 0d0))
        (c (make-array n :element-type 'double-float))
        (beta (make-array k :element-type 'double-float :initial-element 1d0))
        (beta2 (make-array k :element-type 'double-float))
        (loglik 0d0))
    (declare (type (simple-array double-float (*)) a e alpha gamma xi c beta beta2) (type double-float loglik))
    (dotimes (i (* k k)) (setf (aref a i) (exp (aref loga i))))
    ;; the densities of each time, divided by the largest
    (dotimes (tt n)
      (let ((m (aref logb tt)))
        (declare (type double-float m))
        (loop :for s :of-type fixnum :from 1 :below k :do (setf m (max m (aref logb (+ (the fixnum (* s n)) tt)))))
        (incf loglik m)
        (dotimes (s k) (setf (aref e (+ (the fixnum (* s n)) tt)) (exp (- (aref logb (+ (the fixnum (* s n)) tt)) m))))))
    ;; forward
    (let ((sum 0d0))
      (declare (type double-float sum))
      (dotimes (s k)
        (setf (aref alpha (* s n)) (* (exp (aref logpi s)) (aref e (* s n))))
        (incf sum (aref alpha (* s n))))
      (setf sum (max sum 1d-300) (aref c 0) sum)
      (incf loglik (log sum))
      (dotimes (s k) (setf (aref alpha (* s n)) (/ (aref alpha (* s n)) sum))))
    (loop :for tt :of-type fixnum :from 1 :below n
          :do (let ((sum 0d0))
                (declare (type double-float sum))
                (dotimes (j k)
                  (let ((acc 0d0))
                    (declare (type double-float acc))
                    (dotimes (i k) (incf acc (* (aref alpha (+ (the fixnum (* i n)) tt -1)) (aref a (+ (the fixnum (* i k)) j)))))
                    (setf acc (* acc (aref e (+ (the fixnum (* j n)) tt))))
                    (setf (aref alpha (+ (the fixnum (* j n)) tt)) acc)
                    (incf sum acc)))
                (setf sum (max sum 1d-300) (aref c tt) sum)
                (incf loglik (log sum))
                (dotimes (j k) (setf (aref alpha (+ (the fixnum (* j n)) tt)) (/ (aref alpha (+ (the fixnum (* j n)) tt)) sum)))))
    ;; backward, with the smoothed probabilities and the expected transitions on the way
    (dotimes (s k) (setf (aref gamma (+ (the fixnum (* s n)) (- n 1))) (aref alpha (+ (the fixnum (* s n)) (- n 1)))))
    (loop :for tt :of-type fixnum :from (- n 2) :downto 0
          :do (let ((ct (aref c (+ tt 1))))
                (declare (type double-float ct))
                ;; BETA holds the scaled backward probabilities of time TT+1
                (dotimes (i k)
                  (let ((acc 0d0))
                    (declare (type double-float acc))
                    (dotimes (j k)
                      (let ((w (* (aref a (+ (the fixnum (* i k)) j)) (aref e (+ (the fixnum (* j n)) tt 1)) (aref beta j))))
                        (incf acc w)
                        (incf (aref xi (+ (the fixnum (* i k)) j))
                              (/ (* (aref alpha (+ (the fixnum (* i n)) tt)) w) ct))))
                    (setf (aref beta2 i) (/ acc ct))))
                (dotimes (i k)
                  (setf (aref beta i) (aref beta2 i))
                  (setf (aref gamma (+ (the fixnum (* i n)) tt)) (* (aref alpha (+ (the fixnum (* i n)) tt)) (aref beta i))))))
    (values loglik alpha gamma xi)))

;;; ------------------------------------------------------------------------------------------
;;; The differentiable log likelihood.

(defun $hmm-loglik (log-b log-a log-pi)
  "The log likelihood of a hidden Markov model: LOG-B is the K by T array (or vector node) of the log
densities of the observations in each state, LOG-A the K by K matrix of log transition probabilities,
LOG-PI the vector of the log probabilities of the first state.  A number, or a node when one of the
arguments is a node."
  (multiple-value-bind (b cb ob db) (%operand log-b)
    (declare (ignore cb))
    (multiple-value-bind (a ca oa da) (%operand log-a)
      (declare (ignore ca))
      (multiple-value-bind (p cp op dp) (%operand log-pi)
        (declare (ignore cp dp))
        (unless (and b a p (= (length da) 2) (= (length db) 2))
          (error "$HMM-LOGLIK needs a K by T matrix, a K by K matrix and a vector of K numbers"))
        (let ((k (first db)) (n (second db)))
          (unless (and (= (first da) k) (= (second da) k) (= (length p) k))
            (error "$HMM-LOGLIK: ~a states in the densities, ~a by ~a transitions and ~a initial probabilities"
                   k (first da) (second da) (length p)))
          (multiple-value-bind (loglik alpha gamma xi) (%hmm-posteriors b a p n k)
            (declare (ignore alpha))
            (%nn-scalar loglik (or ob oa op)
                        (lambda (g)
                          (when ob
                            (let ((adj (vnode-adjoint ob)))
                              (dotimes (i (* k n)) (incf (aref adj i) (* g (aref gamma i))))))
                          (when oa
                            (let ((adj (vnode-adjoint oa)))
                              (dotimes (i (* k k)) (incf (aref adj i) (* g (aref xi i))))))
                          (when op
                            (let ((adj (vnode-adjoint op)))
                              (dotimes (s k) (incf (aref adj s) (* g (aref gamma (* s n)))))))))))))))

;;; ------------------------------------------------------------------------------------------
;;; Models with independent Gaussian emissions.

(defstruct (hmm (:constructor %make-hmm) (:copier nil))
  (k 0 :type fixnum)
  (d 0 :type fixnum)
  (initial nil)                         ; vector of K probabilities
  (transitions nil)                     ; K by K array of transition probabilities
  (means nil)                           ; K by D array
  (sds nil)                             ; K by D array
  (loglik 0d0)
  (iterations 0))

(defun make-hmm (&key initial transitions means sds)
  "A hidden Markov model with independent Gaussian emissions from lists or arrays: INITIAL, the K
probabilities of the first state; TRANSITIONS, a K by K matrix whose rows add to one; MEANS and SDS,
K by D matrices (a list of rows, or a list of numbers when D is one)."
  (let* ((p (%as-vector initial)) (k (length p))
         (a (%as-matrix transitions)) (m (%as-matrix means)) (sd (%as-matrix sds)))
    (unless (and (= (array-dimension a 0) k) (= (array-dimension a 1) k))
      (error "MAKE-HMM: ~d initial probabilities but transitions of dimensions ~a" k (array-dimensions a)))
    (unless (and (= (array-dimension m 0) k) (equal (array-dimensions m) (array-dimensions sd)))
      (error "MAKE-HMM: MEANS and SDS must both have ~d rows and the same number of columns" k))
    (unless (< (abs (- (reduce #'+ p) 1d0)) 1d-8) (error "MAKE-HMM: the initial probabilities add to ~a" (reduce #'+ p)))
    (dotimes (i k)
      (unless (< (abs (- (loop :for j :below k :sum (aref a i j)) 1d0)) 1d-8)
        (error "MAKE-HMM: row ~d of the transitions adds to ~a" i (loop :for j :below k :sum (aref a i j)))))
    (dotimes (i (array-total-size sd))
      (unless (plusp (row-major-aref sd i)) (error "MAKE-HMM: the standard deviations must be positive")))
    (%make-hmm :k k :d (array-dimension m 1) :initial p :transitions a :means m :sds sd)))

(defun %obs-matrix (obs)
  "OBS as a T by D array of double-floats: a matrix, or a vector (one column)."
  (cond ((and (arrayp obs) (= (array-rank obs) 2))
         (if (typep obs '(simple-array double-float (* *))) obs
             (let ((m (make-array (array-dimensions obs) :element-type 'double-float)))
               (dotimes (i (array-total-size obs) m) (setf (row-major-aref m i) (float (row-major-aref obs i) 1d0))))))
        ((vectorp obs)
         (let ((m (make-array (list (length obs) 1) :element-type 'double-float)))
           (dotimes (i (length obs) m) (setf (aref m i 0) (float (aref obs i) 1d0)))))
        ((listp obs) (%obs-matrix (coerce obs 'vector)))
        (t (error "Not a matrix of observations: ~s" obs))))

(defun %hmm-log-b (model obs)
  "The K by T array (flat, state-major) of the log densities of the rows of the T by D array OBS."
  (let* ((k (hmm-k model)) (d (hmm-d model)) (n (array-dimension obs 0))
         (means (hmm-means model)) (sds (hmm-sds model))
         (out (make-array (* k n) :element-type 'double-float))
         (const (* -0.5d0 (log (* 2d0 pi)))))
    (dotimes (s k out)
      (dotimes (tt n)
        (let ((lp 0d0))
          (dotimes (j d)
            (let* ((sd (aref sds s j)) (z (/ (- (aref obs tt j) (aref means s j)) sd)))
              (incf lp (- const (log sd) (* 0.5d0 z z)))))
          (setf (aref out (+ (* s n) tt)) lp))))))

(defun %flat-log (m)
  (let ((out (make-array (array-total-size m) :element-type 'double-float)))
    (dotimes (i (length out) out) (setf (aref out i) (log (max (row-major-aref m i) 1d-300))))))

(defun %hmm-run (model obs)
  "(values LOGLIK ALPHA GAMMA XI N) of the model on the rows of OBS."
  (let* ((obs (%obs-matrix obs)) (n (array-dimension obs 0)) (k (hmm-k model)))
    (multiple-value-bind (ll alpha gamma xi)
        (%hmm-posteriors (%hmm-log-b model obs) (%flat-log (hmm-transitions model))
                         (map '(simple-array double-float (*)) (lambda (p) (log (max p 1d-300))) (hmm-initial model)) n k)
      (values ll alpha gamma xi n))))

(defun %transpose-flat (v k n)
  "The T by K array of the K by T flat vector V."
  (let ((m (make-array (list n k) :element-type 'double-float)))
    (dotimes (s k m) (dotimes (tt n) (setf (aref m tt s) (aref v (+ (* s n) tt)))))))

(defun hmm-filter (model obs)
  "The T by K array of P(state at t | observations 0 ... t) under the model."
  (multiple-value-bind (ll alpha gamma xi n) (%hmm-run model obs)
    (declare (ignore ll gamma xi))
    (%transpose-flat alpha (hmm-k model) n)))

(defun hmm-smooth (model obs)
  "The T by K array of P(state at t | all the observations) under the model."
  (multiple-value-bind (ll alpha gamma xi n) (%hmm-run model obs)
    (declare (ignore ll alpha xi))
    (%transpose-flat gamma (hmm-k model) n)))

(defun hmm-log-likelihood (model obs)
  "The log likelihood of the rows of OBS under the model."
  (values (%hmm-run model obs)))

(defun hmm-viterbi (model obs)
  "The most probable sequence of states, a vector of integers 0 ... K-1, for the rows of OBS."
  (let* ((obs (%obs-matrix obs)) (n (array-dimension obs 0)) (k (hmm-k model))
         (logb (%hmm-log-b model obs)) (loga (%flat-log (hmm-transitions model)))
         (delta (make-array (list n k) :element-type 'double-float))
         (back (make-array (list n k) :element-type 'fixnum :initial-element 0))
         (path (make-array n :element-type 'fixnum :initial-element 0)))
    (dotimes (s k) (setf (aref delta 0 s) (+ (log (max (aref (hmm-initial model) s) 1d-300)) (aref logb (* s n)))))
    (loop :for tt :from 1 :below n
          :do (dotimes (j k)
                (let ((best most-negative-double-float) (arg 0))
                  (dotimes (i k)
                    (let ((v (+ (aref delta (1- tt) i) (aref loga (+ (* i k) j)))))
                      (when (> v best) (setf best v arg i))))
                  (setf (aref delta tt j) (+ best (aref logb (+ (* j n) tt))) (aref back tt j) arg))))
    (let ((best most-negative-double-float))
      (dotimes (s k) (when (> (aref delta (1- n) s) best) (setf best (aref delta (1- n) s) (aref path (1- n)) s))))
    (loop :for tt :from (- n 2) :downto 0 :do (setf (aref path tt) (aref back (1+ tt) (aref path (1+ tt)))))
    path))

;;; EM.

(defun %sort-states (model)
  "MODEL with its states in the order of increasing spread of the first observed variable."
  (let* ((k (hmm-k model)) (d (hmm-d model))
         (order (sort (loop :for s :below k :collect s) #'< :key (lambda (s) (aref (hmm-sds model) s 0))))
         (a (make-array (list k k) :element-type 'double-float))
         (means (make-array (list k d) :element-type 'double-float))
         (sds (make-array (list k d) :element-type 'double-float))
         (p (make-array k :element-type 'double-float)))
    (loop :for new :from 0 :for old :in order
          :do (setf (aref p new) (aref (hmm-initial model) old))
              (dotimes (j d) (setf (aref means new j) (aref (hmm-means model) old j)
                                   (aref sds new j) (aref (hmm-sds model) old j)))
              (loop :for new2 :from 0 :for old2 :in order
                    :do (setf (aref a new new2) (aref (hmm-transitions model) old old2))))
    (%make-hmm :k k :d d :initial p :transitions a :means means :sds sds
               :loglik (hmm-loglik model) :iterations (hmm-iterations model))))

(defun %m-step (obs gamma xi n k d min-sd sticky-floor)
  "A model from the smoothed probabilities GAMMA (K by N) and the expected transitions XI."
  (let ((a (make-array (list k k) :element-type 'double-float))
        (means (make-array (list k d) :element-type 'double-float))
        (sds (make-array (list k d) :element-type 'double-float))
        (p (make-array k :element-type 'double-float)))
    (dotimes (s k)
      (setf (aref p s) (max (aref gamma (* s n)) 1d-12))
      (let ((row (loop :for j :below k :sum (aref xi (+ (* s k) j)))))
        (dotimes (j k) (setf (aref a s j) (/ (+ (aref xi (+ (* s k) j)) (if (= s j) sticky-floor 0d0)) (+ row sticky-floor)))))
      (let ((w (max 1d-12 (loop :for tt :below n :sum (aref gamma (+ (* s n) tt))))))
        (dotimes (j d)
          (let ((mu (/ (loop :for tt :below n :sum (* (aref gamma (+ (* s n) tt)) (aref obs tt j))) w)))
            (setf (aref means s j) mu)
            (setf (aref sds s j)
                  (max min-sd (sqrt (/ (loop :for tt :below n :sum (* (aref gamma (+ (* s n) tt)) (expt (- (aref obs tt j) mu) 2))) w))))))))
    (let ((sum (reduce #'+ p))) (dotimes (s k) (setf (aref p s) (/ (aref p s) sum))))
    (%make-hmm :k k :d d :initial p :transitions a :means means :sds sds)))

(defun %rolling-spread (obs window)
  "For each row the mean of the squared first variable over the WINDOW rows around it."
  (let* ((n (array-dimension obs 0)) (out (make-array n :element-type 'double-float)))
    (dotimes (tt n out)
      (let ((lo (max 0 (- tt (floor window 2)))) (hi (min n (+ tt (ceiling window 2)))))
        (setf (aref out tt) (/ (loop :for i :from lo :below hi :sum (expt (aref obs i 0) 2)) (- hi lo)))))))

(defun %initial-gamma (obs k restart rng)
  "A K by N array of starting responsibilities: the rows split into K groups by the rolling spread of
the first variable, and for RESTART above 0 mixed with noise."
  (let* ((n (array-dimension obs 0)) (spread (%rolling-spread obs 21))
         (order (sort (loop :for tt :below n :collect tt) #'< :key (lambda (tt) (aref spread tt))))
         (gamma (make-array (* k n) :element-type 'double-float :initial-element 0d0))
         (noise (if (zerop restart) 0d0 (min 0.9d0 (* 0.3d0 restart)))))
    (loop :for tt :in order :for rank :from 0
          :do (let ((s (min (1- k) (floor (* k rank) n))) (sum 0d0))
                (dotimes (j k)
                  (let ((v (+ (if (= j s) (- 1d0 noise) 0d0) (* noise (random 1d0 rng)))))
                    (setf (aref gamma (+ (* j n) tt)) v) (incf sum v)))
                (dotimes (j k) (setf (aref gamma (+ (* j n) tt)) (/ (aref gamma (+ (* j n) tt)) sum)))))
    gamma))

(defun hmm-fit (obs k &key (restarts 4) (iterations 300) (tolerance 1d-7) (min-sd 1d-4) (sticky-floor 1d0) (seed 1))
  "Fit a K-state hidden Markov model with independent Gaussian emissions to the rows of OBS (a T by D
matrix, or a vector) by the EM algorithm.  The best of RESTARTS starts is returned, with the states in
the order of increasing spread of the first column.  The iterations stop when the log likelihood gains
less than TOLERANCE.  STICKY-FLOOR adds that many pseudo-counts of staying in a state (a weak
prior against switching every day).  The model is a structure with the accessors HMM-INITIAL, HMM-TRANSITIONS, HMM-MEANS,
HMM-SDS and HMM-LOGLIK."
  (let* ((obs (%obs-matrix obs)) (n (array-dimension obs 0)) (d (array-dimension obs 1))
         (rng (sb-ext:seed-random-state seed)) (best nil))
    (dotimes (r restarts)
      (let* ((gamma (%initial-gamma obs k r rng))
             (xi (make-array (* k k) :element-type 'double-float :initial-element (/ (float n 1d0) (* k k))))
             (model (%m-step obs gamma xi n k d min-sd sticky-floor))
             (last most-negative-double-float) (its 0))
        ;; start from sticky transitions: the first E step needs a model with them
        (dotimes (s k) (dotimes (j k) (setf (aref (hmm-transitions model) s j) (if (= s j) 0.95d0 (/ 0.05d0 (max 1 (1- k)))))))
        (loop :repeat iterations
              :do (multiple-value-bind (ll alpha g x) (%hmm-run model obs)
                    (declare (ignore alpha))
                    (incf its)
                    (setf (hmm-loglik model) ll)
                    (when (< (abs (- ll last)) tolerance) (return))
                    (setf last ll)
                    (let ((new (%m-step obs g x n k d min-sd sticky-floor)))
                      (setf model new))))
        (multiple-value-bind (ll) (%hmm-run model obs)
          (setf (hmm-loglik model) ll (hmm-iterations model) its))
        (when (or (null best) (> (hmm-loglik model) (hmm-loglik best))) (setf best model))))
    (%sort-states best)))

;;; Simulation and summaries.

(defun %draw-index (probs rng)
  (let ((u (random 1d0 rng)) (acc 0d0))
    (dotimes (i (length probs) (1- (length probs)))
      (incf acc (aref probs i))
      (when (< u acc) (return i)))))

(defun hmm-simulate (model n &key (seed 1))
  "(values STATES OBS) of a series of N times from the model: a vector of states and the N by D array of
observations."
  (let* ((rng (sb-ext:seed-random-state seed)) (k (hmm-k model)) (d (hmm-d model))
         (states (make-array n :element-type 'fixnum)) (obs (make-array (list n d) :element-type 'double-float))
         (s (%draw-index (hmm-initial model) rng)))
    (dotimes (tt n)
      (when (> tt 0)
        (let ((row (make-array k :element-type 'double-float)))
          (dotimes (j k) (setf (aref row j) (aref (hmm-transitions model) s j)))
          (setf s (%draw-index row rng))))
      (setf (aref states tt) s)
      (dotimes (j d)
        (setf (aref obs tt j)
              (+ (aref (hmm-means model) s j)
                 (* (aref (hmm-sds model) s j)
                    (let ((*random-state* rng)) (standard-normal)))))))
    (values states obs)))

(defun hmm-stationary (model)
  "The long-run fraction of time in each state: the left eigenvector of the transition matrix, by power iteration."
  (let* ((k (hmm-k model)) (p (make-array k :element-type 'double-float :initial-element (/ 1d0 k))))
    (dotimes (iteration 5000 p)
      (let ((q (make-array k :element-type 'double-float :initial-element 0d0)))
        (dotimes (i k) (dotimes (j k) (incf (aref q j) (* (aref p i) (aref (hmm-transitions model) i j)))))
        (setf p q)))))

(defun hmm-durations (model)
  "The expected number of consecutive times in each state: 1 / (1 - a_kk)."
  (let ((k (hmm-k model)))
    (coerce (loop :for s :below k :collect (/ 1d0 (max 1d-12 (- 1d0 (aref (hmm-transitions model) s s))))) 'vector)))
