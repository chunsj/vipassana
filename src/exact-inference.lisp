;;;; src/exact-inference.lisp -- distribution utilities, :ENUMERATE, :IMPORTANCE and :LMH.

(in-package #:vipassana)

;;; ------------------------------------------------------------------
;;; Distribution utilities: a distribution is an alist (value . probability)

(defun total (d) (reduce #'+ d :key #'cdr))

(defun normalize (d)
  (let ((s (total d)))
    (if (zerop s)
        nil
        (mapcar (lambda (e) (cons (car e) (/ (cdr e) s))) d))))

(defun collect (d &key (test 'equal))
  "Merge equal outcomes, adding probabilities; keeps first-seen order."
  (let ((h (make-hash-table :test test))
        (keys '()))
    (dolist (e d)
      (unless (nth-value 1 (gethash (car e) h))
        (push (car e) keys))
      (incf (gethash (car e) h 0) (cdr e)))
    (mapcar (lambda (k) (cons k (gethash k h))) (nreverse keys))))

(defun prob (pred d)
  (/ (reduce #'+ (remove-if-not (lambda (e) (funcall pred (car e))) d)
             :key #'cdr :initial-value 0)
     (total d)))

(defun expect (f d)
  (/ (reduce #'+ d :key (lambda (e) (* (funcall f (car e)) (cdr e))))
     (total d)))

(defun show (d &key sort-by)
  (let ((es (collect d)))
    (when sort-by (setf es (sort es sort-by :key #'car)))
    (dolist (e es)
      (format t "  ~14a ~10a ~6,2f%~%" (car e) (cdr e) (* 100 (float (cdr e)))))))

;;; ------------------------------------------------------------------
;;; :ENUMERATE -- exact inference by replay

(defun next-script (trace)
  "Odometer successor of a run's choices (TRACE is latest first), or :DONE."
  (loop :for rest :on trace
        :for (i . n) := (car rest)
        :when (< (1+ i) n)
          :do (return (append (reverse (mapcar #'car (cdr rest)))
                             (list (1+ i))))
        :finally (return :done)))

(defun enumerate-query (thunk)
  "Run THUNK once per path through its SAMPLE choices.  Returns (values
distribution evidence runs): the distribution is normalised over the runs that
survive OBSERVE, EVIDENCE is their total probability, RUNS counts replays."
  (let ((leaves '())
        (script '())
        (runs 0))
    (loop
      (incf runs)
      (let ((*algorithm* :enumerate) (*script* script) (*trace* '()) (*weight* 1))
        (let ((result (catch 'zero-probability
                        (handler-case (list (funcall thunk))
                          (not-positive-definite () nil)))))
          (when result
            (push (cons (car result) *weight*) leaves)))
        (setf script (next-script *trace*)))
      (when (eq script :done) (return)))
    (let* ((merged (collect (nreverse leaves)))
           (evidence (if merged (total merged) 0)))
      (values (normalize merged) evidence runs))))

;;; ------------------------------------------------------------------
;;; :IMPORTANCE -- likelihood weighting with the prior as proposal

(defun importance-query (thunk n)
  (let ((runs '()))
    (dotimes (i n)
      (declare (ignorable i))
      (let ((*algorithm* :importance) (*log-lik* 0d0))
        (let ((result (catch 'zero-probability
                        (handler-case (list (funcall thunk))
                          (not-positive-definite () nil)))))
          (when result
            (push (cons (car result) *log-lik*) runs)))))
    (when (null runs)
      (error "Every importance run had zero probability."))
    (let* ((m (reduce #'max runs :key #'cdr))
           (weighted (mapcar (lambda (r) (cons (car r) (exp (- (cdr r) m)))) runs)))
      (normalize (collect weighted)))))

;;; ------------------------------------------------------------------
;;; :LMH -- lightweight Metropolis-Hastings (Wingate, Stuhlmueller & Goodman
;;; 2011), as in mini-anglican.lisp

(defclass ptrace ()
  ((result    :initarg :result    :reader ptrace-result)
   (sites     :initarg :sites     :reader ptrace-sites)      ; address -> SITE
   (log-lik   :initarg :log-lik   :reader ptrace-log-lik)
   (log-ratio :initarg :log-ratio :reader ptrace-log-ratio)  ; prior ratios, see LMH-SITE
   (addresses :initform nil :accessor ptrace-addresses)     ; cached vector of addresses
   (pointwise :initarg :pointwise :initform nil :reader ptrace-pointwise))) ; log-lik of each datum, or NIL

(defun run-program (thunk reuse proposal kind scale &optional force)
  "Execute THUNK once.  Returns (values trace used): TRACE is NIL if the run has
zero probability; USED is :RW or :PRIOR, how the proposed site was changed."
  (let ((*algorithm* :lmh)
        (*sites* (make-hash-table :test #'equal))
        (*reuse* reuse)
        (*proposal* proposal)
        (*proposal-kind* kind)
        (*proposal-used* nil)
        (*force* force)
        (*pointwise* (and *collect-pointwise* (make-array 0 :adjustable t :fill-pointer t)))
        (*rw-scale* scale)
        (*site-counts* (make-hash-table :test #'eq))
        (*log-lik* 0d0)
        (*obs-counter* 0)
        (*log-ratio* 0d0))
    (let ((trace (catch 'zero-probability
                   (handler-case
                       (let ((result (funcall thunk)))
                         (make-instance 'ptrace :result result :sites *sites*
                                                :log-lik *log-lik*
                                                :log-ratio *log-ratio*
                                                :pointwise (and *pointwise* (copy-seq *pointwise*))))
                     (not-positive-definite () nil)))))
      (values trace *proposal-used*))))

(defun random-address (trace)
  "A uniformly chosen address of TRACE in constant time (the vector of
addresses is built once per trace that stays current)."
  (let ((addresses (or (ptrace-addresses trace)
                       (setf (ptrace-addresses trace)
                             (coerce (loop :for a :being :the :hash-keys :of (ptrace-sites trace)
                                           :collect a)
                                     'vector)))))
    (aref addresses (random (length addresses)))))

(defun lmh-step (thunk current rw-prob scale)
  "One Metropolis-Hastings step.  Picks an address uniformly, then moves it
locally with probability RW-PROB (if its distribution has a PROPOSE method) or
redraws it from its prior.  Returns (values next acceptance-probability
move-kind).  The acceptance probability is
  min(1, exp(LL' - LL + log|D| - log|D'| + LOG-RATIO'))
where LL is the log-likelihood, |D| the number of sites and LOG-RATIO' the
prior ratios of all reused and moved sites."
  (let ((n (hash-table-count (ptrace-sites current))))
    (when (zerop n)
      (return-from lmh-step (values current 1d0 nil)))
    (let ((kind (if (< (random 1d0) rw-prob) :rw :prior)))
      (multiple-value-bind (new used)
          (run-program thunk (ptrace-sites current) (random-address current) kind scale)
        (if (null new)
            (values current 0d0 used)
            (let* ((log-alpha (+ (* *beta* (- (ptrace-log-lik new) (ptrace-log-lik current)))
                                 (log (dbl n))
                                 (- (log (dbl (hash-table-count (ptrace-sites new)))))
                                 (ptrace-log-ratio new)))
                   (accept (if (>= log-alpha 0) 1d0 (exp log-alpha))))
              (values (if (< (random 1d0) accept) new current) accept used)))))))

(defun lmh-query (thunk samples burn-in thin init-tries rw-prob adapt target)
  "Returns (values samples statistics).  During burn-in, when ADAPT is true, the
random-walk step multiplier is tuned by stochastic approximation so that the
mean acceptance probability of random-walk moves approaches TARGET.  It is then
frozen, so the sampling phase is an ordinary fixed Markov chain."
  (let ((current (loop :repeat init-tries
                       :thereis (run-program thunk (make-hash-table :test #'equal)
                                            nil :prior 1d0)
                       :finally (error "No initial trace with nonzero probability.")))
        (log-scale 0d0)
        (rw-n 0)
        (steps 0) (accepts 0d0)
        (rw-steps 0) (rw-accepts 0d0)
        (prior-steps 0) (prior-accepts 0d0) (pw '()))
    (labels ((advance (adapting counting)
               (multiple-value-bind (next accept used)
                   (lmh-step thunk current rw-prob (exp log-scale))
                 (setf current next)
                 (when (and adapting (eq used :rw))
                   (incf rw-n)
                   (incf log-scale (* (/ 1d0 (expt (+ rw-n 1) 0.6d0))
                                      (- accept target)))
                   (setf log-scale (max -7d0 (min 7d0 log-scale))))
                 (when counting
                   (incf steps)
                   (incf accepts accept)
                   (case used
                     (:rw    (incf rw-steps)    (incf rw-accepts accept))
                     (:prior (incf prior-steps) (incf prior-accepts accept)))))))
      (loop :repeat burn-in :do (advance adapt nil))
      (let ((results (loop :repeat samples
                           :do (loop :repeat thin :do (advance nil t))
                           :collect (progn (when *collect-pointwise* (push (ptrace-pointwise current) pw))
                                          (ptrace-result current)))))
        (values results
                (list :acceptance (if (plusp steps) (/ accepts steps) 0d0)
                      :rw-steps rw-steps
                      :rw-acceptance (and (plusp rw-steps) (/ rw-accepts rw-steps))
                      :prior-steps prior-steps
                      :prior-acceptance (and (plusp prior-steps)
                                             (/ prior-accepts prior-steps))
                      :rw-scale (exp log-scale)
                      :pointwise (and *collect-pointwise* (reverse pw))))))))
