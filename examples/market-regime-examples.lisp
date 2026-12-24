;;;; market-regime-examples.lisp
;;;; Market regimes and a sentiment proxy from daily index history, with a hidden Markov model.
;;;;
;;;;   (load "vipassana.lisp")                              ; or (asdf:load-system :vipassana)
;;;;   (load "examples/market-regime-examples.lisp")
;;;;   (vipassana-regime:run-all)                           ; simulated data, with checks
;;;;   (vipassana-regime:analyze-market data :k 3)          ; your own data
;;;;
;;;; DATA.  A list of property lists, one per trading day, oldest first:
;;;;   ((:datecode 20110103 :index 1270.2d0 :volume 3.1d9) ...)
;;;; :DATECODE is an integer YYYYMMDD or a string "YYYY-MM-DD" (or "YYYYMMDD").
;;;;
;;;; THE MODEL.  Each day has a hidden state (a regime) that follows a Markov chain.  Two numbers are
;;;; observed each day, independent given the state and Gaussian:
;;;;   r_t = 100 * (log index_t - log index_{t-1})            the return, in percent
;;;;   v_t = log volume_t - mean of log volume, previous WINDOW days   the volume surprise
;;;; Volume is detrended against its own recent past because its level drifts for years while its
;;;; surprise carries the regime.  The states are numbered by increasing volatility of r, so with
;;;; K = 3 state 0 is calm, state 1 is ordinary and state 2 is stressed.
;;;;
;;;; WHAT "SENTIMENT" MEANS HERE.  Sentiment cannot be observed in prices and volume; what the model
;;;; offers are two PROXIES, and the report labels them so:
;;;;   stress      the filtered probability of the most volatile state
;;;;   appetite    sum over states of P(state) * mean_return / sd_return  (a risk-adjusted drift)
;;;; "Filtered" probabilities use data up to the day only, so they can be used live.  "Smoothed" ones use
;;;; the whole history; they describe the past better but change when new data arrive.
;;;;
;;;; THE EXAMPLES
;;;;   ex01  the data: parsing dates, returns, the volume surprise
;;;;   ex02  EM fit of a 3-state model to simulated data, against the known truth
;;;;   ex03  the report: regimes, the current state, the sentiment proxies, recent spells
;;;;   ex04  a Bayesian 2-state model under NUTS (HMM-LOGLIK inside a query), with uncertainty
;;;; Everything is synthetic.  RUN-ALL counts the failed checks.

(defpackage #:vipassana-regime
  (:use #:common-lisp #:vipassana)
  (:export
   #:prepare-market-data
   #:simulate-market-data
   #:analyze-market
   #:regime-hmm
   #:ex01-data
   #:ex02-fit
   #:ex03-report
   #:ex04-bayesian
   #:run-all))

(in-package #:vipassana-regime)

(defvar *checks-failed* 0)

(defun check (name ok &optional detail)
  (unless ok (incf *checks-failed*))
  (format t "  ~:[CHECK FAILED~;check ok    ~] ~a~@[  (~a)~]~%" ok name detail)
  ok)

(defun banner (text)
  (format t "~%~a~%~a~%" text (make-string (length text) :initial-element #\-)))

;;; ------------------------------------------------------------------
;;; Dates.  Only what is needed: parsing, weekdays, and the number of a day.

(defun parse-datecode (code)
  "(values YEAR MONTH DAY) of an integer YYYYMMDD or of the string \"YYYY-MM-DD\" or \"YYYYMMDD\"."
  (etypecase code
    (integer (values (floor code 10000) (mod (floor code 100) 100) (mod code 100)))
    (string (let ((digits (remove-if-not #'digit-char-p code)))
              (unless (= (length digits) 8) (error "Cannot read the datecode ~s" code))
              (parse-datecode (parse-integer digits))))))

(defun days-from-civil (y m d)
  "Days since 1970-01-01 (Howard Hinnant's algorithm)."
  (let* ((y (if (<= m 2) (1- y) y))
         (era (floor y 400))
         (yoe (- y (* era 400)))
         (doy (+ (floor (+ (* 153 (+ m (if (> m 2) -3 9))) 2) 5) (1- d)))
         (doe (+ (* yoe 365) (floor yoe 4) (- (floor yoe 100)) doy)))
    (+ (* era 146097) doe -719468)))

(defun civil-from-days (z)
  "(values YEAR MONTH DAY) of a day number."
  (let* ((z (+ z 719468))
         (era (floor z 146097))
         (doe (- z (* era 146097)))
         (yoe (floor (- doe (floor doe 1460) (- (floor doe 36524)) (floor doe 146096)) 365))
         (y (+ yoe (* era 400)))
         (doy (- doe (- (+ (* 365 yoe) (floor yoe 4)) (floor yoe 100))))
         (mp (floor (+ (* 5 doy) 2) 153))
         (d (1+ (- doy (floor (+ (* 153 mp) 2) 5))))
         (m (if (< mp 10) (+ mp 3) (- mp 9))))
    (values (if (<= m 2) (1+ y) y) m d)))

(defun weekday-p (day-number)
  "True from Monday to Friday (1970-01-01 was a Thursday)."
  (let ((w (mod (+ day-number 4) 7))) ; 0 = Sunday
    (<= 1 w 5)))

(defun datecode-day (code)
  (multiple-value-bind (y m d) (parse-datecode code) (days-from-civil y m d)))

(defun day-datecode (day-number)
  (multiple-value-bind (y m d) (civil-from-days day-number) (+ (* y 10000) (* m 100) d)))

;;; ------------------------------------------------------------------
;;; Data preparation

(defun prepare-market-data (data &key (window 60))
  "(values OBS DATES): OBS is the N by 2 array of 100*log returns and volume surprises, DATES the
integer datecodes of its rows.  The volume surprise of a day is log volume less the mean of log volume
over the WINDOW days before it; the first WINDOW days are used for that mean only, so they have no row."
  (let* ((n (length data))
         (rows (coerce data 'vector))
         (logp (make-array n :element-type 'double-float))
         (logv (make-array n :element-type 'double-float)))
    (when (<= n (1+ window)) (error "Need more than ~d days, have ~d" (1+ window) n))
    (dotimes (i n)
      (let ((row (aref rows i)))
        (let ((p (getf row :index)) (v (getf row :volume)))
          (unless (and (realp p) (plusp p)) (error "Day ~d: :INDEX must be a positive number, not ~s" i p))
          (unless (and (realp v) (plusp v)) (error "Day ~d: :VOLUME must be a positive number, not ~s" i v))
          (setf (aref logp i) (log (float p 1d0)) (aref logv i) (log (float v 1d0))))))
    (loop :for i :from 1 :below n
          :do (unless (< (datecode-day (getf (aref rows (1- i)) :datecode))
                         (datecode-day (getf (aref rows i) :datecode)))
                (error "The data must be in increasing date order; see day ~d" i)))
    (let* ((m (- n window))
           (obs (make-array (list m 2) :element-type 'double-float))
           (dates (make-array m))
           (sum 0d0))
      (dotimes (j window) (incf sum (aref logv j)))
      (loop :for i :from window :below n
            :for r :from 0
            :do (setf (aref obs r 0) (* 100d0 (- (aref logp i) (aref logp (1- i))))
                      (aref obs r 1) (- (aref logv i) (/ sum window))
                      (aref dates r) (let ((c (getf (aref rows i) :datecode)))
                                       (if (integerp c) c (multiple-value-bind (y mo d) (parse-datecode c) (+ (* y 10000) (* mo 100) d)))))
                (incf sum (- (aref logv i) (aref logv (- i window)))))
      (values obs dates))))

;;; ------------------------------------------------------------------
;;; Simulated data with known regimes, in the format of the real data

(defun true-model ()
  "A 3-state model: calm, ordinary, stressed.  Returns in percent, volume surprise in log units."
  (make-hmm :initial '(0.4d0 0.5d0 0.1d0)
            :transitions '((0.985d0 0.014d0 0.001d0)
                           (0.012d0 0.973d0 0.015d0)
                           (0.004d0 0.036d0 0.960d0))
            :means '((0.07d0 -0.05d0) (0.02d0 0.02d0) (-0.12d0 0.30d0))
            :sds '((0.45d0 0.12d0) (0.95d0 0.15d0) (2.20d0 0.22d0))))

(defun simulate-market-data (&key (from 20110103) (to 20261223) (seed 11))
  "(values DATA STATES): a weekday series in the format the functions here take, with the true state of
each day (a vector).  The index starts at 1250 and the volume level has a slow trend and a cycle."
  (let* ((first (datecode-day from)) (last (datecode-day to))
         (days (loop :for d :from first :to last :when (weekday-p d) :collect d))
         (n (length days)))
    (multiple-value-bind (states obs) (hmm-simulate (true-model) n :seed seed)
      (let ((level (log 2.5d9)) (logp (log 1250d0)) (data '()))
        (loop :for day :in days :for i :from 0
              :do (when (> i 0) (incf logp (/ (aref obs i 0) 100d0)))
                  (push (list :datecode (day-datecode day)
                              :index (exp logp)
                              :volume (round (exp (+ level (* 0.00010d0 i) (* 0.15d0 (sin (/ i 400d0)))
                                                     (aref obs i 1)))))
                        data))
        (values (nreverse data) states)))))

;;; ------------------------------------------------------------------
;;; The report

(defun %annual (x) (* x 252d0))
(defun %annual-sd (x) (* x (sqrt 252d0)))

(defun %spells (path dates)
  "Runs of equal states in PATH: a list of (state first-date last-date days), oldest first."
  (let ((out '()) (start 0))
    (loop :for i :from 1 :to (length path)
          :do (when (or (= i (length path)) (/= (aref path i) (aref path start)))
                (push (list (aref path start) (aref dates start) (aref dates (1- i)) (- i start)) out)
                (setf start i)))
    (nreverse out)))

(defun %sentiment (model filtered row)
  "(values STRESS APPETITE) from the filtered probabilities in ROW of the T by K array."
  (let ((k (hmm-k model)))
    (values (aref filtered row (1- k))
            (loop :for s :below k
                  :sum (* (aref filtered row s)
                          (/ (aref (hmm-means model) s 0) (aref (hmm-sds model) s 0)))))))

(defun analyze-market (data &key (k 3) (window 60) (restarts 5) (seed 1) (quiet nil))
  "Fit a K-regime model to DATA, a list of plists with :DATECODE, :INDEX and :VOLUME, and print the
report.  Returns a plist: :MODEL :DATES :OBS :FILTERED :SMOOTHED :PATH :STRESS :APPETITE (vectors over
the days) and :SPELLS."
  (multiple-value-bind (obs dates) (prepare-market-data data :window window)
    (let* ((n (array-dimension obs 0))
           (model (hmm-fit obs k :restarts restarts :seed seed))
           (filtered (hmm-filter model obs))
           (smoothed (hmm-smooth model obs))
           (path (hmm-viterbi model obs))
           (stress (make-array n :element-type 'double-float))
           (appetite (make-array n :element-type 'double-float))
           (share (hmm-stationary model))
           (duration (hmm-durations model))
           (spells (%spells path dates)))
      (dotimes (i n)
        (multiple-value-bind (s a) (%sentiment model filtered i)
          (setf (aref stress i) s (aref appetite i) a)))
      (unless quiet
        (format t "  ~d days, ~d to ~d, ~d regimes, log likelihood ~,1f (~d EM iterations)~%"
                n (aref dates 0) (aref dates (1- n)) k (hmm-loglik model) (hmm-iterations model))
        (format t "~%  regime   share   days in a row   return/yr   volatility/yr   volume surprise~%")
        (dotimes (s k)
          (format t "  ~6d ~7,1f% ~13d ~11,1f% ~13,1f% ~15,3f~%"
                  s (* 100 (aref share s)) (round (aref duration s))
                  (%annual (aref (hmm-means model) s 0)) (%annual-sd (aref (hmm-sds model) s 0))
                  (aref (hmm-means model) s 1)))
        (format t "~%  chance of moving on from each regime on a day:~%")
        (dotimes (i k)
          (format t "    from ~d:~{ ~6,3f~}~%" i (loop :for j :below k :collect (aref (hmm-transitions model) i j))))
        (format t "~%  today, ~d (filtered, uses data to today only):~%" (aref dates (1- n)))
        (format t "    regime probabilities:~{ ~5,3f~}   most likely regime: ~d~%"
                (loop :for s :below k :collect (aref filtered (1- n) s))
                (position (reduce #'max (loop :for s :below k :collect (aref filtered (1- n) s)))
                          (loop :for s :below k :collect (aref filtered (1- n) s))))
        (format t "    stress proxy (probability of the most volatile regime): ~,3f  [20 days ago ~,3f]~%"
                (aref stress (1- n)) (aref stress (max 0 (- n 21))))
        (format t "    risk-appetite proxy (return/sd, averaged over regimes): ~,3f  [20 days ago ~,3f]~%"
                (aref appetite (1- n)) (aref appetite (max 0 (- n 21))))
        (format t "    (both are proxies computed from price and volume; they are not a survey of sentiment)~%")
        (format t "~%  the last spells of one regime (most likely path):~%")
        (loop :for (s from to days) :in (last spells 6)
              :do (format t "    regime ~d  ~d to ~d  ~d days~%" s from to days)))
      (list :model model :dates dates :obs obs :filtered filtered :smoothed smoothed :path path
            :stress stress :appetite appetite :spells spells))))

;;; ------------------------------------------------------------------
;;; ex01: the data

(defun ex01-data ()
  (banner "1. The data: dates, returns and the volume surprise")
  (multiple-value-bind (data states) (simulate-market-data)
    (let ((n (length data)))
      (format t "  ~d weekdays, ~d to ~d~%" n (getf (first data) :datecode) (getf (car (last data)) :datecode))
      (format t "  first day: ~s~%" (first data))
      (multiple-value-bind (obs dates) (prepare-market-data data)
        (format t "  ~d rows after the first 60 days; the first row is ~d: return ~,3f%, volume surprise ~,3f~%"
                (array-dimension obs 0) (aref dates 0) (aref obs 0 0) (aref obs 0 1))
        (let ((expected (loop :for d :from (datecode-day 20110103) :to (datecode-day 20261223) :count (weekday-p d))))
          (check "one row per weekday from 2011-01-03 to 2026-12-23" (= n expected) (format nil "~d days" n)))
        (check "the first datecode is 20110103 and the last 20261223"
               (and (= (getf (first data) :datecode) 20110103) (= (getf (car (last data)) :datecode) 20261223)))
        (check "no weekend in the data"
               (every (lambda (row) (weekday-p (datecode-day (getf row :datecode)))) data))
        (let ((strings (mapcar (lambda (row)
                                 (multiple-value-bind (y m d) (parse-datecode (getf row :datecode))
                                   (list* :datecode (format nil "~4,'0d-~2,'0d-~2,'0d" y m d) (cddr row))))
                               data)))
          (multiple-value-bind (obs2 dates2) (prepare-market-data strings)
            (check "dates written as \"YYYY-MM-DD\" give the same rows as integers"
                   (and (equalp obs obs2) (equalp dates dates2)))))
        (check "the day numbers and the dates agree" (= (day-datecode (datecode-day 20240229)) 20240229))
        (let ((mean (/ (loop :for i :below (array-dimension obs 0) :sum (aref obs i 1)) (array-dimension obs 0))))
          (check "the volume surprise is centred near zero" (< (abs mean) 0.1d0) (format nil "mean ~,3f" mean)))
        (values data states)))))

;;; ------------------------------------------------------------------
;;; ex02: EM against the truth

(defun ex02-fit ()
  (banner "2. A 3-regime model fitted by EM to simulated data, against the truth")
  (multiple-value-bind (data states) (simulate-market-data)
    (multiple-value-bind (obs) (prepare-market-data data)
      (let* ((truth (true-model)) (n (array-dimension obs 0)) (skip (- (length states) n))
             (t0 (get-internal-real-time))
             (model (hmm-fit obs 3 :restarts 5 :seed 1))
             (secs (/ (- (get-internal-real-time) t0) internal-time-units-per-second 1d0))
             (smoothed (hmm-smooth model obs)) (path (hmm-viterbi model obs))
             (hits-s 0) (hits-v 0))
        (dotimes (i n)
          (let ((truth-state (aref states (+ i skip))))
            (when (= truth-state (position (reduce #'max (loop :for s :below 3 :collect (aref smoothed i s)))
                                           (loop :for s :below 3 :collect (aref smoothed i s))))
              (incf hits-s))
            (when (= truth-state (aref path i)) (incf hits-v))))
        (format t "  ~d rows, ~,1f s (5 restarts)~%~%  regime   return/yr (true)   volatility/yr (true)   stays (true)~%" n secs)
        (dotimes (s 3)
          (format t "  ~6d ~9,1f% (~5,1f%) ~12,1f% (~5,1f%) ~10,3f (~5,3f)~%" s
                  (%annual (aref (hmm-means model) s 0)) (%annual (aref (hmm-means truth) s 0))
                  (%annual-sd (aref (hmm-sds model) s 0)) (%annual-sd (aref (hmm-sds truth) s 0))
                  (aref (hmm-transitions model) s s) (aref (hmm-transitions truth) s s)))
        (format t "~%  the true regime is found on ~,1f% of the days (smoothed), ~,1f% (one best path)~%"
                (* 100d0 (/ hits-s n)) (* 100d0 (/ hits-v n)))
        (check "the fitted volatilities are within 20% of the true ones"
               (loop :for s :below 3 :always (< (abs (1- (/ (aref (hmm-sds model) s 0) (aref (hmm-sds truth) s 0)))) 0.2d0)))
        (check "the persistence of every regime is within 0.03 of the true one"
               (loop :for s :below 3 :always (< (abs (- (aref (hmm-transitions model) s s) (aref (hmm-transitions truth) s s))) 0.03d0)))
        (check "the smoothed probabilities find the true regime on more than 80% of the days" (> (/ hits-s n) 0.8d0))
        (check "the fit is at least as good as the truth, less a little"
               (>= (hmm-loglik model) (- (hmm-log-likelihood truth obs) 3d0)))
        (format t "  (a regime's mean return is poorly determined: with ~,1f years in the stressed regime its yearly return~%   has a standard error of about ~d%, so -51% against -30% is about one standard error.  The volume surprise~%   is below the simulated 0.30 because the trailing mean it is measured against rises in a long stress spell.)~%"
                (/ (* n (aref (hmm-stationary model) 2)) 252d0)
                (round (/ (%annual-sd (aref (hmm-sds model) 2 0)) (sqrt (/ (* n (aref (hmm-stationary model) 2)) 252d0)))))
        (check "only the stressed regime has a clearly positive volume surprise"
               (and (> (aref (hmm-means model) 2 1) 0.1d0) (< (aref (hmm-means model) 0 1) 0d0) (< (aref (hmm-means model) 1 1) 0.05d0))
               (format nil "~,3f, ~,3f, ~,3f" (aref (hmm-means model) 0 1) (aref (hmm-means model) 1 1) (aref (hmm-means model) 2 1)))
        (values model data)))))

;;; ------------------------------------------------------------------
;;; ex03: the report

(defun ex03-report ()
  (banner "3. The report for a list of :DATECODE :INDEX :VOLUME plists")
  (multiple-value-bind (data states) (simulate-market-data)
    (let* ((result (analyze-market data :k 3))
           (stress (getf result :stress)) (n (length stress))
           (model (getf result :model))
           (skip (- (length states) n))
           (mean-in-stress 0d0) (count-stress 0) (mean-else 0d0) (count-else 0))
      (dotimes (i n)
        (if (= (aref states (+ i skip)) 2)
            (progn (incf mean-in-stress (aref stress i)) (incf count-stress))
            (progn (incf mean-else (aref stress i)) (incf count-else))))
      (format t "~%  mean stress proxy on truly stressed days ~,3f, on the others ~,3f~%"
              (/ mean-in-stress count-stress) (/ mean-else count-else))
      (check "the stress proxy is high on stressed days and low on the others"
             (and (> (/ mean-in-stress count-stress) 0.7d0) (< (/ mean-else count-else) 0.15d0)))
      (check "the spells cover every day"
             (= n (reduce #'+ (mapcar #'fourth (getf result :spells)))))
      (check "the regime probabilities add to one on the last day"
             (< (abs (1- (loop :for s :below 3 :sum (aref (getf result :filtered) (1- n) s)))) 1d-9))
      (check "the proxy on the last day agrees with the filtered probability"
             (< (abs (- (aref stress (1- n)) (aref (getf result :filtered) (1- n) 2))) 1d-12))
      (check "the regimes are ordered by volatility"
             (< (aref (hmm-sds model) 0 0) (aref (hmm-sds model) 1 0) (aref (hmm-sds model) 2 0)))
      result)))

;;; ------------------------------------------------------------------
;;; ex04: a Bayesian 2-state model

(defun %scalar (v i) ($sum ($subvector v i (1+ i))))

(defquery regime-hmm (rets vols k)
  "K regimes with Gaussian returns and volume surprises.  The volatilities are ordered by construction
(the first plus positive steps); every transition row has a Dirichlet prior that favours staying.
HMM-LOGLIK sums the hidden state out, so NUTS sees only the continuous parameters.  Returns the
means and volatilities of the returns and the probability of staying in each regime."
  (let* ((n (length rets))
         (mu-r (sample (iid (normal 0d0 1d0) k)))
         (mu-v (sample (iid (normal 0d0 1d0) k)))
         (sd-v (sample (iid (half-normal 1d0) k)))
         (sd-first (sample (half-normal 2d0)))
         (steps (sample (iid (half-normal 2d0) (1- k))))
         (rows (loop :for i :below k
                     :collect (sample (dirichlet (loop :for j :below k :collect (if (= i j) 10d0 1d0)) :vector t))))
         (sds (let ((acc (list sd-first)))
                (dotimes (j (1- k)) (push ($+ (first acc) (%scalar steps j)) acc))
                (nreverse acc)))
         (logb (apply #'$cat
                      (loop :for s :below k
                            :collect (let* ((sr (nth s sds)) (zr ($/ ($- rets (%scalar mu-r s)) sr))
                                            (sv (%scalar sd-v s)) (zv ($/ ($- vols (%scalar mu-v s)) sv)))
                                       ($- ($- (* -1d0 (log (* 2 pi))) ($+ ($log sr) ($log sv)))
                                           ($* 0.5d0 ($+ ($* zr zr) ($* zv zv))))))))
         (loga (apply #'$cat (mapcar #'$log rows))))
    (potential ($hmm-loglik ($reshape logb (list k n)) ($reshape loga (list k k))
                            (make-array k :element-type 'double-float :initial-element (log (/ 1d0 k)))))
    (apply #'$cat (append (list mu-r) (list (apply #'$cat sds))
                          (list (apply #'$cat (loop :for i :below k :collect ($subvector (nth i rows) i (1+ i)))))))))

(defun ex04-bayesian (&key (days 800) (samples 150) (burn-in 200))
  (banner "4. A Bayesian 2-regime model under NUTS: the uncertainty of the regimes")
  (multiple-value-bind (data states) (simulate-market-data)
    (declare (ignore states))
    (multiple-value-bind (obs dates) (prepare-market-data data)
      (let* ((n (array-dimension obs 0)) (from (- n days))
             (rets (make-array days :element-type 'double-float))
             (vols (make-array days :element-type 'double-float)))
        (dotimes (i days) (setf (aref rets i) (aref obs (+ from i) 0) (aref vols i) (aref obs (+ from i) 1)))
        (format t "  the last ~d days, ~d to ~d, ~d warm-up and ~d kept iterations~%"
                days (aref dates from) (aref dates (1- n)) burn-in samples)
        (let* ((sub (make-array (list days 2) :element-type 'double-float))
               (em (progn (dotimes (i days) (setf (aref sub i 0) (aref rets i) (aref sub i 1) (aref vols i)))
                          (hmm-fit sub 2 :restarts 4 :seed 1)))
               (t0 (get-internal-real-time))
               (draws (doquery :nuts #'regime-hmm (list rets vols 2) :samples samples :burn-in burn-in))
               (secs (/ (- (get-internal-real-time) t0) internal-time-units-per-second 1d0)))
          (flet ((column (j) (sort (mapcar (lambda (d) (aref d j)) draws) #'<))
                 (mean (j) (/ (reduce #'+ (mapcar (lambda (d) (aref d j)) draws)) (length draws))))
            (flet ((interval (j) (let ((c (column j))) (list (nth (floor (* 0.05 (length c))) c) (nth (floor (* 0.95 (length c))) c)))))
              (format t "  ~,1f s~%~%  quantity                 posterior mean   90% interval         EM~%" secs)
              (loop :for (label j em-value) :in (list (list "volatility, regime 0 (%/day)" 2 (aref (hmm-sds em) 0 0))
                                                      (list "volatility, regime 1 (%/day)" 3 (aref (hmm-sds em) 1 0))
                                                      (list "stay in regime 0" 4 (aref (hmm-transitions em) 0 0))
                                                      (list "stay in regime 1" 5 (aref (hmm-transitions em) 1 1)))
                    :do (format t "  ~26a ~10,3f   ~{~7,3f~^ to ~}   ~8,3f~%" label (mean j) (interval j) em-value))
              (check "every volatility is ordered in every draw" (every (lambda (d) (< (aref d 2) (aref d 3))) draws))
              (check "the posterior mean volatilities are within 20% of the EM fit"
                     (and (< (abs (1- (/ (mean 2) (aref (hmm-sds em) 0 0)))) 0.2d0)
                          (< (abs (1- (/ (mean 3) (aref (hmm-sds em) 1 0)))) 0.2d0)))
              (check "the staying probabilities are within 0.05 of the EM fit"
                     (and (< (abs (- (mean 4) (aref (hmm-transitions em) 0 0))) 0.05d0)
                          (< (abs (- (mean 5) (aref (hmm-transitions em) 1 1))) 0.05d0)))
              (format t "~%  EM gives one answer; NUTS gives the range of regimes the data allow.  Few days, or~%  regimes that look alike, widen the intervals.~%")))
          draws)))))

;;; ------------------------------------------------------------------

(defun run-all ()
  (setf *checks-failed* 0)
  (ex01-data)
  (ex02-fit)
  (ex03-report)
  (ex04-bayesian)
  (format t "~%checks failed: ~d~%" *checks-failed*)
  *checks-failed*)
