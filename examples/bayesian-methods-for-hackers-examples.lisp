;;;; bayesian-methods-for-hackers-examples.lisp
;;;; Examples from "Bayesian Methods for Hackers: Probabilistic Programming and
;;;; Bayesian Inference" (Davidson-Pilon) written with #:vipassana.  The data
;;;; are the book's own files (github.com/CamDavidsonPilon/Probabilistic-
;;;; Programming-and-Bayesian-Methods-for-Hackers, MIT licence), read from
;;;; the directory bmh-data/ next to this file.  Where the book simulates its
;;;; data the examples do the same, with a fixed seed.
;;;;
;;;;   (load "vipassana.lisp")                 ; or (asdf:load-system :vipassana)
;;;;   (load "examples/bayesian-methods-for-hackers-examples.lisp")
;;;;   (vipassana-bmh:run-all)               ; everything
;;;;   (vipassana-bmh:ch01-sms-changepoint)  ; or one example at a time
;;;;
;;;; Every example is a function that prints a summary, with a check against
;;;; an exact or independent result where one exists, and returns its samples.
;;;; The book uses PyMC with the Metropolis sampler; here the samplers are
;;;; Vipassana's (NUTS, Gibbs, LMH, ...), so individual draws differ though the
;;;; posteriors should agree.  The models follow the book's likelihoods and
;;;; priors; they are not line-by-line translations.

(defpackage #:vipassana-bmh
  (:use #:common-lisp
        #:vipassana)
  (:export #:run-all
           #:ch01-sms-changepoint
           #:ch02-ab-test
           #:ch02-privacy
           #:ch02-challenger
           #:ch03-mixture
           #:ch04-large-numbers
           #:ch04-ranking
           #:ch05-price-is-right
           #:ch05-stock-loss
           #:ch06-bandits
           #:*data-directory*))

(in-package #:vipassana-bmh)

;;; The data directory is found when it is first needed: next to this file when the
;;; file is loaded or compiled as a file, otherwise (for instance when a form is
;;; evaluated from an editor buffer) relative to the current directory.  Set
;;; *DATA-DIRECTORY* to override.

(defparameter *source-file* #.(or *compile-file-truename* *load-truename*)
  "The file this code came from, NIL when it was evaluated without one.")

(defvar *data-directory* nil
  "Where the book's data files are (bmh-data/).  NIL means: look for it.")

(defun %locate-data-directory ()
  (let* ((here (and *source-file*
                    (make-pathname :name nil :type nil :version nil :defaults *source-file*)))
         (cwd *default-pathname-defaults*))
    (or (loop :for base :in (remove nil (list here cwd (merge-pathnames "examples/" cwd)))
              :for dir := (merge-pathnames "bmh-data/" base)
              :when (probe-file (merge-pathnames "txtdata.csv" dir))
                :return dir)
        (error "Cannot find the directory bmh-data/ (the book's data files). ~
                Set vipassana-bmh::*DATA-DIRECTORY* to it, for example ~
                (setf vipassana-bmh::*data-directory* #p\"/path/to/bmh-data/\")."))))

(defun data-file (name)
  "The pathname of the data file NAME."
  (merge-pathnames name (or *data-directory*
                            (setf *data-directory* (%locate-data-directory)))))

(defun %split-csv-line (line)
  "The fields of one csv LINE; double quotes group, a doubled quote is a quote."
  (let ((fields '()) (cur (make-string-output-stream)) (in-quote nil) (n (length line)))
    (do ((i 0 (1+ i))) ((>= i n))
      (let ((c (char line i)))
        (cond ((and in-quote (char= c #\") (< (1+ i) n) (char= (char line (1+ i)) #\"))
               (write-char #\" cur) (incf i))
              ((char= c #\") (setf in-quote (not in-quote)))
              ((and (char= c #\,) (not in-quote))
               (push (get-output-stream-string cur) fields))
              ((char= c #\Return))
              (t (write-char c cur)))))
    (push (get-output-stream-string cur) fields)
    (nreverse fields)))

(defun %parse-number (s)
  "S as a double-float, or NIL if it is not a plain decimal number.  No reader
is involved, so a data file cannot run code."
  (let ((s (string-trim " " s)) (i 0) (sign 1) (mant 0) (scale 0) (seen nil) (exp 0))
    (when (zerop (length s)) (return-from %parse-number nil))
    (case (char s 0) (#\- (setf sign -1) (incf i)) (#\+ (incf i)))
    (loop :while (and (< i (length s)) (digit-char-p (char s i)))
          :do (setf mant (+ (* mant 10) (digit-char-p (char s i))) seen t) (incf i))
    (when (and (< i (length s)) (char= (char s i) #\.))
      (incf i)
      (loop :while (and (< i (length s)) (digit-char-p (char s i)))
            :do (setf mant (+ (* mant 10) (digit-char-p (char s i))) seen t) (decf scale) (incf i)))
    (unless seen (return-from %parse-number nil))
    (when (and (< i (length s)) (char-equal (char s i) #\e))
      (incf i)
      (let ((esign 1) (e 0) (eseen nil))
        (case (and (< i (length s)) (char s i)) (#\- (setf esign -1) (incf i)) (#\+ (incf i)))
        (loop :while (and (< i (length s)) (digit-char-p (char s i)))
              :do (setf e (+ (* e 10) (digit-char-p (char s i))) eseen t) (incf i))
        (unless eseen (return-from %parse-number nil))
        (setf exp (* esign e))))
    (when (< i (length s)) (return-from %parse-number nil))
    (float (* sign mant (expt 10 (+ scale exp))) 1d0)))

(defun read-csv (name)
  "The csv file NAME (in *DATA-DIRECTORY*) as (values header rows).  HEADER is a
list of column names; each row is a list of fields, numbers where the field is
one and strings otherwise."
  (with-open-file (in (data-file name))
    (let ((header (%split-csv-line (read-line in))))
      (values header
              (loop :for line := (read-line in nil) :while line
                    :unless (zerop (length (string-trim '(#\Space #\Return) line)))
                      :collect (mapcar (lambda (f) (or (%parse-number f) f)) (%split-csv-line line)))))))

(defun column (name header rows)
  "The column NAME of ROWS as a list."
  (let ((k (position name header :test #'string=)))
    (unless k (error "No column ~a in ~a" name header))
    (mapcar (lambda (r) (nth k r)) rows)))

(defun codes (strings)
  "(values integer-codes levels): the strings as codes 0, 1, ... in order of first appearance."
  (let ((levels '()))
    (dolist (s strings) (pushnew s levels :test #'equal))
    (setf levels (nreverse levels))
    (values (mapcar (lambda (s) (position s levels :test #'equal)) strings) levels)))

;;; ------------------------------------------------------------------
;;; Small helpers

(defun %mean (xs) (/ (reduce #'+ xs) (length xs)))
(defun %sd (xs) (let ((m (%mean xs))) (sqrt (/ (reduce #'+ xs :key (lambda (x) (expt (- x m) 2))) (1- (length xs))))))
(defun %vec (xs) (coerce xs '(simple-array double-float (*))))
(defun %column-of (samples i) (mapcar (lambda (s) (elt s i)) samples))

(defun report (title samples names &key (digits 3))
  "Mean, sd and 95% HDI of each element of the SAMPLES' result lists."
  (format t "~%  ~a~%" title)
  (loop :for name :in names :for i :from 0
        :do (let ((xs (%column-of samples i)))
             (multiple-value-bind (lo hi) (hpd-interval xs 0.95d0)
               (format t "    ~14a mean ~9,vf  sd ~8,vf  95% HDI [~,vf, ~,vf]~%"
                       name digits (%mean xs) digits (%sd xs) digits lo digits hi)))))

(defun prob-in (xs lo hi)
  "The fraction of XS in [LO, HI]."
  (/ (count-if (lambda (x) (<= lo x hi)) xs) (float (length xs) 1d0)))

(defun %banner (title)
  (format t "~%~%================================================================~%~a~%================================================================~%" title))

(defun %seed (n) #+sbcl (setf *random-state* (sb-ext:seed-random-state n)) #-sbcl n)

(defun %standardize (xs)
  "(values z mean sd) for the list XS."
  (let* ((m (%mean xs)) (s (%sd xs)))
    (values (mapcar (lambda (x) (/ (- x m) s)) xs) m s)))

;;; ------------------------------------------------------------------
;;; Helpers

(defun %read-numbers (name)
  "The numbers in the headerless one-column file NAME (in *DATA-DIRECTORY*)."
  (with-open-file (in (data-file name))
    (loop :for line := (read-line in nil) :while line
          :for v := (%parse-number line) :when v :collect v)))

(defun %hdi-string (xs)
  (multiple-value-bind (lo hi) (hpd-interval xs 0.95d0) (format nil "[~,3f, ~,3f]" lo hi)))
(defun %frac (pred xs) (/ (count-if pred xs) (float (length xs) 1d0)))
(defun %d (x) (float x 1d0))

(defclass log-density (distribution)
  ((lp :initarg :lp :reader log-density-lp))
  (:documentation "A 'distribution' whose log density is a given node: a way to add
a likelihood that no built-in distribution expresses.  It cannot be sampled."))
(defmethod draw ((d log-density)) (error "A LOG-DENSITY cannot be sampled."))
(defmethod log-pdf ((d log-density) x) (declare (ignore x)) (log-density-lp d))
(defun %potential (lp) (observe (make-instance 'log-density :lp lp) 0))

(defun %randn ()
  "A standard normal draw (Box-Muller)."
  (* (sqrt (* -2d0 (log (- 1d0 (random 1d0))))) (cos (* 2d0 pi (random 1d0)))))

(defun %softmax-list (xs)
  (let* ((m (reduce #'max xs)) (e (mapcar (lambda (x) (exp (- x m))) xs)) (s (reduce #'+ e)))
    (mapcar (lambda (v) (/ v s)) e)))

;;; ------------------------------------------------------------------
;;; Chapter 1: when did the text-message rate change?  (txtdata.csv: 74 days of counts.)
;;; The rate is lambda_1 before day tau and lambda_2 from day tau on; both rates have an
;;; exponential prior with mean equal to the data mean and tau is uniform over the days.

(defquery sms-switch (counts alpha)
  "Returns (lambda_1 lambda_2 tau); tau is a discrete site, so Vipassana mixes
Gibbs steps for it with HMC steps for the rates."
  (let* ((n (length counts))
         (l1 (sample (exponential alpha))) (l2 (sample (exponential alpha)))
         (tau (sample (uniform-dist (loop :for i :below n :collect i)))))
    (dotimes (i n) (observe (poisson (if (< i tau) l1 l2)) (aref counts i)))
    (list l1 l2 tau)))

(defquery sms-marginal (p1 p2 tt tail alpha)
  "The same model with tau summed out: log sum_t p(data | l1, l2, t).  P1[t] and P2[t] are the
counts before and from day t, TT[t] = t and TAIL[t] = n - t.  Returns (lambda_1 lambda_2)."
  (let* ((l1 (sample (exponential alpha))) (l2 (sample (exponential alpha)))
         (ll ($- ($+ ($* p1 ($log l1)) ($* p2 ($log l2))) ($+ ($* tt l1) ($* tail l2)))))
    (%potential ($logsumexp ll))
    (list l1 l2)))

(defun %sms-exact (counts alpha)
  "(values p(tau) mean-lambda_1 mean-lambda_2) in closed form: with an exponential (gamma)
prior the rates integrate out, leaving p(tau | data) proportional to
Gamma(s1 + 1) / (tau + alpha)^(s1 + 1) * Gamma(s2 + 1) / (n - tau + alpha)^(s2 + 1)."
  (let* ((n (length counts)) (total (reduce #'+ counts)) (s1 0) (logs '()) (m1s '()) (m2s '()))
    (dotimes (tau n)
      (let ((s2 (- total s1)))
        (push (+ (log-gamma (+ s1 1d0)) (- (* (+ s1 1) (log (+ tau alpha))))
                 (log-gamma (+ s2 1d0)) (- (* (+ s2 1) (log (+ (- n tau) alpha)))))
              logs)
        (push (/ (+ s1 1d0) (+ tau alpha)) m1s)
        (push (/ (+ s2 1d0) (+ (- n tau) alpha)) m2s))
      (incf s1 (aref counts tau)))
    (let ((p (%softmax-list (nreverse logs))))
      (values p (reduce #'+ (mapcar #'* p (nreverse m1s))) (reduce #'+ (mapcar #'* p (nreverse m2s)))))))

(defun ch01-sms-changepoint (&key (seed 1))
  "Chapter 1.4: the text-message data.  Gibbs/NUTS on the model with a discrete tau, NUTS on the
model with tau summed out, and the exact answer."
  (%seed seed)
  (%banner "Chapter 1: text messages, a change point (txtdata.csv)")
  (let* ((counts (map 'simple-vector #'round (%read-numbers "txtdata.csv"))) (n (length counts))
         (alpha (/ 1d0 (%mean (coerce counts 'list)))))
    (format t "  ~d days, mean ~,2f messages a day, prior rate alpha = 1/mean = ~,4f~%" n (/ 1 alpha) alpha)
    (multiple-value-bind (ptau m1 m2) (%sms-exact counts alpha)
      (let* ((mode (position (reduce #'max ptau) ptau))
             (e-tau (loop :for p :in ptau :for i :from 0 :sum (* p i))))
        (format t "~%  exact: E[lambda_1] ~,3f  E[lambda_2] ~,3f  E[tau] ~,2f  P(tau = ~d) = ~,3f~%" m1 m2 e-tau mode (reduce #'max ptau))
        (format t "         P(tau in 43..45) = ~,3f~%" (+ (nth 43 ptau) (nth 44 ptau) (nth 45 ptau)))))
    (flet ((show (name s)
             (let ((l1 (%column-of s 0)) (l2 (%column-of s 1)) (tau (and (> (length (first s)) 2) (%column-of s 2))))
               (format t "  ~a~%    lambda_1 mean ~,3f ~a   lambda_2 mean ~,3f ~a~%" name (%mean l1) (%hdi-string l1) (%mean l2) (%hdi-string l2))
               (when tau
                 (format t "    tau mean ~,2f  mode ~d  P(tau = mode) ~,3f~%" (%mean tau)
                         (car (first (sort (mapcar (lambda (v) (cons v (count v tau))) (remove-duplicates tau)) #'> :key #'cdr)))
                         (/ (reduce #'max (mapcar (lambda (v) (count v tau)) (remove-duplicates tau))) (float (length tau) 1d0)))))))
      (format t "~%")
      (let ((s (doquery :nuts 'sms-switch (list counts alpha) :samples 4000 :burn-in 1000)))
        (show "NUTS for the rates, Gibbs for tau (tau kept in the model)" s))
      (let* ((p1 (make-array n :element-type 'double-float)) (p2 (make-array n :element-type 'double-float))
             (tt (make-array n :element-type 'double-float)) (tail (make-array n :element-type 'double-float))
             (total (%d (reduce #'+ counts))) (acc 0d0))
        (dotimes (i n) (setf (aref p1 i) acc (aref p2 i) (- total acc) (aref tt i) (%d i) (aref tail i) (%d (- n i)))
          (incf acc (aref counts i)))
        (let* ((s (doquery :nuts 'sms-marginal (list p1 p2 tt tail alpha) :samples 4000 :burn-in 1000
                                               :gradient :vector-reverse-mode))
               (ptau (let ((acc (make-list n :initial-element 0d0)))
                       (dolist (r s)
                         (let ((p (%softmax-list (loop :for i :below n
                                                       :collect (- (+ (* (aref p1 i) (log (first r))) (* (aref p2 i) (log (second r))))
                                                                  (+ (* (aref tt i) (first r)) (* (aref tail i) (second r))))))))
                           (setf acc (mapcar #'+ acc p))))
                       (mapcar (lambda (v) (/ v (length s))) acc))))
          (show "NUTS with tau summed out" s)
          (format t "    P(tau | data) from the draws: E[tau] ~,2f, max ~,3f at ~d~%"
                  (loop :for p :in ptau :for i :from 0 :sum (* p i)) (reduce #'max ptau) (position (reduce #'max ptau) ptau))
          s)))))

;;; ------------------------------------------------------------------
;;; Chapter 2.2: A/B testing.  The book simulates the sites' conversions; so does this, from
;;; the book's true values p_A = 0.05 (1500 visitors) and p_B = 0.04 (750 visitors).

(defquery ab-model (xa na xb nb)
  "p_A, p_B ~ uniform(0, 1); the number converting ~ binomial.  Returns (p_A p_B delta)."
  (let* ((pa (sample (uniform-continuous 0d0 1d0))) (pb (sample (uniform-continuous 0d0 1d0))))
    (observe (binomial na pa) xa)
    (observe (binomial nb pb) xb)
    (list pa pb ($- pa pb))))

(defun %binomial-draw (n p) (loop :repeat n :count (< (random 1d0) p)))

(defun ch02-ab-test (&key (seed 2))
  "Chapter 2.2: which site converts better?  Checked against the exact beta posteriors, which
are independent, so P(delta > 0) is computed from direct draws of them."
  (%seed seed)
  (%banner "Chapter 2: A/B testing")
  (let* ((na 1500) (nb 750) (xa (%binomial-draw na 0.05d0)) (xb (%binomial-draw nb 0.04d0))
         (s (doquery :nuts 'ab-model (list xa na xb nb) :samples 20000 :burn-in 1000))
         (da (beta (+ 1 xa) (+ 1 (- na xa)))) (db (beta (+ 1 xb) (+ 1 (- nb xb))))
         (exact-delta (loop :repeat 100000 :collect (- (draw da) (draw db)))))
    (format t "  site A: ~d of ~d converted (~,4f);  site B: ~d of ~d (~,4f)~%" xa na (/ xa (float na)) xb nb (/ xb (float nb)))
    (report "posterior (NUTS)" s '("p_A" "p_B" "delta = p_A - p_B") :digits 4)
    (let ((d (%column-of s 2)))
      (format t "~%  P(delta > 0): ~,3f from NUTS, ~,3f from the exact beta posteriors~%" (%frac #'plusp d) (%frac #'plusp exact-delta))
      (format t "  delta mean: ~,4f NUTS, ~,4f exact~%" (%mean d) (%mean exact-delta)))
    s))

;;; Chapter 2.2.? : the privacy algorithm.  Each of 100 students flips a coin; on heads
;;; they answer honestly, on tails they flip again and answer yes on heads.  So
;;; P(yes) = 0.5 p + 0.25 for a cheating frequency p.  35 said yes.

(defquery privacy-model (yes n)
  "p ~ uniform(0, 1); yes ~ binomial(n, 0.5 p + 0.25).  Summing out each student's two coin
flips gives this binomial exactly (the book's model has the flips as 200 latent variables)."
  (let ((p (sample (uniform-continuous 0d0 1d0))))
    (observe (binomial n ($+ ($* 0.5d0 p) 0.25d0)) yes)
    p))

(defun ch02-privacy (&key (seed 3) (yes 35) (n 100))
  "Chapter 2.2: the frequency of cheating from 35 'yes' answers out of 100, against the grid."
  (%seed seed)
  (%banner "Chapter 2: the privacy algorithm")
  (let* ((s (doquery :nuts 'privacy-model (list yes n) :samples 8000 :burn-in 1000))
         (m 2000) (grid (loop :for i :from 0 :below m :collect (/ (+ i 0.5d0) m)))
         (w (mapcar (lambda (p) (exp (log-pdf (binomial n (+ (* 0.5d0 p) 0.25d0)) yes))) grid))
         (tot (reduce #'+ w))
         (gm (/ (reduce #'+ (mapcar #'* grid w)) tot))
         (gsd (sqrt (- (/ (reduce #'+ (mapcar (lambda (p x) (* p p x)) grid w)) tot) (* gm gm)))))
    (format t "  ~d yes answers out of ~d (a cheater-free class would give about 25)~%" yes n)
    (format t "  p(cheating): NUTS mean ~,4f sd ~,4f ~a~%" (%mean s) (%sd s) (%hdi-string s))
    (format t "               grid mean ~,4f sd ~,4f~%" gm gsd)
    (format t "  P(p < 0.1) = ~,3f, P(p > 0.3) = ~,3f~%" (%frac (lambda (p) (< p 0.1d0)) s) (%frac (lambda (p) (> p 0.3d0)) s))
    s))

;;; Chapter 2.2.?: the Challenger space shuttle disaster (challenger_data.csv).  O-ring damage
;;; against temperature, logistic with p = 1 / (1 + exp(beta t + alpha)).

(defun %challenger-data ()
  "(values temperatures damage) of the 23 launches whose damage is recorded."
  (with-open-file (in (data-file "challenger_data.csv"))
    (read-line in)
    (let ((temps '()) (dmg '()))
      (loop :for line := (read-line in nil) :while line
            :do (let* ((f (%split-csv-line line)) (tp (%parse-number (second f))) (d (%parse-number (third f))))
                 (when (and tp d) (push tp temps) (push d dmg))))
      (values (nreverse temps) (nreverse dmg)))))

(defquery challenger-model (temps damage)
  "alpha, beta ~ normal(0, 1/sqrt(0.001)) (the book's tau = 0.001); damage ~ flip(1 / (1 +
exp(beta t + alpha))).  Returns (alpha beta)."
  (let* ((sd (/ 1d0 (sqrt 0.001d0)))
         (alpha (sample (normal 0d0 sd))) (beta (sample (normal 0d0 sd))))
    (observe (flip ($sigmoid ($- ($+ alpha ($* beta temps))))) damage)
    (list alpha beta)))

(defun %gauss-solve (a b)
  "Solve A x = B (A a list of row vectors) by elimination with partial pivoting."
  (let* ((n (length b)) (m (make-array (list n (1+ n)) :element-type 'double-float)))
    (dotimes (i n)
      (dotimes (j n) (setf (aref m i j) (float (elt (elt a i) j) 1d0)))
      (setf (aref m i n) (float (elt b i) 1d0)))
    (dotimes (c n)
      (let ((p c))
        (loop :for r :from (1+ c) :below n :when (> (abs (aref m r c)) (abs (aref m p c))) :do (setf p r))
        (dotimes (j (1+ n)) (rotatef (aref m c j) (aref m p j)))
        (loop :for r :from (1+ c) :below n
              :do (let ((f (/ (aref m r c) (aref m c c))))
                   (loop :for j :from c :to n :do (decf (aref m r j) (* f (aref m c j))))))))
    (let ((x (make-array n :element-type 'double-float)))
      (loop :for i :from (1- n) :downto 0
            :do (setf (aref x i) (/ (- (aref m i n) (loop :for j :from (1+ i) :below n :sum (* (aref m i j) (aref x j)))) (aref m i i))))
      (coerce x 'list))))

(defun %logistic-ml (columns y)
  "Maximum-likelihood coefficients (intercept first) by Newton's method."
  (let* ((k (1+ (length columns))) (b (make-list k :initial-element 0d0))
         (rows (apply #'mapcar (lambda (&rest xs) (cons 1d0 xs)) columns)))
    (dotimes (it 30 b)
      (let ((grad (make-list k :initial-element 0d0)) (hess (loop :repeat k :collect (make-list k :initial-element 0d0))))
        (loop :for r :in rows :for yi :in y
              :do (let* ((p (/ 1d0 (+ 1d0 (exp (- (loop :for bj :in b :for x :in r :sum (* bj x)))))))
                        (w (* p (- 1d0 p))))
                   (loop :for x :in r :for g :on grad :do (incf (car g) (* x (- yi p))))
                   (loop :for hrow :in hess :for xi :in r :do (loop :for h :on hrow :for xj :in r :do (incf (car h) (* w xi xj))))))
        (setf b (mapcar #'+ b (%gauss-solve hess grad)))))))

(defun ch02-challenger (&key (seed 4))
  "Chapter 2.2: the probability of O-ring damage as a function of temperature.  The launch
temperature was 31 F; the data contain nothing below 53 F.  Checked against maximum likelihood."
  (%seed seed)
  (%banner "Chapter 2: the Challenger disaster (challenger_data.csv)")
  (multiple-value-bind (temps damage) (%challenger-data)
    (let* ((s (doquery :nuts 'challenger-model (list (%vec temps) (%vec damage)) :samples 6000 :burn-in 2000
                                                :gradient :vector-reverse-mode))
           (ml (%logistic-ml (list temps) damage))
           (p-at (lambda (tp) (mapcar (lambda (r) (/ 1d0 (+ 1d0 (exp (+ (* (second r) tp) (first r)))))) s))))
      (format t "  ~d launches, ~d with damage; temperatures ~d to ~d F~%" (length temps) (round (reduce #'+ damage))
              (round (reduce #'min temps)) (round (reduce #'max temps)))
      (report "posterior (the book's parameterisation)" s '("alpha" "beta") :digits 3)
      (format t "~%  maximum likelihood: alpha ~,3f, beta ~,3f   (the posterior is a little more cautious: it averages over the likelihood's skew)~%"
              (- (first ml)) (- (second ml)))
      (format t "~%  P(damage) at   temperature   posterior mean   95% HDI~%")
      (dolist (tp '(31 50 60 66 75))
        (let ((ps (funcall p-at tp)))
          (format t "                  ~3d F ~15,3f   ~a~%" tp (%mean ps) (%hdi-string ps))))
      (let ((t50 (mapcar (lambda (r) (- (/ (first r) (second r)))) s)))
        (format t "~%  temperature at which damage is a coin flip: mean ~,1f F, 95% HDI ~a~%" (%mean t50) (%hdi-string t50)))
      s)))

;;; ------------------------------------------------------------------
;;; Chapter 3.1: unsupervised clustering with a mixture of two normals (mixture_data.csv).
;;; The book gives each point a latent label; here the labels are summed out.

(defquery normal-mixture (xs)
  "x ~ p normal(mu_1, s_1) + (1 - p) normal(mu_2, s_2); p ~ uniform(0, 1), mu_1 ~ normal(120, 10),
mu_2 ~ normal(190, 10), s_k ~ uniform(0, 100).  Returns (p mu_1 mu_2 s_1 s_2)."
  (let* ((p (sample (uniform-continuous 0d0 1d0)))
         (m1 (sample (normal 120d0 10d0))) (m2 (sample (normal 190d0 10d0)))
         (s1 (sample (uniform-continuous 0d0 100d0))) (s2 (sample (uniform-continuous 0d0 100d0)))
         (c (- (* 0.5d0 (log (* 2d0 pi)))))
         (l1 ($- ($+ c ($log p)) ($+ ($log s1) ($* 0.5d0 ($* ($/ ($- xs m1) s1) ($/ ($- xs m1) s1))))))
         (l2 ($- ($+ c ($log ($- 1d0 p))) ($+ ($log s2) ($* 0.5d0 ($* ($/ ($- xs m2) s2) ($/ ($- xs m2) s2)))))))
    (%potential ($sum ($log ($+ ($exp l1) ($exp l2)))))
    (list p m1 m2 s1 s2)))

(defun %em-two-normals (xs &key (iterations 500))
  "Maximum-likelihood (p mu1 mu2 s1 s2) of a two-component normal mixture by EM."
  (let ((p 0.5d0) (m1 120d0) (m2 190d0) (s1 10d0) (s2 10d0) (n (length xs)))
    (flet ((dens (x m s) (/ (exp (* -0.5d0 (expt (/ (- x m) s) 2))) s)))
      (dotimes (it iterations)
        (let* ((r (mapcar (lambda (x) (let ((a (* p (dens x m1 s1))) (b (* (- 1 p) (dens x m2 s2)))) (/ a (+ a b)))) xs))
               (n1 (reduce #'+ r)) (n2 (- n n1)))
          (setf p (/ n1 n)
                m1 (/ (reduce #'+ (mapcar #'* r xs)) n1)
                m2 (/ (reduce #'+ (mapcar (lambda (ri x) (* (- 1 ri) x)) r xs)) n2)
                s1 (sqrt (/ (reduce #'+ (mapcar (lambda (ri x) (* ri (expt (- x m1) 2))) r xs)) n1))
                s2 (sqrt (/ (reduce #'+ (mapcar (lambda (ri x) (* (- 1 ri) (expt (- x m2) 2))) r xs)) n2)))))
      (list p m1 m2 s1 s2))))

(defun ch03-mixture (&key (seed 5))
  "Chapter 3.1.1: 300 points from two clusters.  The posterior means are compared with the
maximum-likelihood (EM) fit and the cluster membership of a few values is shown."
  (%seed seed)
  (%banner "Chapter 3: a two-component mixture (mixture_data.csv)")
  (let* ((xs (%read-numbers "mixture_data.csv"))
         (s (doquery :nuts 'normal-mixture (list (%vec xs)) :samples 4000 :burn-in 1500 :gradient :vector-reverse-mode))
         (em (%em-two-normals xs)) (post (loop :for i :below 5 :collect (%mean (%column-of s i)))))
    (format t "  ~d points, range ~,0f to ~,0f~%" (length xs) (reduce #'min xs) (reduce #'max xs))
    (report "posterior" s '("p (cluster 1)" "mu_1" "mu_2" "sigma_1" "sigma_2") :digits 2)
    (format t "~%  EM maximum likelihood:  p ~,3f  mu ~,2f ~,2f  sigma ~,2f ~,2f~%" (first em) (second em) (third em) (fourth em) (fifth em))
    (format t "  posterior means:        p ~,3f  mu ~,2f ~,2f  sigma ~,2f ~,2f~%" (first post) (second post) (third post) (fourth post) (fifth post))
    (format t "~%  P(cluster 1 | x) at the posterior means:~%")
    (dolist (x '(120 150 165 170 175 200))
      (flet ((dens (m sg) (/ (exp (* -0.5d0 (expt (/ (- x m) sg) 2))) sg)))
        (let ((a (* (first post) (dens (second post) (fourth post)))) (b (* (- 1 (first post)) (dens (third post) (fifth post)))))
          (format t "    x = ~3d: ~,3f~%" x (/ a (+ a b))))))
    s))

;;; ------------------------------------------------------------------
;;; Chapter 4: the law of large numbers.  Sample means of Poisson(4.5) draws, and why small
;;; samples give extreme averages (the book's reason for the census and ranking examples).

(defun ch04-large-numbers (&key (seed 6) (lambda-true 4.5d0))
  "The average absolute error of a sample mean of N Poisson draws, against the theory
sqrt(lambda / N) sqrt(2 / pi) (the mean absolute value of a normal with that sd)."
  (%seed seed)
  (%banner "Chapter 4: the law of large numbers")
  (format t "  sample mean of N Poisson(~,1f) draws, 400 repeats each~%~%        N   mean |error|   theory    largest error~%" lambda-true)
  (dolist (n '(1 10 100 1000 10000))
    (let* ((pd (poisson lambda-true))
           (reps (if (<= n 1000) 400 100))
           (errs (loop :repeat reps
                       :collect (abs (- (/ (loop :repeat n :sum (draw pd)) (float n 1d0)) lambda-true)))))
      (format t "  ~7d ~12,4f ~9,4f ~12,3f~%" n (%mean errs) (* (sqrt (/ lambda-true n)) (sqrt (/ 2 pi))) (reduce #'max errs))))
  (values))

;;; Chapter 4.3.?: sorting by a lower bound.  Ranking items by their raw fraction of up-votes
;;; favours items with one vote; the book ranks by the 5th percentile of the beta posterior
;;; of the true up-vote fraction.  The vote counts below are made up for the illustration.

(defun ch04-ranking (&key (seed 7))
  "Rank items by raw proportion and by the lower bound of a 95% credible interval; the exact
posterior is beta(1 + ups, 1 + downs), whose quantiles are estimated from 100000 draws."
  (%seed seed)
  (%banner "Chapter 4: ranking by a posterior lower bound (illustrative votes)")
  (let* ((items '(("one vote, up" 1 0) ("12 up, 1 down" 12 1) ("30 up, 10 down" 30 10)
                  ("300 up, 120 down" 300 120) ("2 up, 0 down" 2 0) ("5 up, 5 down" 5 5)
                  ("1000 up, 400 down" 1000 400)))
         (rows (mapcar (lambda (it)
                         (destructuring-bind (name u d) it
                           (let ((draws (loop :repeat 100000 :collect (draw (beta (+ 1 u) (+ 1 d))))))
                             (list name u d (/ u (float (max 1 (+ u d)))) (quantile draws 0.05d0)))))
                       items)))
    (format t "  ~20a raw fraction   5% lower bound   exact posterior mean~%" "item")
    (dolist (r (sort (copy-list rows) #'> :key #'fifth))
      (format t "  ~20a ~12,3f ~15,3f ~16,3f~%" (first r) (fourth r) (fifth r) (/ (+ 1 (second r)) (+ 2d0 (second r) (third r)))))
    (format t "~%  ranked by raw fraction: ~{~a~^ > ~}~%" (mapcar #'first (sort (copy-list rows) #'> :key #'fourth)))
    (format t "  ranked by lower bound:   ~{~a~^ > ~}~%" (mapcar #'first (sort (copy-list rows) #'> :key #'fifth)))
    (values)))

;;; ------------------------------------------------------------------
;;; Chapter 5: loss functions.  The Price Is Right: a contestant sees two prizes and
;;; has a prior for the price of a showcase.

(defquery showcase-price (mu-prior sd-prior)
  "true_price ~ normal(35000, 7500); the first prize is worth normal(3000, 500) and the second
normal(12000, 3000); the contestant's estimate of the price is their sum with noise sd 3000,
added as a potential on true_price exactly as in the book.  Returns true_price."
  (let* ((true (sample (normal mu-prior sd-prior)))
         (p1 (sample (normal 3000d0 500d0))) (p2 (sample (normal 12000d0 3000d0)))
         (r ($/ ($- true ($+ p1 p2)) 3000d0)))
    (%potential ($* -0.5d0 ($* r r)))
    true))

(defun %showdown-loss (guess true risk)
  "The book's showdown loss: bidding above the price costs RISK; bidding within 250 wins the
prize (a gain of twice the price); otherwise the loss is the shortfall."
  (cond ((< true guess) risk)
        ((<= (abs (- true guess)) 250d0) (* -2d0 true))
        (t (abs (- guess true)))))

(defun ch05-price-is-right (&key (seed 8))
  "Chapter 5.2: the posterior of the true price, checked against its exact normal form, and the
Bayes action (the bid minimising posterior expected loss) at several risk levels."
  (%seed seed)
  (%banner "Chapter 5: the Price Is Right, Bayes actions")
  (let* ((s (doquery :nuts 'showcase-price (list 35000d0 7500d0) :samples 8000 :burn-in 1500))
         (est-var (+ (expt 500d0 2) (expt 3000d0 2) (expt 3000d0 2)))
         (prec (+ (/ 1d0 (expt 7500d0 2)) (/ 1d0 est-var)))
         (exact-mean (/ (+ (/ 35000d0 (expt 7500d0 2)) (/ 15000d0 est-var)) prec))
         (exact-sd (sqrt (/ 1d0 prec))))
    (format t "  posterior of the true price: mean ~d, sd ~d   (exact: mean ~d, sd ~d)~%" (round (%mean s)) (round (%sd s)) (round exact-mean) (round exact-sd))
    (format t "  prior mean 35000, estimate from the prizes 15000: the posterior sits between, nearer the estimate~%")
    (format t "~%  risk of overbidding   Bayes action (bid)   expected loss at that bid~%")
    (dolist (risk '(30000d0 54000d0 78000d0 102000d0 126000d0 150000d0))
      (let ((best nil) (best-loss nil))
        (loop :for g :from 5000d0 :to 50000d0 :by 50d0
              :do (let ((l (/ (loop :for tp :in s :sum (%showdown-loss g tp risk)) (length s))))
                   (when (or (null best-loss) (< l best-loss)) (setf best g best-loss l))))
        (format t "  ~16d ~19d ~22d~%" (round risk) (round best) (round best-loss))))
    (format t "~%  (a bid that minimises squared error would be the posterior mean, ~d, whatever the risk)~%" (round (%mean s)))
    s))

;;; Chapter 5.3: financial prediction.  The loss is large when the predicted sign of a return
;;; is wrong, so the best prediction is not the least-squares one.  The book simulates the
;;; data: signal X ~ normal(0, 0.025), return Y = 0.5 X + normal(0, 0.01).

(defquery stock-regression (xs ys)
  "y ~ normal(alpha + beta x, std); std ~ uniform(0, 100); alpha, beta ~ normal(0, 100).
Returns (alpha beta std)."
  (let* ((std (sample (uniform-continuous 0d0 100d0)))
         (beta (sample (normal 0d0 100d0))) (alpha (sample (normal 0d0 100d0))))
    (observe (normal ($+ alpha ($* beta xs)) std) ys)
    (list alpha beta std)))

(defun %stock-loss (true pred &optional (coef 500d0))
  (if (< (* true pred) 0)
      (+ (* coef pred pred) (- (* (signum true) pred)) (abs true))
      (abs (- true pred))))

(defun ch05-stock-loss (&key (seed 9))
  "Chapter 5.3: least-squares prediction against the Bayes action under the sign-sensitive loss."
  (%seed seed)
  (%banner "Chapter 5: stock returns, a loss that punishes wrong signs (simulated data)")
  (let* ((n 100)
         (xs (loop :repeat n :collect (* 0.025d0 (%randn))))
         (ys (mapcar (lambda (x) (+ (* 0.5d0 x) (* 0.01d0 (%randn)))) xs))
         (mx (%mean xs)) (my (%mean ys))
         (ls-slope (/ (loop :for x :in xs :for y :in ys :sum (* (- x mx) (- y my))) (loop :for x :in xs :sum (expt (- x mx) 2))))
         (ls-int (- my (* ls-slope mx)))
         (s (doquery :nuts 'stock-regression (list (%vec xs) (%vec ys)) :samples 4000 :burn-in 1500
                                             :gradient :vector-reverse-mode))
         (noise (mapcar (lambda (r) (* (third r) (%randn))) s)))
    (report "posterior (true values: alpha 0, beta 0.5, std 0.01)" s '("alpha" "beta" "std") :digits 4)
    (format t "~%  least squares: intercept ~,5f, slope ~,4f~%" ls-int ls-slope)
    (format t "~%  signal     least-squares prediction   Bayes action (coef 500)   P(return > 0 | signal)~%")
    (dolist (sig '(-0.05d0 -0.025d0 -0.01d0 -0.002d0 0d0 0.002d0 0.01d0 0.025d0 0.05d0))
      (let* ((outcomes (mapcar (lambda (r e) (+ (first r) (* (second r) sig) e)) s noise))
             (best nil) (best-loss nil))
        (loop :for pred :from -0.08d0 :to 0.08d0 :by 0.0005d0
              :do (let ((l (/ (loop :for o :in outcomes :sum (%stock-loss o pred)) (length outcomes))))
                   (when (or (null best-loss) (< l best-loss)) (setf best pred best-loss l))))
        (format t "  ~7,3f ~21,4f ~25,4f ~22,3f~%" sig (+ ls-int (* ls-slope sig)) best (%frac #'plusp outcomes))))
    s))

;;; ------------------------------------------------------------------
;;; Chapter 6.1: multi-armed bandits.  A Bayesian bandit (Thompson sampling) keeps a beta
;;; posterior for each arm's success probability, draws one value from each posterior, and
;;; pulls the arm with the largest draw.

(defun %bandit-run (strategy probs rounds)
  "Play ROUNDS pulls with STRATEGY (:random :greedy :epsilon :thompson) on arms with success
probabilities PROBS.  Returns (values regret pulls-of-the-best-arm wins-per-arm pulls-per-arm)."
  (let* ((k (length probs)) (wins (make-array k :initial-element 0)) (tries (make-array k :initial-element 0))
         (best (reduce #'max probs)) (regret 0d0) (best-pulls 0))
    (dotimes (r rounds)
      (let ((arm (ecase strategy
                   (:random (random k))
                   (:greedy (let ((u (position 0 tries)))
                              (or u (position (reduce #'max (loop :for i :below k :collect (/ (aref wins i) (float (aref tries i)))))
                                              (loop :for i :below k :collect (/ (aref wins i) (float (aref tries i)))))))) 
                   (:epsilon (let ((u (position 0 tries)))
                               (cond (u u)
                                     ((< (random 1d0) 0.1d0) (random k))
                                     (t (let ((rates (loop :for i :below k :collect (/ (aref wins i) (float (aref tries i))))))
                                          (position (reduce #'max rates) rates))))))
                   (:thompson (let ((draws (loop :for i :below k :collect (draw (beta (+ 1 (aref wins i)) (+ 1 (- (aref tries i) (aref wins i))))))))
                                (position (reduce #'max draws) draws))))))
        (incf (aref tries arm))
        (when (< (random 1d0) (nth arm probs)) (incf (aref wins arm)))
        (incf regret (- best (nth arm probs)))
        (when (= (nth arm probs) best) (incf best-pulls))))
    (values regret best-pulls wins tries)))

(defun ch06-bandits (&key (seed 10) (probs '(0.85d0 0.60d0 0.75d0)) (rounds 1000) (replications 100))
  "Chapter 6.1: three arms (the book's 0.85, 0.60, 0.75), 1000 pulls.  Total regret, over
repeated plays, for four strategies; and the posterior left by one Thompson-sampling run."
  (%seed seed)
  (%banner "Chapter 6: Bayesian bandits (simulated, as in the book)")
  (format t "  arm success probabilities ~{~,2f~^, ~}; ~d pulls, ~d plays of each strategy~%~%" probs rounds replications)
  (format t "  strategy            mean regret   sd    pulls of the best arm~%")
  (dolist (st '(:random :greedy :epsilon :thompson))
    (let ((regrets '()) (bests '()))
      (dotimes (i replications)
        (multiple-value-bind (r b) (%bandit-run st probs rounds) (push r regrets) (push b bests)))
      (format t "  ~12a ~14,1f ~7,1f ~12d of ~d~%" (string-downcase (symbol-name st)) (%mean regrets) (%sd regrets) (round (%mean bests)) rounds)))
  (multiple-value-bind (regret best wins tries) (%bandit-run :thompson probs rounds)
    (declare (ignore best))
    (format t "~%  one Thompson-sampling run (regret ~,1f):~%  arm  true p   pulls   wins   posterior mean   95% interval~%" regret)
    (dotimes (i (length probs))
      (let* ((a (+ 1 (aref wins i))) (b (+ 1 (- (aref tries i) (aref wins i))))
             (draws (loop :repeat 20000 :collect (draw (beta a b)))))
        (format t "  ~3d ~7,2f ~7d ~6d ~14,3f   [~,3f, ~,3f]~%" i (nth i probs) (aref tries i) (aref wins i)
                (/ a (+ a b 0d0)) (quantile draws 0.025d0) (quantile draws 0.975d0))))
    (values)))

;;; ------------------------------------------------------------------
;;; Everything

(defun run-all ()
  "Run every example in the book's order, printing each one's summary and the time it took."
  (let ((t0 (get-internal-real-time)))
    (dolist (f '(ch01-sms-changepoint ch02-ab-test ch02-privacy ch02-challenger ch03-mixture
                 ch04-large-numbers ch04-ranking ch05-price-is-right ch05-stock-loss ch06-bandits))
      (let ((start (get-internal-real-time)))
        (funcall f)
        (format t "~%  [~(~a~) took ~,1f s]~%" f (/ (- (get-internal-real-time) start) (float internal-time-units-per-second 1d0)))))
    (format t "~%All done in ~,1f s.~%" (/ (- (get-internal-real-time) t0) (float internal-time-units-per-second 1d0)))
    (values)))
