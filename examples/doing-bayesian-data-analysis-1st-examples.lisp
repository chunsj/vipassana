;;;; doing-bayesian-data-analysis-1st-examples.lisp
;;;; Examples in the order of "Doing Bayesian Data Analysis: A Tutorial with R and BUGS"
;;;; (Kruschke, 1st edition, 2011), written with #:vipassana.  The book's BUGS programs and
;;;; R scripts are replaced by Vipassana queries and hand-written Lisp, so a reader can follow
;;;; a chapter of the book and see how each of its analyses is done here.
;;;;
;;;;   (load "vipassana.lisp")                         ; or (asdf:load-system :vipassana)
;;;;   (load "examples/doing-bayesian-data-analysis-1st-examples.lisp")
;;;;   (vipassana-dbda1:run-all)                       ; everything, about six minutes
;;;;   (vipassana-dbda1:ch08-two-proportions)          ; or one example at a time
;;;;
;;;; Every example is a function that prints a summary and some CHECKs against an exact or
;;;; independent result (a conjugate posterior, a grid, least squares, maximum likelihood) and
;;;; returns its samples or a plist.  RUN-ALL counts the failed checks.
;;;;
;;;; HOW THIS FILE RELATES TO THE BOOK
;;;;   - The chapter numbers follow the 1st edition's table of contents, which I read before writing
;;;;     this: 5 exact analysis, 6 grid approximation, 7 Metropolis, 8 two proportions and Gibbs
;;;;     sampling, 9 hierarchical priors, 10 model comparison with pseudopriors, 11 NHST, 12 point
;;;;     ("null") hypotheses, 13 power and sample size, 15 a single group of metric data, 16 simple
;;;;     regression, 17 multiple regression, 18 one-way ANOVA, 19 multifactor ANOVA, 20 logistic
;;;;     regression, 21 ordinal probit, 22 contingency tables, 23 tools.  Chapters 1-4 and 14 have no
;;;;     analyses.  The 1st edition has no softmax chapter (that is in the 2nd edition; see
;;;;     doing-bayesian-data-analysis-examples.lisp, which follows the 2nd edition).
;;;;   - I could not open the book itself, only its table of contents.  The models follow the
;;;;     descriptions there (the same likelihoods, the same kinds of hierarchical priors, the same
;;;;     standardisation of the data) but they are not translations of the book's programs, and the
;;;;     numbers will not match the book's digit for digit.  Where the section is a method rather
;;;;     than a data set (the Metropolis walk, Gibbs sampling, pseudopriors, stopping rules, power)
;;;;     the example shows the method on a problem of the book's kind.
;;;;   - The data files are the ones in dbda-data/ next to this file (the 2nd edition's web site);
;;;;     the 1st edition's own files of the same names may differ.  Examples with synthetic data say
;;;;     so, in their first line of output.
;;;;
;;;; BUGS to Vipassana
;;;;     model { ... }                   (defquery name (data) ...)
;;;;     theta ~ dbeta(a, b)             (let ((theta (sample (beta a b)))) ...)
;;;;     y[i] ~ dbern(theta)             (observe (flip theta) y)            one flip
;;;;     tau ~ dgamma(...), sigma = 1/sqrt(tau)   BUGS counts precisions; Vipassana uses scales (sd)
;;;;     BRugs / JAGS sampling           (doquery :nuts 'query args :samples n :burn-in m)
;;;;     several chains, Gelman-Rubin    (doquery-chains :nuts 'query args :chains 4 ...), summarize-chains
;;;;     HDIofMCMC(sample)               (hpd-interval list-of-numbers 0.95d0)
;;;;     effective size, autocorrelation (effective-sample-size list)
;;;;     pseudopriors (Chapter 10)       a hand-written Gibbs sampler, CH10-PSEUDOPRIORS

(defpackage #:vipassana-dbda1
  (:use #:common-lisp
        #:vipassana)
  (:export #:run-all
           #:*data-directory*
           #:read-csv
           #:ch05-exact-beta-binomial
           #:ch06-grid-approximation
           #:ch07-metropolis
           #:ch08-two-proportions
           #:ch09-single-coin
           #:ch09-two-coins
           #:ch09-therapeutic-touch
           #:ch09-multiple-mints
           #:ch10-pseudopriors
           #:ch11-stopping-rules
           #:ch12-rope
           #:ch12-two-priors
           #:ch13-sample-size
           #:ch15-single-group
           #:ch15-repeated-measures
           #:ch16-simple-regression
           #:ch16-repeated-measures
           #:ch17-multiple-regression
           #:ch18-oneway-anova
           #:ch18-two-groups
           #:ch19-heterogeneous-variance
           #:ch19-twoway-anova
           #:ch20-logistic-regression
           #:ch21-ordinal-probit
           #:ch22-contingency-table
           #:ch23-tools))

(in-package #:vipassana-dbda1)

(defvar *failed* 0 "The number of failed checks since the last RUN-ALL started.")

(defun %check (name ok &optional detail)
  (unless ok (incf *failed*))
  (format t "  ~:[CHECK FAILED~;ok~]: ~a~@[  (~a)~]~%" ok name detail)
  ok)

(defun %near (a b tol) (<= (abs (- a b)) tol))

;;; ------------------------------------------------------------------
;;; Reading the data

;;; The data directory is found when it is first needed: next to this file when the
;;; file is loaded or compiled as a file, otherwise (for instance when a form is
;;; evaluated from an editor buffer) relative to the current directory.  Set
;;; *DATA-DIRECTORY* to override.

(defparameter *source-file* #.(or *compile-file-truename* *load-truename*)
  "The file this code came from, NIL when it was evaluated without one.")

(defvar *data-directory* nil
  "Where the book's csv files are (dbda-data/).  NIL means: look for it.")

(defun %locate-data-directory ()
  (let* ((here (and *source-file*
                    (make-pathname :name nil :type nil :version nil :defaults *source-file*)))
         (cwd *default-pathname-defaults*))
    (or (loop :for base :in (remove nil (list here cwd (merge-pathnames "examples/" cwd)))
              :for dir := (merge-pathnames "dbda-data/" base)
              :when (probe-file (merge-pathnames "z15N50.csv" dir))
                :return dir)
        (error "Cannot find the directory dbda-data/ (the book's csv files). ~
                Set vipassana-dbda::*DATA-DIRECTORY* to it, for example ~
                (setf vipassana-dbda::*data-directory* #p\"/path/to/dbda-data/\")."))))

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
;;; Helpers for the regression and ANOVA chapters

(defun %cols (file &rest names)
  "(values column-lists...) of the named columns of csv FILE."
  (multiple-value-bind (header rows) (read-csv file)
    (values-list (mapcar (lambda (n) (column n header rows)) names))))

(defun %index-vec (codes) (coerce codes '(simple-array fixnum (*))))

(defun %zscore-vec (xs)
  "(values z-vector mean sd) of the list XS, z a double-float vector."
  (multiple-value-bind (z m s) (%standardize xs) (values (%vec z) m s)))

(defun %column-matrix (&rest cols)
  "The n x k double-float matrix whose columns are the lists COLS."
  (let* ((n (length (first cols))) (k (length cols))
         (m (make-array (list n k) :element-type 'double-float)))
    (loop :for c :in cols :for j :from 0
          :do (loop :for x :in c :for i :from 0 :do (setf (aref m i j) (float x 1d0))))
    m))

(defun %gauss-solve (a b)
  "Solve A x = B (A a list of row vectors) by elimination with partial pivoting."
  (let* ((n (length b))
         (m (make-array (list n (1+ n)) :element-type 'double-float)))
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
            :do (setf (aref x i) (/ (- (aref m i n) (loop :for j :from (1+ i) :below n :sum (* (aref m i j) (aref x j))))
                                   (aref m i i))))
      (coerce x 'list))))

(defun %ols (columns y)
  "Least-squares coefficients (intercept first) of the list Y on the COLUMNS (lists)."
  (let* ((cols (cons (make-list (length y) :initial-element 1d0) columns))
         (k (length cols))
         (xtx (loop :for a :in cols :collect (loop :for b :in cols :collect (loop :for u :in a :for v :in b :sum (* u v)))))
         (xty (loop :for a :in cols :collect (loop :for u :in a :for v :in y :sum (* u v)))))
    (assert (= k (length xty)))
    (%gauss-solve xtx xty)))

(defun %gamma-mode-sd (mode sd)
  "(values shape rate) of the gamma distribution with the given mode and standard deviation."
  (let* ((rate (/ (+ mode (sqrt (+ (* mode mode) (* 4 sd sd)))) (* 2 sd sd))))
    (values (+ 1 (* mode rate)) rate)))

(defclass log-density (distribution)
  ((lp :initarg :lp :reader log-density-lp))
  (:documentation "A 'distribution' whose log density is a given node: a way to add
a likelihood that no built-in distribution expresses.  It cannot be sampled."))
(defmethod draw ((d log-density)) (error "A LOG-DENSITY cannot be sampled."))
(defmethod log-pdf ((d log-density) x) (declare (ignore x)) (log-density-lp d))
(defun %potential (lp) (observe (make-instance 'log-density :lp lp) 0))

(defun %d (x) (float x 1d0))
(defun %hdi-string (xs)
  (multiple-value-bind (lo hi) (hpd-interval xs 0.95d0) (format nil "[~,3f, ~,3f]" lo hi)))
(defun %frac (pred xs) (/ (count-if pred xs) (float (length xs) 1d0)))
;;; ------------------------------------------------------------------
;;; Chapter 9: hierarchical models for proportions

(defquery hier-binomial (zs ns omega-a omega-b kappa-shape kappa-rate)
  "Subjects with counts ZS of successes in NS trials, each with its own theta drawn
from a beta distribution with mode omega and concentration kappa:
theta_s ~ beta(omega (kappa - 2) + 1, (1 - omega) (kappa - 2) + 1), omega ~ beta,
kappa - 2 ~ gamma.  Returns (omega kappa theta_1 ... theta_S)."
  (let* ((omega (sample (beta omega-a omega-b)))
         (km2   (sample (gamma kappa-shape kappa-rate)))
         (a ($+ ($* omega km2) 1d0))
         (b ($+ ($* ($- 1d0 omega) km2) 1d0))
         (thetas (loop :for z :in zs :for n :in ns
                       :collect (let ((th (sample (beta a b))))
                                 (observe (binomial n th) z)
                                 th))))
    (list* omega ($+ km2 2d0) thetas)))

(defun %subject-counts (file subject-col y-col)
  "(values subject-names successes trials) from a long-format csv of 0/1 outcomes."
  (multiple-value-bind (header rows) (read-csv file)
    (let ((subjects (column subject-col header rows)) (ys (column y-col header rows)))
      (multiple-value-bind (ids names) (codes subjects)
        (let ((z (make-array (length names) :initial-element 0))
              (n (make-array (length names) :initial-element 0)))
          (loop :for id :in ids :for y :in ys :do (incf (aref n id)) (incf (aref z id) (round y)))
          (values names (coerce z 'list) (coerce n 'list)))))))


;;; ------------------------------------------------------------------
;;; Numerical helpers for the coin chapters

(defun %flips (&optional (file "z15N50.csv"))
  "The 0/1 flips in FILE (column y) as a list of integers."
  (multiple-value-bind (header rows) (read-csv file)
    (mapcar #'round (column "y" header rows))))

(defun %beta-grid (a b &optional (n 4000))
  "(values grid probs): the Beta(A, B) density on N midpoints of (0, 1), normalised to sum to one."
  (let ((grid (make-array n :element-type 'double-float))
        (pr (make-array n :element-type 'double-float))
        (m most-negative-double-float) (tot 0d0))
    (dotimes (i n)
      (let ((th (/ (+ i 0.5d0) n)))
        (setf (aref grid i) th
              (aref pr i) (+ (* (- a 1d0) (log th)) (* (- b 1d0) (log (- 1d0 th)))))
        (setf m (max m (aref pr i)))))
    (dotimes (i n) (setf (aref pr i) (exp (- (aref pr i) m))) (incf tot (aref pr i)))
    (dotimes (i n) (setf (aref pr i) (/ (aref pr i) tot)))
    (values grid pr)))

(defun %hdi-from-grid (grid probs &optional (mass 0.95d0))
  "The shortest interval of the grid that holds MASS of the probabilities PROBS (both vectors).
For a unimodal distribution this is the highest density interval.  (values lo hi)."
  (let* ((n (length grid)) (cum (make-array (1+ n) :element-type 'double-float :initial-element 0d0))
         (best nil) (bi 0) (bj 0) (j 0))
    (dotimes (i n) (setf (aref cum (1+ i)) (+ (aref cum i) (aref probs i))))
    (dotimes (i n)
      (setf j (max j i))
      (loop :while (and (< j n) (< (- (aref cum (1+ j)) (aref cum i)) mass)) :do (incf j))
      (when (>= j n) (return))
      (let ((w (- (aref grid j) (aref grid i))))
        (when (or (null best) (< w best)) (setf best w bi i bj j))))
    (values (aref grid bi) (aref grid bj))))

(defun %beta-hdi (a b &optional (mass 0.95d0))
  "The HDI of Beta(A, B) by grid."
  (multiple-value-bind (g p) (%beta-grid a b) (%hdi-from-grid g p mass)))

(defun %beta-mean (a b) (/ a (+ a b)))
(defun %beta-sd (a b) (sqrt (/ (* a b) (* (expt (+ a b) 2) (+ a b 1d0)))))

(defun %log-evidence (a b z n)
  "log p(D | Beta(A, B) prior) for the particular sequence of N flips with Z heads."
  (- (log-beta (+ a z) (+ b (- n z))) (log-beta a b)))

(defun %beta-pdf (th a b) (exp (- (+ (* (- a 1d0) (log th)) (* (- b 1d0) (log (- 1d0 th)))) (log-beta a b))))

(defun %binomial-draw (n p) (loop :repeat n :count (< (random 1d0) p)))

(defquery coin-model (flips a b)
  "Bernoulli likelihood, beta(A, B) prior; FLIPS is a list of 0 and 1.  Returns theta."
  (let ((theta (sample (beta a b))))
    (dolist (y flips) (observe (flip theta) (= y 1)))
    theta))

;;; ------------------------------------------------------------------
;;; Chapter 5: inferring a binomial proportion by exact mathematical analysis.
;;; Bernoulli likelihood, beta prior, beta posterior: Beta(a + z, b + N - z).

(defun ch05-exact-beta-binomial (&key (seed 1))
  "A coin (z15N50.csv: 15 heads in 50 flips) with several beta priors: the posterior mean as a
compromise between the prior mean and the data (5.2), predicting new data (5.3.2), and comparing
two priors by the probability of the data (5.3.3)."
  (%seed seed)
  (%banner "Chapter 5: a coin, exactly (z15N50.csv: 15 heads in 50 flips)")
  (let* ((flips (%flips)) (n (length flips)) (z (reduce #'+ flips))
         ;; a prior is its mean and its 'prior sample size' n0: Beta(m n0, (1 - m) n0)
         (priors '(("uniform" 0.5d0 2d0) ("fair coin, confident" 0.5d0 40d0)
                   ("heads-leaning" 0.75d0 8d0) ("tails-leaning" 0.2d0 10d0)))
         (all-ok t))
    (format t "  prior (mean, n0)           a      b   posterior mean   sd     95% HDI          weight of prior~%")
    (dolist (p priors)
      (destructuring-bind (name m n0) p
        (let* ((a (* m n0)) (b (* (- 1d0 m) n0)) (pa (+ a z)) (pb (+ b (- n z)))
               (pm (%beta-mean pa pb)) (w (/ n0 (+ n0 n))))
          (multiple-value-bind (lo hi) (%beta-hdi pa pb)
            (format t "  ~22a ~6,2f ~6,2f ~12,4f ~9,4f   [~,3f, ~,3f] ~11,3f~%" name a b pm (%beta-sd pa pb) lo hi w))
          ;; the posterior mean is w * prior mean + (1 - w) * z / N
          (unless (%near pm (+ (* w m) (* (- 1d0 w) (/ z (float n 1d0)))) 1d-12) (setf all-ok nil)))))
    (%check "posterior mean = w (prior mean) + (1 - w) (proportion of heads), w = n0 / (n0 + N)" all-ok)
    ;; predicting data: the next 10 flips, from the uniform-prior posterior Beta(16, 36)
    (let* ((pa (+ 1d0 z)) (pb (+ 1d0 (- n z)))
           (pmf (loop :for k :to 10 :collect (exp (+ (log-choose 10 k) (- (log-beta (+ pa k) (+ pb (- 10 k))) (log-beta pa pb))))))
           (sim (let ((counts (make-array 11 :initial-element 0)))
                  (dotimes (i 20000)
                    (incf (aref counts (%binomial-draw 10 (draw (beta pa pb))))))
                  (map 'list (lambda (c) (/ c 20000d0)) counts))))
      (format t "~%  predicted number of heads in the next 10 flips (uniform prior):~%    k      exact   simulated~%")
      (loop :for k :from 0 :for e :in pmf :for s :in sim :do (format t "   ~3d ~10,4f ~10,4f~%" k e s))
      (%check "the predictive probabilities sum to one" (%near (reduce #'+ pmf) 1d0 1d-9))
      (%check "the predictive mean is 10 times the posterior mean"
              (%near (loop :for k :from 0 :for e :in pmf :sum (* k e)) (* 10 (%beta-mean pa pb)) 1d-9))
      (%check "simulation from the posterior reproduces the exact predictive probabilities"
              (every (lambda (e s) (%near e s 0.015d0)) pmf sim)))
    ;; model comparison: p(D | prior) for the uniform prior and for Beta(20, 20)
    (let* ((e1 (%log-evidence 1d0 1d0 z n)) (e2 (%log-evidence 20d0 20d0 z n))
           (numeric (lambda (a b)
                      (multiple-value-bind (g pr) (%beta-grid a b 20000)
                        (log (loop :for th :across g :for w :across pr
                                   :sum (* w (exp (+ (* z (log th)) (* (- n z) (log (- 1d0 th)))))))))))
           (n1 (funcall numeric 1d0 1d0)) (n2 (funcall numeric 20d0 20d0)))
      (format t "~%  log p(D | Beta(1, 1)) = ~,4f, log p(D | Beta(20, 20)) = ~,4f;  Bayes factor (uniform over Beta(20, 20)) = ~,4f~%"
              e1 e2 (exp (- e1 e2)))
      (%check "the closed form agrees with numerical integration of likelihood x prior"
              (and (%near e1 n1 1d-3) (%near e2 n2 1d-3)))
      (list :posterior-uniform (list (+ 1 z) (+ 1 (- n z))) :log-evidence (list e1 e2)))))

;;; ------------------------------------------------------------------
;;; Chapter 6: grid approximation.  Any prior that can be written as a function of theta, as
;;; a vector of numbers on a grid.  Bayes' rule is then arithmetic on vectors.

(defun %grid-bayes (prior-fn z n &optional (m 2000))
  "Bayes' rule for a coin on a grid of M midpoints.  PRIOR-FN gives an unnormalised prior density.
Returns (values grid prior posterior log-evidence); prior and posterior sum to one."
  (let ((grid (make-array m :element-type 'double-float))
        (prior (make-array m :element-type 'double-float))
        (post (make-array m :element-type 'double-float))
        (tot 0d0) (ev 0d0))
    (dotimes (i m)
      (setf (aref grid i) (/ (+ i 0.5d0) m) (aref prior i) (funcall prior-fn (aref grid i)))
      (incf tot (aref prior i)))
    (dotimes (i m)
      (setf (aref prior i) (/ (aref prior i) tot))
      (let ((th (aref grid i)))
        (setf (aref post i) (* (aref prior i) (exp (+ (* z (log th)) (* (- n z) (log (- 1d0 th)))))))
        (incf ev (aref post i))))
    (dotimes (i m) (setf (aref post i) (/ (aref post i) ev)))
    (values grid prior post (log ev))))

(defun ch06-grid-approximation (&key (seed 2))
  "The coin of Chapter 5 with priors that are not beta distributions: a triangle and a two-peaked
prior.  Estimation, prediction of the next flip, model comparison, and data-order invariance."
  (%seed seed)
  (%banner "Chapter 6: grid approximation (z15N50.csv: 15 heads in 50 flips)")
  (let* ((flips (%flips)) (n (length flips)) (z (reduce #'+ flips))
         (priors (list (list "uniform" (lambda (th) (declare (ignore th)) 1d0))
                       (list "Beta(2, 2)" (lambda (th) (%beta-pdf th 2d0 2d0)))
                       (list "triangle at 0.5" (lambda (th) (min th (- 1d0 th))))
                       (list "two peaks (0.25, 0.75)"
                             (lambda (th) (+ (%beta-pdf th 20d0 60d0) (%beta-pdf th 60d0 20d0))))))
         (evidence '()))
    (format t "  prior                      post. mean   95% HDI          log p(D)   (the mean is also P(next flip = heads))~%")
    (dolist (p priors)
      (multiple-value-bind (grid prior post logev) (%grid-bayes (second p) z n)
        (declare (ignore prior))
        (multiple-value-bind (lo hi) (%hdi-from-grid grid post)
          (let ((mean (loop :for g :across grid :for w :across post :sum (* g w))))
            (format t "  ~24a ~8,4f   [~,3f, ~,3f] ~10,4f~%" (first p) mean lo hi logev)))
        (push (cons (first p) logev) evidence)))
    (setf evidence (nreverse evidence))
    (let ((bf (exp (- (cdr (assoc "triangle at 0.5" evidence :test #'string=))
                      (cdr (assoc "two peaks (0.25, 0.75)" evidence :test #'string=))))))
      (format t "~%  Bayes factor, triangle over two peaks: ~,3f~%" bf))
    ;; the grid agrees with the exact conjugate result for the Beta(2, 2) prior
    (multiple-value-bind (grid prior post logev) (%grid-bayes (second (second priors)) z n)
      (declare (ignore prior))
      (%check "the grid log evidence matches the exact one for the Beta(2, 2) prior"
              (%near logev (%log-evidence 2d0 2d0 z n) 1d-4))
      (%check "the grid posterior mean matches the exact one"
              (%near (loop :for g :across grid :for w :across post :sum (* g w)) (%beta-mean (+ 2d0 z) (+ 2d0 (- n z))) 1d-4)))
    ;; data order invariance: the posterior after the first half is the prior for the second half
    (let* ((h (floor n 2)) (z1 (reduce #'+ (subseq flips 0 h))) (z2 (- z z1))
           (tri (second (third priors))))
      (multiple-value-bind (grid prior post1) (%grid-bayes tri z1 h)
        (declare (ignore prior))
        (let* ((post-all (nth-value 2 (%grid-bayes tri z n)))
               (post2 (nth-value 2 (%grid-bayes (lambda (th) (aref post1 (min (1- (length grid)) (floor (* th (length grid))))))
                                                z2 (- n h)))))
          (%check "updating in two steps gives the same posterior as one step (data order invariance)"
                  (< (reduce #'max (map 'list (lambda (a b) (abs (- a b))) post-all post2)) 1d-9)))))
    evidence))

;;; ------------------------------------------------------------------
;;; Chapter 7: the Metropolis algorithm.

(defun %politician (&optional (steps 200000))
  "Chapter 7.1: the politician who hops between seven islands, island i having population
proportional to i.  He proposes a step left or right by a coin flip and goes only with
probability min(1, population(proposed) / population(current)).  Returns the visit frequencies."
  (let ((pos 4) (visits (make-array 8 :initial-element 0)))
    (dotimes (i steps)
      (let ((prop (if (zerop (random 2)) (1- pos) (1+ pos))))
        (when (and (<= 1 prop 7) (< (random 1d0) (/ prop (float pos 1d0))))
          (setf pos prop))
        (incf (aref visits pos))))
    (loop :for k :from 1 :to 7 :collect (/ (aref visits k) (float steps 1d0)))))

(defun %metropolis-coin (z n a b steps sd &optional (start 0.5d0))
  "Random-walk Metropolis for the posterior of a coin with a Beta(A, B) prior (the book's
BernMetropolisTemplate).  (values chain acceptance-rate)."
  (flet ((lp (th) (and (< 0d0 th 1d0)
                       (+ (* (+ z a -1d0) (log th)) (* (+ (- n z) b -1d0) (log (- 1d0 th)))))))
    (let ((th start) (l (lp start)) (acc 0) (out '()))
      (dotimes (i steps)
        (let* ((prop (+ th (* sd (draw (normal 0d0 1d0))))) (lq (lp prop)))
          (when (and lq (< (log (max (random 1d0) 1d-300)) (- lq l)))
            (setf th prop l lq) (incf acc)))
        (push th out))
      (values (nreverse out) (/ acc (float steps 1d0))))))

(defun %log-mean-exp (xs)
  (let ((m (reduce #'max xs))) (+ m (log (/ (reduce #'+ xs :key (lambda (x) (exp (- x m)))) (length xs))))))

(defun ch07-metropolis (&key (seed 3))
  "The politician, then the coin: the effect of the proposal width on acceptance and effective
sample size, and p(D) estimated from the chain (7.3.3) by fitting a beta density to the sample."
  (%seed seed)
  (%banner "Chapter 7: the Metropolis algorithm")
  (let* ((freq (%politician)) (truth (loop :for k :from 1 :to 7 :collect (/ k 28d0))))
    (format t "  the politician on seven islands (200000 steps): visit frequency against population share~%")
    (loop :for k :from 1 :for f :in freq :for tr :in truth :do (format t "    island ~d  ~,4f  ~,4f~%" k f tr))
    (%check "the visit frequencies are proportional to the populations"
            (every (lambda (f tr) (%near f tr 0.01d0)) freq truth)))
  (let* ((flips (%flips)) (n (length flips)) (z (reduce #'+ flips)) (exact (/ (+ 1d0 z) (+ 2d0 n)))
         (ess '()))
    (format t "~%  coin posterior, exact mean ~,4f; 40000 steps, the first 1000 discarded~%" exact)
    (dolist (sd '(0.01d0 0.2d0 3d0))
      (multiple-value-bind (chain acc) (%metropolis-coin z n 1d0 1d0 40000 sd 0.05d0)
        (let* ((kept (nthcdr 1000 chain)) (e (effective-sample-size kept)))
          (push (cons sd e) ess)
          (format t "    proposal sd ~5,2f: acceptance ~5,3f, mean ~,4f, effective sample size ~7,0f~%" sd acc (%mean kept) e))))
    (%check "a moderate proposal width has a much larger effective sample size than a tiny one"
            (> (cdr (assoc 0.2d0 ess)) (* 5 (cdr (assoc 0.01d0 ess)))))
    ;; 7.3.3: p(D) = 1 / mean( h(theta) / (p(D | theta) p(theta)) ), h a beta density fitted to the sample
    (let* ((chain (nthcdr 1000 (%metropolis-coin z n 1d0 1d0 60000 0.2d0 0.3d0)))
           (m (%mean chain)) (v (expt (%sd chain) 2))
           (k (- (/ (* m (- 1d0 m)) v) 1d0)) (ha (* m k)) (hb (* (- 1d0 m) k))
           (terms (mapcar (lambda (th)
                            (- (+ (* (- ha 1d0) (log th)) (* (- hb 1d0) (log (- 1d0 th))) (- (log-beta ha hb)))
                               (+ (* z (log th)) (* (- n z) (log (- 1d0 th))))))
                          chain))
           (est (- (%log-mean-exp terms))) (ex (%log-evidence 1d0 1d0 z n)))
      (format t "~%  log p(D) from the chain (beta fitted to the sample: a = ~,2f, b = ~,2f): ~,4f; exact ~,4f~%" ha hb est ex)
      (%check "the chain's estimate of p(D) is close to the exact one" (%near est ex 0.05d0))
      (list :ess ess :log-evidence est))))

;;; ------------------------------------------------------------------
;;; Chapter 8: two binomial proportions.  Two coins (z6N8z2N7.csv: 6 heads in 8 flips, and 2
;;; heads in 7), a prior over the pair (theta1, theta2), and the question "how different are
;;; the underlying biases?" (8.6).  The posterior by exact analysis, by a two-dimensional grid,
;;; by Metropolis and by Gibbs sampling.

(defun %draw-on-grid (weights)
  "An index into the vector WEIGHTS drawn with probability proportional to the weights."
  (let* ((tot (reduce #'+ weights)) (u (* (random 1d0) tot)) (acc 0d0) (n (length weights)))
    (dotimes (i n (1- n))
      (incf acc (aref weights i))
      (when (>= acc u) (return i)))))

(defun %coin-lik (th z n) (exp (+ (* z (log th)) (* (- n z) (log (- 1d0 th))))))

(defun %similar-prior (th1 th2 s)
  "A joint prior that says the two coins are probably alike: independent Beta(2, 2) densities
times a Gaussian bump in theta1 - theta2 of width S.  Not a product, so not conjugate."
  (* (%beta-pdf th1 2d0 2d0) (%beta-pdf th2 2d0 2d0) (exp (/ (- (expt (- th1 th2) 2)) (* 2 s s)))))

(defun %grid-2d (prior-fn z1 n1 z2 n2 &optional (m 300))
  "The joint posterior on an M x M grid: (values grid posterior-matrix)."
  (let ((grid (make-array m :element-type 'double-float))
        (post (make-array (list m m) :element-type 'double-float)) (tot 0d0))
    (dotimes (i m) (setf (aref grid i) (/ (+ i 0.5d0) m)))
    (dotimes (i m)
      (dotimes (j m)
        (let ((v (* (funcall prior-fn (aref grid i) (aref grid j))
                    (%coin-lik (aref grid i) z1 n1) (%coin-lik (aref grid j) z2 n2))))
          (setf (aref post i j) v) (incf tot v))))
    (dotimes (i m) (dotimes (j m) (setf (aref post i j) (/ (aref post i j) tot))))
    (values grid post)))

(defun %grid-2d-summary (grid post)
  "(values mean1 mean2 P(theta1 > theta2) mean-difference) of a grid posterior."
  (let ((m (length grid)) (m1 0d0) (m2 0d0) (pg 0d0))
    (dotimes (i m)
      (dotimes (j m)
        (let ((p (aref post i j)))
          (incf m1 (* p (aref grid i))) (incf m2 (* p (aref grid j)))
          (when (> i j) (incf pg p)))))
    (values m1 m2 pg (- m1 m2))))

(defun %gibbs-two-coins (z1 n1 z2 n2 s steps &optional (grid-size 1000))
  "Gibbs sampling of the posterior under %SIMILAR-PRIOR: each coin in turn is drawn from its full
conditional, theta1 | theta2, data, which is evaluated on a grid and sampled by inverse cdf."
  (let ((th1 0.5d0) (th2 0.5d0) (out '())
        (w (make-array grid-size :element-type 'double-float)))
    (flet ((draw-conditional (other z n)
             (dotimes (i grid-size)
               (let ((th (/ (+ i 0.5d0) grid-size)))
                 (setf (aref w i) (* (%coin-lik th z n) (%beta-pdf th 2d0 2d0)
                                     (exp (/ (- (expt (- th other) 2)) (* 2 s s)))))))
             (/ (+ (%draw-on-grid w) (random 1d0)) grid-size)))
      (dotimes (it steps)
        (setf th1 (draw-conditional th2 z1 n1))
        (setf th2 (draw-conditional th1 z2 n2))
        (push (cons th1 th2) out)))
    (nreverse out)))

(defun ch08-two-proportions (&key (seed 4))
  (%seed seed)
  (%banner "Chapter 8: two coins (z6N8z2N7.csv), how different are their biases?")
  (multiple-value-bind (names zs ns) (%subject-counts "z6N8z2N7.csv" "s" "y")
    (destructuring-bind (z1 z2) zs
      (destructuring-bind (n1 n2) ns
        (format t "  ~a: ~d heads in ~d flips;  ~a: ~d heads in ~d flips~%" (first names) z1 n1 (second names) z2 n2)
        ;; 8.2 exact: independent Beta(1, 1) priors give independent beta posteriors
        (let* ((d (loop :repeat 40000 :collect (- (draw (beta (+ 1d0 z1) (+ 1d0 (- n1 z1))))
                                                (draw (beta (+ 1d0 z2) (+ 1d0 (- n2 z2)))))))
               (p-exact (%frac #'plusp d)))
          (format t "~%  independent uniform priors, exact posteriors Beta(~d, ~d) and Beta(~d, ~d):~%"
                  (+ 1 z1) (+ 1 (- n1 z1)) (+ 1 z2) (+ 1 (- n2 z2)))
          (format t "    theta1 - theta2: mean ~,3f, 95% HDI ~a, P(theta1 > theta2) = ~,3f~%" (%mean d) (%hdi-string d) p-exact)
          ;; 8.3 the two-dimensional grid
          (multiple-value-bind (grid post) (%grid-2d (lambda (a b) (declare (ignore a b)) 1d0) z1 n1 z2 n2)
            (multiple-value-bind (m1 m2 pg) (%grid-2d-summary grid post)
              (format t "    grid (300 x 300):  mean ~,3f, ~,3f, P(theta1 > theta2) = ~,4f~%" m1 m2 pg)
              (%check "the grid agrees with the exact posteriors" (%near pg p-exact 0.01d0))))
          ;; 8.4.1 Metropolis on the pair
          (let* ((th1 0.5d0) (th2 0.5d0) (out '()) (acc 0))
            (flet ((lp (a b) (and (< 0d0 a 1d0) (< 0d0 b 1d0)
                                  (+ (* z1 (log a)) (* (- n1 z1) (log (- 1d0 a))) (* z2 (log b)) (* (- n2 z2) (log (- 1d0 b)))))))
              (let ((l (lp th1 th2)))
                (dotimes (i 40000)
                  (let* ((a (+ th1 (* 0.15d0 (draw (normal 0d0 1d0))))) (b (+ th2 (* 0.15d0 (draw (normal 0d0 1d0)))))
                         (lq (lp a b)))
                    (when (and lq (< (log (max (random 1d0) 1d-300)) (- lq l)))
                      (setf th1 a th2 b l lq) (incf acc)))
                  (push (- th1 th2) out))))
            (let ((dm (nthcdr 1000 (nreverse out))))
              (format t "    Metropolis (40000 steps, acceptance ~,2f): mean difference ~,3f, P(theta1 > theta2) = ~,3f, ESS ~,0f~%"
                      (/ acc 40000d0) (%mean dm) (%frac #'plusp dm) (effective-sample-size dm))
              (%check "Metropolis agrees with the exact posteriors" (%near (%frac #'plusp dm) p-exact 0.03d0))))
          ;; 8.4.2 Gibbs sampling, with a prior that ties the coins together
          (let* ((s 0.15d0)
                 (chain (nthcdr 500 (%gibbs-two-coins z1 n1 z2 n2 s 8500)))
                 (diff (mapcar (lambda (c) (- (car c) (cdr c))) chain)))
            (multiple-value-bind (grid post) (%grid-2d (lambda (a b) (%similar-prior a b s)) z1 n1 z2 n2)
              (multiple-value-bind (g1 g2 gp gd) (%grid-2d-summary grid post)
                (format t "~%  a prior that says the coins are probably alike (Beta(2, 2) x Beta(2, 2) x a bump of width ~,2f in the difference):~%" s)
                (format t "    grid:  mean ~,3f, ~,3f, mean difference ~,3f, P(theta1 > theta2) = ~,3f~%" g1 g2 gd gp)
                (format t "    Gibbs (8000 sweeps): mean ~,3f, ~,3f, mean difference ~,3f, P(theta1 > theta2) = ~,3f, ESS of the difference ~,0f~%"
                        (%mean (mapcar #'car chain)) (%mean (mapcar #'cdr chain)) (%mean diff) (%frac #'plusp diff)
                        (effective-sample-size diff))
                (%check "Gibbs sampling agrees with the grid (means and P(theta1 > theta2))"
                        (and (%near (%mean (mapcar #'car chain)) g1 0.015d0) (%near (%mean (mapcar #'cdr chain)) g2 0.015d0)
                             (%near (%frac #'plusp diff) gp 0.03d0)))
                (%check "the prior that ties the coins together shrinks the difference between them"
                        (< (%mean diff) (%mean d)))))
            (list :exact d :gibbs diff)))))))

;;; ------------------------------------------------------------------
;;; Chapter 9: Bernoulli likelihood with a hierarchical prior.  Coins come from a mint, and
;;; the mint has a typical bias omega (the mode) and a concentration kappa: how tightly its coins
;;; cluster around omega.  theta ~ Beta(omega (kappa - 2) + 1, (1 - omega) (kappa - 2) + 1).

(defquery single-mint (z n kappa)
  "9.1: one coin from one mint whose concentration KAPPA is known; omega ~ Beta(2, 2).
Returns (omega theta)."
  (let* ((omega (sample (beta 2d0 2d0)))
         (theta (sample (beta ($+ ($* omega (- kappa 2d0)) 1d0) ($+ ($* ($- 1d0 omega) (- kappa 2d0)) 1d0)))))
    (observe (binomial n theta) z)
    (list omega theta)))

(defun ch09-single-coin (&key (seed 5))
  "One coin from one mint, kappa = 20: the posterior of the coin's bias theta and of the mint's
omega, on a two-dimensional grid and by NUTS."
  (%seed seed)
  (%banner "Chapter 9: a single coin from a single mint (15 heads in 50 flips, kappa = 20)")
  (let* ((z 15) (n 50) (kappa 20d0) (m 300)
         (grid (loop :for i :below m :collect (/ (+ i 0.5d0) m)))
         (mt 0d0) (mo 0d0) (tot 0d0))
    ;; joint posterior on the grid: p(theta, omega | D) is proportional to p(D | theta) p(theta | omega) p(omega)
    (dolist (om grid)
      (let ((a (+ (* om (- kappa 2d0)) 1d0)) (b (+ (* (- 1d0 om) (- kappa 2d0)) 1d0)))
        (dolist (th grid)
          (let ((w (* (%coin-lik th z n) (%beta-pdf th a b) (%beta-pdf om 2d0 2d0))))
            (incf tot w) (incf mt (* w th)) (incf mo (* w om))))))
    (setf mt (/ mt tot) mo (/ mo tot))
    (let ((s (doquery :nuts 'single-mint (list z n kappa) :samples 6000 :burn-in 1000)))
      (format t "  posterior means:        theta       omega~%")
      (format t "    grid               ~8,4f  ~8,4f~%" mt mo)
      (format t "    NUTS               ~8,4f  ~8,4f~%" (%mean (%column-of s 1)) (%mean (%column-of s 0)))
      (format t "  the data proportion is 0.3; the prior mean of omega is 0.5; the mint's omega is pulled towards the coin~%")
      (%check "the grid and NUTS agree" (and (%near mt (%mean (%column-of s 1)) 0.01d0) (%near mo (%mean (%column-of s 0)) 0.015d0)))
      (%check "omega ends up between its prior mean and the data proportion" (< 0.3d0 mo 0.5d0))
      s)))

(defun ch09-two-coins (&key (seed 6))
  "9.2: two coins from the same mint (z6N8z2N7.csv), with the mint's omega and kappa estimated too."
  (%seed seed)
  (%banner "Chapter 9: two coins from one mint")
  (multiple-value-bind (names zs ns) (%subject-counts "z6N8z2N7.csv" "s" "y")
    (format t "  ~{~a~^, ~}: ~{~a~^, ~} heads of ~{~a~^, ~}~%" names zs ns)
    (let ((s (doquery :nuts 'hier-binomial (list zs ns 2d0 2d0 0.5d0 0.5d0)
                      :samples 8000 :burn-in 2000)))
      (report "posterior" s (append '("omega" "kappa") (mapcar (lambda (n) (format nil "theta[~a]" n)) names)))
      (let ((raw1 (/ (first zs) (float (first ns) 1d0))) (raw2 (/ (second zs) (float (second ns) 1d0)))
            (t1 (%mean (%column-of s 2))) (t2 (%mean (%column-of s 3))))
        (format t "    shrinkage: raw ~,3f -> ~,3f and ~,3f -> ~,3f~%" raw1 t1 raw2 t2)
        (%check "each coin's estimate is pulled towards the other (shrinkage)" (and (< t1 raw1) (> t2 raw2))))
      s)))

(defun ch09-therapeutic-touch (&key (seed 7))
  "9.2.4: therapeutic touch.  28 practitioners each try 10 times to say which of their hands is
near the experimenter's; chance performance is 0.5."
  (%seed seed)
  (%banner "Chapter 9: therapeutic touch, 28 practitioners (TherapeuticTouchData.csv)")
  (multiple-value-bind (names zs ns) (%subject-counts "TherapeuticTouchData.csv" "s" "y")
    (multiple-value-bind (chains stats)
        (doquery-chains :nuts 'hier-binomial (list zs ns 1d0 1d0 0.05d0 0.05d0)
                        :chains 4 :samples 2000 :burn-in 1000)
      (declare (ignore stats))
      (summarize-chains chains :names (append '("omega" "kappa") (mapcar (lambda (n) (format nil "theta[~a]" n)) names))
                               :triangle nil)
      (let* ((s (apply #'append chains))
             (th (lambda (i) (%column-of s (+ i 2)))))
        (format t "~%  subject   raw    posterior mean   (shrinkage towards omega = ~,3f)~%" (%mean (%column-of s 0)))
        (loop :for name :in names :for z :in zs :for n :in ns :for i :from 0
              :when (member i '(0 1 2 13 26 27))
                :do (format t "  ~7a ~5,2f   ~8,3f~%" name (/ z (float n 1d0)) (%mean (funcall th i))))
        (let ((best (position (reduce #'max zs) zs)) (worst (position (reduce #'min zs) zs)))
          (format t "~%  The best (~a, ~d/10) and the worst (~a, ~d/10) practitioners: P(theta_best > theta_worst) = ~,3f~%"
                  (nth best names) (nth best zs) (nth worst names) (nth worst zs)
                  (%frac #'plusp (mapcar #'- (funcall th best) (funcall th worst))))
          (%check "the best practitioner is shrunk down, the worst is shrunk up"
                  (and (< (%mean (funcall th best)) (/ (nth best zs) 10d0)) (> (%mean (funcall th worst)) (/ (nth worst zs) 10d0)))))
        (format t "  P(omega in [0.45, 0.55]) = ~,3f;  95% HDI of omega: [~,3f, ~,3f]~%"
                (prob-in (%column-of s 0) 0.45d0 0.55d0)
                (hpd-interval (%column-of s 0) 0.95d0) (nth-value 1 (hpd-interval (%column-of s 0) 0.95d0)))
        s))))

(defquery mints-model (pos-index zs ns n-pos)
  "9.3.2 dependent mints: coin i comes from mint c(i); theta_i ~ beta(omega_c (kappa_c - 2) + 1,
(1 - omega_c)(kappa_c - 2) + 1); the mints' omega_c come from one higher-level distribution with
mode omega and concentration kappa.  POS-INDEX holds the 0-based mint of each coin; ZS and NS are
double-float vectors.  kappa - 2 and every kappa_c - 2 have a gamma prior with mean and sd 30.
Returns (omega kappa omega_1 ... omega_C)."
  (let* ((omega (sample (beta 1d0 1d0)))
         (km2   (sample (gamma 1d0 (/ 1d0 30d0))))
         (a0 ($+ ($* omega km2) 1d0)) (b0 ($+ ($* ($- 1d0 omega) km2) 1d0))
         (omegas (sample (iid (beta a0 b0) n-pos)))
         (kc     (sample (iid (gamma 1d0 (/ 1d0 30d0)) n-pos)))
         (om ($gather omegas pos-index)) (k ($gather kc pos-index))
         (theta (sample (beta ($+ ($* om k) 1d0) ($+ ($* ($- 1d0 om) k) 1d0)))))
    (observe (binomial ns theta) zs)
    (cons omega (cons ($+ km2 2d0) (loop :for c :below n-pos :collect ($aref omegas c))))))

(defun ch09-multiple-mints (&key (seed 8))
  "9.3: coins from three mints, one of which has only two coins.  With independent mints each
mint's omega is estimated from its own coins only; with dependent mints the mints are themselves
draws from a distribution, and the small mint borrows strength from the others."
  (%seed seed)
  (%banner "Chapter 9: multiple coins from multiple mints (synthetic: omega 0.35, 0.65, 0.50)")
  (let* ((layout '((0.35d0 8) (0.65d0 8) (0.50d0 2))) (flips 20) (kappa 30d0)
         (mint '()) (zs '()))
    (loop :for (om ncoins) :in layout :for c :from 0
          :do (dotimes (k ncoins)
               (let ((th (draw (beta (+ (* om (- kappa 2)) 1) (+ (* (- 1 om) (- kappa 2)) 1)))))
                 (push c mint) (push (float (%binomial-draw flips th) 1d0) zs))))
    (setf mint (nreverse mint) zs (nreverse zs))
    (let* ((ns (make-list (length zs) :initial-element (float flips 1d0)))
           (dep (doquery :nuts 'mints-model (list (%index-vec mint) (%vec zs) (%vec ns) 3)
                         :samples 3000 :burn-in 2000))
           (indep (loop :for c :below 3
                        :collect (let ((zc (loop :for m :in mint :for z :in zs :when (= m c) :collect (round z))))
                                  (doquery :nuts 'hier-binomial
                                           (list zc (make-list (length zc) :initial-element flips) 1d0 1d0 0.05d0 0.05d0)
                                           :samples 3000 :burn-in 1000)))))
      (format t "  mint  coins  true omega   pooled proportion   independent mints: omega (sd)   dependent mints: omega (sd)~%")
      (loop :for (om nc) :in layout :for c :from 0
            :do (let ((ind (%column-of (nth c indep) 0)) (de (%column-of dep (+ c 2))))
                 (format t "  ~4d ~6d ~10,2f ~19,3f ~20,3f (~,3f) ~22,3f (~,3f)~%" (1+ c) nc om
                         (/ (loop :for m :in mint :for z :in zs :when (= m c) :sum z) (float (* nc flips) 1d0))
                         (%mean ind) (%sd ind) (%mean de) (%sd de))))
      (%check "the mint with two coins is estimated more tightly when the mints are dependent"
              (< (%sd (%column-of dep 4)) (%sd (%column-of (third indep) 0))))
      (list :dependent dep :independent indep))))

;;; ------------------------------------------------------------------
;;; Chapter 10: hierarchical modelling and model comparison.  Two models of a coin differ in
;;; their prior for theta.  The model index m is a parameter, and the posterior probability of the
;;; models is estimated by sampling it.  Both thetas are sampled in every sweep: the one that
;;; belongs to the model that is not currently selected is drawn from a PSEUDOPRIOR.

(defun %omega-kappa (omega kappa) (values (+ (* omega (- kappa 2d0)) 1d0) (+ (* (- 1d0 omega) (- kappa 2d0)) 1d0)))

(defun %pseudoprior-gibbs (z n omegas kappa pseudo sweeps)
  "Gibbs sampling of (m, theta0, theta1).  OMEGAS are the modes of the two models' beta priors (with
concentration KAPPA).  PSEUDO is :POSTERIOR (pseudopriors equal to each model's own posterior, the
ideal) or :PRIOR (pseudopriors equal to the priors).  Returns (values P(m = 1) number-of-switches)."
  (let* ((ab (loop :for om :in omegas :collect (multiple-value-list (%omega-kappa om kappa))))
         (post (loop :for (a b) :in ab :collect (list (+ a z) (+ b (- n z)))))
         (pse (if (eq pseudo :posterior) post ab))
         (m 0) (th (list 0.5d0 0.5d0)) (ones 0) (switches 0) (kept 0))
    (flet ((lbeta (x p) (log (%beta-pdf x (first p) (second p))))
           (llik (x) (+ (* z (log x)) (* (- n z) (log (- 1d0 x))))))
      (dotimes (it sweeps)
        ;; theta_m from its posterior, the other theta from its pseudoprior
        (dotimes (k 2)
          (setf (nth k th) (if (= k m) (draw (beta (first (nth k post)) (second (nth k post))))
                               (draw (beta (first (nth k pse)) (second (nth k pse)))))))
        ;; m given both thetas: p(D | theta_m) p(theta_m | m) times the pseudoprior of the other theta
        (let* ((lp (loop :for cand :below 2
                         :collect (+ (llik (nth cand th)) (lbeta (nth cand th) (nth cand ab))
                                    (lbeta (nth (- 1 cand) th) (nth (- 1 cand) pse)))))
               (p1 (/ 1d0 (+ 1d0 (exp (- (first lp) (second lp))))))
               (new (if (< (random 1d0) p1) 1 0)))
          (when (/= new m) (incf switches))
          (setf m new)
          (when (>= it 200) (incf kept) (incf ones m)))))
    (values (/ ones (float kept 1d0)) switches)))

(defun %pseudoprior-scenario (z n omegas kappa label &key tsmc)
  "Run the exact calculation and the two Gibbs samplers on one pair of models; returns
(values exact p-ideal switches-ideal p-naive switches-naive)."
  (let* ((ev (loop :for om :in omegas :collect (multiple-value-bind (a b) (%omega-kappa om kappa) (%log-evidence a b z n))))
         (exact (/ 1d0 (+ 1d0 (exp (- (first ev) (second ev)))))))
    (format t "~%  ~a: models with modes ~{~,2f~^ and ~}, concentration ~,1f; ~d heads in ~d flips~%" label omegas kappa z n)
    (format t "    exact:  log p(D | model 0) ~,4f, log p(D | model 1) ~,4f, Bayes factor (1 over 0) ~,3f, P(m = 1 | D) = ~,5f~%"
            (first ev) (second ev) (exp (- (second ev) (first ev))) exact)
    (multiple-value-bind (p-ideal sw-ideal) (%pseudoprior-gibbs z n omegas kappa :posterior 20000)
      (multiple-value-bind (p-naive sw-naive) (%pseudoprior-gibbs z n omegas kappa :prior 20000)
        (format t "    Gibbs, pseudopriors = each model's posterior:  P(m = 1 | D) = ~,5f, model switches in 20000 sweeps: ~d~%" p-ideal sw-ideal)
        (format t "    Gibbs, pseudopriors = the priors:               P(m = 1 | D) = ~,5f, model switches in 20000 sweeps: ~d~%" p-naive sw-naive)
        (when tsmc
          (let* ((flips (append (make-list z :initial-element 1) (make-list (- n z) :initial-element 0)))
                 (e (loop :for om :in omegas
                          :collect (getf (nth-value 1 (doquery :tsmc 'coin-one-model (list flips om kappa) :particles 3000)) :log-evidence))))
            (format t "    tempered SMC: log p(D | model 0) ~,4f, log p(D | model 1) ~,4f, Bayes factor ~,3f~%"
                    (first e) (second e) (exp (- (second e) (first e))))
            (%check "tempered SMC agrees with the exact log evidences"
                    (and (%near (first e) (first ev) 0.2d0) (%near (second e) (second ev) 0.2d0)))))
        (values exact p-ideal sw-ideal p-naive sw-naive)))))

(defun ch10-pseudopriors (&key (seed 9))
  "Which of two models of a coin is right?  The models differ in the mode of the beta prior of theta.
The posterior probability of model 1 is estimated by a Gibbs sampler over (model, theta0, theta1) with
pseudopriors, and with pseudopriors that are just the priors, and checked against the exact Bayes factor.
Scenario A: moderately concentrated priors, where the pseudoprior hardly matters.  Scenario B: broad
priors and plenty of data, so the posterior of theta is far narrower than its prior; a pseudoprior equal
to the prior then almost never proposes a theta near the posterior and the sampler hardly ever switches."
  (%seed seed)
  (%banner "Chapter 10: model comparison with pseudopriors")
  (multiple-value-bind (ea pa swa pna swna) (%pseudoprior-scenario 30 45 '(0.25d0 0.75d0) 20d0 "Scenario A" :tsmc t)
    (declare (ignorable swa))
    (%check "A: both samplers agree with the exact probability" (and (%near pa ea 0.01d0) (%near pna ea 0.01d0)))
    (%check "A: switching happens in both" (and (> swa 100) (> swna 100)))
    (multiple-value-bind (eb pb swb pnb swnb) (%pseudoprior-scenario 234 450 '(0.4d0 0.6d0) 6d0 "Scenario B")
      (declare (ignorable pnb))
      (%check "B: with pseudopriors the sampler agrees with the exact probability" (%near pb eb 0.03d0))
      (%check "B: with the prior as pseudoprior the sampler switches at least 5 times less often" (< (* 5 swnb) swb))
      (list :a (list ea pa pna) :b (list eb pb pnb)))))

(defquery coin-one-model (flips omega kappa)
  "One model of a coin: theta ~ Beta with mode OMEGA and concentration KAPPA."
  (let ((theta (sample (beta (+ (* omega (- kappa 2)) 1) (+ (* (- 1 omega) (- kappa 2)) 1)))))
    (dolist (y flips) (observe (flip theta) (= y 1)))
    theta))

;;; ------------------------------------------------------------------
;;; Chapter 11: null hypothesis significance testing, for contrast.  The p-value depends on the
;;; experimenter's intention (stop at N flips, or stop at z heads); the Bayesian posterior does not.

(defun %binomial-pmf (k n p) (exp (+ (log-choose n k) (* k (log p)) (* (- n k) (log (- 1d0 p))))))
(defun %binomial-cdf (k n p) (loop :for i :from 0 :to k :sum (%binomial-pmf i n p)))

(defun %runs (flips) (1+ (loop :for (a b) :on flips :while b :count (/= a b))))

(defun ch11-stopping-rules (&key (seed 10))
  "11.1: 7 heads in 24 flips, null theta = 0.5.  The two-tailed p-value if the plan was to flip 24
times, and if the plan was to flip until 7 heads had appeared; the Bayesian posterior for both; and
11.5.2, a posterior predictive check."
  (%seed seed)
  (%banner "Chapter 11: stopping rules (7 heads in 24 flips) and a posterior predictive check")
  (let* ((z 7) (n 24)
         (p-fixed-n (* 2 (%binomial-cdf z n 0.5d0)))
         ;; fixed z: N is random.  P(N >= 24) is the probability of at most z - 1 heads in 23 flips
         (p-fixed-z (* 2 (%binomial-cdf (1- z) (1- n) 0.5d0))))
    (format t "  two-tailed p-value if the plan was to flip ~d times:               ~,4f~%" n p-fixed-n)
    (format t "  two-tailed p-value if the plan was to flip until ~d heads appeared: ~,4f~%" z p-fixed-z)
    (%check "the same data are not significant under one plan and significant under the other (at 0.05)"
            (and (> p-fixed-n 0.05d0) (< p-fixed-z 0.05d0)))
    ;; the likelihoods of the two plans are proportional in theta, so the posterior is the same
    (let ((ratios (loop :for th :in '(0.1d0 0.3d0 0.5d0 0.7d0 0.9d0)
                        :collect (/ (* (exp (log-choose n z)) (expt th z) (expt (- 1 th) (- n z)))
                                   (* (exp (log-choose (1- n) (1- z))) (expt th z) (expt (- 1 th) (- n z)))))))
      (%check "the two likelihoods differ only by the constant N / z, so the Bayesian posterior is the same"
              (every (lambda (r) (%near r (/ n (float z 1d0)) 1d-9)) ratios)))
    (multiple-value-bind (lo hi) (%beta-hdi (+ 1d0 z) (+ 1d0 (- n z)))
      (format t "  Bayesian: posterior Beta(~d, ~d), mean ~,3f, 95% HDI [~,3f, ~,3f] under either plan; P(theta < 0.5) = ~,3f~%"
              (+ 1 z) (+ 1 (- n z)) (%beta-mean (+ 1d0 z) (+ 1d0 (- n z))) lo hi
              (loop :with a := (+ 1d0 z) :with b := (+ 1d0 (- n z))
                    :for th :across (nth-value 0 (%beta-grid a b)) :for w :across (nth-value 1 (%beta-grid a b))
                    :when (< th 0.5d0) :sum w)))
    ;; 11.5.2: do the flips of z15N50.csv behave like independent flips?  Count the runs.
    (let* ((flips (%flips)) (nn (length flips)) (zz (reduce #'+ flips)) (obs (%runs flips))
           (reps (loop :repeat 3000
                       :collect (let ((th (draw (beta (+ 1d0 zz) (+ 1d0 (- nn zz))))))
                                 (%runs (loop :repeat nn :collect (if (< (random 1d0) th) 1 0))))))
           (p-low (%frac (lambda (r) (<= r obs)) reps)) (p-high (%frac (lambda (r) (>= r obs)) reps)))
      (format t "~%  z15N50.csv: ~d runs in ~d flips; posterior predictive P(runs <= observed) = ~,3f, P(runs >= observed) = ~,3f~%"
              obs nn p-low p-high)
      (%check "the number of runs is not extreme under the model of independent flips"
              (and (> p-low 0.02d0) (> p-high 0.02d0))))
    (list p-fixed-n p-fixed-z)))

;;; ------------------------------------------------------------------
;;; Chapter 12: Bayesian approaches to testing a point ("null") hypothesis.

(defun ch12-rope (&key (rope '(0.45d0 0.55d0)) (seed 11))
  "12.1.3: the estimation approach with a region of practical equivalence.  Reject a value if the 95%
HDI lies outside its ROPE, accept it if the HDI lies inside, otherwise withhold judgment."
  (%seed seed)
  (%banner "Chapter 12: HDI and ROPE for the coin bias (null value 0.5)")
  (let ((all (%flips)))
    (dolist (n '(10 20 50))
      (let* ((flips (subseq all 0 n))
             (s (doquery :nuts 'coin-model (list flips 1d0 1d0) :samples 4000 :burn-in 500)))
        (multiple-value-bind (lo hi) (hpd-interval s 0.95d0)
          (format t "  first ~2d flips (~2d heads): 95% HDI [~,3f, ~,3f], P(in ROPE) = ~,3f  -> ~a~%"
                  n (reduce #'+ flips) lo hi (prob-in s (first rope) (second rope))
                  (cond ((or (> lo (second rope)) (< hi (first rope))) "reject 0.5")
                        ((and (>= lo (first rope)) (<= hi (second rope))) "accept 0.5")
                        (t "withhold judgment"))))))
    (let* ((s (doquery :nuts 'coin-model (list all 1d0 1d0) :samples 4000 :burn-in 500)))
      (%check "with all 50 flips (15 heads) the HDI excludes the ROPE: 0.5 is rejected"
              (< (nth-value 1 (hpd-interval s 0.95d0)) (first rope))))
    (values)))

(defun ch12-two-priors (&key (seed 12))
  "12.2: the model-comparison approach.  The null model says theta = 0.5 exactly, the alternative
gives theta a Beta(a, a) prior.  The Bayes factor depends on the alternative prior, which is the
chapter's warning.  Then 12.2.1, are the biases of two coins equal?"
  (%seed seed)
  (%banner "Chapter 12: null hypothesis against an alternative prior (Bayes factors)")
  (let* ((flips (%flips)) (n (length flips)) (z (reduce #'+ flips))
         (log-null (* n (log 0.5d0))))
    (format t "  z15N50.csv: ~d heads in ~d flips.  Bayes factor for the null (theta = 0.5) over the alternative Beta(a, a):~%" z n)
    (dolist (a '(0.5d0 1d0 2d0 10d0 50d0 500d0))
      (let* ((alt (%log-evidence a a z n)) (bf01 (exp (- log-null alt)))
             (p-null (/ bf01 (+ 1d0 bf01))))
        (format t "    a = ~6,1f   BF(null : alt) = ~8,3f   P(null | D) with prior odds 1 = ~,3f~%" a bf01 p-null)))
    ;; Savage-Dickey: BF(null : alt) = p(theta = 0.5 | D, alt) / p(theta = 0.5 | alt) for the alternative Beta(1, 1)
    (let* ((sd (/ (%beta-pdf 0.5d0 (+ 1d0 z) (+ 1d0 (- n z))) (%beta-pdf 0.5d0 1d0 1d0)))
           (direct (exp (- log-null (%log-evidence 1d0 1d0 z n)))))
      (format t "~%  Savage-Dickey (posterior density at 0.5 over prior density at 0.5): ~,4f;  direct ratio of the evidences: ~,4f~%" sd direct)
      (%check "the Savage-Dickey ratio equals the direct Bayes factor" (%near sd direct 1d-9)))
    (%check "the Bayes factor changes by more than a factor of 10 over reasonable alternative priors"
            (let ((bfs (loop :for a :in '(0.5d0 1d0 2d0 10d0 50d0 500d0) :collect (exp (- log-null (%log-evidence a a z n))))))
              (> (/ (reduce #'max bfs) (reduce #'min bfs)) 10d0))))
  ;; 12.2.1 two coins: M0, one theta for both; M1, two thetas
  (multiple-value-bind (names zs ns) (%subject-counts "z6N8z2N7.csv" "s" "y")
    (declare (ignore names))
    (destructuring-bind (z1 z2) zs
      (destructuring-bind (n1 n2) ns
        (format t "~%  two coins, ~d of ~d and ~d of ~d heads: are their biases equal?~%" z1 n1 z2 n2)
        (dolist (a '(0.5d0 1d0 2d0 10d0))
          (let* ((m0 (%log-evidence a a (+ z1 z2) (+ n1 n2)))
                 (m1 (+ (%log-evidence a a z1 n1) (%log-evidence a a z2 n2))))
            (format t "    Beta(~4,1f, ~4,1f) priors:  BF(equal : different) = ~,3f~%" a a (exp (- m0 m1)))))
        ;; check the a = 1 value against the two-dimensional grid
        (let* ((m1-exact (+ (%log-evidence 1d0 1d0 z1 n1) (%log-evidence 1d0 1d0 z2 n2)))
               (m 400) (tot 0d0))
          (dotimes (i m)
            (dotimes (j m)
              (incf tot (* (%coin-lik (/ (+ i 0.5d0) m) z1 n1) (%coin-lik (/ (+ j 0.5d0) m) z2 n2)))))
          (%check "the two-coin evidence of the 'different' model matches a two-dimensional grid"
                  (%near (log (/ tot (* m m))) m1-exact 1d-3)))))))

;;; ------------------------------------------------------------------
;;; Chapter 13: goals, power and sample size.  Simulate data from hypothetical parameter values,
;;; analyse each data set as it would be analysed, and count how often the goal is achieved.

(defun %goal-probabilities (n sims rope-lo rope-hi width a b)
  "(values P(HDI excludes the ROPE) P(HDI width < WIDTH)) for N flips, over SIMS data sets whose theta
is drawn from Beta(A, B); the analysis uses a uniform prior."
  (let ((excl 0) (prec 0))
    (dotimes (i sims)
      (let* ((th (draw (beta a b))) (z (%binomial-draw n th)))
        (multiple-value-bind (lo hi) (%beta-hdi (+ 1d0 z) (+ 1d0 (- n z)))
          (when (or (> lo rope-hi) (< hi rope-lo)) (incf excl))
          (when (< (- hi lo) width) (incf prec)))))
    (values (/ excl (float sims 1d0)) (/ prec (float sims 1d0)))))

(defun ch13-sample-size (&key (seed 13) (sims 300))
  "13.2: how many flips does it take?  The hypothetical coin has theta ~ Beta(7.5, 2.5) (mean 0.75).
Goal 1: the 95% HDI excludes the ROPE [0.45, 0.55].  Goal 2: the 95% HDI is narrower than 0.2."
  (%seed seed)
  (%banner "Chapter 13: sample size for a single coin (simulation, 300 data sets per N)")
  (let ((results '()))
    (format t "     N   P(HDI excludes the ROPE)   P(HDI width < 0.2)~%")
    (dolist (n '(10 20 40 80 160 320))
      (multiple-value-bind (pe pp) (%goal-probabilities n sims 0.45d0 0.55d0 0.2d0 7.5d0 2.5d0)
        (push (list n pe pp) results)
        (format t "  ~4d ~22,3f ~20,3f~%" n pe pp)))
    (setf results (nreverse results))
    (let ((need (find-if (lambda (r) (>= (second r) 0.8d0)) results)))
      (format t "~%  smallest N in the table with at least 80% probability of excluding the ROPE: ~a~%"
              (if need (first need) "none")))
    (%check "the chance of achieving each goal grows with N"
            (and (> (second (car (last results))) (second (first results)))
                 (> (third (car (last results))) (third (first results)))))
    (let* ((outside (multiple-value-bind (g p) (%beta-grid 7.5d0 2.5d0)
                      (loop :for th :across g :for w :across p :when (or (< th 0.45d0) (> th 0.55d0)) :sum w))))
      (format t "  The first goal can never be reached more often than theta falls outside the ROPE: ~,3f under the hypothetical prior;~%  that ceiling is approached only as N grows, because values of theta just outside the ROPE need very many flips.~%" outside)
      (%check "no N exceeds that ceiling (allowing for the simulation error of 300 data sets)"
              (every (lambda (r) (<= (second r) (+ outside 0.06d0))) results)))
    (%check "320 flips are enough for a 95% HDI narrower than 0.2 (width is about 3.9 sqrt(theta (1 - theta) / N), at most 0.11)"
            (>= (third (car (last results))) 0.99d0))
    results))

;;; ------------------------------------------------------------------
;;; Chapter 15: metric predicted variable on a single group.  The IQ scores of the people who took
;;; the smart drug (TwoGroupIQ.csv).  Estimate the mean and scale of a normal likelihood (15.1), then
;;; allow outliers with a t likelihood (15.1.3).

(defquery normal-single (ys ymean ysd)
  "y ~ normal(mu, sigma); mu ~ normal(mean y, 10 sd y); sigma ~ uniform(sd y / 1000, 1000 sd y)."
  (let ((mu (sample (normal ymean (* 10d0 ysd))))
        (sigma (sample (uniform-continuous (/ ysd 1000d0) (* 1000d0 ysd)))))
    (observe (iid (normal mu sigma) (length ys)) ys)
    (list mu sigma)))

(defquery t-single (ys ymean ysd)
  "As NORMAL-SINGLE with a t likelihood: nu - 1 ~ exponential(1/29).  Returns (mu sigma nu)."
  (let ((mu (sample (normal ymean (* 10d0 ysd))))
        (sigma (sample (uniform-continuous (/ ysd 1000d0) (* 1000d0 ysd))))
        (nu ($+ 1d0 (sample (exponential (/ 1d0 29d0))))))
    (observe (iid (student-t nu mu sigma) (length ys)) ys)
    (list mu sigma nu)))

(defun ch15-single-group (&key (seed 14))
  "Is the mean IQ of people on the smart drug different from 100?  With a normal likelihood the
posterior of mu is, to a very good approximation, a t distribution with n - 1 degrees of freedom
(the mathematical analysis of 15.1.1); the t likelihood then guards against outliers."
  (%seed seed)
  (%banner "Chapter 15: a single group, the IQ of the smart-drug group (TwoGroupIQ.csv)")
  (multiple-value-bind (scores groups) (%cols "TwoGroupIQ.csv" "Score" "Group")
    (let* ((ys (loop :for s :in scores :for g :in groups :when (string= g "Smart Drug") :collect s))
           (n (length ys)) (ybar (%mean ys)) (ysd (%sd ys))
           (analytic-sd (* (/ ysd (sqrt n)) (sqrt (/ (- n 1d0) (- n 3d0)))))
           (yv (%vec ys))
           (g (doquery :nuts 'normal-single (list yv ybar ysd) :samples 4000 :burn-in 1000))
           (r (doquery :nuts 't-single (list yv ybar ysd) :samples 4000 :burn-in 1000)))
      (format t "  ~d people; sample mean ~,3f, sample sd ~,3f, range ~,0f to ~,0f~%" n ybar ysd (reduce #'min ys) (reduce #'max ys))
      (format t "~%  normal likelihood:~%")
      (report "" g '("mu" "sigma") :digits 3)
      (format t "    analytic posterior of mu (t with ~d df): mean ~,3f, sd ~,3f~%" (1- n) ybar analytic-sd)
      (let ((eff (mapcar (lambda (row) (/ (- (first row) 100d0) (second row))) g)))
        (format t "    effect size (mu - 100) / sigma: mean ~,3f, 95% HDI ~a;  P(mu > 100) = ~,3f~%"
                (%mean eff) (%hdi-string eff) (%frac #'plusp (mapcar (lambda (row) (- (first row) 100d0)) g))))
      (format t "~%  t likelihood:~%")
      (report "" r '("mu" "sigma" "nu") :digits 3)
      (let ((eff (mapcar (lambda (row) (/ (- (first row) 100d0) (second row))) r)))
        (format t "    effect size (mu - 100) / sigma: mean ~,3f, 95% HDI ~a;  P(mu > 100) = ~,3f~%"
                (%mean eff) (%hdi-string eff) (%frac #'plusp (mapcar (lambda (row) (- (first row) 100d0)) r))))
      (%check "the normal model's posterior of mu matches the analytic t posterior (mean and sd)"
              (and (%near (%mean (%column-of g 0)) ybar (* 0.1d0 analytic-sd))
                   (%near (%sd (%column-of g 0)) analytic-sd (* 0.1d0 analytic-sd))))
      (%check "the t likelihood gives a smaller scale than the normal one when there are outliers"
              (< (%mean (%column-of r 1)) (%mean (%column-of g 1))))
      (list :normal g :t r))))

;;; 15.2: repeated measures and individual differences.  Each subject is measured several times:
;;; the measurements scatter around the subject's own mean (normal within), and the subjects' means
;;; scatter around the group mean (normal across).

(defquery repeated-measures (ys sidx n-subj ymean ysd)
  "y ~ normal(m_s, sigma_within); m_s = mu + sigma_between z_s, z_s ~ normal(0, 1) (non-centred).
mu ~ normal(mean y, 10 sd y); both scales ~ half-normal(2 sd y).  Returns (mu sigma_between
sigma_within m_1 ... m_S)."
  (let* ((mu (sample (normal ymean (* 10d0 ysd))))
         (sb (sample (half-normal (* 2d0 ysd)))) (sw (sample (half-normal (* 2d0 ysd))))
         (z (sample (iid (normal 0d0 1d0) n-subj)))
         (m ($+ mu ($* sb z))))
    (observe (normal ($gather m sidx) sw) ys)
    (list* mu sb sw (loop :for j :below n-subj :collect ($aref m j)))))

(defun ch15-repeated-measures (&key (seed 15))
  "12 subjects, 8 measurements each, synthetic: group mean 100, between-subject sd 10, within-subject
sd 5.  The posterior of the two scales, checked against the method-of-moments (one-way random
effects ANOVA) estimates, and the shrinkage of the subjects' means."
  (%seed seed)
  (%banner "Chapter 15: repeated measures (synthetic: mu 100, sigma between 10, sigma within 5)")
  (let* ((ns 12) (k 8)
         (means (loop :repeat ns :collect (+ 100d0 (* 10d0 (draw (normal 0d0 1d0))))))
         (ys (loop :for m :in means :append (loop :repeat k :collect (+ m (* 5d0 (draw (normal 0d0 1d0)))))))
         (sidx (%index-vec (loop :for j :below ns :append (make-list k :initial-element j))))
         (ymean (%mean ys)) (ysd (%sd ys))
         (raw (loop :for j :below ns :collect (%mean (subseq ys (* j k) (* (1+ j) k)))))
         ;; method of moments
         (msw (/ (loop :for j :below ns :sum (loop :for y :in (subseq ys (* j k) (* (1+ j) k)) :sum (expt (- y (nth j raw)) 2))) (* ns (1- k))))
         (msb (* k (/ (loop :for r :in raw :sum (expt (- r ymean) 2)) (1- ns))))
         (sb-mom (sqrt (max 0d0 (/ (- msb msw) k)))) (sw-mom (sqrt msw))
         (s (doquery :nuts 'repeated-measures (list (%vec ys) sidx ns ymean ysd) :samples 3000 :burn-in 1500)))
    (report "posterior" (mapcar (lambda (r) (subseq r 0 3)) s) '("mu" "sigma_between" "sigma_within") :digits 2)
    (format t "    method of moments:  sigma_between ~,2f, sigma_within ~,2f   (truth 10, 5)~%" sb-mom sw-mom)
    (let ((shrunk (loop :for j :below ns :collect (%mean (%column-of s (+ 3 j))))))
      (format t "    subject   raw mean   posterior mean~%")
      (loop :for j :below 4 :do (format t "    ~7d ~10,2f ~14,2f~%" (1+ j) (nth j raw) (nth j shrunk)))
      (%check "the within-subject scale agrees with the method-of-moments estimate (10%)"
              (%near (%mean (%column-of s 2)) sw-mom (* 0.1d0 sw-mom)))
      (%check "the between-subject scale agrees with the method-of-moments estimate (25%)"
              (%near (%mean (%column-of s 1)) sb-mom (* 0.25d0 sb-mom)))
      (let ((mu-hat (%mean (%column-of s 0))))
        (%check "every subject's mean is shrunk towards the group mean (the posterior mean of mu)"
                (every (lambda (r sh) (<= (abs (- sh mu-hat)) (+ (abs (- r mu-hat)) 0.05d0))) raw shrunk))))
    s))
;;; ------------------------------------------------------------------
;;; Chapter 16: simple linear regression (HtWtData30.csv), robust (t) errors (16.2), on
;;; standardised data, then back-transformed to the original scale.

(defquery robust-regression (zx zy)
  "zy ~ student-t(nu, zb0 + zb1 zx, zsigma).  Priors: zb0, zb1 ~ normal(0, 10),
zsigma ~ uniform(1/1000, 1000), nu - 1 ~ exponential(1/29).  Returns (zb0 zb1 zsigma nu)."
  (let* ((zb0 (sample (normal 0d0 10d0))) (zb1 (sample (normal 0d0 10d0)))
         (zs (sample (uniform-continuous 0.001d0 1000d0)))
         (nu ($+ 1d0 (sample (exponential (/ 1d0 29d0))))))
    (observe (student-t nu ($+ zb0 ($* zb1 zx)) zs) zy)
    (list zb0 zb1 zs nu)))

(defun ch16-simple-regression (&key (seed 9))
  "Chapter 16.1: weight on height for 30 people; checked against least squares."
  (%seed seed)
  (%banner "Chapter 16: simple linear regression, weight on height (HtWtData30.csv)")
  (multiple-value-bind (h w) (%cols "HtWtData30.csv" "height" "weight")
    (multiple-value-bind (zx mx sx) (%zscore-vec h)
      (multiple-value-bind (zy my sy) (%zscore-vec w)
        (let* ((s (doquery :nuts 'robust-regression (list zx zy) :samples 4000 :burn-in 1500
                                                     :gradient :vector-reverse-mode))
               (b1 (mapcar (lambda (r) (* (second r) (/ sy sx))) s))
               (b0 (mapcar (lambda (r) (- (+ my (* (first r) sy)) (* (second r) sy (/ mx sx)))) s))
               (sig (mapcar (lambda (r) (* (third r) sy)) s))
               (ols (%ols (list h) w)))
          (format t "  ~d people; mean height ~,2f, mean weight ~,2f~%" (length h) mx my)
          (report "posterior (original scale)" (mapcar #'list b0 b1 sig (mapcar #'fourth s))
                  '("intercept" "slope" "sigma" "nu") :digits 3)
          (format t "~%  least squares: intercept ~,3f, slope ~,3f   (the t likelihood weights the points differently from least squares, so the two differ)~%"
                  (first ols) (second ols))
          (format t "  P(slope > 0) = ~,4f; correlation (standardised slope) mean ~,3f~%"
                  (%frac #'plusp b1) (%mean (mapcar #'second s)))
          (format t "  95% HDI of the mean weight at height 70: ~a~%"
                  (%hdi-string (mapcar (lambda (a b) (+ a (* b 70d0))) b0 b1)))
          s)))))

;;; Chapter 16.3: simple linear regression with repeated measures: one line per subject (HierLinRegressData.csv).

(defquery hier-regression (zx zy sidx n-subj)
  "Subject j has its own intercept and slope: b_j = mu + sigma_b z_j with z_j ~ normal(0, 1)
(non-centred).  mu ~ normal(0, 10), sigma_b ~ gamma with mode 1 and sd 10, noise
zsigma ~ uniform(1/1000, 1000), nu - 1 ~ exponential(1/29).  Returns (mu0 mu1 sigma0
sigma1 zsigma nu slope_1 ... slope_J)."
  (multiple-value-bind (shape rate) (%gamma-mode-sd 1d0 10d0)
    (let* ((mu0 (sample (normal 0d0 10d0))) (mu1 (sample (normal 0d0 10d0)))
           (s0 (sample (gamma shape rate))) (s1 (sample (gamma shape rate)))
           (z0 (sample (iid (normal 0d0 1d0) n-subj))) (z1 (sample (iid (normal 0d0 1d0) n-subj)))
           (b0 ($+ mu0 ($* s0 z0))) (b1 ($+ mu1 ($* s1 z1)))
           (zs (sample (uniform-continuous 0.001d0 1000d0)))
           (nu ($+ 1d0 (sample (exponential (/ 1d0 29d0)))))
           (mean ($+ ($gather b0 sidx) ($* ($gather b1 sidx) zx))))
      (observe (student-t nu mean zs) zy)
      (append (list mu0 mu1 s0 s1 zs nu) (loop :for j :below n-subj :collect ($aref b1 j))))))

(defun ch16-repeated-measures (&key (seed 10))
  "Chapter 16.3: 25 subjects, 132 points; per-subject slopes shrink towards the group slope."
  (%seed seed)
  (%banner "Chapter 16: regression with repeated measures (HierLinRegressData.csv)")
  (multiple-value-bind (subj x y) (%cols "HierLinRegressData.csv" "Subj" "X" "Y")
    (multiple-value-bind (codes levels) (codes subj)
      (multiple-value-bind (zx mx sx) (%zscore-vec x)
        (declare (ignore mx))
        (multiple-value-bind (zy my sy) (%zscore-vec y)
          (declare (ignore my))
          (let* ((nj (length levels))
                 (s (doquery :nuts 'hier-regression (list zx zy (%index-vec codes) nj)
                             :samples 3000 :burn-in 1500 :gradient :vector-reverse-mode))
                 (to-orig (/ sy sx)))
            (format t "  ~d subjects, ~d points~%" nj (length x))
            (report "group level (standardised scale)" s '("mu0" "mu1 (slope)" "sigma0" "sigma1" "zsigma" "nu") :digits 3)
            (format t "~%  subject  points   separate least-squares slope   posterior slope (original units)~%")
            (let ((counts (loop :for j :below nj :collect (count j codes))))
              (dolist (j (list (position (reduce #'min counts) counts) 0 (position (reduce #'max counts) counts)))
                (let* ((xs (loop :for c :in codes :for v :in x :when (= c j) :collect v))
                       (ys (loop :for c :in codes :for v :in y :when (= c j) :collect v))
                       (sep (and (> (length (remove-duplicates xs)) 1) (second (%ols (list xs) ys)))))
                  (format t "  ~7a ~7d   ~28a   ~,3f~%" (let ((nm (nth j levels))) (if (numberp nm) (round nm) nm)) (nth j counts)
                          (if sep (format nil "~,3f" sep) "undefined")
                          (* to-orig (%mean (%column-of s (+ 6 j))))))))
            (format t "  (group mean slope in original units: ~,3f)~%" (* to-orig (%mean (%column-of s 1))))
            s))))))


;;; ------------------------------------------------------------------
;;; Chapter 17: multiple linear regression (Guber1999data.csv): SAT total score on
;;; spending per student and the percentage of students taking the test.

(defquery multi-regression (xmat zy)
  "zy ~ student-t(nu, zb0 + X zb, zsigma); zb0, zb_j ~ normal(0, 2); zsigma ~ uniform(1/1000,
1000); nu - 1 ~ exponential(1/29).  XMAT is the n x k matrix of standardised predictors.
Returns (zb0 zb_1 ... zb_k zsigma nu)."
  (let* ((k (array-dimension xmat 1))
         (zb0 (sample (normal 0d0 2d0))) (zb (sample (iid (normal 0d0 2d0) k)))
         (zs (sample (uniform-continuous 0.001d0 1000d0)))
         (nu ($+ 1d0 (sample (exponential (/ 1d0 29d0))))))
    (observe (student-t nu ($+ zb0 ($matvec xmat zb)) zs) zy)
    (append (list zb0) (loop :for j :below k :collect ($aref zb j)) (list zs nu))))

(defun %fit-multi (predictors zy)
  "Fit MULTI-REGRESSION to the standardised PREDICTOR columns; (values samples stats)."
  (doquery :nuts 'multi-regression (list (apply #'%column-matrix predictors) zy)
           :samples 3000 :burn-in 1500 :pointwise t :gradient :vector-reverse-mode))

(defun ch17-multiple-regression (&key (seed 11))
  "Chapter 17: the famous reversal.  Alone, spending predicts a LOWER SAT score; with the
percentage of test takers in the model its coefficient turns positive.  Checked against
least squares; the interaction model is compared with LOO."
  (%seed seed)
  (%banner "Chapter 17: multiple regression, SAT scores in 50 states (Guber1999data.csv)")
  (multiple-value-bind (spend take satt) (%cols "Guber1999data.csv" "Spend" "PrcntTake" "SATT")
    (multiple-value-bind (zsp msp ssp) (%standardize spend)
      (declare (ignore msp))
      (multiple-value-bind (ztk mtk stk) (%standardize take)
        (declare (ignore mtk))
        (multiple-value-bind (zy my sy) (%standardize satt)
          (declare (ignore my))
          (let* ((zint (%standardize (mapcar #'* zsp ztk))))
            (multiple-value-bind (s1 st1) (%fit-multi (list zsp) (%vec zy))
              (multiple-value-bind (s2 st2) (%fit-multi (list zsp ztk) (%vec zy))
                (multiple-value-bind (s3 st3) (%fit-multi (list zsp ztk zint) (%vec zy))
                  (let ((ols1 (%ols (list spend) satt)) (ols2 (%ols (list spend take) satt)))
                    (format t "  Model 1, Spend only~%")
                    (format t "    slope on spending (points per $1000): posterior mean ~,2f   least squares ~,2f   P(slope < 0) = ~,3f~%"
                            (* (/ sy ssp) (%mean (%column-of s1 1))) (second ols1)
                            (%frac #'minusp (%column-of s1 1)))
                    (format t "~%  Model 2, Spend + PrcntTake~%")
                    (let ((bsp (mapcar (lambda (r) (* (/ sy ssp) (second r))) s2))
                          (btk (mapcar (lambda (r) (* (/ sy stk) (third r))) s2)))
                      (format t "    spending slope:   mean ~,2f  95% HDI ~a  least squares ~,2f  P(> 0) = ~,3f~%"
                              (%mean bsp) (%hdi-string bsp) (second ols2) (%frac #'plusp bsp))
                      (format t "    PrcntTake slope:  mean ~,2f  95% HDI ~a  least squares ~,2f~%"
                              (%mean btk) (%hdi-string btk) (third ols2))
                      (format t "    R^2 of the posterior-mean line: ~,3f~%"
                              (let* ((b (mapcar #'%mean (list (%column-of s2 0) (%column-of s2 1) (%column-of s2 2))))
                                     (res (loop :for a :in zsp :for c :in ztk :for y :in zy
                                                :sum (expt (- y (first b) (* (second b) a) (* (third b) c)) 2))))
                                (- 1 (/ res (loop :for y :in zy :sum (* y y)))))))
                    (format t "~%  Model 3, Spend + PrcntTake + Spend x PrcntTake~%")
                    (let ((bint (%column-of s3 3)))
                      (format t "    standardised interaction coefficient: mean ~,3f  95% HDI ~a~%"
                              (%mean bint) (%hdi-string bint)))
                    (format t "~%  LOO (elpd, higher is better):~%")
                    (let ((l1 (loo st1)) (l2 (loo st2)) (l3 (loo st3)))
                      (format t "    spend only ~,2f;  spend + take ~,2f;  with interaction ~,2f~%"
                              (getf l1 :elpd-loo) (getf l2 :elpd-loo) (getf l3 :elpd-loo))
                      (multiple-value-bind (d se) (elpd-difference l2 l1)
                        (format t "    (2) - (1) = ~,2f (se ~,2f)~%" d se))
                      (multiple-value-bind (d se) (elpd-difference l3 l2)
                        (format t "    (3) - (2) = ~,2f (se ~,2f)~%" d se)))
                    (values))))))))))) 


;;; ------------------------------------------------------------------
;;; Chapter 18: one-way ANOVA.  Fruit-fly longevity by companions (FruitflyDataReduced.csv).
;;; Group deflections a_j = sigma_A z_j (non-centred); after sampling they are shifted so
;;; that they sum to zero.

(defquery anova-one-way (ys gidx n-groups ymean ysd)
  "y ~ normal(a0 + a_gidx, sigma_y), a_j = sigma_A z_j, z_j ~ normal(0, 1);
a0 ~ normal(mean y, 5 sd y); sigma_A ~ gamma(mode sd y / 2, sd 2 sd y); sigma_y ~
uniform(sd y / 100, 10 sd y).  Returns (a0 sigma_A sigma_y a_1 ... a_J)."
  (multiple-value-bind (shape rate) (%gamma-mode-sd (/ ysd 2d0) (* 2d0 ysd))
    (let* ((a0 (sample (normal ymean (* 5d0 ysd))))
           (sa (sample (gamma shape rate)))
           (z (sample (iid (normal 0d0 1d0) n-groups)))
           (a ($* sa z))
           (sy (sample (uniform-continuous (/ ysd 100d0) (* 10d0 ysd)))))
      (observe (normal ($+ a0 ($gather a gidx)) sy) ys)
      (append (list a0 sa sy) (loop :for j :below n-groups :collect ($aref a j))))))

(defquery ancova-one-way (ys gidx n-groups xs xmean xsd ymean ysd)
  "As ANOVA-ONE-WAY plus a covariate: y ~ normal(a0 + a_gidx + b (x - mean x), sigma_y),
b ~ normal(0, 2 sd y / sd x).  Returns (a0 sigma_A sigma_y b a_1 ... a_J)."
  (multiple-value-bind (shape rate) (%gamma-mode-sd (/ ysd 2d0) (* 2d0 ysd))
    (let* ((a0 (sample (normal ymean (* 5d0 ysd))))
           (sa (sample (gamma shape rate)))
           (z (sample (iid (normal 0d0 1d0) n-groups)))
           (a ($* sa z))
           (b (sample (normal 0d0 (/ (* 2d0 ysd) xsd))))
           (sy (sample (uniform-continuous (/ ysd 100d0) (* 10d0 ysd))))
           (xc ($- xs xmean)))
      (observe (normal ($+ a0 ($gather a gidx) ($* b xc)) sy) ys)
      (append (list a0 sa sy b) (loop :for j :below n-groups :collect ($aref a j))))))

(defun %centre-deflections (s first-a)
  "(values group-means deflections): per sample, the group means a0 + a_j (a0 at index 0,
the a_j from index FIRST-A) and the deflections a_j - mean(a), which sum to zero (the
book's a0 is then a0 + mean(a))."
  (let ((defl '()) (means '()))
    (dolist (r s)
      (let* ((a (nthcdr first-a r)) (m (%mean a)))
        (push (mapcar (lambda (x) (- x m)) a) defl)
        (push (mapcar (lambda (x) (+ (first r) x)) a) means)))
    (values (nreverse means) (nreverse defl))))

(defun %contrast (means weights)
  "Sample-wise sum of WEIGHTS times group MEANS (each sample a list)."
  (mapcar (lambda (m) (loop :for w :in weights :for x :in m :sum (* w x))) means))

(defun ch18-oneway-anova (&key (seed 12))
  "Chapter 18: does longevity depend on the companions?  Group means and contrasts, then the
same with the thorax length as a covariate (which removes much of the within-group noise)."
  (%seed seed)
  (%banner "Chapter 18: one-way ANOVA, fruit-fly longevity (FruitflyDataReduced.csv)")
  (multiple-value-bind (y comp thorax) (%cols "FruitflyDataReduced.csv" "Longevity" "CompanionNumber" "Thorax")
    (multiple-value-bind (codes levels) (codes comp)
      (let* ((nj (length levels)) (ymean (%mean y)) (ysd (%sd y)) (gidx (%index-vec codes))
             (xmean (%mean thorax)) (xsd (%sd thorax)) (sigma-anova nil)
             (contrasts
               (flet ((w (&rest pairs)
                        (loop :for l :in levels
                              :collect (or (cdr (assoc l pairs :test #'string=)) 0d0))))
                 (list (cons "Virgin8 vs Virgin1" (w '("Virgin8" . 1d0) '("Virgin1" . -1d0)))
                       (cons "Virgin8 vs (None0, Pregnant1, Pregnant8)"
                             (w '("Virgin8" . 1d0) '("None0" . -0.3333333333333333d0)
                                '("Pregnant1" . -0.3333333333333333d0) '("Pregnant8" . -0.3333333333333333d0)))
                       (cons "Pregnant8 vs None0" (w '("Pregnant8" . 1d0) '("None0" . -1d0)))))))
        (format t "  groups: ~{~a~^, ~}~%  sample means: ~{~,1f~^, ~}~%" levels
                (loop :for j :below nj :collect (%mean (loop :for c :in codes :for v :in y :when (= c j) :collect v))))
        (let ((s (doquery :nuts 'anova-one-way (list (%vec y) gidx nj ymean ysd)
                          :samples 4000 :burn-in 1500 :gradient :vector-reverse-mode)))
          (format t "~%  ANOVA (no covariate)~%")
          (multiple-value-bind (means defl) (%centre-deflections s 3)
            (declare (ignore defl))
            (report "group means" (mapcar (lambda (r) r) means) levels :digits 2)
            (setf sigma-anova (%mean (%column-of s 2)))
            (format t "    sigma_y mean ~,2f~%" sigma-anova)
            (dolist (c contrasts)
              (let ((d (%contrast means (cdr c))))
                (format t "    ~38a mean ~6,2f  95% HDI ~a  P(> 0) = ~,3f  effect size ~,2f~%"
                        (car c) (%mean d) (%hdi-string d) (%frac #'plusp d)
                        (%mean (mapcar (lambda (x sg) (/ x sg)) d (%column-of s 2))))))))
        (let ((s (doquery :nuts 'ancova-one-way (list (%vec y) gidx nj (%vec thorax) xmean xsd ymean ysd)
                          :samples 4000 :burn-in 1500 :gradient :vector-reverse-mode)))
          (format t "~%  ANCOVA (thorax length as covariate)~%")
          (multiple-value-bind (means defl) (%centre-deflections s 4)
            (declare (ignore defl))
            (report "group means at the mean thorax length" means levels :digits 2)
            (format t "    slope on thorax ~,1f (95% HDI ~a); sigma_y ~,2f (it was ~,2f without the covariate)~%"
                    (%mean (%column-of s 3)) (%hdi-string (%column-of s 3)) (%mean (%column-of s 2)) sigma-anova)
            (dolist (c contrasts)
              (let ((d (%contrast means (cdr c))))
                (format t "    ~38a mean ~6,2f  95% HDI ~a  P(> 0) = ~,3f~%"
                        (car c) (%mean d) (%hdi-string d) (%frac #'plusp d))))
            (values))))))) 

;;; Chapter 19.1.5: unequal variances (NonhomogVarData.csv).

(defquery anova-hetero (ys gidx n-groups ymean ysd hetero)
  "As ANOVA-ONE-WAY but, when HETERO is true, each group has its own scale sigma_j,
sigma_j ~ gamma with mode m and sd d, m and d ~ gamma(mode sd y, sd 2 sd y) (a hierarchical
hierarchical scale prior).  With HETERO false there is one sigma.  Returns (a0 sigma_A
sigma_1 ... sigma_J a_1 ... a_J)."
  (multiple-value-bind (shape rate) (%gamma-mode-sd (/ ysd 2d0) (* 2d0 ysd))
    (multiple-value-bind (sh2 ra2) (%gamma-mode-sd ysd (* 2d0 ysd))
      (let* ((a0 (sample (normal ymean (* 5d0 ysd))))
             (sa (sample (gamma shape rate)))
             (z (sample (iid (normal 0d0 1d0) n-groups)))
             (a ($* sa z)))
        (if hetero
            (let* ((mode (sample (gamma sh2 ra2))) (sd (sample (gamma sh2 ra2)))
                   (rt ($/ ($+ mode ($sqrt ($+ ($* mode mode) ($* 4d0 ($* sd sd))))) ($* 2d0 ($* sd sd))))
                   (sg (sample (iid (gamma ($+ 1d0 ($* mode rt)) rt) n-groups))))
              (observe (normal ($+ a0 ($gather a gidx)) ($gather sg gidx)) ys)
              (append (list a0 sa) (loop :for j :below n-groups :collect ($aref sg j))
                      (loop :for j :below n-groups :collect ($aref a j))))
            (let ((sy (sample (uniform-continuous (/ ysd 100d0) (* 10d0 ysd)))))
              (observe (normal ($+ a0 ($gather a gidx)) sy) ys)
              (append (list a0 sa) (loop :repeat n-groups :collect sy)
                      (loop :for j :below n-groups :collect ($aref a j)))))))))

(defun ch19-heterogeneous-variance (&key (seed 13))
  "Chapter 19.1.5: four groups with similar means but very different spreads; allowing one
scale per group is compared with a common scale by LOO."
  (%seed seed)
  (%banner "Chapter 19: unequal variances (NonhomogVarData.csv)")
  (multiple-value-bind (grp y) (%cols "NonhomogVarData.csv" "Group" "Y")
    (multiple-value-bind (codes levels) (codes grp)
      (let* ((nj (length levels)) (ymean (%mean y)) (ysd (%sd y)) (gidx (%index-vec codes)) (fits '()))
        (format t "  groups ~{~a~^, ~}~%  sample means ~{~,2f~^, ~}~%  sample sds   ~{~,2f~^, ~}~%" levels
                (loop :for j :below nj :collect (%mean (loop :for c :in codes :for v :in y :when (= c j) :collect v)))
                (loop :for j :below nj :collect (%sd (loop :for c :in codes :for v :in y :when (= c j) :collect v))))
        (dolist (hetero '(nil t))
          (multiple-value-bind (s st)
              (doquery :nuts 'anova-hetero (list (%vec y) gidx nj ymean ysd hetero)
                       :samples 3000 :burn-in 1500 :pointwise t :gradient :vector-reverse-mode)
            (push (cons hetero st) fits)
            (format t "~%  ~a~%" (if hetero "one scale per group" "one common scale"))
            (report "" (mapcar (lambda (r) (subseq r 2 (+ 2 nj))) s)
                    (mapcar (lambda (l) (format nil "sigma[~a]" l)) levels) :digits 2)))
        (let ((l0 (loo (cdr (assoc nil fits)))) (l1 (loo (cdr (assoc t fits)))))
          (multiple-value-bind (d se) (elpd-difference l1 l0)
            (format t "~%  LOO: common scale ~,2f, per-group scales ~,2f; difference ~,2f (se ~,2f)~%"
                    (getf l0 :elpd-loo) (getf l1 :elpd-loo) d se)))
        (values)))))


;;; ------------------------------------------------------------------
;;; Chapter 19: two-way ANOVA with interaction, hierarchical (Salary.csv): salary by
;;; position (Pos, 5 levels) and organisation (Org, 60 levels).  Everything is standardised
;;; so that the same priors work whatever the units.

(defquery anova-two-way (zy pidx oidx cidx np no)
  "zy ~ normal(a0 + a1[pos] + a2[org] + a12[cell], sigma); each family of deflections
is sigma_family times standard-normal z (non-centred); the three sigmas ~ gamma with mode
1/2 and sd 2; a0 ~ normal(0, 5); sigma ~ uniform(1/100, 10).
Returns the vector (a0 sigma sA1 sA2 sA12 a1 a2 a12)."
  (multiple-value-bind (shape rate) (%gamma-mode-sd 0.5d0 2d0)
    (let* ((a0 (sample (normal 0d0 5d0)))
           (s1 (sample (gamma shape rate))) (s2 (sample (gamma shape rate))) (s12 (sample (gamma shape rate)))
           (a1 ($* s1 (sample (iid (normal 0d0 1d0) np))))
           (a2 ($* s2 (sample (iid (normal 0d0 1d0) no))))
           (a12 ($* s12 (sample (iid (normal 0d0 1d0) (* np no)))))
           (sg (sample (uniform-continuous 0.01d0 10d0))))
      (observe (normal ($+ a0 ($gather a1 pidx) ($gather a2 oidx) ($gather a12 cidx)) sg) zy)
      ($concat a0 sg s1 s2 s12 a1 a2 a12))))

(defun ch19-twoway-anova (&key (seed 14))
  "Chapter 19: salaries by position and organisation, with their interaction (normal likelihood)."
  (%seed seed)
  (%banner "Chapter 19: two-way ANOVA, salary by position x organisation (Salary.csv)")
  (multiple-value-bind (org pos salary) (%cols "Salary.csv" "Org" "Pos" "Salary")
    (multiple-value-bind (pc plevels) (codes pos)
      (multiple-value-bind (oc olevels) (codes org)
        (multiple-value-bind (zy my sy) (%zscore-vec salary)
          (let* ((np (length plevels)) (no (length olevels)) (n (length salary))
                 (cidx (%index-vec (mapcar (lambda (p o) (+ (* p no) o)) pc oc)))
                 (s (doquery :nuts 'anova-two-way (list zy (%index-vec pc) (%index-vec oc) cidx np no)
                             :samples 500 :burn-in 500 :gradient :vector-reverse-mode))
                 (rows-of (loop :for p :below np
                                :collect (loop :for i :below n :when (= (nth i pc) p) :collect (nth i oc))))
                 (marg
                   (mapcar (lambda (v)
                             (loop :for p :below np
                                   :collect (let ((rows (nth p rows-of)))
                                             (+ (* sy (+ (aref v 0) (aref v (+ 5 p))
                                                         (/ (loop :for o :in rows
                                                                  :sum (+ (aref v (+ 5 np o)) (aref v (+ 5 np no (+ (* p no) o)))))
                                                            (length rows))))
                                                my))))
                           s)))
            (format t "  ~d salaries, ~d positions, ~d organisations, ~d occupied cells~%"
                    n np no (length (remove-duplicates (coerce cidx 'list))))
            (format t "~%  salary by position: sample mean   posterior mean (model-based marginal)   95% HDI~%")
            (loop :for p :below np :for name :in plevels
                  :do (let ((xs (%column-of marg p)))
                       (format t "    ~4a ~13d ~22d   ~a~%" name
                               (round (%mean (loop :for c :in pc :for v :in salary :when (= c p) :collect v)))
                               (round (%mean xs))
                               (multiple-value-bind (lo hi) (hpd-interval xs 0.95d0) (format nil "[~d, ~d]" (round lo) (round hi))))))
            (let* ((i-ft1 (position "FT1" plevels :test #'string=)) (i-ft3 (position "FT3" plevels :test #'string=))
                   (d (mapcar (lambda (m) (- (nth i-ft1 m) (nth i-ft3 m))) marg)))
              (format t "~%  FT1 - FT3: mean ~d  95% HDI ~a  P(> 0) = ~,3f~%" (round (%mean d))
                      (multiple-value-bind (lo hi) (hpd-interval d 0.95d0) (format nil "[~d, ~d]" (round lo) (round hi)))
                      (%frac #'plusp d)))
            (format t "~%  sigma_A1 (positions) ~,2f   sigma_A2 (organisations) ~,2f   sigma_A12 (interaction) ~,2f   (standardised units)~%"
                    (%mean (mapcar (lambda (v) (aref v 2)) s)) (%mean (mapcar (lambda (v) (aref v 3)) s))
                    (%mean (mapcar (lambda (v) (aref v 4)) s)))
            (format t "  residual scale ~,2f (standardised units)~%" (%mean (mapcar (lambda (v) (aref v 1)) s)))
            (%check "the model-based salary of every position is within 2% of its sample mean"
                    (loop :for p :below np
                          :always (let ((sm (%mean (loop :for c :in pc :for v :in salary :when (= c p) :collect v))))
                                   (%near (%mean (%column-of marg p)) sm (* 0.02d0 sm)))))
            s))))))


;;; ------------------------------------------------------------------
;;; Chapter 20: logistic regression (HtWtData110.csv): sex from height and weight.

(defquery logistic-model (zh zw male)
  "male ~ flip(sigmoid(b0 + b1 zh + b2 zw)); b ~ normal(0, 2).  Returns (b0 b1 b2)."
  (let* ((b0 (sample (normal 0d0 2d0))) (b1 (sample (normal 0d0 2d0))) (b2 (sample (normal 0d0 2d0))))
    (observe (flip ($sigmoid ($+ b0 ($* b1 zh) ($* b2 zw)))) male)
    (list b0 b1 b2)))

(defun %logistic-ml (columns y)
  "Maximum-likelihood coefficients (intercept first) by Newton's method."
  (let* ((k (1+ (length columns))) (b (make-list k :initial-element 0d0))
         (rows (apply #'mapcar (lambda (&rest xs) (cons 1d0 xs)) columns)))
    (dotimes (it 25 b)
      (let ((grad (make-list k :initial-element 0d0))
            (hess (loop :repeat k :collect (make-list k :initial-element 0d0))))
        (loop :for r :in rows :for yi :in y
              :do (let* ((p (/ 1d0 (+ 1d0 (exp (- (loop :for bj :in b :for x :in r :sum (* bj x)))))))
                        (w (* p (- 1d0 p))))
                   (loop :for x :in r :for g :on grad :do (incf (car g) (* x (- yi p))))
                   (loop :for hrow :in hess :for xi :in r
                         :do (loop :for h :on hrow :for xj :in r :do (incf (car h) (* w xi xj))))))
        (setf b (mapcar #'+ b (%gauss-solve hess grad)))))))

(defun ch20-logistic-regression (&key (seed 15))
  "Chapter 20.1: the probability that a person is male, from height and weight."
  (%seed seed)
  (%banner "Chapter 20: logistic regression, sex from height and weight (HtWtData110.csv)")
  (multiple-value-bind (male h w) (%cols "HtWtData110.csv" "male" "height" "weight")
    (multiple-value-bind (zh mh sh) (%zscore-vec h)
      (multiple-value-bind (zw mw sw) (%zscore-vec w)
        (let* ((s (doquery :nuts 'logistic-model (list zh zw (%vec male)) :samples 4000 :burn-in 1000
                                                   :gradient :vector-reverse-mode))
               (b1 (mapcar (lambda (r) (/ (second r) sh)) s))
               (b2 (mapcar (lambda (r) (/ (third r) sw)) s))
               (b0 (mapcar (lambda (r) (- (first r) (/ (* (second r) mh) sh) (/ (* (third r) mw) sw))) s))
               (ml (%logistic-ml (list h w) male)))
          (format t "  ~d people, ~d male~%" (length male) (round (reduce #'+ male)))
          (report "posterior (original scale)" (mapcar #'list b0 b1 b2) '("intercept" "per inch" "per pound") :digits 3)
          (format t "~%  maximum likelihood: intercept ~,3f, per inch ~,3f, per pound ~,3f~%" (first ml) (second ml) (third ml))
          (format t "  P(height coefficient > 0) = ~,3f;  P(weight coefficient > 0) = ~,3f~%" (%frac #'plusp b1) (%frac #'plusp b2))
          (dolist (pt '((63 125) (68 160) (70 190)))
            (let ((ps (mapcar (lambda (a b c) (/ 1d0 (+ 1d0 (exp (- (+ a (* b (first pt)) (* c (second pt)))))))) b0 b1 b2)))
              (format t "  P(male | ~d in, ~d lb): mean ~,3f  95% HDI ~a~%" (first pt) (second pt) (%mean ps) (%hdi-string ps))))
          s)))))


;;; ------------------------------------------------------------------
;;; Chapter 21: ordinal probit regression, one group (OrdinalProbitData-1grp-1.csv): 100
;;; ratings on a 1-7 scale from a latent normal(mu, sigma) cut at thresholds.

(defun %phi+ (z)
  "Standard normal cdf for Z >= 0 (Abramowitz and Stegun 26.2.17, error below 1e-7)."
  (let* ((tt ($/ 1d0 ($+ 1d0 ($* 0.2316419d0 z))))
         (poly ($* tt ($+ 0.319381530d0
                          ($* tt ($+ -0.356563782d0
                                     ($* tt ($+ 1.781477937d0
                                                ($* tt ($+ -1.821255978d0 ($* tt 1.330274429d0)))))))))))
    ($- 1d0 ($* ($/ ($exp ($* -0.5d0 ($* z z))) (sqrt (* 2d0 pi))) poly))))

(defun %phi (z)
  "Standard normal cdf as a smooth function of nodes."
  (if ($> z 0) (%phi+ z) ($- 1d0 (%phi+ ($- z)))))

(defquery ordinal-probit (counts)
  "Latent y ~ normal(mu, sigma); category k when theta_{k-1} < y <= theta_k.  theta_1 = 1.5
and theta_{K-1} = K - 0.5 are fixed, the others are ordered points in between (a Dirichlet
split of the gap; independent thresholds would not be ordered).  mu ~ normal((K+1)/2, K),
sigma ~ uniform(K/1000, 10 K).  Returns (mu sigma theta_2 ... theta_{K-2})."
  (let* ((kk (length counts))
         (mu (sample (normal (/ (+ kk 1) 2d0) (float kk 1d0))))
         (sg (sample (uniform-continuous (/ kk 1000d0) (* 10d0 kk))))
         (d (sample (dirichlet (make-list (- kk 2) :initial-element 1d0) :vector t)))
         (inner (let ((acc 0d0))
                  (loop :for j :below (- kk 3) :collect (setf acc ($+ acc ($aref d j))))))
         (thetas (append (list 1.5d0)
                         (mapcar (lambda (c) ($+ 1.5d0 ($* (- kk 2d0) c))) inner)
                         (list (- kk 0.5d0))))
         (cdfs (mapcar (lambda (th) (%phi ($/ ($- th mu) sg))) thetas))
         (probs (loop :for k :below kk
                      :collect (cond ((= k 0) (first cdfs))
                                    ((= k (1- kk)) ($- 1d0 (car (last cdfs))))
                                    (t ($- (nth k cdfs) (nth (1- k) cdfs)))))))
    (%potential (reduce #'$+ (mapcar (lambda (c p) ($* c ($log ($+ p 1d-12)))) counts probs)))
    (append (list mu sg) (rest (butlast thetas)))))

(defun ch21-ordinal-probit (&key (seed 17))
  "Chapter 21: a latent-normal model for 100 ratings on a 1-7 scale."
  (%seed seed)
  (%banner "Chapter 21: ordinal probit, one group (OrdinalProbitData-1grp-1.csv)")
  (let* ((y (%cols "OrdinalProbitData-1grp-1.csv" "Y")) (n (length y)) (kk 7)
         (counts (loop :for c :from 1 :to kk :collect (float (count c y :key #'round) 1d0))))
    (format t "  check: standard normal cdf at 1.96 is ~,7f (exact 0.9750021)~%"
            (let ((z (%phi 1.96d0))) (if (numberp z) z (vipassana::node-value z))))
    (format t "  counts of the ratings 1..7: ~{~d~^ ~}~%" (mapcar #'round counts))
    (let* ((s (doquery :nuts 'ordinal-probit (list counts) :samples 3000 :burn-in 1500))
           (mu-m (%mean (%column-of s 0))) (sg-m (%mean (%column-of s 1))))
      (report "posterior" s (append '("mu" "sigma") (loop :for j :from 2 :to (- kk 2) :collect (format nil "theta[~d]" j)))
              :digits 3)
      (format t "~%  rating   data share   posterior-mean model~%")
      (let* ((th (append (list 1.5d0) (loop :for j :below (- kk 3) :collect (%mean (%column-of s (+ 2 j)))) (list (- kk 0.5d0))))
             (cdf (lambda (z) (let ((v (%phi (%d z)))) (if (numberp v) v (vipassana::node-value v)))))
             (cs (mapcar (lambda (t0) (funcall cdf (/ (- t0 mu-m) sg-m))) th)))
        (loop :for k :from 1 :to kk
              :do (format t "  ~6d ~11,3f ~14,3f~%" k (/ (nth (1- k) counts) n)
                         (cond ((= k 1) (first cs)) ((= k kk) (- 1 (car (last cs)))) (t (- (nth (1- k) cs) (nth (- k 2) cs)))))))
      s)))


;;; ------------------------------------------------------------------
;;; Chapter 22: Poisson exponential ANOVA for a contingency table (HairEyeColor.csv): hair colour x
;;; eye colour counts, as a log-linear model with an interaction.

(defquery poisson-table (counts ridx cidx cellidx nr nc)
  "counts ~ poisson(exp(a0 + a_row + b_col + ab_cell)); each family of deflections is its
sigma times standard-normal z; a0 ~ normal(log mean count, 5), the three sigmas ~ gamma with
mode 1 and sd 2.  Returns (a0 sA sB sAB a_1.. b_1.. ab_11 ...)."
  (multiple-value-bind (shape rate) (%gamma-mode-sd 1d0 2d0)
    (let* ((a0 (sample (normal (log (/ (reduce #'+ counts) (length counts))) 5d0)))
           (s1 (sample (gamma shape rate))) (s2 (sample (gamma shape rate))) (s12 (sample (gamma shape rate)))
           (a ($* s1 (sample (iid (normal 0d0 1d0) nr))))
           (b ($* s2 (sample (iid (normal 0d0 1d0) nc))))
           (ab ($* s12 (sample (iid (normal 0d0 1d0) (* nr nc))))))
      (observe (poisson ($exp ($+ a0 ($gather a ridx) ($gather b cidx) ($gather ab cellidx)))) counts)
      ($concat a0 s1 s2 s12 a b ab))))

(defun ch22-contingency-table (&key (seed 18))
  "Chapter 22: are hair and eye colour independent?  The interaction scale and an odds ratio,
checked against the table's own odds ratio."
  (%seed seed)
  (%banner "Chapter 22: Poisson regression for a contingency table (HairEyeColor.csv)")
  (multiple-value-bind (hair eye count) (%cols "HairEyeColor.csv" "Hair" "Eye" "Count")
    (multiple-value-bind (hc hlev) (codes hair)
      (multiple-value-bind (ec elev) (codes eye)
        (let* ((nr (length hlev)) (nc (length elev))
               (cellidx (%index-vec (mapcar (lambda (h e) (+ (* h nc) e)) hc ec)))
               (s (doquery :nuts 'poisson-table (list (%vec count) (%index-vec hc) (%index-vec ec) cellidx nr nc)
                           :samples 3000 :burn-in 1500 :gradient :vector-reverse-mode))
               (cell (lambda (h e) (loop :for hh :in hc :for ee :in ec :for c :in count
                                         :when (and (= hh h) (= ee e)) :return c))))
          (format t "  ~d people in a ~d x ~d table (hair: ~{~a~^, ~}; eye: ~{~a~^, ~})~%"
                  (round (reduce #'+ count)) nr nc hlev elev)
          (format t "  interaction scale sigma_AB: mean ~,2f, 95% HDI ~a   (0 would mean independence)~%"
                  (%mean (mapcar (lambda (v) (aref v 3)) s)) (%hdi-string (mapcar (lambda (v) (aref v 3)) s)))
          ;; log odds ratio of (Blond vs Black hair) x (Blue vs Brown eyes)
          (let* ((h1 (position "Blond" hlev :test #'string=)) (h0 (position "Black" hlev :test #'string=))
                 (e1 (position "Blue" elev :test #'string=)) (e0 (position "Brown" elev :test #'string=))
                 (ab (lambda (v h e) (aref v (+ 4 nr nc (+ (* h nc) e)))))
                 (lor (mapcar (lambda (v) (- (+ (funcall ab v h1 e1) (funcall ab v h0 e0))
                                             (+ (funcall ab v h1 e0) (funcall ab v h0 e1))))
                              s))
                 (data-lor (log (/ (* (funcall cell h1 e1) (funcall cell h0 e0))
                                   (* (funcall cell h1 e0) (funcall cell h0 e1))))))
            (format t "  log odds ratio, Blond vs Black hair, Blue vs Brown eyes:  posterior mean ~,3f  95% HDI ~a;  the table's own value ~,3f~%"
                    (%mean lor) (%hdi-string lor) data-lor))
          (let ((worst 0d0))
            (loop :for r :below (length count)
                  :do (let* ((h (nth r hc)) (e (nth r ec))
                            (fit (%mean (mapcar (lambda (v)
                                                  (exp (+ (aref v 0) (aref v (+ 4 h)) (aref v (+ 4 nr e))
                                                          (aref v (+ 4 nr nc (+ (* h nc) e))))))
                                                s))))
                       (setf worst (max worst (abs (- fit (nth r count)))))))
            (format t "  largest difference between a fitted cell mean and its count: ~,1f (counts range from ~d to ~d)~%"
                    worst (round (reduce #'min count)) (round (reduce #'max count))))
          s)))))


;;; ------------------------------------------------------------------
;;; Chapter 18.3: two groups, as a two-group ANOVA and in place of the NHST t test.  Smart drug vs
;;; placebo (TwoGroupIQ.csv).
;;; A robust model: a t likelihood with a separate mean and
;;; scale per group and one normality parameter nu.

(defquery two-group-t (ys gidx ymean ysd robust)
  "Returns (mu_0 mu_1 sigma_0 sigma_1 nu).  Broad priors: mu_g ~ normal(mean y,
100 sd y), sigma_g ~ uniform(sd y / 1000, 1000 sd y), nu - 1 ~ exponential(1/29).
With ROBUST false the likelihood is normal (nu is then not used and is returned as 0)."
  (let* ((mu (sample (iid (normal ymean (* 100d0 ysd)) 2)))
         (sg (sample (iid (uniform-continuous (/ ysd 1000d0) (* 1000d0 ysd)) 2)))
         (m ($gather mu gidx)) (s ($gather sg gidx)))
    (if robust
        (let ((nu ($+ 1d0 (sample (exponential (/ 1d0 29d0))))))
          (observe (student-t nu m s) ys)
          (list ($aref mu 0) ($aref mu 1) ($aref sg 0) ($aref sg 1) nu))
        (progn (observe (normal m s) ys)
               (list ($aref mu 0) ($aref mu 1) ($aref sg 0) ($aref sg 1) 0d0)))))

(defun ch18-two-groups (&key (seed 8))
  "Chapter 18.3: does the smart drug raise IQ?  Robust (t) and normal models are fitted
and compared with LOO; effect size is (mu_1 - mu_0) / sqrt((sigma_0^2 + sigma_1^2) / 2)."
  (%seed seed)
  (%banner "Chapter 18: two groups, smart drug vs placebo (TwoGroupIQ.csv)")
  (multiple-value-bind (scores groups) (%cols "TwoGroupIQ.csv" "Score" "Group")
    (let* ((levels (sort (remove-duplicates groups :test #'string=) #'string<)) ; Placebo, Smart Drug
           (gidx (%index-vec (mapcar (lambda (g) (position g levels :test #'string=)) groups)))
           (ys (%vec scores)) (ymean (%mean scores)) (ysd (%sd scores))
           (fits '()))
      (format t "  groups: ~{~a~^, ~}; sample means ~{~,2f~^, ~}; sample sds ~{~,2f~^, ~}~%" levels
              (loop :for g :in levels :collect (%mean (loop :for s :in scores :for gg :in groups :when (string= g gg) :collect s)))
              (loop :for g :in levels :collect (%sd (loop :for s :in scores :for gg :in groups :when (string= g gg) :collect s))))
      (dolist (robust '(t nil))
        (multiple-value-bind (s st)
            (doquery :nuts 'two-group-t (list ys gidx ymean ysd robust)
                     :samples 4000 :burn-in 1500 :pointwise t :gradient :vector-reverse-mode)
          (push (cons robust st) fits)
          (format t "~%  ~a likelihood~%" (if robust "t (robust)" "normal"))
          (let ((names (append (mapcar (lambda (l) (format nil "mu[~a]" l)) levels)
                               (mapcar (lambda (l) (format nil "sigma[~a]" l)) levels)
                               (and robust '("nu")))))
            (report "" (if robust s (mapcar (lambda (r) (subseq r 0 4)) s)) names :digits 2))
          (let* ((mu0 (%column-of s 0)) (mu1 (%column-of s 1))
                 (s0 (%column-of s 2)) (s1 (%column-of s 3))
                 (diff (mapcar #'- mu1 mu0))
                 (eff (mapcar (lambda (d a b) (/ d (sqrt (/ (+ (* a a) (* b b)) 2)))) diff s0 s1)))
            (format t "    mu[1] - mu[0]   mean ~,2f  95% HDI ~a  P(> 0) = ~,3f~%" (%mean diff) (%hdi-string diff) (%frac #'plusp diff))
            (format t "    effect size     mean ~,3f  95% HDI ~a~%" (%mean eff) (%hdi-string eff))
            (when robust
              (let ((lnu (mapcar (lambda (r) (log (fifth r) 10)) s)))
                (format t "    log10(nu)       mean ~,3f  95% HDI ~a   (small nu = heavy tails)~%" (%mean lnu) (%hdi-string lnu)))))))
      (let ((lt (loo (cdr (assoc t fits)))) (ln (loo (cdr (assoc nil fits)))))
        (multiple-value-bind (d se) (elpd-difference lt ln)
          (format t "~%  LOO: elpd(t) ~,2f, elpd(normal) ~,2f; difference (t - normal) ~,2f (se ~,2f)~%"
                  (getf lt :elpd-loo) (getf ln :elpd-loo) d se)))
      (values))))


;;; ------------------------------------------------------------------
;;; Chapter 23: tools in the trunk.  Burn-in and thinning (23.2), three ways to find a highest density
;;; interval (23.3) and reparameterization of probability distributions (23.4).

(defun %hdi-of-density (density-fn lo hi &optional (mass 0.95d0) (m 20001))
  "The HDI of a unimodal density given as a function on (LO, HI): lower the water level until the region
above it holds MASS.  (values lo hi)."
  (let* ((grid (make-array m :element-type 'double-float)) (d (make-array m :element-type 'double-float)) (tot 0d0))
    (dotimes (i m)
      (setf (aref grid i) (+ lo (* (- hi lo) (/ (+ i 0.5d0) m))) (aref d i) (funcall density-fn (aref grid i)))
      (incf tot (aref d i)))
    (let ((low 0d0) (high (reduce #'max d)))
      (dotimes (it 80)
        (let* ((level (/ (+ low high) 2)) (inside (loop :for v :across d :when (>= v level) :sum v)))
          (if (>= (/ inside tot) mass) (setf low level) (setf high level))))
      (let ((first nil) (last nil))
        (dotimes (i m) (when (>= (aref d i) low) (unless first (setf first i)) (setf last i)))
        (values (aref grid first) (aref grid last))))))

(defun ch23-tools (&key (seed 16))
  (%seed seed)
  (%banner "Chapter 23: burn-in and thinning, HDIs three ways, reparameterization")
  ;; 23.2 burn-in and thinning
  (let* ((flips (%flips)) (n (length flips)) (z (reduce #'+ flips)) (exact (/ (+ 1d0 z) (+ 2d0 n)))
         (chain (%metropolis-coin z n 1d0 1d0 30000 0.04d0 0.95d0))
         (early (%mean (subseq chain 0 20))) (burned (nthcdr 500 chain))
         (thin (loop :for x :in burned :for i :from 0 :when (zerop (mod i 10)) :collect x))
         (ess-full (effective-sample-size burned)) (ess-thin (effective-sample-size thin)))
    (format t "  23.2  chain started at theta = 0.95, posterior mean ~,4f~%" exact)
    (format t "    mean of the first 20 steps ~,4f;  mean after discarding 500 steps ~,4f~%" early (%mean burned))
    (format t "    effective sample size: all ~d kept steps ~,0f;  every 10th step (~d values) ~,0f~%"
            (length burned) ess-full (length thin) ess-thin)
    (%check "the early part of the chain is biased by the starting value; after burn-in it is not"
            (and (> (abs (- early exact)) 0.2d0) (%near (%mean burned) exact 0.01d0)))
    (%check "thinning does not add information: the thinned chain's effective size is no larger"
            (<= ess-thin (* 1.05d0 ess-full)))
    ;; 23.3 HDI of a grid approximation, of an MCMC sample and of a function
    (let ((a (+ 1d0 z)) (b (+ 1d0 (- n z))))
      (multiple-value-bind (g-lo g-hi) (%beta-hdi a b)
        (multiple-value-bind (s-lo s-hi) (hpd-interval (loop :repeat 40000 :collect (draw (beta a b))) 0.95d0)
          (multiple-value-bind (f-lo f-hi) (%hdi-of-density (lambda (th) (%beta-pdf th a b)) 0d0 1d0)
            (format t "~%  23.3  95% HDI of Beta(~d, ~d):  grid [~,4f, ~,4f]   sample [~,4f, ~,4f]   density function [~,4f, ~,4f]~%"
                    (round a) (round b) g-lo g-hi s-lo s-hi f-lo f-hi)
            (%check "the three HDIs agree" (and (%near g-lo f-lo 0.002d0) (%near g-hi f-hi 0.002d0)
                                                (%near g-lo s-lo 0.01d0) (%near g-hi s-hi 0.01d0)))))))
    ;; 23.4 reparameterization
    (format t "~%  23.4  a beta distribution in terms of its mode omega and concentration kappa: a = omega (kappa - 2) + 1~%")
    (let ((worst 0d0))
      (dolist (ok '((0.25d0 5d0) (0.5d0 12d0) (0.8d0 50d0) (0.1d0 30d0)))
        (multiple-value-bind (a b) (%omega-kappa (first ok) (second ok))
          (multiple-value-bind (g p) (%beta-grid a b 20000)
            (let* ((mode (aref g (position (reduce #'max p) p))))
              (setf worst (max worst (abs (- mode (first ok)))))
              (format t "    omega ~4,2f, kappa ~4,0f -> Beta(~,2f, ~,2f); the density peaks at ~,4f~%" (first ok) (second ok) a b mode)))))
      (%check "the density of Beta(omega (kappa - 2) + 1, (1 - omega) (kappa - 2) + 1) peaks at omega" (< worst 1d-3)))
    ;; a change of variable: phi = logit(theta) for theta ~ Beta(2, 3) has density p(theta) theta (1 - theta)
    (let* ((sig (lambda (x) (/ 1d0 (+ 1d0 (exp (- x))))))
           (m 20000) (dphi (/ 2d0 m))
           (via-phi (loop :for i :below m
                          :sum (let* ((phi (+ -1d0 (* dphi (+ i 0.5d0)))) (th (funcall sig phi)))
                                (* dphi (%beta-pdf th 2d0 3d0) th (- 1d0 th)))))
           (via-theta (let ((lo (funcall sig -1d0)) (hi (funcall sig 1d0)) (dt 0d0))
                        (setf dt (/ (- hi lo) m))
                        (loop :for i :below m :sum (* dt (%beta-pdf (+ lo (* dt (+ i 0.5d0))) 2d0 3d0)))))
           (sim (%frac (lambda (th) (< -1d0 (log (/ th (- 1d0 th))) 1d0)) (loop :repeat 40000 :collect (draw (beta 2d0 3d0))))))
      (format t "  P(-1 < logit(theta) < 1) for theta ~~ Beta(2, 3): from the density of phi ~,4f, from the density of theta ~,4f, by simulation ~,4f~%"
              via-phi via-theta sim)
      (%check "the transformed density, with its Jacobian theta (1 - theta), gives the same probability"
              (and (%near via-phi via-theta 1d-4) (%near sim via-theta 0.01d0))))
    (values)))

;;; ------------------------------------------------------------------
;;; Everything

(defun run-all ()
  "Run every example in the order of the book, print the time each took and how many checks failed.
Returns the number of failed checks."
  (setf *failed* 0)
  (let ((t0 (get-internal-real-time)))
    (dolist (f '(ch05-exact-beta-binomial ch06-grid-approximation ch07-metropolis ch08-two-proportions
                 ch09-single-coin ch09-two-coins ch09-therapeutic-touch ch09-multiple-mints
                 ch10-pseudopriors ch11-stopping-rules ch12-rope ch12-two-priors ch13-sample-size
                 ch15-single-group ch15-repeated-measures ch16-simple-regression ch16-repeated-measures
                 ch17-multiple-regression ch18-oneway-anova ch18-two-groups ch19-heterogeneous-variance
                 ch19-twoway-anova ch20-logistic-regression ch21-ordinal-probit ch22-contingency-table
                 ch23-tools))
      (let ((start (get-internal-real-time)))
        (funcall f)
        (format t "~%  [~(~a~) took ~,1f s]~%" f
                (/ (- (get-internal-real-time) start) (float internal-time-units-per-second 1d0)))))
    (format t "~%~%~d check~:p failed; ~,0f seconds~%" *failed*
            (/ (- (get-internal-real-time) t0) (float internal-time-units-per-second 1d0))))
  *failed*)
