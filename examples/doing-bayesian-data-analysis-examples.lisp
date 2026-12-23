;;;; doing-bayesian-data-analysis-examples.lisp
;;;; Examples from "Doing Bayesian Data Analysis" (Kruschke, 2nd ed.) written
;;;; with #:vipassana.  The data are the book's own files (from the book's web
;;;; site), read from the directory dbda-data/ next to this file.
;;;;
;;;;   (load "vipassana.lisp")                 ; or (asdf:load-system :vipassana)
;;;;   (load "examples/doing-bayesian-data-analysis-examples.lisp")
;;;;   (vipassana-dbda:run-all)            ; everything, a few minutes
;;;;   (vipassana-dbda:ch09-therapeutic-touch)  ; or one example at a time
;;;;
;;;; Every example is a function that prints a summary, with a check against an
;;;; exact or independent result where one exists (conjugate posterior, least
;;;; squares, maximum likelihood), and returns its samples.  The models follow
;;;; the book's: the same likelihoods, the same priors and the same
;;;; standardisation of the data.  They are not line-by-line translations: the
;;;; book's JAGS/Stan programs are replaced by Vipassana queries and the
;;;; samplers are Vipassana's (NUTS unless said otherwise).

(defpackage #:vipassana-dbda
  (:use #:common-lisp
        #:vipassana)
  (:export #:run-all
           #:ch06-coin
           #:ch07-metropolis
           #:ch09-two-coins
           #:ch09-therapeutic-touch
           #:ch09-baseball
           #:ch10-model-comparison
           #:ch12-rope
           #:ch16-two-group-iq
           #:ch17-simple-regression
           #:ch17-hierarchical-regression
           #:ch18-multiple-regression
           #:ch19-oneway-anova
           #:ch19-heterogeneous-variance
           #:ch20-twoway-anova
           #:ch21-logistic-regression
           #:ch22-softmax-regression
           #:ch23-ordinal-probit
           #:ch24-poisson-contingency
           #:read-csv
           #:*data-directory*))

(in-package #:vipassana-dbda)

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
;;; Chapters 5-8: a coin with a beta prior (z15N50.csv: 50 flips, 15 heads)

(defquery coin-model (flips a b)
  "Bernoulli likelihood, beta(A, B) prior; FLIPS is a list of 0 and 1.  Returns theta."
  (let ((theta (sample (beta a b))))
    (dolist (y flips) (observe (flip theta) (= y 1)))
    theta))

(defun %grid-posterior (log-prior-fn log-lik-fn &key (n 1001) (lo 1d-6) (hi (- 1d0 1d-6)))
  "Grid approximation as in the book's BernGrid: (values grid posterior-probabilities)."
  (let* ((grid (loop :for i :below n :collect (+ lo (* (- hi lo) (/ i (float (1- n) 1d0))))))
         (lw (mapcar (lambda (th) (+ (funcall log-prior-fn th) (funcall log-lik-fn th))) grid))
         (m (reduce #'max lw))
         (w (mapcar (lambda (x) (exp (- x m))) lw))
         (tot (reduce #'+ w)))
    (values grid (mapcar (lambda (x) (/ x tot)) w))))

(defun %grid-hdi (grid probs &optional (mass 0.95d0))
  "The 95% HDI of a unimodal grid posterior: the highest-probability points holding MASS."
  (let ((acc 0d0) (lo nil) (hi nil))
    (dolist (pr (sort (mapcar #'cons probs grid) #'> :key #'car))
      (when (>= acc mass) (return))
      (incf acc (car pr))
      (setf lo (if lo (min lo (cdr pr)) (cdr pr)) hi (if hi (max hi (cdr pr)) (cdr pr))))
    (values lo hi)))

(defun ch06-coin (&key (a 1d0) (b 1d0) (seed 1))
  "Chapter 6: the posterior of a coin's bias, exactly, by grid approximation (the
book's BernGrid) and by four of Vipassana's samplers; with the marginal likelihood."
  (%seed seed)
  (%banner (format nil "Chapter 6: coin bias, beta(~,1f, ~,1f) prior, 15 heads in 50 flips" a b))
  (multiple-value-bind (header rows) (read-csv "z15N50.csv")
    (let* ((flips (mapcar (lambda (x) (round x)) (column "y" header rows)))
           (n (length flips)) (z (reduce #'+ flips))
           (pa (+ a z)) (pb (+ b (- n z)))
           (exact-mean (/ pa (+ pa pb)))
           (exact-sd (sqrt (/ (* pa pb) (* (expt (+ pa pb) 2) (+ pa pb 1)))))
           (log-z (- (log-beta pa pb) (log-beta a b))))
      (format t "  exact:  Beta(~,1f, ~,1f), mean ~,4f, sd ~,4f, log marginal likelihood ~,4f~%"
              pa pb exact-mean exact-sd log-z)
      (multiple-value-bind (grid pr)
          (%grid-posterior (lambda (th) (- (+ (* (1- a) (log th)) (* (1- b) (log (- 1d0 th)))) (log-beta a b)))
                           (lambda (th) (+ (* z (log th)) (* (- n z) (log (- 1d0 th))))))
        (multiple-value-bind (lo hi) (%grid-hdi grid pr)
          (format t "  grid:   mean ~,4f, 95% HDI [~,4f, ~,4f]~%"
                  (reduce #'+ (mapcar #'* grid pr)) lo hi)))
      (let (nuts-samples)
        (dolist (alg '(:nuts :gibbs :lmh))
          (multiple-value-bind (s st) (doquery alg 'coin-model (list flips a b)
                                               :samples (if (eq alg :lmh) 20000 5000) :burn-in 1000)
            (when (eq alg :nuts) (setf nuts-samples s))
            (multiple-value-bind (lo hi) (hpd-interval s 0.95d0)
              (format t "  ~6a mean ~,4f, sd ~,4f, 95% HDI [~,4f, ~,4f], ESS ~d~@[  (~a conjugate updates)~]~%"
                      (format nil "~(~a~):" alg) (%mean s) (%sd s) lo hi (round (effective-sample-size s))
                      (and (eq alg :gibbs) (getf st :conjugate-updates))))))
        (multiple-value-bind (s st) (doquery :tsmc 'coin-model (list flips a b) :particles 2000)
          (format t "  tsmc:   mean ~,4f, sd ~,4f, log marginal likelihood ~,4f (exact ~,4f)~%"
                  (%mean s) (%sd s) (getf st :log-evidence) log-z))
        nuts-samples))))

;;; Chapter 7: the Metropolis algorithm written out (BernMetropolisTemplate), to
;;; show what the proposal width does.  The target is the posterior of the coin.

(defun %log-post-coin (theta z n a b)
  (if (<= 0d0 theta 1d0)
      (if (or (and (zerop theta) (> (+ z a -1) 0)) (and (= theta 1d0) (> (+ (- n z) b -1) 0)))
          nil
          (+ (* (+ z a -1) (log (max theta 1d-300))) (* (+ (- n z) b -1) (log (max (- 1d0 theta) 1d-300)))))
      nil))

(defun ch07-metropolis (&key (proposal-sds '(0.02d0 0.2d0 2d0)) (steps 50000) (seed 2))
  "Chapter 7: a random-walk Metropolis sampler for the coin posterior, with three
proposal widths.  Too narrow and the chain crawls (high autocorrelation, low
effective sample size); too wide and most proposals are rejected."
  (%seed seed)
  (%banner "Chapter 7: Metropolis algorithm, coin posterior with proposal widths")
  (multiple-value-bind (header rows) (read-csv "z15N50.csv")
    (let* ((flips (mapcar #'round (column "y" header rows)))
           (n (length flips)) (z (reduce #'+ flips)) (a 1d0) (b 1d0)
           (exact (/ (+ a z) (+ a b n))))
      (format t "  exact posterior mean ~,4f~%" exact)
      (dolist (sd proposal-sds)
        (let ((theta 0.5d0) (acc 0) (chain '()))
          (dotimes (i steps)
            (let* ((prop (+ theta (* sd (draw (normal 0 1)))))
                   (lp-new (%log-post-coin prop z n a b))
                   (lp-old (%log-post-coin theta z n a b)))
              (when (and lp-new (or (>= lp-new lp-old) (< (log (random 1d0)) (- lp-new lp-old))))
                (setf theta prop) (incf acc)))
            (push theta chain))
          (setf chain (nreverse chain))
          (let ((kept (nthcdr 1000 chain)))
            (format t "  proposal sd ~5,2f: acceptance ~4,2f, mean ~,4f, ESS ~6d of ~d~%"
                    sd (/ acc (float steps 1d0)) (%mean kept) (round (effective-sample-size kept)) (length kept))))))))

;;; Chapter 12: the HDI and a region of practical equivalence

(defun ch12-rope (&key (rope '(0.45d0 0.55d0)) (seed 3))
  "Chapter 12: the decision rule with a ROPE.  Reject a value if the 95% HDI lies
outside its ROPE, accept it if the HDI lies inside, otherwise withhold judgment."
  (%seed seed)
  (%banner "Chapter 12: HDI and ROPE for the coin bias (null value 0.5)")
  (multiple-value-bind (header rows) (read-csv "z15N50.csv")
    (let* ((all (mapcar #'round (column "y" header rows))))
      (dolist (n '(10 20 50))
        (let* ((flips (subseq all 0 n))
               (s (doquery :nuts 'coin-model (list flips 1d0 1d0) :samples 4000 :burn-in 500)))
          (multiple-value-bind (lo hi) (hpd-interval s 0.95d0)
            (format t "  first ~2d flips (~2d heads): 95% HDI [~,3f, ~,3f], P(in ROPE) = ~,3f  -> ~a~%"
                    n (reduce #'+ flips) lo hi (prob-in s (first rope) (second rope))
                    (cond ((or (> lo (second rope)) (< hi (first rope))) "reject 0.5")
                          ((and (>= lo (first rope)) (<= hi (second rope))) "accept 0.5")
                          (t "withhold judgment")))))))))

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

(defun ch09-two-coins (&key (seed 4))
  "Chapter 9.2: two coins from the same mint (z6N8z2N7.csv: 6 heads in 8 flips and
2 in 7), with the mint's bias omega and concentration kappa estimated too."
  (%seed seed)
  (%banner "Chapter 9: two coins from one mint")
  (multiple-value-bind (names zs ns) (%subject-counts "z6N8z2N7.csv" "s" "y")
    (format t "  ~{~a~^, ~}: ~{~a~^, ~} heads of ~{~a~^, ~}~%" names zs ns)
    (let ((s (doquery :nuts 'hier-binomial (list zs ns 2d0 2d0 0.5d0 0.5d0)
                      :samples 8000 :burn-in 2000)))
      (report "posterior" s (append '("omega" "kappa") (mapcar (lambda (n) (format nil "theta[~a]" n)) names)))
      (format t "    P(theta[~a] > theta[~a]) = ~,3f;  shrinkage: raw ~,3f -> ~,3f and ~,3f -> ~,3f~%"
              (first names) (second names)
              (/ (count-if (lambda (r) (> (third r) (fourth r))) s) (float (length s) 1d0))
              (/ (first zs) (float (first ns) 1d0)) (%mean (%column-of s 2))
              (/ (second zs) (float (second ns) 1d0)) (%mean (%column-of s 3)))
      s)))

(defun ch09-therapeutic-touch (&key (seed 5))
  "Chapter 9.3: therapeutic touch.  28 practitioners each try 10 times to say which
of their hands is near the experimenter's; chance performance is 0.5."
  (%seed seed)
  (%banner "Chapter 9: therapeutic touch, 28 practitioners")
  (multiple-value-bind (names zs ns) (%subject-counts "TherapeuticTouchData.csv" "s" "y")
    (multiple-value-bind (chains stats)
        (doquery-chains :nuts 'hier-binomial (list zs ns 1d0 1d0 0.05d0 0.05d0)
                        :chains 4 :samples 3000 :burn-in 1000)
      (declare (ignore stats))
      (summarize-chains chains :names (append '("omega" "kappa") (mapcar (lambda (n) (format nil "theta[~a]" n)) names))
                               :triangle nil)
      (let* ((s (apply #'append chains))
             (th (lambda (i) (%column-of s (+ i 2)))))
        (format t "~%  ~a   raw    posterior mean   (shrinkage towards omega = ~,3f)~%" "subject" (%mean (%column-of s 0)))
        (loop :for name :in names :for z :in zs :for n :in ns :for i :from 0
              :when (member i '(0 1 2 13 26 27))
                :do (format t "  ~7a ~5,2f   ~8,3f~%" name (/ z (float n 1d0)) (%mean (funcall th i))))
        (let ((best (position (reduce #'max zs) zs)) (worst (position (reduce #'min zs) zs)))
          (format t "~%  The best (~a, ~d/10) and the worst (~a, ~d/10) practitioners: P(theta_best > theta_worst) = ~,3f~%"
                  (nth best names) (nth best zs) (nth worst names) (nth worst zs)
                  (/ (count-if #'plusp (mapcar #'- (funcall th best) (funcall th worst))) (float (length s) 1d0))))
        (format t "  P(omega in [0.45, 0.55]) = ~,3f;  95% HDI of omega: [~,3f, ~,3f]~%"
                (prob-in (%column-of s 0) 0.45d0 0.55d0)
                (hpd-interval (%column-of s 0) 0.95d0) (nth-value 1 (hpd-interval (%column-of s 0) 0.95d0)))
        s))))

(defquery hier-batting (pos-index zs ns n-pos)
  "Chapter 9.5: batting averages.  Player i plays position c(i); theta_i ~ beta(omega_c
(kappa_c - 2) + 1, (1 - omega_c)(kappa_c - 2) + 1), omega_c ~ beta(omega (kappa - 2) + 1,
(1 - omega)(kappa - 2) + 1), omega ~ beta(1, 1), kappa - 2 ~ gamma(0.1, 0.1),
kappa_c - 2 ~ gamma(0.01, 0.01).  POS-INDEX holds the 0-based position code of each
player; ZS and NS are double-float vectors of hits and at-bats.  The position
parameters are vectors and $GATHER spreads them over the players, so the 948 thetas
and their binomial likelihood are each one vector operation.  Returns (omega kappa
omega_1 ... omega_P)."
  (let* ((omega (sample (beta 1d0 1d0)))
         (km2   (sample (gamma 0.1d0 0.1d0)))
         (a0 ($+ ($* omega km2) 1d0)) (b0 ($+ ($* ($- 1d0 omega) km2) 1d0))
         (omegas (sample (iid (beta a0 b0) n-pos)))
         (kc     (sample (iid (gamma 0.01d0 0.01d0) n-pos)))
         (om ($gather omegas pos-index)) (k ($gather kc pos-index))
         (theta (sample (beta ($+ ($* om k) 1d0) ($+ ($* ($- 1d0 om) k) 1d0)))))
    (observe (binomial ns theta) zs)
    (cons omega (cons ($+ km2 2d0) (loop :for c :below n-pos :collect ($aref omegas c))))))

(defun ch09-baseball (&key (seed 6) (samples 500) (burn-in 500))
  "Chapter 9.5: shrinkage of batting averages (BattingAverage.csv, 948 players, 9
positions) in a three-level model."
  (%seed seed)
  (%banner "Chapter 9: batting averages, 948 players in 9 positions")
  (multiple-value-bind (header rows) (read-csv "BattingAverage.csv")
    (multiple-value-bind (pos-codes pos-names) (codes (column "PriPos" header rows))
      (let* ((zs (%vec (column "Hits" header rows)))
             (ns (%vec (column "AtBats" header rows)))
             (t0 (get-internal-real-time)))
        (multiple-value-bind (s st)
            (doquery :nuts 'hier-batting (list (coerce pos-codes '(simple-array fixnum (*))) zs ns (length pos-names))
                     :samples samples :burn-in burn-in :gradient :vector-reverse-mode)
          (format t "  ~d players; ~,1f s; gradient: ~a~%" (length zs)
                  (/ (- (get-internal-real-time) t0) (float internal-time-units-per-second 1d0))
                  (getf st :gradient))
          (format t "  effective sample size: omega ~d, kappa ~d (one chain of ~d draws; use more samples for the player-level quantities)~%"
                  (round (effective-sample-size (%column-of s 0))) (round (effective-sample-size (%column-of s 1))) samples)
          (report "position-level batting abilities omega_c" s
                  (append '("omega" "kappa") (mapcar (lambda (p) (format nil "omega[~a]" p)) pos-names))
                  :digits 3)
          (let ((pitcher (position "Pitcher" pos-names :test #'string=))
                (catcher (position "Catcher" pos-names :test #'string=)))
            (when (and pitcher catcher)
              (let ((d (mapcar (lambda (r) (- (elt r (+ 2 catcher)) (elt r (+ 2 pitcher)))) s)))
                (multiple-value-bind (lo hi) (hpd-interval d 0.95d0)
                  (format t "~%  Catcher minus pitcher: mean ~,3f, 95% HDI [~,3f, ~,3f], P(> 0) = ~,3f~%"
                          (%mean d) lo hi (/ (count-if #'plusp d) (float (length d) 1d0)))))))
          s)))))

;;; ------------------------------------------------------------------
;;; Chapter 10: model comparison for a coin

(defquery coin-two-models (flips omega0 omega1 kappa)
  "Model index m ~ flip(1/2); theta ~ beta with mode omega0 (m = 0) or omega1 (m = 1)
and concentration KAPPA.  Both thetas are always sampled, the unused one from its
prior (so the pseudo-prior is the prior).  Returns (m theta)."
  (let* ((m (sample (flip 0.5d0)))
         (th0 (sample (beta (+ (* omega0 (- kappa 2)) 1) (+ (* (- 1 omega0) (- kappa 2)) 1))))
         (th1 (sample (beta (+ (* omega1 (- kappa 2)) 1) (+ (* (- 1 omega1) (- kappa 2)) 1))))
         (theta (if m th1 th0)))
    (dolist (y flips) (observe (flip theta) (= y 1)))
    (list (if m 1 0) theta)))

(defquery coin-one-model (flips omega kappa)
  (let ((theta (sample (beta (+ (* omega (- kappa 2)) 1) (+ (* (- 1 omega) (- kappa 2)) 1)))))
    (dolist (y flips) (observe (flip theta) (= y 1)))
    theta))

(defun ch10-model-comparison (&key (seed 7))
  "Chapter 10: is the coin biased towards tails (model 0, mode 0.25) or towards heads
(model 1, mode 0.75), both with concentration 12?  Data: 6 heads in 9 flips.  The
posterior probability of the model index, from a Gibbs sample over the index, from
the marginal likelihoods of tempered SMC, and exactly."
  (%seed seed)
  (%banner "Chapter 10: model comparison, 6 heads in 9 flips")
  (let* ((flips '(1 1 1 1 1 1 0 0 0)) (z 6) (n 9) (kappa 12d0)
         (exact (lambda (omega)
                  (let ((a (+ (* omega (- kappa 2)) 1)) (b (+ (* (- 1 omega) (- kappa 2)) 1)))
                    (- (log-beta (+ a z) (+ b (- n z))) (log-beta a b)))))
         (l0 (funcall exact 0.25d0)) (l1 (funcall exact 0.75d0))
         (p1 (/ (exp l1) (+ (exp l0) (exp l1)))))
    (format t "  exact:  log p(D|m=0) ~,4f, log p(D|m=1) ~,4f, Bayes factor (1 over 0) ~,3f, P(m=1|D) ~,4f~%"
            l0 l1 (exp (- l1 l0)) p1)
    (let ((s (doquery :gibbs 'coin-two-models (list flips 0.25d0 0.75d0 kappa) :samples 20000 :burn-in 500)))
      (format t "  gibbs:  P(m=1|D) = ~,4f   (theta | m=1: mean ~,3f; theta | m=0: mean ~,3f)~%"
              (/ (count-if (lambda (r) (= (first r) 1)) s) (float (length s) 1d0))
              (%mean (mapcar #'second (remove-if-not (lambda (r) (= (first r) 1)) s)))
              (%mean (mapcar #'second (remove-if-not (lambda (r) (= (first r) 0)) s)))))
    (let ((e0 (getf (nth-value 1 (doquery :tsmc 'coin-one-model (list flips 0.25d0 kappa) :particles 3000)) :log-evidence))
          (e1 (getf (nth-value 1 (doquery :tsmc 'coin-one-model (list flips 0.75d0 kappa) :particles 3000)) :log-evidence)))
      (format t "  tsmc:   log p(D|m=0) ~,4f, log p(D|m=1) ~,4f, Bayes factor ~,3f~%" e0 e1 (exp (- e1 e0))))
    (format t "  With the equal prior odds, the posterior odds are the Bayes factor.~%")))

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
;;; Chapter 16: comparing two groups.  Smart drug vs placebo (TwoGroupIQ.csv).
;;; The robust model of the book's Figure 16.2: a t likelihood with a separate mean and
;;; scale per group and one normality parameter nu.

(defquery two-group-t (ys gidx ymean ysd robust)
  "Returns (mu_0 mu_1 sigma_0 sigma_1 nu).  Priors as in the book: mu_g ~ normal(mean y,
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

(defun ch16-two-group-iq (&key (seed 8))
  "Chapter 16: does the smart drug raise IQ?  Robust (t) and normal models are fitted
and compared with LOO; effect size is (mu_1 - mu_0) / sqrt((sigma_0^2 + sigma_1^2) / 2)."
  (%seed seed)
  (%banner "Chapter 16: two groups, smart drug vs placebo (TwoGroupIQ.csv)")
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
;;; Chapter 17: simple linear regression (HtWtData30.csv), robust (t) errors, on
;;; standardised data as in the book, then back-transformed to the original scale.

(defquery robust-regression (zx zy)
  "zy ~ student-t(nu, zb0 + zb1 zx, zsigma).  Priors: zb0, zb1 ~ normal(0, 10),
zsigma ~ uniform(1/1000, 1000), nu - 1 ~ exponential(1/29).  Returns (zb0 zb1 zsigma nu)."
  (let* ((zb0 (sample (normal 0d0 10d0))) (zb1 (sample (normal 0d0 10d0)))
         (zs (sample (uniform-continuous 0.001d0 1000d0)))
         (nu ($+ 1d0 (sample (exponential (/ 1d0 29d0))))))
    (observe (student-t nu ($+ zb0 ($* zb1 zx)) zs) zy)
    (list zb0 zb1 zs nu)))

(defun ch17-simple-regression (&key (seed 9))
  "Chapter 17.2: weight on height for 30 people; checked against least squares."
  (%seed seed)
  (%banner "Chapter 17: simple linear regression, weight on height (HtWtData30.csv)")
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

;;; Chapter 17.3: hierarchical regression, one line per subject (HierLinRegressData.csv).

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

(defun ch17-hierarchical-regression (&key (seed 10))
  "Chapter 17.3: 25 subjects, 132 points; per-subject slopes shrink towards the group slope."
  (%seed seed)
  (%banner "Chapter 17: hierarchical regression (HierLinRegressData.csv)")
  (multiple-value-bind (subj x y) (%cols "HierLinRegressData.csv" "Subj" "X" "Y")
    (multiple-value-bind (codes levels) (codes subj)
      (multiple-value-bind (zx mx sx) (%zscore-vec x)
        (multiple-value-bind (zy my sy) (%zscore-vec y)
          (declare (ignore mx my))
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
;;; Chapter 18: multiple linear regression (Guber1999data.csv): SAT total score on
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

(defun ch18-multiple-regression (&key (seed 11))
  "Chapter 18: the famous reversal.  Alone, spending predicts a LOWER SAT score; with the
percentage of test takers in the model its coefficient turns positive.  Checked against
least squares; the interaction model is compared with LOO."
  (%seed seed)
  (%banner "Chapter 18: multiple regression, SAT scores in 50 states (Guber1999data.csv)")
  (multiple-value-bind (spend take satt) (%cols "Guber1999data.csv" "Spend" "PrcntTake" "SATT")
    (multiple-value-bind (zsp msp ssp) (%standardize spend)
      (multiple-value-bind (ztk mtk stk) (%standardize take)
        (multiple-value-bind (zy my sy) (%standardize satt)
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
;;; Chapter 19: one-way ANOVA.  Fruit-fly longevity by companions (FruitflyDataReduced.csv).
;;; Group deflections a_j = sigma_A z_j (non-centred); after sampling they are shifted so
;;; that they sum to zero, as in the book.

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

(defun ch19-oneway-anova (&key (seed 12))
  "Chapter 19: does longevity depend on the companions?  Group means and contrasts, then the
same with the thorax length as a covariate (which removes much of the within-group noise)."
  (%seed seed)
  (%banner "Chapter 19: one-way ANOVA, fruit-fly longevity (FruitflyDataReduced.csv)")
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

;;; Chapter 19.5: unequal variances (NonhomogVarData.csv).

(defquery anova-hetero (ys gidx n-groups ymean ysd hetero)
  "As ANOVA-ONE-WAY but, when HETERO is true, each group has its own scale sigma_j,
sigma_j ~ gamma with mode m and sd d, m and d ~ gamma(mode sd y, sd 2 sd y) (the book's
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
  "Chapter 19.5: four groups with similar means but very different spreads; allowing one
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
;;; Chapter 20: two-way ANOVA with interaction, hierarchical (Salary.csv): salary by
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

(defun ch20-twoway-anova (&key (seed 14))
  "Chapter 20: salaries by position and organisation, with their interaction (normal likelihood)."
  (%seed seed)
  (%banner "Chapter 20: two-way ANOVA, salary by position x organisation (Salary.csv)")
  (multiple-value-bind (org pos salary) (%cols "Salary.csv" "Org" "Pos" "Salary")
    (multiple-value-bind (pc plevels) (codes pos)
      (multiple-value-bind (oc olevels) (codes org)
        (multiple-value-bind (zy my sy) (%zscore-vec salary)
          (let* ((np (length plevels)) (no (length olevels)) (n (length salary))
                 (cidx (%index-vec (mapcar (lambda (p o) (+ (* p no) o)) pc oc)))
                 (s (doquery :nuts 'anova-two-way (list zy (%index-vec pc) (%index-vec oc) cidx np no)
                             :samples 1000 :burn-in 1000 :gradient :vector-reverse-mode))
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
            s))))))

;;; ------------------------------------------------------------------
;;; Chapter 21: logistic regression (HtWtData110.csv): sex from height and weight.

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

(defun ch21-logistic-regression (&key (seed 15))
  "Chapter 21.1: the probability that a person is male, from height and weight."
  (%seed seed)
  (%banner "Chapter 21: logistic regression, sex from height and weight (HtWtData110.csv)")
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
;;; Chapter 22: softmax (multinomial logistic) regression (SoftmaxRegData1.csv): four
;;; classes, two predictors.  Class 1 is the reference (its coefficients are zero).

(defquery softmax-model (zx1 zx2 masks)
  "P(class k) = softmax_k(b0_k + b1_k zx1 + b2_k zx2), class 0 the reference; all other
coefficients ~ normal(0, 10).  MASKS is a list of 0/1 vectors, one per class, marking the
cases in that class.  The likelihood is added with %POTENTIAL (sum of the chosen logits minus
the log of the sum of exponentials).  Returns (b0_1 b1_1 b2_1 b0_2 ...)."
  (let* ((k (length masks)) (n (length zx1)) (zero (make-array n :element-type 'double-float :initial-element 0d0))
         (coefs (loop :repeat (1- k) :append (list (sample (normal 0d0 10d0)) (sample (normal 0d0 10d0)) (sample (normal 0d0 10d0)))))
         (lins (cons zero (loop :for c :on coefs :by #'cdddr
                                :collect ($+ (first c) ($* (second c) zx1) ($* (third c) zx2)))))
         (chosen (reduce #'$+ (mapcar (lambda (m l) ($dot m l)) masks lins)))
         (logz ($sum ($log (reduce #'$+ (mapcar #'$exp lins))))))
    (%potential ($- chosen logz))
    coefs))

(defun ch22-softmax-regression (&key (seed 16))
  "Chapter 22.1: four classes from two predictors; reports the coefficients and how well the
fitted probabilities reproduce the data."
  (%seed seed)
  (%banner "Chapter 22: softmax regression, 4 classes (SoftmaxRegData1.csv)")
  (multiple-value-bind (x1 x2 y) (%cols "SoftmaxRegData1.csv" "X1" "X2" "Y")
    (multiple-value-bind (z1) (%zscore-vec x1)
      (multiple-value-bind (z2) (%zscore-vec x2)
        (let* ((k 4) (n (length y))
               (masks (loop :for c :from 1 :to k :collect (%vec (mapcar (lambda (v) (if (= (round v) c) 1d0 0d0)) y))))
               (s (doquery :nuts 'softmax-model (list z1 z2 masks) :samples 1500 :burn-in 1000
                                                 :gradient :vector-reverse-mode))
               (post (loop :for j :below (* 3 (1- k)) :collect (%mean (%column-of s j))))
               (probs (loop :for i :below n
                            :collect (let* ((lin (cons 0d0 (loop :for c :on post :by #'cdddr
                                                                :collect (+ (first c) (* (second c) (aref z1 i)) (* (third c) (aref z2 i))))))
                                           (e (mapcar #'exp lin)) (tot (reduce #'+ e)))
                                      (mapcar (lambda (v) (/ v tot)) e))))
               (hits (loop :for pr :in probs :for yi :in y :count (= (1+ (position (reduce #'max pr) pr)) (round yi)))))
          (report "posterior coefficients on the standardised predictors (class 1 = reference)" s
                  (loop :for c :from 2 :to k :append (list (format nil "b0[~d]" c) (format nil "b1[~d]" c) (format nil "b2[~d]" c)))
                  :digits 2)
          (format t "~%  class   data share   mean fitted probability~%")
          (loop :for c :from 1 :to k
                :do (format t "  ~5d ~11,3f ~14,3f~%" c (/ (count c y :key #'round) (float n 1d0))
                           (/ (loop :for pr :in probs :sum (nth (1- c) pr)) n)))
          (format t "~%  posterior-mean model classifies ~d of ~d cases correctly (~,1f%)~%" hits n (* 100d0 (/ hits n)))
          (format t "  (At the maximum-likelihood fit the two columns are equal exactly, since the model has class intercepts; here they agree to the digits shown.)~%")
          s)))))

;;; ------------------------------------------------------------------
;;; Chapter 23: ordinal probit regression, one group (OrdinalProbitData-1grp-1.csv): 100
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
split of the gap; the book's independent thresholds are not ordered).  mu ~ normal((K+1)/2, K),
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

(defun ch23-ordinal-probit (&key (seed 17))
  "Chapter 23: a latent-normal model for 100 ratings on a 1-7 scale."
  (%seed seed)
  (%banner "Chapter 23: ordinal probit, one group (OrdinalProbitData-1grp-1.csv)")
  (let* ((y (%cols "OrdinalProbitData-1grp-1.csv" "Y")) (n (length y)) (kk 7)
         (counts (loop :for c :from 1 :to kk :collect (float (count c y :key #'round) 1d0))))
    (format t "  check: standard normal cdf at 1.96 is ~,7f (exact 0.9750021)~%"
            (let ((z (%phi 1.96d0))) (if (numberp z) z (node-value z))))
    (format t "  counts of the ratings 1..7: ~{~d~^ ~}~%" (mapcar #'round counts))
    (let* ((s (doquery :nuts 'ordinal-probit (list counts) :samples 3000 :burn-in 1500))
           (mu-m (%mean (%column-of s 0))) (sg-m (%mean (%column-of s 1))))
      (report "posterior" s (append '("mu" "sigma") (loop :for j :from 2 :to (- kk 2) :collect (format nil "theta[~d]" j)))
              :digits 3)
      (format t "~%  rating   data share   posterior-mean model~%")
      (let* ((th (append (list 1.5d0) (loop :for j :below (- kk 3) :collect (%mean (%column-of s (+ 2 j)))) (list (- kk 0.5d0))))
             (cdf (lambda (z) (let ((v (%phi (%d z)))) (if (numberp v) v (node-value v)))))
             (cs (mapcar (lambda (t0) (funcall cdf (/ (- t0 mu-m) sg-m))) th)))
        (loop :for k :from 1 :to kk
              :do (format t "  ~6d ~11,3f ~14,3f~%" k (/ (nth (1- k) counts) n)
                         (cond ((= k 1) (first cs)) ((= k kk) (- 1 (car (last cs)))) (t (- (nth (1- k) cs) (nth (- k 2) cs)))))))
      s)))

;;; ------------------------------------------------------------------
;;; Chapter 24: Poisson regression for a contingency table (HairEyeColor.csv): hair colour x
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

(defun ch24-poisson-contingency (&key (seed 18))
  "Chapter 24: are hair and eye colour independent?  The interaction scale and an odds ratio,
checked against the table's own odds ratio."
  (%seed seed)
  (%banner "Chapter 24: Poisson regression for a contingency table (HairEyeColor.csv)")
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
;;; Everything

(defun run-all (&key (baseball t))
  "Run every example in the book's order, printing each one's summary and the time it took.
BASEBALL false skips the 948-player model, the slowest (several minutes)."
  (let ((t0 (get-internal-real-time)))
    (dolist (f (append '(ch06-coin ch07-metropolis ch09-two-coins ch09-therapeutic-touch)
                       (and baseball '(ch09-baseball))
                       '(ch10-model-comparison ch12-rope ch16-two-group-iq ch17-simple-regression
                         ch17-hierarchical-regression ch18-multiple-regression ch19-oneway-anova
                         ch19-heterogeneous-variance ch20-twoway-anova ch21-logistic-regression
                         ch22-softmax-regression ch23-ordinal-probit ch24-poisson-contingency)))
      (let ((start (get-internal-real-time)))
        (funcall f)
        (format t "~%  [~(~a~) took ~,1f s]~%" f
                (/ (- (get-internal-real-time) start) (float internal-time-units-per-second 1d0)))))
    (format t "~%All done in ~,1f s.~%" (/ (- (get-internal-real-time) t0) (float internal-time-units-per-second 1d0)))
    (values)))
