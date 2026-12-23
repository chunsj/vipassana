;;;; src/diagnostics.lisp -- summaries, quantiles, convergence diagnostics, WAIC and LOO.

(in-package #:vipassana)

;;; ------------------------------------------------------------------
;;; Summaries of sample lists (:LMH)

(defun mean (xs) (/ (reduce #'+ xs) (length xs)))

(defun variance (xs)
  (let ((m (mean xs)))
    (/ (reduce #'+ xs :key (lambda (x) (expt (- x m) 2))) (length xs))))

(defun effective-sample-size (xs)
  "Effective sample size of a series of numbers: N / (1 + 2 sum of autocorrelations),
with the sum truncated by Geyer's initial monotone sequence rule."
  (let* ((v (map '(simple-array double-float (*)) #'dbl xs))
         (n (length v))
         (m (/ (reduce #'+ v) n))
         (c0 (/ (loop :for x :across v :sum (expt (- x m) 2)) n)))
    (declare (type (simple-array double-float (*)) v) (type fixnum n)
             (type double-float m c0))
    (if (zerop c0)
        n
        (flet ((rho (lag)
                 (declare (type fixnum lag))
                 (let ((acc 0d0))
                   (declare (type double-float acc))
                   (loop :for i :of-type fixnum :from 0 :below (- n lag)
                         :do (incf acc (* (- (aref v i) m) (- (aref v (+ i lag)) m))))
                   (/ (/ acc n) c0))))
          (let ((sum 0d0) (previous nil))
            (loop :for k :from 0
                  :for lag := (* 2 k)
                  :while (< (+ lag 1) (- n 1))
                  :do (let ((pair (+ (if (zerop lag) 1d0 (rho lag)) (rho (1+ lag)))))
                       (when (<= pair 0) (return))
                       (when previous (setf pair (min pair previous)))
                       (setf previous pair)
                       (incf sum pair)))
            (/ n (max (- (* 2 sum) 1d0) 1d-12)))))))

(defun frequencies (xs)
  "Alist (value . fraction), most frequent first."
  (let ((table (make-hash-table :test #'equal)) (n (length xs)))
    (dolist (x xs) (incf (gethash x table 0)))
    (sort (loop :for k :being :the :hash-keys :of table :using (hash-value c)
                :collect (cons k (/ c n 1d0)))
          #'> :key #'cdr)))

;;; ------------------------------------------------------------------
;;; Quantiles, intervals and convergence diagnostics

(defun sorted-vector (xs)
  (sort (map 'vector #'dbl xs) #'<))

(defun quantile-of-sorted (v p)
  (let* ((n (length v))
         (h (* (1- n) p))
         (i (floor h))
         (j (min (1- n) (1+ i))))
    (+ (aref v i) (* (- h i) (- (aref v j) (aref v i))))))

(defun quantile (xs p)
  "The P-quantile of a list of numbers, interpolating linearly between order
statistics (the default of R and NumPy)."
  (quantile-of-sorted (sorted-vector xs) p))

(defun quantiles (xs ps)
  "The list of quantiles of XS at the probabilities PS."
  (let ((v (sorted-vector xs)))
    (mapcar (lambda (p) (quantile-of-sorted v p)) ps)))

(defun credible-interval (xs &optional (mass 0.95d0))
  "The central posterior interval with probability MASS, as (values lo hi)."
  (let ((tail (/ (- 1 mass) 2)))
    (values-list (quantiles xs (list tail (- 1 tail))))))

(defun hpd-interval (xs &optional (mass 0.95d0))
  "The shortest interval containing a fraction MASS of the samples (highest
posterior density for a unimodal posterior), as (values lo hi)."
  (let* ((v (sorted-vector xs))
         (n (length v))
         (k (max 1 (ceiling (* mass n))))
         (best nil)
         (best-i 0))
    (loop :for i :from 0 :to (- n k)
          :for w := (- (aref v (+ i k -1)) (aref v i))
          :when (or (null best) (< w best))
            :do (setf best w best-i i))
    (values (aref v best-i) (aref v (+ best-i k -1)))))

(defun dist-quantile (d p)
  "The smallest value whose cumulative probability reaches P, for a weighted
distribution (a list of (value . probability), as returned by :ENUMERATE,
:IMPORTANCE and :SMC)."
  (let* ((es (sort (copy-list (collect d)) #'< :key #'car))
         (target (* p (total es)))
         (acc 0))
    (dolist (e es (car (car (last es))))
      (incf acc (cdr e))
      (when (>= acc target) (return (car e))))))

(defun dist-interval (d &optional (mass 0.95d0))
  "The central interval with probability MASS of a weighted distribution."
  (let ((tail (/ (- 1 mass) 2)))
    (values (dist-quantile d tail) (dist-quantile d (- 1 tail)))))

(defun split-sequences (chains)
  "Cut every chain to the shortest length, split it into two halves, and return
the 2m sequences as arrays of doubles (BDA3, section 11.4)."
  (let* ((n (reduce #'min chains :key #'length))
         (half (floor n 2)))
    (when (< half 2)
      (error "Chains are too short to split: need at least 4 samples each."))
    (loop :for chain :in chains
          :for v := (map '(simple-array double-float (*)) #'dbl chain)
          :collect (subseq v 0 half)
          :collect (subseq v (- n half) n))))

(defun sequence-moments (seqs)
  "Returns (values m n W B var+): within- and between-sequence variances and
the pooled variance estimate."
  (let* ((m (length seqs))
         (n (length (first seqs)))
         (means (mapcar (lambda (s) (/ (reduce #'+ s) n)) seqs))
         (grand (/ (reduce #'+ means) m))
         (w (/ (reduce #'+ (mapcar (lambda (s mu)
                                     (/ (reduce #'+ s :key (lambda (x) (expt (- x mu) 2)))
                                        (- n 1)))
                                   seqs means))
               m))
         (b (* (/ n (- m 1d0))
               (reduce #'+ means :key (lambda (mu) (expt (- mu grand) 2)))))
         (var+ (+ (* (/ (- n 1d0) n) w) (/ b n))))
    (values m n w b var+)))

(defun split-r-hat (chains)
  "The split potential scale reduction factor of BDA3, section 11.4, for a list
of chains of numbers.  Values near 1 (below about 1.1) indicate that the chains
have mixed; splitting also catches a chain that drifts."
  (multiple-value-bind (m n w b var+) (sequence-moments (split-sequences chains))
    (declare (ignore m n b))
    (if (<= w 0d0) 1d0 (sqrt (/ var+ w)))))

(defun multi-chain-ess (chains)
  "Effective sample size from several chains (BDA3, section 11.5), using the
variogram estimate of the autocorrelations and Geyer's truncation of the sum."
  (let ((seqs (split-sequences chains)))
    (multiple-value-bind (m n w b var+) (sequence-moments seqs)
      (declare (ignore w b) (type fixnum m n) (type double-float var+))
      (if (<= var+ 0d0)
          (* m n)
          (flet ((rho (lag)
                   (declare (type fixnum lag))
                   (let ((acc 0d0))
                     (declare (type double-float acc))
                     (dolist (s seqs)
                       (let ((s s))
                         (declare (type (simple-array double-float (*)) s))
                         (loop :for i :of-type fixnum :from lag :below n
                               :do (let ((d (- (aref s i) (aref s (- i lag)))))
                                    (incf acc (* d d))))))
                     (- 1d0 (/ (/ acc (* m (- n lag))) (* 2 var+))))))
            (let ((sum 0d0) (previous nil))
              (loop :for k :from 0
                    :for lag := (* 2 k)
                    :while (< (+ lag 1) n)
                    :do (let ((pair (+ (if (zerop lag) 1d0 (rho lag)) (rho (1+ lag)))))
                         (when (<= pair 0) (return))
                         (when previous (setf pair (min pair previous)))
                         (setf previous pair)
                         (incf sum pair)))
              (/ (* m n) (max (- (* 2 sum) 1d0) 1d-12))))))))

(defun %component (sample i)
  "Component I of a sample that is a list, vector or matrix (matrices in row-major
order); a number is its own component 0."
  (cond ((listp sample) (nth i sample))
        ((and (arrayp sample) (not (stringp sample))) (row-major-aref sample i))
        (t sample)))

(defun %component-count (sample)
  (cond ((listp sample) (length sample))
        ((and (arrayp sample) (not (stringp sample))) (array-total-size sample))
        (t 1)))

(defun %component-name (sample i)
  "[i] for a vector and [r,c] for a matrix."
  (if (and (arrayp sample) (not (stringp sample)) (= (array-rank sample) 2))
      (multiple-value-bind (r c) (floor i (array-dimension sample 1)) (format nil "[~d,~d]" r c))
      (format nil "[~d]" i)))

(defun %component-selected-p (sample i triangle)
  "Whether component I of SAMPLE is wanted when TRIANGLE is :lower or :upper
(only matrices are filtered; the diagonal is kept)."
  (or (null triangle)
      (not (and (arrayp sample) (not (stringp sample)) (= (array-rank sample) 2)))
      (multiple-value-bind (r c) (floor i (array-dimension sample 1))
        (ecase triangle (:lower (>= r c)) (:upper (<= r c))))))

(defun parameter-chains (chains i)
  "The I-th component of every sample of every chain (a sample that is a number
counts as a one-component vector)."
  (mapcar (lambda (chain)
            (mapcar (lambda (s) (%component s i)) chain))
          chains))

(defun summarize-chains (chains &key names (stream t) triangle)
  "Print a table of posterior summaries, one row per component of the query's
result: mean, sd, quantiles, effective sample size and split R-hat.  CHAINS is a
list of chains, each a list of samples (numbers, or lists, vectors or matrices of
numbers; a matrix gives one row per element named [r,c]).  TRIANGLE :lower or :upper
keeps only that triangle of matrix samples, for symmetric or triangular results.  NAMES
overrides the row names.  Returns the rows as property lists."
  (let* ((first-sample (first (first chains)))
         (k (%component-count first-sample))
         (rows '()))
    (format stream "~%~12a ~10a ~9a ~9a ~9a ~9a ~9a ~9a ~8a ~6a~%"
            "" "mean" "sd" "2.5%" "25%" "50%" "75%" "97.5%" "n_eff" "R-hat")
    (dotimes (i k)
      (when (%component-selected-p first-sample i triangle)
        (let* ((cs (parameter-chains chains i))
               (pooled (reduce #'append cs))
               (n (length pooled))
               (qs (quantiles pooled '(0.025d0 0.25d0 0.5d0 0.75d0 0.975d0)))
               (m (mean pooled))
               (sd (sqrt (* (variance pooled) (/ n (- n 1d0)))))
               (ess (multi-chain-ess cs))
               (rhat (split-r-hat cs))
               (name (or (nth (length rows) names) (%component-name first-sample i))))
          (format stream "~12a ~10,3f ~9,3f ~9,3f ~9,3f ~9,3f ~9,3f ~9,3f ~8,0f ~6,3f~%"
                  name m sd (first qs) (second qs) (third qs) (fourth qs) (fifth qs) ess rhat)
          (push (list :name name :mean m :sd sd :q025 (first qs) :q25 (second qs)
                      :q50 (third qs) :q75 (fourth qs) :q975 (fifth qs)
                      :n-eff ess :r-hat rhat)
                rows))))
    (nreverse rows)))

(defun summarize-samples (samples &key names (stream t) triangle)
  "SUMMARIZE-CHAINS for a single chain, as returned by DOQUERY."
  (summarize-chains (list samples) :names names :stream stream :triangle triangle))

;;; ------------------------------------------------------------------
;;; Information criteria: WAIC and PSIS-LOO
;;; DOQUERY with :POINTWISE T returns, among the statistics, the log-likelihood
;;; of every observed datum for every retained sample.  From that matrix
;;; ll[s][i] of S draws and n data:
;;;   lppd_i = log mean_s exp ll[s][i]       p_waic_i = var_s ll[s][i]
;;;   elpd_waic_i = lppd_i - p_waic_i                        (Watanabe 2010)
;;; and for leave-one-out the importance weights 1/p(y_i | theta_s), whose
;;; upper tail is smoothed by fitting a generalised Pareto distribution
;;; (Vehtari, Gelman and Gabry 2017); the fitted shape k says how far the
;;; estimate can be trusted (k < 0.5 good, 0.5 to 0.7 acceptable, above 0.7 not).

(defun %pointwise-draws (source)
  "The list of pointwise log-likelihood vectors in SOURCE: the statistics of one
chain (a property list with :POINTWISE), a list of such lists, or the list of
vectors itself."
  (cond ((and (consp source) (keywordp (first source))) (getf source :pointwise))
        ((and (consp source) (consp (first source)) (keywordp (first (first source))))
         (loop :for st :in source :append (getf st :pointwise)))
        (t source)))

(defun %pointwise-matrix (source)
  "(values MATRIX S N): the S by N double-float matrix of log-likelihoods."
  (let* ((draws (coerce (%pointwise-draws source) 'simple-vector))
         (s (length draws)))
    (when (< s 2) (error "WAIC/LOO need the :POINTWISE statistics of at least two draws (DOQUERY :POINTWISE T)."))
    (let* ((n (length (svref draws 0)))
           (m (make-array (list s n) :element-type 'double-float)))
      (when (zerop n) (error "The query made no OBSERVE calls: there is no likelihood to compare."))
      (dotimes (i s)
        (unless (= (length (svref draws i)) n)
          (error "The number of observed data differs between draws (~d and ~d)." n (length (svref draws i))))
        (dotimes (j n) (setf (aref m i j) (float (aref (svref draws i) j) 1d0))))
      (values m s n))))

(defun %logsumexp-seq (xs)
  (let ((m (reduce #'max xs)))
    (if (= m most-negative-double-float)
        m
        (+ m (log (reduce #'+ xs :key (lambda (x) (exp (- x m)))))))))

(defun %variance (v)
  (let* ((n (length v)) (m (/ (reduce #'+ v) n)))
    (/ (reduce #'+ v :key (lambda (x) (square (- x m)))) (max 1 (1- n)))))

(defun waic (source)
  "The widely applicable information criterion from the pointwise log-likelihoods
of DOQUERY :POINTWISE T (SOURCE is the statistics of one chain, the list of
statistics from DOQUERY-CHAINS, or a list of vectors).  Returns a property list:
:ELPD-WAIC (expected log pointwise predictive density, higher is better),
:P-WAIC (effective number of parameters), :WAIC (-2 elpd), :SE-ELPD,
:POINTWISE-ELPD, :N (data) and :DRAWS."
  (multiple-value-bind (ll s n) (%pointwise-matrix source)
    (let ((elpd (make-array n)) (pw (make-array n)) (lppd-total 0d0))
      (dotimes (j n)
        (let* ((col (loop :for i :below s :collect (aref ll i j)))
               (lppd (- (%logsumexp-seq col) (log (dbl s))))
               (p (%variance col)))
          (incf lppd-total lppd)
          (setf (aref pw j) p (aref elpd j) (- lppd p))))
      (let ((total (reduce #'+ elpd)))
        (when (some (lambda (p) (> p 0.4d0)) pw)
          (warn "WAIC: ~d of ~d data have a posterior variance of the log-likelihood above 0.4, so WAIC may be unreliable; use LOO."
                (count-if (lambda (p) (> p 0.4d0)) pw) n))
        (list :elpd-waic total :p-waic (reduce #'+ pw) :waic (* -2d0 total)
              :se-elpd (sqrt (* n (%variance elpd))) :se-waic (* 2d0 (sqrt (* n (%variance elpd))))
              :pointwise-elpd elpd :n n :draws s)))))

(defun %gpd-fit (x)
  "Fit the generalised Pareto distribution to the ascending exceedances X by the
profile-likelihood estimate of Zhang and Stephens (2009), with the weakly
informative prior on the shape of Vehtari et al.  Returns (values K SIGMA), or
NIL if the fit is impossible."
  (let* ((n (length x)) (prior-bs 3d0) (prior-k 10d0)
         (m (+ 30 (floor (sqrt n))))
         (xstar (aref x (max 0 (1- (floor (+ (/ n 4d0) 0.5d0))))))
         (xmax (aref x (1- n))))
    (when (or (<= xstar 0d0) (<= xmax 0d0)) (return-from %gpd-fit nil))
    (let ((bs (make-array m)) (ls (make-array m)))
      (dotimes (j m)
        (let* ((b (+ (/ (- 1d0 (sqrt (/ m (- (1+ j) 0.5d0)))) (* prior-bs xstar)) (/ 1d0 xmax)))
               (k (/ (loop :for xi :across x :sum (%log1p (- (* b xi)))) n))
               (ratio (and (/= k 0d0) (/ (- b) k))))
          (setf (aref bs j) b
                (aref ls j) (if (and ratio (> ratio 0d0))
                                (* n (- (log ratio) k 1d0))
                                most-negative-double-float))))
      (let* ((lmax (reduce #'max ls))
             (ws (map 'vector (lambda (l) (exp (- l lmax))) ls))
             (tot (reduce #'+ ws))
             (b (/ (loop :for j :below m :sum (* (aref bs j) (aref ws j))) tot))
             (k (/ (loop :for xi :across x :sum (%log1p (- (* b xi)))) n)))
        (when (or (zerop b) (/= k k)) (return-from %gpd-fit nil))
        (values (/ (+ (* k n) (* prior-k 0.5d0)) (+ n prior-k)) (/ (- k) b))))))

(defun %qgpd (p k sigma)
  (if (< (abs k) 1d-10)
      (* (- sigma) (%log1p (- p)))
      (* sigma (/ (- (exp (* (- k) (%log1p (- p)))) 1d0) k))))

(defun %psis-weights (log-ratios)
  "Pareto-smoothed importance weights for the vector of log importance ratios:
(values NORMALISED-LOG-WEIGHTS K)."
  (let* ((s (length log-ratios))
         (mx (reduce #'max log-ratios))
         (lr (map 'vector (lambda (x) (- x mx)) log-ratios))
         (tail (ceiling (min (* 0.2d0 s) (* 3d0 (sqrt s)))))
         (k most-positive-double-float))
    (when (>= tail 5)
      (let* ((order (sort (coerce (loop :for i :below s :collect i) 'vector) #'< :key (lambda (i) (aref lr i))))
             (tail-ids (subseq order (- s tail)))
             (cutoff (aref lr (aref order (- s tail 1))))
             (excess (map 'vector (lambda (i) (- (exp (aref lr i)) (exp cutoff))) tail-ids)))
        (multiple-value-bind (kk sigma) (and (> (- (aref lr (aref tail-ids (1- tail)))
                                                   (aref lr (aref tail-ids 0))) 1d-12)
                                             (%gpd-fit excess))
          (when kk
            (setf k kk)
            (dotimes (j tail)
              (let ((smoothed (log (+ (%qgpd (/ (- (1+ j) 0.5d0) tail) kk sigma) (exp cutoff)))))
                (setf (aref lr (aref tail-ids j)) (min smoothed 0d0))))))))
    (let ((norm (%logsumexp-seq lr)))
      (values (map 'vector (lambda (x) (- x norm)) lr) k))))

(defun loo (source)
  "Pareto-smoothed importance-sampling leave-one-out cross-validation from the
pointwise log-likelihoods (see WAIC for SOURCE).  Returns a property list:
:ELPD-LOO (higher is better), :P-LOO (effective number of parameters), :LOOIC
(-2 elpd), :SE-ELPD, :POINTWISE-ELPD, :PARETO-K (one per datum), :N-BAD (data with
k above 0.7, for which the estimate is unreliable), :N-WARN (k above 0.5), :N
and :DRAWS."
  (multiple-value-bind (ll s n) (%pointwise-matrix source)
    (let ((elpd (make-array n)) (ks (make-array n)) (lppd-total 0d0))
      (dotimes (j n)
        (let* ((col (coerce (loop :for i :below s :collect (aref ll i j)) 'vector)))
          (incf lppd-total (- (%logsumexp-seq col) (log (dbl s))))
          (multiple-value-bind (lw k) (%psis-weights (map 'vector #'- col))
            (setf (aref ks j) k
                  (aref elpd j) (%logsumexp-seq (map 'vector #'+ lw col))))))
      (let ((total (reduce #'+ elpd)))
        (when (some (lambda (k) (> k 0.7d0)) ks)
          (warn "LOO: ~d of ~d Pareto k estimates are above 0.7, so the leave-one-out estimate is unreliable for them; consider a different model or K-fold cross-validation."
                (count-if (lambda (k) (> k 0.7d0)) ks) n))
        (list :elpd-loo total :p-loo (- lppd-total total) :looic (* -2d0 total)
              :se-elpd (sqrt (* n (%variance elpd))) :pointwise-elpd elpd
              :pareto-k ks :n-bad (count-if (lambda (k) (> k 0.7d0)) ks)
              :n-warn (count-if (lambda (k) (> k 0.5d0)) ks) :n n :draws s)))))

(defun %refit-terms (algorithm query args omit-list keys)
  "Run with the data in OMIT-LIST left out; for each, the log of the mean
likelihood of the datum over the draws, as an alist (index . elpd)."
  (let ((stats (nth-value 1 (apply #'doquery algorithm query args :omit omit-list :pointwise t keys))))
    (multiple-value-bind (ll s) (%pointwise-matrix stats)
      (mapcar (lambda (j)
                (cons j (- (%logsumexp-seq (coerce (loop :for i :below s :collect (aref ll i j)) 'vector))
                           (log (dbl s)))))
              omit-list))))

(defun %replace-elpd (loo-result elpd)
  "LOO-RESULT with the pointwise elpd ELPD and everything that follows from it."
  (let* ((n (getf loo-result :n))
         (lppd (+ (getf loo-result :elpd-loo) (getf loo-result :p-loo)))
         (total (reduce #'+ elpd))
         (out (copy-list loo-result)))
    (setf (getf out :elpd-loo) total
          (getf out :p-loo) (- lppd total)
          (getf out :looic) (* -2d0 total)
          (getf out :se-elpd) (sqrt (* n (%variance elpd)))
          (getf out :pointwise-elpd) elpd)
    out))

(defun loo-refit (loo-result algorithm query args &rest keys &key (threshold 0.7d0) groups
                  &allow-other-keys)
  "Replace the unreliable terms of a LOO result by exact leave-out terms.
For every datum whose Pareto k exceeds THRESHOLD (default 0.7) the query is run
again with that datum left out of the conditioning (DOQUERY :OMIT) and the
datum's elpd is the log of the mean likelihood of the datum over that run's
draws.  GROUPS, a list of lists of data indices, makes it leave out a whole
group at once (every group that holds a flagged datum is omitted as a unit and
all of its members are replaced); a flagged datum in no group is left out alone.
ALGORITHM, QUERY, ARGS and the remaining keywords go to DOQUERY (:POINTWISE is
added); use the settings of the original run.  Returns LOO-RESULT with
:ELPD-LOO, :P-LOO, :LOOIC, :SE-ELPD, :POINTWISE-ELPD and :N-BAD updated, and
:REFIT, the list of data that were refitted.  Costs one run per refitted datum
or group."
  (let* ((thr (dbl threshold))
         (ks (getf loo-result :pareto-k))
         (elpd (copy-seq (getf loo-result :pointwise-elpd)))
         (n (getf loo-result :n))
         (opts (let ((o (copy-list keys))) (remf o :threshold) (remf o :groups) o))
         (bad (loop :for j :below n :when (> (aref ks j) thr) :collect j))
         (units '()))
    (dolist (j bad)
      (let ((g (find j groups :test #'member)))
        (pushnew (or g (list j)) units :test #'equal)))
    (setf units (nreverse units))
    (dolist (u units)
      (dolist (e (%refit-terms algorithm query args u opts))
        (setf (aref elpd (car e)) (cdr e))))
    (let ((out (%replace-elpd loo-result elpd)))
      (setf (getf out :n-bad) 0
            (getf out :refit) (sort (copy-list (reduce #'union units :initial-value nil)) #'<))
      out)))

(defun kfold (algorithm query args &rest keys &key (k 10) folds (n nil) &allow-other-keys)
  "K-fold cross-validation.  The N data (counted as for :POINTWISE; by default
their number is found from a first run) are split into K folds of consecutive
data, or into the lists of indices in FOLDS (for example the data of each
group).  For each fold the query is run with the fold left out (DOQUERY :OMIT),
and each datum's elpd is the log of the mean likelihood of that datum over the
run's draws.  The other keywords go to DOQUERY.  Returns a property list in the
form of LOO: :ELPD-KFOLD, :ELPD-LOO (the same, so that ELPD-DIFFERENCE works),
:SE-ELPD, :POINTWISE-ELPD, :FOLDS, :N and :DRAWS.  Costs one run per fold."
  (let* ((opts (let ((o (copy-list keys))) (remf o :k) (remf o :folds) (remf o :n) o))
         (n (or n (let ((st (nth-value 1 (apply #'doquery algorithm query args :pointwise t opts))))
                    (nth-value 2 (%pointwise-matrix st)))))
         (folds (or folds
                    (let ((k (min k n)))
                      (loop :for f :below k
                            :collect (loop :for j :from (floor (* f n) k) :below (floor (* (1+ f) n) k)
                                          :collect j)))))
         (elpd (make-array n :initial-element nil)))
    (dolist (fold folds)
      (dolist (e (%refit-terms algorithm query args fold opts))
        (setf (aref elpd (car e)) (cdr e))))
    (when (some #'null elpd) (error "The folds do not cover every datum."))
    (let ((total (reduce #'+ elpd)))
      (list :elpd-kfold total :elpd-loo total :looic (* -2d0 total)
            :se-elpd (sqrt (* n (%variance elpd))) :pointwise-elpd elpd
            :folds (length folds) :n n :draws (getf opts :samples 1000)))))

(defun elpd-difference (a b)
  "The difference in elpd, A minus B, of two WAIC or LOO results for the same data,
and its standard error: (values DIFFERENCE SE).  Positive means A predicts better."
  (let* ((ea (getf a :pointwise-elpd)) (eb (getf b :pointwise-elpd)) (n (length ea)))
    (unless (and ea eb (= n (length eb))) (error "ELPD-DIFFERENCE needs two results for the same data."))
    (let ((d (map 'vector #'- ea eb)))
      (values (reduce #'+ d) (sqrt (* n (%variance d)))))))
