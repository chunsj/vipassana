;;;; tests/27-hmm.lisp -- stand-alone script; prints "failures: 0" when it passes.
;;;; Hidden Markov models (src/hmm.lisp): the forward-backward algorithm against enumeration of all the
;;;; paths, the gradient of $HMM-LOGLIK against finite differences, long series, EM, Viterbi.
(load (merge-pathnames "support.lisp" #.(or *compile-file-truename* *load-truename*)))
(vp-load-library)
(in-package :vipassana)
(setf *random-state* (sb-ext:seed-random-state 27))
(defvar *fails* 0)
(defun check (name ok &optional detail) (unless ok (incf *fails*)) (format t "~:[FAIL~;ok  ~] ~a~@[  ~a~]~%" ok name detail))
(defun close-p (a b tol) (<= (abs (- a b)) tol))
(defun dvec (n &optional (sd 1d0)) (let ((v (make-array n :element-type 'double-float))) (dotimes (i n v) (setf (aref v i) (* sd (standard-normal))))))
(defun max-rel (g f) (loop :for a :across g :for b :across f :maximize (/ (abs (- a b)) (max 1d0 (abs b)))))
(defun log-rows (rows) ; random log transition matrix, flat
  (let* ((k (length rows)) (m (make-array (* k k) :element-type 'double-float)))
    (dotimes (i k m) (let* ((w (loop :for j :below k :collect (+ 0.2d0 (random 1d0)))) (s (reduce #'+ w)))
                       (loop :for j :from 0 :for x :in w :do (setf (aref m (+ (* i k) j)) (log (/ x s))))))))
(defun log-probs (k) (let* ((w (loop :repeat k :collect (+ 0.2d0 (random 1d0)))) (s (reduce #'+ w))) (map '(simple-array double-float (*)) (lambda (x) (log (/ x s))) w)))
(defun logsumexp-list (xs) (let ((m (reduce #'max xs))) (+ m (log (reduce #'+ (mapcar (lambda (x) (exp (- x m))) xs))))))

;;; 1. The forward-backward algorithm against the enumeration of all the state paths.
(dolist (kt '((2 6) (3 5) (4 4)))
  (destructuring-bind (k n) kt
    (let* ((logb (dvec (* k n) 1.5d0)) (loga (log-rows (make-list k))) (logpi (log-probs k))
           (paths '()) (total nil))
      ;; every path with its log probability
      (labels ((walk (tt path lp)
                 (if (= tt n)
                     (push (cons (reverse path) lp) paths)
                     (dotimes (s k)
                       (walk (1+ tt) (cons s path)
                             (+ lp (aref logb (+ (* s n) tt))
                                (if (= tt 0) (aref logpi s) (aref loga (+ (* (first path) k) s)))))))))
        (walk 0 '() 0d0))
      (setf total (logsumexp-list (mapcar #'cdr paths)))
      (multiple-value-bind (ll alpha gamma xi) (%hmm-posteriors logb loga logpi n k)
        (declare (ignore alpha))
        (check (format nil "log likelihood, ~d states, ~d times, equals the sum over all paths" k n) (close-p ll total 1d-10))
        (let ((worst 0d0))
          (dotimes (tt n)
            (dotimes (s k)
              (let ((p (exp (- (logsumexp-list (loop :for (path . lp) :in paths :when (= (nth tt path) s) :collect lp)) total))))
                (setf worst (max worst (abs (- p (aref gamma (+ (* s n) tt))))))))) 
          (check (format nil "smoothed probabilities, ~d states, agree with the enumeration" k) (< worst 1d-10) (format nil "~,2e" worst)))
        (let ((worst 0d0))
          (dotimes (i k)
            (dotimes (j k)
              (let ((expected (loop :for tt :from 0 :below (1- n)
                                    :sum (exp (- (logsumexp-list (loop :for (path . lp) :in paths :when (and (= (nth tt path) i) (= (nth (1+ tt) path) j)) :collect lp)) total)))))
                (setf worst (max worst (abs (- expected (aref xi (+ (* i k) j)))))))))
          (check (format nil "expected transitions, ~d states, agree with the enumeration" k) (< worst 1d-10) (format nil "~,2e" worst)))))))

;;; 2. The gradient of $HMM-LOGLIK, through the parameters of a Gaussian model, against finite differences.
(let* ((n 40) (xs (dvec n)) (k 3))
  (flet ((loglik (q)
           ;; q: k means, k log sds, k*k logits (rows softmaxed), k initial logits
           (let* ((mu (loop :for s :below k :collect ($sum ($subvector q s (1+ s)))))
                  (lsd (loop :for s :below k :collect ($sum ($subvector q (+ k s) (+ k s 1)))))
                  (rows (loop :for i :below k
                              :collect (let ((z ($subvector q (+ (* 2 k) (* i k)) (+ (* 2 k) (* i k) k))))
                                         ($- z ($logsumexp z)))))
                  (zi ($subvector q (+ (* 2 k) (* k k)) (+ (* 2 k) (* k k) k)))
                  (logb (apply #'$cat
                               (loop :for s :below k
                                     :collect (let* ((sd ($exp (nth s lsd))) (z ($/ ($- xs (nth s mu)) sd)))
                                                ($- ($- (* -0.5d0 (log (* 2 pi))) ($log sd)) ($* 0.5d0 ($* z z)))))))
                  (loga (apply #'$cat rows)))
             ($hmm-loglik ($reshape logb (list k n)) ($reshape loga (list k k)) ($- zi ($logsumexp zi))))))
    (let ((q (concatenate '(simple-array double-float (*)) (dvec k) (dvec k 0.2d0) (dvec (* k k) 0.5d0) (dvec k 0.3d0))))
      (let* ((g (vad-gradient #'loglik q))
             (fd (fd-gradient (lambda (x) (%dv (loglik (coerce x '(simple-array double-float (*)))))) q)))
        (check "gradient of the log likelihood agrees with finite differences" (< (max-rel g fd) 1d-6) (format nil "~,2e" (max-rel g fd)))))))

;;; 3. Long series do not underflow, and one state is a sum of logs.
(let* ((n 20000) (logb (dvec n 3d0)))
  (check "one state: the log likelihood is the sum of the log densities"
         (close-p (%hmm-posteriors logb (make-array 1 :element-type 'double-float :initial-element 0d0)
                                   (make-array 1 :element-type 'double-float :initial-element 0d0) n 1)
                  (reduce #'+ logb) 1d-7)))
(let* ((n 20000) (k 2) (logb (make-array (* k n) :element-type 'double-float)))
  (dotimes (i (* k n)) (setf (aref logb i) (- -1000d0 (random 5d0))))
  (let ((ll (%hmm-posteriors logb (log-rows (make-list k)) (log-probs k) n k)))
    (check "very small densities over 20000 times give a finite log likelihood" (and (< ll -1d6) (< (abs ll) 1d12)))))

;;; 4. EM on a simulated series.
(let* ((truth (%make-hmm :k 3 :d 2
                         :initial (coerce '(0.5d0 0.3d0 0.2d0) '(simple-array double-float (*)))
                         :transitions (make-array '(3 3) :element-type 'double-float
                                                  :initial-contents '((0.98d0 0.015d0 0.005d0) (0.02d0 0.96d0 0.02d0) (0.01d0 0.04d0 0.95d0)))
                         :means (make-array '(3 2) :element-type 'double-float :initial-contents '((0.06d0 -0.2d0) (0d0 0.2d0) (-0.15d0 0.8d0)))
                         :sds (make-array '(3 2) :element-type 'double-float :initial-contents '((0.5d0 0.4d0) (1.0d0 0.5d0) (2.2d0 0.6d0)))))
       (n 4000))
  (multiple-value-bind (states obs) (hmm-simulate truth n :seed 5)
    (let* ((fit (hmm-fit obs 3 :restarts 3 :seed 2))
           (smooth (hmm-smooth fit obs)) (filter (hmm-filter fit obs)) (path (hmm-viterbi fit obs))
           (agree-s 0) (agree-v 0))
      (dotimes (tt n)
        (let ((best 0)) (dotimes (s 3) (when (> (aref smooth tt s) (aref smooth tt best)) (setf best s)))
          (when (= best (aref states tt)) (incf agree-s)))
        (when (= (aref path tt) (aref states tt)) (incf agree-v)))
      (check "EM: the states come out ordered by spread" (< (aref (hmm-sds fit) 0 0) (aref (hmm-sds fit) 1 0) (aref (hmm-sds fit) 2 0)))
      (check "EM: the log likelihood is at least that of the true model (less a little)"
             (>= (hmm-loglik fit) (- (hmm-log-likelihood truth obs) 1d0))
             (format nil "~,1f against ~,1f" (hmm-loglik fit) (hmm-log-likelihood truth obs)))
      (check "EM: the spreads of the first variable are close to the truth"
             (loop :for s :below 3 :always (< (abs (/ (- (aref (hmm-sds fit) s 0) (aref (hmm-sds truth) s 0)) (aref (hmm-sds truth) s 0))) 0.2d0)))
      (check "EM: the means of the second variable are close to the truth"
             (loop :for s :below 3 :always (< (abs (- (aref (hmm-means fit) s 1) (aref (hmm-means truth) s 1))) 0.15d0)))
      (check "EM: the persistence of the states is close to the truth"
             (loop :for s :below 3 :always (< (abs (- (aref (hmm-transitions fit) s s) (aref (hmm-transitions truth) s s))) 0.03d0)))
      (check "the smoothed probabilities find the true state on most days" (> (/ agree-s n) 0.8d0) (format nil "~,3f" (/ agree-s n)))
      (check "Viterbi finds the true state on most days" (> (/ agree-v n) 0.8d0) (format nil "~,3f" (/ agree-v n)))
      (check "every row of the filtered and of the smoothed probabilities adds to one"
             (loop :for tt :below n :always (and (close-p (loop :for s :below 3 :sum (aref smooth tt s)) 1d0 1d-9)
                                                 (close-p (loop :for s :below 3 :sum (aref filter tt s)) 1d0 1d-9))))
      (check "at the last time the filtered and the smoothed probabilities are the same"
             (loop :for s :below 3 :always (close-p (aref filter (1- n) s) (aref smooth (1- n) s) 1d-12)))
      (check "the stationary distribution adds to one and the durations are above one"
             (and (close-p (reduce #'+ (hmm-stationary fit)) 1d0 1d-9) (every (lambda (x) (> x 1d0)) (hmm-durations fit)))))))
(format t "~%failures: ~d~%" *fails*)
(sb-ext:exit :code (if (zerop *fails*) 0 1))
