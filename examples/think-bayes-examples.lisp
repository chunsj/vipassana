;;;; think-bayes-examples.lisp
;;;; Standalone Common Lisp examples & runner for Allen B. Downey's
;;;; *Think Bayes* (2nd ed.), updated for #:vipassana (nickname #:vp).

(defpackage #:vipassana-think-bayes
  (:use #:common-lisp
        #:vipassana)
  (:export #:cookie-problem
           #:dice-problem
           #:monty-hall-tb
           #:euro-coin-grid
           #:euro-coin-continuous
           #:locomotive-problem
           #:dnd-3d6
           #:dnd-best-stat
           #:world-cup-goals
           #:world-cup-match-outcome
           #:showcase-bid-posterior
           #:optimal-showcase-bid
           #:euro-hypothesis-fair
           #:euro-hypothesis-biased
           #:censored-lifetime-model
           #:mark-recapture-model
           #:linear-regression-tb
           #:run-all-think-bayes))

(in-package #:vipassana-think-bayes)

(defun %dbl (x)
  "Coerce X to double-float."
  (float x 1d0))

;;; ------------------------------------------------------------------
;;; 1. Chapter 2: The Cookie Problem
;;;    Bowl 1: 30 vanilla, 10 chocolate (P(vanilla) = 3/4)
;;;    Bowl 2: 20 vanilla, 20 chocolate (P(vanilla) = 1/2)

(defquery cookie-problem (cookies)
  (let ((bowl (sample (uniform-dist '(:bowl-1 :bowl-2)))))
    (dolist (c cookies)
      (let ((p-vanilla (ecase bowl
                         (:bowl-1 3/4)
                         (:bowl-2 1/2))))
        (observe (flip p-vanilla) (eq c :vanilla))))
    bowl))

;;; ------------------------------------------------------------------
;;; 2. Chapter 3: The Dice Problem
;;;    Box contains 4-, 6-, 8-, 12-, and 20-sided dice.

(defquery dice-problem (rolls &optional (sides '(4 6 8 12 20)))
  (let ((d (sample (uniform-dist sides))))
    (dolist (r rolls)
      (observe (uniform-dist (loop :for k :from 1 :to d :collect k)) r))
    d))

;;; ------------------------------------------------------------------
;;; 3. Chapter 3: The Monty Hall Problem

(defquery monty-hall-tb (strategy &optional (doors '(1 2 3)))
  (let* ((prize  (sample (uniform-dist doors)))
         (choice (sample (uniform-dist doors)))
         (opened (sample (uniform-dist
                          (remove-if (lambda (d) (member d (list prize choice)))
                                     doors))))
         (final  (ecase strategy
                   (:stay   choice)
                   (:switch (find-if (lambda (d) (not (member d (list choice opened))))
                                     doors)))))
    (if (eql final prize) :win :lose)))

;;; ------------------------------------------------------------------
;;; 4. Chapter 4: The Euro Problem (MacKay's Coin Spin)
;;;    140 heads in 250 spins: discrete grid (:ENUMERATE) vs. Beta(1, 1) (:LMH).

(defun %triangle-grid (steps)
  "Normalized alist of (x . weight) on 0..STEPS/STEPS with tent weights peaking at 1/2."
  (loop :for k :from 0 :to steps
        :for w := (if (<= k (/ steps 2)) k (- steps k))
        :when (plusp w)
          :collect (cons (/ k steps) w)))

(defquery euro-coin-grid (heads total &key (prior :uniform) (steps 100))
  (let* ((prior-dist (ecase prior
                       (:uniform  (uniform-dist (loop :for k :from 0 :to steps
                                                      :collect (/ k steps))))
                       (:triangle (categorical (%triangle-grid steps)))))
         (x (sample prior-dist)))
    (observe (binomial total x) heads)
    x))

(defquery euro-coin-continuous (heads total)
  (let ((x (sample (beta 1 1))))
    (observe (binomial total x) heads)
    x))

;;; ------------------------------------------------------------------
;;; 5. Chapter 5: The Locomotive (German Tank) Problem

(defquery locomotive-problem (seen-numbers &key (upper 1000) (prior :power-law) (alpha 1))
  (let* ((ns (loop :for n :from 1 :to upper :collect n))
         (prior-dist (ecase prior
                       (:uniform   (uniform-dist ns))
                       (:power-law (categorical
                                    (mapcar (lambda (n) (cons n (/ 1 (expt n alpha))))
                                            ns)))))
         (n (sample prior-dist)))
    (dolist (k seen-numbers)
      (observe (uniform-dist (loop :for i :from 1 :to n :collect i)) k))
    n))

;;; ------------------------------------------------------------------
;;; 6. Chapter 6: Odds & Addends (Dungeons & Dragons Character Stats)

(defquery dnd-3d6 ()
  (let ((d6 (uniform-dist '(1 2 3 4 5 6))))
    (+ (sample d6) (sample d6) (sample d6))))

(defquery dnd-best-stat (&optional (num-stats 6))
  "Maximum of NUM-STATS independent 3d6 rolls."
  (let ((d6 (uniform-dist '(1 2 3 4 5 6))))
    (loop :repeat num-stats
          :maximize (+ (sample d6) (sample d6) (sample d6)))))

;;; ------------------------------------------------------------------
;;; 7. Chapter 8: Poisson Processes — World Cup Soccer Goal Rates

(defquery world-cup-goals (observed-goals &key (prior-shape 1.4d0) (prior-rate 1.0d0))
  "Posterior over goal-scoring rate lambda (goals per 90-min match) given
a list of OBSERVED-GOALS across matches."
  (let ((lam (sample (gamma prior-shape prior-rate))))
    (dolist (g observed-goals)
      (observe (poisson lam) g))
    lam))

(defquery world-cup-match-outcome (goals-a goals-b &key (prior-shape 1.4d0) (prior-rate 1.0d0))
  "Given historical goal lists GOALS-A and GOALS-B for two teams, infer both
rates and simulate a future 90-minute match outcome (:team-a, :team-b, or :draw)."
  (let ((lam-a (sample (gamma prior-shape prior-rate)))
        (lam-b (sample (gamma prior-shape prior-rate))))
    (dolist (g goals-a) (observe (poisson lam-a) g))
    (dolist (g goals-b) (observe (poisson lam-b) g))
    (let ((sim-a (draw (poisson lam-a)))
          (sim-b (draw (poisson lam-b))))
      (cond ((> sim-a sim-b) :team-a)
            ((< sim-a sim-b) :team-b)
            (t               :draw)))))

;;; ------------------------------------------------------------------
;;; 8. Chapter 9: Decision Analysis — The Price Is Right Showcase Bid

(defquery showcase-bid-posterior (guess &key (mu0 30000d0) (sigma0 5000d0) (sigma-guess 3000d0))
  (let ((price (sample (normal mu0 sigma0))))
    (constrain (> price 0d0))
    (observe (normal price sigma-guess) guess)
    price))

(defun showcase-gain (bid price opponent-diff)
  "Payoff for bidding BID when the showcase is worth PRICE and the opponent's
bid is OPPONENT-DIFF below it (negative if the opponent overbid).  Overbidding
loses; otherwise you win if you are closer than the opponent, and win both
showcases if you are within $250."
  (let ((diff (- price bid)))
    (cond ((< diff 0d0) 0d0)                       ; overbid
          ((>= diff opponent-diff) 0d0)            ; opponent closer or equal
          ((<= diff 250d0) (* 2d0 price))
          (t price))))

(defun optimal-showcase-bid (posterior-prices
                             &key (min-bid 15000) (max-bid 45000) (step 100)
                                  (opponent-mean 3000d0) (opponent-sd 3000d0))
  "Find the bid maximizing expected gain across POSTERIOR-PRICES (a list of
numbers), against an opponent whose bid is OPPONENT-DIFF below the true price,
with OPPONENT-DIFF ~ Normal(OPPONENT-MEAN, OPPONENT-SD) (negative values are
overbids).  The opponent parameters are illustrative; in the book they are
estimated from past showcases.  Each posterior price is paired with one
opponent draw, and the same draws are used for every bid.
Returns (values best-bid max-expected-gain)."
  (let* ((diffs (mapcar (lambda (v) (declare (ignore v))
                          (draw (normal opponent-mean opponent-sd)))
                        posterior-prices))
         (best-bid nil)
         (best-gain -1d0))
    (loop :for bid :from min-bid :to max-bid :by step
          :for b := (%dbl bid)
          :for eg := (mean (mapcar (lambda (v d) (showcase-gain b v d))
                                 posterior-prices diffs))
          :when (> eg best-gain)
            :do (setf best-gain eg best-bid bid))
    (values best-bid best-gain)))

;;; ------------------------------------------------------------------
;;; 9. Chapter 10: Testing (Bayes factors via the evidence) (Bayes Factors via Evidence)

(defquery euro-hypothesis-fair (heads total)
  (observe (binomial total 1/2) heads)
  :fair)

(defquery euro-hypothesis-biased (heads total &key (steps 100))
  (let ((x (sample (uniform-dist (loop :for k :from 0 :to steps :collect (/ k steps))))))
    (observe (binomial total x) heads)
    x))

;;; ------------------------------------------------------------------
;;; 10. Chapter 14: Survival Analysis with Right-Censored Data

(defquery censored-lifetime-model (failures censored-times)
  "Estimate exponential failure rate LAMBDA from exact FAILURES times and
right-censored survival times CENSORED-TIMES."
  (let ((lam (sample (gamma 1d0 100d0))))
    (dolist (tt failures)
      (observe (exponential lam) tt))
    (dolist (cc censored-times)
      (observe (poisson (* lam cc)) 0))
    (list lam (/ 1d0 lam))))

;;; ------------------------------------------------------------------
;;; 11. Chapter 15: Mark and Recapture (Lincoln-Petersen Population Size)

(defun %hypergeometric-prob (total-n marked-k sample-n recaptured-k)
  "Exact hypergeometric probability P(X = recaptured-k) when drawing SAMPLE-N
without replacement from TOTAL-N containing MARKED-K tagged individuals."
  (let ((unmarked (- total-n marked-k))
        (untagged (- sample-n recaptured-k)))
    (if (or (< recaptured-k 0)
            (> recaptured-k marked-k)
            (< untagged 0)
            (> untagged unmarked))
        0d0
        (exp (- (+ (vipassana::log-choose marked-k recaptured-k)
                   (vipassana::log-choose unmarked untagged))
                (vipassana::log-choose total-n sample-n))))))

(defquery mark-recapture-model (marked-k sample-n recaptured-k &key (max-n 500))
  "Posterior over total population size N given mark-recapture counts."
  (let* ((min-n (+ marked-k (- sample-n recaptured-k)))
         (n (sample (uniform-dist (loop :for pop :from min-n :to max-n :collect pop))))
         (p (%hypergeometric-prob n marked-k sample-n recaptured-k)))
    (observe (flip (max 0d0 (min 1d0 p))) t)
    n))

;;; ------------------------------------------------------------------
;;; 12. Chapter 17: Bayesian Linear Regression

(defparameter *height-weight-data*
  '((155 52.0) (160 56.5) (163 59.0) (167 63.2) (170 66.0)
    (172 68.5) (175 72.1) (178 75.0) (181 78.8) (185 83.4)))

(defquery linear-regression-tb (pairs)
  "Linear regression y ~ Normal(alpha + beta * (x - x_bar), sigma).
Returns (list alpha beta sigma)."
  (let* ((x-bar (/ (reduce #'+ pairs :key #'first) (%dbl (length pairs))))
         (alpha (sample (normal 65d0 20d0)))
         (beta  (sample (normal 0.8d0 1.0d0)))
         (sigma (sample (half-cauchy 5d0))))
    (dolist (xy pairs)
      (let* ((x (- (%dbl (first xy)) x-bar))
             (y (%dbl (second xy))))
        (observe (normal (+ alpha (* beta x)) sigma) y)))
    (list alpha beta sigma)))

;;; ------------------------------------------------------------------
;;; 13. Interactive Walkthrough Runner

(defun run-all-think-bayes ()
  "Run all Think Bayes (2nd ed.) examples across :ENUMERATE, :IMPORTANCE,
and :LMH.  Floats print without the D exponent marker (the default format is
rebound only for the duration of the call)."
  (let ((*read-default-float-format* 'double-float))
    (%run-all-think-bayes)))

(defun %run-all-think-bayes ()
  #+sbcl (setf *random-state* (sb-ext:seed-random-state 20261217))

  (format t "~%================================================================~%")
  (format t "1. Think Bayes Ch. 2: The Cookie Problem (:ENUMERATE)~%")
  (let ((d1 (doquery :enumerate #'cookie-problem '((:vanilla))))
        (d2 (doquery :enumerate #'cookie-problem '((:vanilla :vanilla :chocolate)))))
    (format t "   Given 1 vanilla cookie:               P(Bowl 1) = ~a (~,4f)~%"
            (prob (lambda (b) (eq b :bowl-1)) d1)
            (float (prob (lambda (b) (eq b :bowl-1)) d1)))
    (format t "   Given (vanilla, vanilla, chocolate):  P(Bowl 1) = ~a (~,4f)~%"
            (prob (lambda (b) (eq b :bowl-1)) d2)
            (float (prob (lambda (b) (eq b :bowl-1)) d2))))

  (format t "~%================================================================~%")
  (format t "2. Think Bayes Ch. 3: The Dice Problem (:ENUMERATE)~%")
  (let ((d (doquery :enumerate #'dice-problem '((6 8 7 7 5 4)))))
    (format t "   Posterior over (4, 6, 8, 12, 20)-sided dice after rolling (6 8 7 7 5 4):~%")
    (show d :sort-by #'<))

  (format t "~%================================================================~%")
  (format t "3. Think Bayes Ch. 3: Monty Hall (:ENUMERATE vs. :IMPORTANCE)~%")
  (dolist (strat '(:stay :switch))
    (multiple-value-bind (d _ev runs) (doquery :enumerate #'monty-hall-tb (list strat))
      (declare (ignore _ev))
      (let ((imp (doquery :importance #'monty-hall-tb (list strat) :samples 10000)))
        (format t "   ~(~7a~) -> exact P(win) = ~a (~a runs), :importance = ~,4f~%"
                strat
                (prob (lambda (r) (eq r :win)) d)
                runs
                (float (prob (lambda (r) (eq r :win)) imp))))))

  (format t "~%================================================================~%")
  (format t "4. Think Bayes Ch. 4: Euro Coin Bias (140 Heads in 250 Spins)~%")
  (dolist (pr '(:uniform :triangle))
    (let ((d (doquery :enumerate #'euro-coin-grid (list 140 250 :prior pr))))
      (multiple-value-bind (lo hi) (dist-interval d 0.90d0)
        (format t "   Grid (:prior ~(~8a~)) -> mean = ~,4f, 90% DIST-INTERVAL [~,2f, ~,2f]~%"
                pr (float (expect #'identity d)) (float lo) (float hi)))))
  (multiple-value-bind (chains _stats)
      (doquery-chains :lmh #'euro-coin-continuous '(140 250)
                      :chains 4 :samples 5000 :burn-in 1000)
    (declare (ignore _stats))
    (summarize-chains chains :names '("euro_p")))

  (format t "~%================================================================~%")
  (format t "5. Think Bayes Ch. 5: Locomotive / German Tank Problem (Seen: 60)~%")
  (dolist (pr '(:uniform :power-law))
    (let ((d (doquery :enumerate #'locomotive-problem (list '(60) :upper 1000 :prior pr))))
      (multiple-value-bind (lo hi) (dist-interval d 0.90d0)
        (format t "   Prior ~(~10a~) -> E[N] = ~6,1f, 90% interval [~a, ~a]~%"
                pr (float (expect #'identity d)) lo hi))))

  (format t "~%================================================================~%")
  (format t "6. Think Bayes Ch. 6: D&D 3d6 & Best of 6 Attributes~%")
  ;; Enumerating six 3d6 rolls would take 6^18 runs, so the best-of-six is
  ;; estimated by :IMPORTANCE and checked against the exact value from the
  ;; CDF of 3d6, P(max <= k) = F(k)^6.
  (let* ((d-3d6  (doquery :enumerate #'dnd-3d6 '()))
         (cdf    (lambda (k) (float (prob (lambda (x) (<= x k)) d-3d6) 1d0)))
         (exact-mean (loop :for k :from 3 :to 18
                           :sum (* k (- (expt (funcall cdf k) 6)
                                       (expt (funcall cdf (1- k)) 6)))))
         (exact-p16  (- 1d0 (expt (funcall cdf 15) 6)))
         (d-best (doquery :importance #'dnd-best-stat '(6) :samples 100000)))
    (format t "   Single 3d6 mean = ~,2f (exact, 216 runs)~%"
            (float (expect #'identity d-3d6)))
    (format t "   Best of six 3d6: mean ~,2f (:importance), ~,2f (exact) | P(max >= 16) ~,3f (:importance), ~,3f (exact)~%"
            (float (expect #'identity d-best)) exact-mean
            (float (prob (lambda (x) (>= x 16)) d-best)) exact-p16))

  (format t "~%================================================================~%")
  (format t "7. Think Bayes Ch. 8: World Cup Goal Rates & Match Prediction~%")
  (let ((germany-draws (doquery :lmh #'world-cup-goals '((4 0 2 2 1 7))
                                :samples 6000 :burn-in 1500)))
    (summarize-samples germany-draws :names '("lambda_GER")))
  (let ((match-dist (doquery :importance #'world-cup-match-outcome
                             '((4 0 2 2 1 7) (3 0 4 1 2 1))
                             :samples 20000)))
    (format t "   Rematch outcome probabilities (:importance, 20000 runs):~%")
    (show match-dist))

  (format t "~%================================================================~%")
  (format t "8. Think Bayes Ch. 9: Price Is Right Optimal Showcase Bid~%")
  (let ((prices (doquery :lmh #'showcase-bid-posterior '(26000d0)
                         :samples 10000 :burn-in 2000)))
    (summarize-samples prices :names '("showcase_V"))
    (multiple-value-bind (best-bid max-gain) (optimal-showcase-bid prices)
      (format t "   Given guess $26,000 -> Optimal bid = $~a, Expected gain = $~,2f~%"
              best-bid max-gain)))

  (format t "~%================================================================~%")
  (format t "9. Think Bayes Ch. 10: Bayes Factor for Euro Coin (140/250 Heads)~%")
  (multiple-value-bind (_d0 ev-fair _r0)
      (doquery :enumerate #'euro-hypothesis-fair '(140 250))
    (declare (ignore _d0 _r0))
    (multiple-value-bind (_d1 ev-biased _r1)
        (doquery :enumerate #'euro-hypothesis-biased '(140 250))
      (declare (ignore _d1 _r1))
      (let ((bf-biased-over-fair (/ (float ev-biased 1d0) (float ev-fair 1d0))))
        (format t "   P(data | fair) = ~,6e | P(data | biased) = ~,6e | BF(biased/fair) = ~,3f~%"
                (float ev-fair 1d0) (float ev-biased 1d0) bf-biased-over-fair))))

  (format t "~%================================================================~%")
  (format t "10. Think Bayes Ch. 14: Right-Censored Lifetime Survival Analysis~%")
  (let ((surv-draws (doquery :lmh #'censored-lifetime-model
                             '((120d0 185d0 240d0 310d0) (300d0 300d0 350d0 400d0))
                             :samples 8000 :burn-in 2000)))
    (summarize-samples surv-draws :names '("fail_rate" "mean_life")))

  (format t "~%================================================================~%")
  (format t "11. Think Bayes Ch. 15: Mark-and-Recapture Population Size~%")
  (let ((pop-dist (doquery :enumerate #'mark-recapture-model '(25 20 4 :max-n 400))))
    (multiple-value-bind (lo hi) (dist-interval pop-dist 0.90d0)
      (format t "   K=25, n=20, k=4 -> E[N] = ~,1f, 90% DIST-INTERVAL [~a, ~a]~%"
              (float (expect #'identity pop-dist)) lo hi)))

  (format t "~%================================================================~%")
  (format t "12. Think Bayes Ch. 17: Bayesian Linear Regression (Height -> Weight)~%")
  (multiple-value-bind (reg-chains _stats)
      (doquery-chains :lmh #'linear-regression-tb (list *height-weight-data*)
                      :chains 4 :samples 8000 :burn-in 2500)
    (declare (ignore _stats))
    (summarize-chains reg-chains :names '("alpha_wt" "beta_slope" "sigma")))

  :done)

(run-all-think-bayes)
