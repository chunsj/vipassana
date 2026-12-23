;;;; src/optimization.lisp -- linear and quadratic programming, mean-variance portfolios, the critical line algorithm.

(in-package #:vipassana)

;;; Linear programming, quadratic programming (Frank-Wolfe) and the critical line
;;; algorithm.  Like the linear algebra above, these work on plain numbers and have
;;; no gradient.
;;;
;;; A linear constraint is a list  (a1 ... an RELATION rhs)  with RELATION one of
;;; :<  :>  :=  (also :<= :>= :==), meaning  a1 x1 + ... + an xn  RELATION  rhs.
;;; By default every variable is non-negative; SIGNS (a list with :> for x >= 0,
;;; :< for x <= 0 and := for a free variable) changes that.

(defun %lp-vector (x who)
  "A fresh (SIMPLE-ARRAY DOUBLE-FLOAT (*)) from a list, a vector or any array of reals."
  (let* ((flat (typecase x
                 (list x)
                 (string (error "~a: expected numbers, got ~s" who x))
                 (vector (coerce x 'list))
                 (array (loop :for i :below (array-total-size x) :collect (row-major-aref x i)))
                 (t (error "~a: expected a list or vector of numbers, got ~s" who x))))
         (out (make-array (length flat) :element-type 'double-float)))
    (loop :for v :in flat :for i :from 0
          :do (unless (realp v) (error "~a: ~s is not a real number" who v))
             (setf (aref out i) (coerce v 'double-float)))
    out))

(defun %bound-vector (b n who)
  "N doubles from the number or the sequence B."
  (if (realp b)
      (make-array n :element-type 'double-float :initial-element (coerce b 'double-float))
      (let ((v (%lp-vector b who)))
        (unless (= (length v) n) (error "~a: a bound has ~d entries, expected ~d" who (length v) n))
        v)))

(defun %lp-relation (op who)
  (case op
    ((:< :<=) :<)
    ((:> :>=) :>)
    ((:= :==) :=)
    (t (error "~a: unknown constraint relation ~s (use :<, :> or :=)" who op))))

(defun %lp-rows (constraints n who)
  "A list of (A-ROW RELATION RHS) from constraints (a1 ... an RELATION rhs)."
  (mapcar (lambda (con)
            (unless (and (consp con) (= (length con) (+ n 2)))
              (error "~a: a constraint needs ~d coefficients, a relation and a right-hand side; got ~s" who n con))
            (let ((rhs (nth (1+ n) con)))
              (unless (realp rhs) (error "~a: the right-hand side ~s is not a real number" who rhs))
              (list (%lp-vector (subseq con 0 n) who)
                    (%lp-relation (nth n con) who)
                    (coerce rhs 'double-float))))
          constraints))

(defun %lp-signs (signs n who)
  (if (null signs)
      (make-list n :initial-element :>)
      (progn
        (unless (= (length signs) n) (error "~a: SIGNS has ~d entries, expected ~d" who (length signs) n))
        (mapcar (lambda (s) (case s
                              ((:> :>=) :>) ((:< :<=) :<) ((:= :free) :=)
                              (t (error "~a: unknown sign ~s (use :>, :< or :=)" who s))))
                signs))))

(defun %simplex-pivot (tab z row col ncols)
  (declare (type (simple-array double-float (* *)) tab) (type (simple-array double-float (*)) z)
           (type fixnum row col ncols))
  (let ((m (array-dimension tab 0)) (p (aref tab row col)))
    (dotimes (j (1+ ncols)) (setf (aref tab row j) (/ (aref tab row j) p)))
    (dotimes (i m)
      (unless (= i row)
        (let ((f (aref tab i col)))
          (unless (zerop f)
            (dotimes (j (1+ ncols)) (decf (aref tab i j) (* f (aref tab row j))))
            (setf (aref tab i col) 0d0)))))
    (let ((f (aref z col)))
      (unless (zerop f)
        (dotimes (j (1+ ncols)) (decf (aref z j) (* f (aref tab row j))))
        (setf (aref z col) 0d0)))))

(defun %simplex-run (tab z basis ncols allowed)
  "Simplex iterations with Bland's rule (no cycling) on the tableau TAB, m x (NCOLS + 1)
with the right-hand side last, the reduced costs Z (Z[NCOLS] is minus the objective) and the
basic column of each row in BASIS.  Only columns below ALLOWED may enter the basis.
Returns :OPTIMAL or :UNBOUNDED."
  (declare (type (simple-array double-float (* *)) tab) (type (simple-array double-float (*)) z)
           (type (simple-array fixnum (*)) basis) (type fixnum ncols allowed))
  (let ((m (array-dimension tab 0)) (tol 1d-9))
    (loop :repeat 200000
          :do (let ((enter (loop :for j :below allowed :when (< (aref z j) (- tol)) :return j)))
               (unless enter (return-from %simplex-run :optimal))
               (let ((row -1) (best 0d0))
                 (dotimes (i m)
                   (let ((p (aref tab i enter)))
                     (when (> p tol)
                       (let ((r (/ (max 0d0 (aref tab i ncols)) p)))
                         (when (or (< row 0)
                                   (< r (- best (* 1d-12 (+ 1d0 (abs best)))))
                                   (and (<= r (+ best (* 1d-12 (+ 1d0 (abs best)))))
                                        (< (aref basis i) (aref basis row))))
                           (setf row i best r))))))
                 (when (< row 0) (return-from %simplex-run :unbounded))
                 (%simplex-pivot tab z row enter ncols)
                 (setf (aref basis row) enter))))
    (error "LINEAR-PROGRAM: too many simplex iterations")))

(defun %simplex (c rows signs maximize)
  "Two-phase simplex.  C is the objective vector, ROWS the parsed constraints and SIGNS the
parsed signs.  Returns (values X OBJECTIVE STATUS)."
  (let* ((n (length c))
         ;; each structural column k is  coef * x_j  (a free variable has two)
         (cols (loop :for j :below n :for s :in signs
                     :append (ecase s
                              (:> (list (cons j 1d0)))
                              (:< (list (cons j -1d0)))
                              (:= (list (cons j 1d0) (cons j -1d0))))))
         (ny (length cols))
         (m (length rows))
         (ops (mapcar (lambda (r) (if (< (third r) 0d0)
                                      (case (second r) (:< :>) (:> :<) (t (second r)))
                                      (second r)))
                      rows))
         (ns (count-if (lambda (o) (member o '(:< :>))) ops))
         (na (count-if (lambda (o) (member o '(:> :=))) ops))
         (ncols (+ ny ns na))
         (real-cols (+ ny ns))
         (bnorm (loop :for r :in rows :sum (abs (third r))))
         (tab (make-array (list m (1+ ncols)) :element-type 'double-float :initial-element 0d0))
         (basis (make-array m :element-type 'fixnum :initial-element 0))
         (slack ny) (art real-cols))
    (loop :for r :in rows :for op :in ops :for i :from 0
          :do (let ((sg (if (< (third r) 0d0) -1d0 1d0)))
               (loop :for (j . coef) :in cols :for k :from 0
                     :do (setf (aref tab i k) (* sg coef (aref (first r) j))))
               (setf (aref tab i ncols) (* sg (third r)))
               (ecase op
                 (:< (setf (aref tab i slack) 1d0 (aref basis i) slack) (incf slack))
                 (:> (setf (aref tab i slack) -1d0) (incf slack)
                  (setf (aref tab i art) 1d0 (aref basis i) art) (incf art))
                 (:= (setf (aref tab i art) 1d0 (aref basis i) art) (incf art)))))
    ;; phase 1: minimise the sum of the artificial variables
    (when (plusp na)
      (let ((z (make-array (1+ ncols) :element-type 'double-float :initial-element 0d0)))
        (loop :for j :from real-cols :below ncols :do (setf (aref z j) 1d0))
        (dotimes (i m)
          (when (>= (aref basis i) real-cols)
            (dotimes (j (1+ ncols)) (decf (aref z j) (aref tab i j)))))
        (%simplex-run tab z basis ncols ncols)
        (when (> (- (aref z ncols)) (* 1d-7 (+ 1d0 bnorm)))
          (return-from %simplex (values nil nil :infeasible)))
        ;; artificial variables still basic sit at zero: pivot them out where a row allows it;
        ;; a row with no real entry is redundant and stays inert
        (dotimes (i m)
          (when (>= (aref basis i) real-cols)
            (let ((j nil) (big 1d-9))
              (dotimes (k real-cols) (when (> (abs (aref tab i k)) big) (setf big (abs (aref tab i k)) j k)))
              (when j
                (%simplex-pivot tab z i j ncols)
                (setf (aref basis i) j)))))))
    ;; phase 2: the real objective
    (let ((z (make-array (1+ ncols) :element-type 'double-float :initial-element 0d0))
          (cost (make-array ncols :element-type 'double-float :initial-element 0d0)))
      (loop :for (j . coef) :in cols :for k :from 0
            :do (setf (aref cost k) (* (if maximize -1d0 1d0) coef (aref c j))))
      (dotimes (j ncols) (setf (aref z j) (aref cost j)))
      (dotimes (i m)
        (let ((cb (aref cost (aref basis i))))
          (unless (zerop cb)
            (dotimes (j (1+ ncols)) (decf (aref z j) (* cb (aref tab i j)))))))
      (when (eq (%simplex-run tab z basis ncols real-cols) :unbounded)
        (return-from %simplex (values nil nil :unbounded)))
      (let ((y (make-array ncols :element-type 'double-float :initial-element 0d0))
            (x (make-array n :element-type 'double-float :initial-element 0d0)))
        (dotimes (i m) (setf (aref y (aref basis i)) (max 0d0 (aref tab i ncols))))
        (loop :for (j . coef) :in cols :for k :from 0 :do (incf (aref x j) (* coef (aref y k))))
        (values x (loop :for j :below n :sum (* (aref c j) (aref x j))) :optimal)))))

(defun linear-program (c constraints &key (optimize :minimize) signs)
  "Solve the linear program  optimise c.x  subject to the CONSTRAINTS by the two-phase
simplex method (Bland's rule, so it cannot cycle).  C is a list or vector of the n
objective coefficients; CONSTRAINTS is a list of (a1 ... an RELATION rhs) with RELATION
one of :<  :>  :=; OPTIMIZE is :MINIMIZE (default) or :MAXIMIZE.  Variables are
non-negative unless SIGNS (a list of :> for x >= 0, :< for x <= 0, := for a free
variable) says otherwise.
Returns (values X OBJECTIVE STATUS).  STATUS is :OPTIMAL (X is a vertex of the feasible
region, a vector of doubles, and OBJECTIVE is c.x), :INFEASIBLE or :UNBOUNDED (X and
OBJECTIVE are then NIL).  Dense tableau: meant for problems of up to a few hundred
variables and constraints."
  (let* ((c (%lp-vector c "LINEAR-PROGRAM")) (n (length c)))
    (unless (member optimize '(:minimize :maximize))
      (error "LINEAR-PROGRAM: OPTIMIZE must be :MINIMIZE or :MAXIMIZE, got ~s" optimize))
    (%simplex c (%lp-rows constraints n "LINEAR-PROGRAM") (%lp-signs signs n "LINEAR-PROGRAM")
              (eq optimize :maximize))))

(defun box-constraints (n &key lower upper sum)
  "The constraints of a box and a budget on N variables, in the form LINEAR-PROGRAM takes:
x_i >= LOWER_i, x_i <= UPPER_i (each a number or a sequence of N numbers, NIL for none)
and sum x_i = SUM (NIL for none)."
  (let ((lo (and lower (%bound-vector lower n "BOX-CONSTRAINTS")))
        (hi (and upper (%bound-vector upper n "BOX-CONSTRAINTS"))))
    (flet ((unit (i) (loop :for j :below n :collect (if (= i j) 1d0 0d0))))
      (append (when sum (list (append (make-list n :initial-element 1d0) (list := sum))))
              (when lo (loop :for i :below n :collect (append (unit i) (list :> (aref lo i)))))
              (when hi (loop :for i :below n :collect (append (unit i) (list :< (aref hi i)))))))))

(defun quadratic-program (q c constraints &key signs x0 (tolerance 1d-7) (max-iterations 20000))
  "Minimise  1/2 x'Qx + c'x  over the polytope given by the linear CONSTRAINTS (as in
LINEAR-PROGRAM, with the same SIGNS) by the Frank-Wolfe method: each step solves the linear
program that minimises the current gradient Qx + c over the polytope and moves towards its
solution by an exact line search.  Q must be positive semi-definite (it is symmetrised
first; an indefinite Q is an error), C a vector or NIL, and the polytope bounded and
non-empty.  X0 is an optional feasible starting point (the default is a vertex found by the
simplex method).  The iteration stops when the duality gap g.(x - s) falls below TOLERANCE
(an absolute number: it bounds the distance of the objective from its minimum), or after MAX-ITERATIONS, with a
warning.  Frank-Wolfe converges slowly (the gap falls like 1/k), so for the budget-and-bounds
problems of portfolio selection CLA is exact and much faster.
Returns (values X OBJECTIVE GAP ITERATIONS)."
  (let* ((q (%plain-matrix q "QUADRATIC-PROGRAM")) (n (array-dimension q 0))
         (c (if c (%lp-vector c "QUADRATIC-PROGRAM")
                (make-array n :element-type 'double-float :initial-element 0d0))))
    (unless (and (= n (array-dimension q 1)) (= n (length c)))
      (error "QUADRATIC-PROGRAM: Q must be n x n and C of length n"))
    (dotimes (i n)
      (dotimes (j i)
        (let ((s (* 0.5d0 (+ (aref q i j) (aref q j i)))))
          (setf (aref q i j) s (aref q j i) s))))
    (let ((lam (symmetric-eigen q)))
      (when (< (aref lam (1- n)) (- (* 1d-9 (max 1d0 (abs (aref lam 0))))))
        (error "QUADRATIC-PROGRAM: Q is not positive semi-definite (smallest eigenvalue ~,3e); Frank-Wolfe needs a convex objective"
               (aref lam (1- n)))))
    (let* ((x (if x0
                  (let ((v (%lp-vector x0 "QUADRATIC-PROGRAM")))
                    (unless (= (length v) n) (error "QUADRATIC-PROGRAM: X0 must have ~d entries" n))
                    v)
                  (multiple-value-bind (v obj status)
                      (linear-program (make-list n :initial-element 0) constraints :signs signs)
                    (declare (ignore obj))
                    (unless (eq status :optimal)
                      (error "QUADRATIC-PROGRAM: the constraints are ~(~a~)" status))
                    v)))
           (g (make-array n :element-type 'double-float))
           (gap 0d0) (iter 0))
      (loop
        (dotimes (i n)
          (setf (aref g i) (+ (aref c i) (loop :for j :below n :sum (* (aref q i j) (aref x j))))))
        (multiple-value-bind (v obj status) (linear-program g constraints :signs signs)
          (declare (ignore obj))
          (unless (eq status :optimal)
            (error "QUADRATIC-PROGRAM: a linear subproblem is ~(~a~); the feasible set must be bounded and non-empty"
                   status))
          (setf gap (loop :for i :below n :sum (* (aref g i) (- (aref x i) (aref v i)))))
          (when (or (<= gap tolerance) (>= iter max-iterations)) (return))
          (let* ((dqd (loop :for i :below n
                            :sum (* (- (aref v i) (aref x i))
                                   (loop :for j :below n :sum (* (aref q i j) (- (aref v j) (aref x j)))))))
                 (gamma (if (> dqd 0d0) (min 1d0 (/ gap dqd)) 1d0)))
            (dotimes (i n) (incf (aref x i) (* gamma (- (aref v i) (aref x i)))))
            (incf iter))))
      (when (> gap tolerance)
        (warn "QUADRATIC-PROGRAM: stopped after ~d iterations with duality gap ~,3e (tolerance ~,3e)"
              iter gap tolerance))
      (values x
              (+ (loop :for i :below n :sum (* (aref c i) (aref x i)))
                 (* 0.5d0 (loop :for i :below n :sum (* (aref x i) (loop :for j :below n :sum (* (aref q i j) (aref x j)))))))
              gap iter))))

(defun mean-variance-portfolio (mu cov &key target-return (lower 0) (upper 1) (sum 1) constraints
                                         (tolerance 1d-7) (max-iterations 20000))
  "The minimum-variance portfolio w for expected returns MU and covariance COV, by
Frank-Wolfe (see QUADRATIC-PROGRAM): minimise w'Cw subject to LOWER <= w_i <= UPPER (numbers
or sequences; NIL for no bound), sum w = SUM (NIL for none), mu.w >= TARGET-RETURN (if given)
and any further linear CONSTRAINTS (lists  (a1 ... an RELATION rhs)).  Weights are free
variables, so a negative LOWER allows short positions.  A target above the largest
attainable return is an error.
Returns (values WEIGHTS RETURN VARIANCE GAP)."
  (let* ((mu (%lp-vector mu "MEAN-VARIANCE-PORTFOLIO")) (n (length mu))
         (cov (%plain-matrix cov "MEAN-VARIANCE-PORTFOLIO"))
         (free (make-list n :initial-element :=))
         (base (append (box-constraints n :lower lower :upper upper :sum sum) constraints)))
    (unless (and (= n (array-dimension cov 0)) (= n (array-dimension cov 1)))
      (error "MEAN-VARIANCE-PORTFOLIO: COV must be ~d x ~d" n n))
    (when target-return
      (multiple-value-bind (x best status) (linear-program mu base :optimize :maximize :signs free)
        (declare (ignore x))
        (unless (eq status :optimal) (error "MEAN-VARIANCE-PORTFOLIO: the constraints are ~(~a~)" status))
        (when (> target-return (+ best (* 1d-9 (max 1d0 (abs best)))))
          (error "MEAN-VARIANCE-PORTFOLIO: target return ~f exceeds the largest attainable return ~f"
                 target-return best))))
    (multiple-value-bind (w obj gap)
        (quadratic-program cov nil
                           (if target-return
                               (append base (list (append (coerce mu 'list) (list :> target-return))))
                               base)
                           :signs free :tolerance tolerance :max-iterations max-iterations)
      (declare (ignore obj))
      (values w
              (loop :for i :below n :sum (* (aref mu i) (aref w i)))
              (loop :for i :below n :sum (* (aref w i) (loop :for j :below n :sum (* (aref cov i j) (aref w j)))))
              gap))))

;;; The critical line algorithm (Markowitz) for  max  lambda mu.x - 1/2 x'Cx
;;; subject to  A x = b  and  lower <= x <= upper.  The solution x(lambda) is
;;; piecewise linear in lambda; the "corner portfolios" are the points where a
;;; variable reaches a bound or leaves one.  Between two corners every portfolio on
;;; the efficient frontier is a convex combination of them.

(defstruct (efficient-frontier (:conc-name frontier-))
  "The distinct corner portfolios of an efficient frontier, from the largest return down to
the minimum-variance portfolio.  PORTFOLIOS is a k x n matrix with one portfolio per row;
RETURNS, VARIANCES and LAMBDAS are vectors of length k.  Each lambda is the value, falling
from infinity (stored as MOST-POSITIVE-DOUBLE-FLOAT for the largest-return portfolio) to 0,
at which the frontier reaches that portfolio; it stays there until the next lambda."
  portfolios returns variances lambdas mu covariance)

(defun %dense-solve (m rhs)
  "Solve M X = RHS by Gaussian elimination with partial pivoting.  M (s x s) and RHS (s x k)
are overwritten; RHS comes back holding X, or NIL if M is singular."
  (declare (type (simple-array double-float (* *)) m rhs))
  (let* ((s (array-dimension m 0)) (k (array-dimension rhs 1))
         (scale (max 1d-300 (loop :for i :below s :maximize (loop :for j :below s :maximize (abs (aref m i j)))))))
    (dotimes (c s)
      (let ((p c))
        (loop :for i :from (1+ c) :below s :when (> (abs (aref m i c)) (abs (aref m p c))) :do (setf p i))
        (when (< (abs (aref m p c)) (* 1d-13 scale)) (return-from %dense-solve nil))
        (unless (= p c)
          (dotimes (j s) (rotatef (aref m c j) (aref m p j)))
          (dotimes (j k) (rotatef (aref rhs c j) (aref rhs p j))))
        (loop :for i :from (1+ c) :below s
              :do (let ((f (/ (aref m i c) (aref m c c))))
                   (unless (zerop f)
                     (loop :for j :from c :below s :do (decf (aref m i j) (* f (aref m c j))))
                     (dotimes (j k) (decf (aref rhs i j) (* f (aref rhs c j)))))))))
    (loop :for i :from (1- s) :downto 0
          :do (dotimes (j k)
               (let ((sum (aref rhs i j)))
                 (loop :for q :from (1+ i) :below s :do (decf sum (* (aref m i q) (aref rhs q j))))
                 (setf (aref rhs i j) (/ sum (aref m i i))))))
    rhs))

(defun %cla-system (c a b mu state lb ub)
  "Solve the KKT system of the CLA for the variables' STATE (+1 at the upper bound, -1 at the
lower bound, 0 free).  The solution is  alpha + lambda beta  in the unknowns (x, multipliers):
returns (values ALPHA BETA), vectors of length n + m, or NIL if the system is singular."
  (let* ((n (length mu)) (m (array-dimension a 0)) (s (+ n m))
         (mat (make-array (list s s) :element-type 'double-float :initial-element 0d0))
         (rhs (make-array (list s 2) :element-type 'double-float :initial-element 0d0))
         (kv (make-array n :element-type 'double-float :initial-element 0d0)))
    (dotimes (i n)
      (let ((st (aref state i)))
        (setf (aref kv i) (cond ((> st 0) (aref ub i)) ((< st 0) (aref lb i)) (t 0d0)))
        (if (zerop st)
            (progn
              (dotimes (j n) (setf (aref mat i j) (aref c i j)))
              (dotimes (r m)
                (setf (aref mat i (+ n r)) (aref a r i)
                      (aref mat (+ n r) i) (aref a r i)))
              (setf (aref rhs i 1) (aref mu i)))
            (setf (aref mat i i) 1d0 (aref rhs i 0) (aref kv i)))))
    (dotimes (r m)
      (setf (aref rhs (+ n r) 0)
            (- (aref b r) (loop :for i :below n :sum (* (aref a r i) (aref kv i))))))
    (let ((sol (%dense-solve mat rhs)))
      (when sol
        (values (let ((v (make-array s :element-type 'double-float)))
                  (dotimes (i s v) (setf (aref v i) (aref sol i 0))))
                (let ((v (make-array s :element-type 'double-float)))
                  (dotimes (i s v) (setf (aref v i) (aref sol i 1)))))))))

(defun %cla-p-times (c a v n m j)
  "Component J of  [C A'] v  for the vector V of length n + m."
  (+ (loop :for k :below n :sum (* (aref c j k) (aref v k)))
     (loop :for r :below m :sum (* (aref a r j) (aref v (+ n r))))))

(defun %cla-start-valid-p (c a b mu state lb ub x0)
  "True if STATE is a valid starting basis at lambda = infinity for the corner X0: the free
variables do not move (beta = 0) and every variable at a bound is held there strictly (a
multiplier of zero would mean another portfolio has the same, largest, return)."
  (let ((n (length mu)) (m (array-dimension a 0)))
    (multiple-value-bind (alpha beta) (%cla-system c a b mu state lb ub)
      (when alpha
        (let ((tol 1d-7) (scale (max 1d0 (loop :for i :below n :maximize (abs (aref mu i))))))
          (and (loop :for i :below n :always (< (abs (- (aref alpha i) (aref x0 i))) tol))
               (loop :for i :below n :always (or (/= (aref state i) 0) (< (abs (aref beta i)) tol)))
               (loop :for j :below n
                     :always (let ((delta (- (%cla-p-times c a beta n m j) (aref mu j))))
                              (cond ((> (aref state j) 0) (< delta (- (* 1d-9 scale))))
                                    ((< (aref state j) 0) (> delta (* 1d-9 scale)))
                                    (t t))))))))))

(defun cla (mu cov &key a b lower upper)
  "The critical line algorithm: the whole mean-variance efficient frontier, exactly, of the
problem  maximise lambda mu.x - 1/2 x'Cov x  subject to  A x = b  and  LOWER <= x <= UPPER
for every lambda >= 0.  MU is the vector of expected returns, COV the covariance matrix.
A (m x n, default one row of ones) and B (a vector of m numbers, or a number if m = 1;
default 1) are the equality constraints, i.e. the budget; LOWER and UPPER are numbers or
sequences (defaults 0 and 1, i.e. long-only, fully invested).  A must have full row rank.
The start is the portfolio of largest return, found by the simplex method.  If several
portfolios tie for the largest return (assets with equal expected returns at the margin) the
frontier is not determined by this algorithm and CLA signals an error; separate the returns
by a negligible amount.
Returns an EFFICIENT-FRONTIER; query it with FRONTIER-PORTFOLIO and the accessors
FRONTIER-PORTFOLIOS, FRONTIER-RETURNS, FRONTIER-VARIANCES and FRONTIER-LAMBDAS."
  (let* ((a-given a)
         (mu (%lp-vector mu "CLA")) (n (length mu))
         (c (%plain-matrix cov "CLA"))
         (a (if a (%plain-matrix a "CLA")
                (make-array (list 1 n) :element-type 'double-float :initial-element 1d0)))
         (m (array-dimension a 0))
         (b (cond ((and (null b) a-given) (error "CLA: A is given, so B is needed"))
                  ((null b) (%lp-vector (list 1) "CLA"))
                  ((realp b) (%lp-vector (list b) "CLA"))
                  (t (%lp-vector b "CLA"))))
         (lb (%bound-vector (or lower 0) n "CLA"))
         (ub (%bound-vector (or upper 1) n "CLA"))
         (tol 1d-9))
    (unless (and (= n (array-dimension c 0)) (= n (array-dimension c 1)) (= n (array-dimension a 1)) (= m (length b)))
      (error "CLA: MU has ~d entries, so COV must be ~d x ~d, A m x ~d and B of length m" n n n n))
    (let ((cmax (max 1d0 (loop :for i :below (* n n) :maximize (abs (row-major-aref c i))))))
      (dotimes (i n)
        (dotimes (j i)
          (when (> (abs (- (aref c i j) (aref c j i))) (* 1d-8 cmax))
            (error "CLA: the covariance matrix is not symmetric"))
          (let ((s (* 0.5d0 (+ (aref c i j) (aref c j i)))))
            (setf (aref c i j) s (aref c j i) s)))))
    (dotimes (i n)
      (when (> (aref lb i) (aref ub i)) (error "CLA: LOWER exceeds UPPER for variable ~d" i)))
    (unless (= (matrix-rank a) m) (error "CLA: the rows of A are linearly dependent"))
    ;; starting corner: the portfolio of largest return
    (let ((x0 (multiple-value-bind (x ret status)
                  (linear-program mu
                                  (append (loop :for r :below m
                                                :collect (append (loop :for j :below n :collect (aref a r j))
                                                                (list := (aref b r))))
                                          (box-constraints n :lower lb :upper ub))
                                  :optimize :maximize :signs (make-list n :initial-element :=))
                (declare (ignore ret))
                (unless (eq status :optimal) (error "CLA: the constraints are ~(~a~)" status))
                x))
          (state (make-array n :element-type 'fixnum :initial-element 0))
          (fixed (make-array n :initial-element nil)))
      (dotimes (i n)
        (cond ((<= (- (aref ub i) (aref lb i)) tol)
               (setf (aref fixed i) t (aref state i) -1 (aref x0 i) (aref lb i)))
              ((< (abs (- (aref x0 i) (aref ub i))) tol) (setf (aref state i) 1 (aref x0 i) (aref ub i)))
              ((< (abs (- (aref x0 i) (aref lb i))) tol) (setf (aref state i) -1 (aref x0 i) (aref lb i)))))
      ;; the free variables must form a basis of size m; at a degenerate corner some variables
      ;; sitting at a bound have to be freed, and only some choices satisfy the optimality conditions
      (let* ((free-now (count 0 state))
             (need (- m free-now)))
        (when (< need 0) (error "CLA: the starting portfolio has more free variables than constraints"))
        (let ((candidates (sort (loop :for i :below n :unless (or (zerop (aref state i)) (aref fixed i)) :collect i)
                                #'> :key (lambda (i) (aref mu i))))
              (trials 0))
          (labels ((attempt (cands k chosen)
                     (cond ((zerop k)
                            (when (> (incf trials) 20000) (error "CLA: cannot find a starting basis (degenerate start)"))
                            (let ((st (copy-seq state)))
                              (dolist (i chosen) (setf (aref st i) 0))
                              (when (%cla-start-valid-p c a b mu st lb ub x0)
                                (replace state st)
                                t)))
                           ((< (length cands) k) nil)
                           (t (or (attempt (cdr cands) (1- k) (cons (car cands) chosen))
                                  (attempt (cdr cands) k chosen))))))
            (unless (attempt candidates need nil)
              (error "CLA: no valid starting basis: the largest return is attained by several portfolios (for instance two assets with the same expected return at the margin), or the constraints leave a single portfolio; make the expected returns distinct, e.g. by adding a tiny different amount to each")))))
      ;; the critical lines
      (let ((corners (list (copy-seq x0))) (lams (list most-positive-double-float))
            (lam-cur nil) (last nil) (iter 0)
            (btol 1d-9)
            (dtol (* 1d-9 (max 1d0 (loop :for i :below n :maximize (abs (aref mu i)))))))
        (loop
          (when (> (incf iter) (+ 1000 (* 100 n))) (error "CLA: too many iterations"))
          (multiple-value-bind (alpha beta) (%cla-system c a b mu state lb ub)
            (unless alpha (error "CLA: the KKT system is singular (dependent constraints or a degenerate corner)"))
            (let ((best nil) (best-lam 0d0) (best-kind nil))
              (flet ((consider (lam i kind)
                       (when (and (> lam 0d0)
                                  (or (null lam-cur) (<= lam (+ lam-cur (* 1d-9 (+ 1d0 (abs lam-cur))))))
                                  (not (eql i last))
                                  (or (null best) (> lam best-lam)))
                         (setf best i best-lam lam best-kind kind))))
                (dotimes (i n)
                  (unless (aref fixed i)
                    (if (zerop (aref state i))
                        (let ((bi (aref beta i)) (ai (aref alpha i)))
                          (cond ((< bi (- btol)) (consider (/ (- (aref ub i) ai) bi) i :to-upper))
                                ((> bi btol) (consider (/ (- (aref lb i) ai) bi) i :to-lower))))
                        (let ((g (%cla-p-times c a alpha n m i))
                              (d (- (%cla-p-times c a beta n m i) (aref mu i))))
                          (cond ((and (> (aref state i) 0) (< d (- dtol))) (consider (/ (- g) d) i :enter))
                                ((and (< (aref state i) 0) (> d dtol)) (consider (/ (- g) d) i :enter))))))))
              (let ((x (make-array n :element-type 'double-float)))
                (cond
                  ((null best)
                   ;; no more events with positive lambda: lambda = 0, the minimum-variance portfolio
                   (dotimes (i n) (setf (aref x i) (aref alpha i)))
                   (push x corners) (push 0d0 lams)
                   (return))
                  (t
                   (dotimes (i n) (setf (aref x i) (+ (aref alpha i) (* best-lam (aref beta i)))))
                   (ecase best-kind
                     (:to-upper (setf (aref x best) (aref ub best) (aref state best) 1))
                     (:to-lower (setf (aref x best) (aref lb best) (aref state best) -1))
                     (:enter (setf (aref state best) 0)))
                   (push x corners) (push best-lam lams)
                   (setf lam-cur best-lam last best)))))))
        (setf corners (nreverse corners) lams (nreverse lams))
        ;; an entering variable does not move the portfolio, so some corners repeat the one
        ;; before them (the portfolio stays put while lambda falls from one to the other);
        ;; keep the first, the lambda at which the portfolio is reached
        (let ((keep-c (list (first corners))) (keep-l (list (first lams))))
          (loop :for x :in (rest corners) :for l :in (rest lams)
                :do (unless (loop :for i :below n :always (< (abs (- (aref x i) (aref (first keep-c) i))) 1d-10))
                     (push x keep-c) (push l keep-l)))
          (setf corners (nreverse keep-c) lams (nreverse keep-l)))
        (let* ((k (length corners))
               (port (make-array (list k n) :element-type 'double-float))
               (rets (make-array k :element-type 'double-float))
               (vars (make-array k :element-type 'double-float)))
          (loop :for x :in corners :for r :from 0
                :do (dotimes (i n) (setf (aref port r i) (aref x i)))
                   (setf (aref rets r) (loop :for i :below n :sum (* (aref mu i) (aref x i)))
                         (aref vars r) (loop :for i :below n
                                             :sum (* (aref x i) (loop :for j :below n :sum (* (aref c i j) (aref x j)))))))
          (make-efficient-frontier :portfolios port :returns rets :variances vars
                                   :lambdas (coerce lams '(simple-array double-float (*)))
                                   :mu mu :covariance c))))))

(defun frontier-portfolio (frontier target-return)
  "The efficient portfolio of FRONTIER (from CLA) whose expected return is TARGET-RETURN: the
convex combination of the two neighbouring corner portfolios, which is exact because the
frontier is linear in the weights between corners.  Returns (values WEIGHTS RETURN VARIANCE).
The return must lie between that of the minimum-variance portfolio and the largest return."
  (let* ((rets (frontier-returns frontier)) (port (frontier-portfolios frontier))
         (k (length rets)) (n (array-dimension port 1))
         (hi (aref rets 0)) (lo (aref rets (1- k)))
         (w (make-array n :element-type 'double-float)))
    (when (or (> target-return (+ hi (* 1d-9 (max 1d0 (abs hi)))))
              (< target-return (- lo (* 1d-9 (max 1d0 (abs lo))))))
      (error "FRONTIER-PORTFOLIO: target return ~f is outside the frontier [~f, ~f]" target-return lo hi))
    (let ((r (max lo (min hi target-return))))
      (if (= k 1)
          (dotimes (i n) (setf (aref w i) (aref port 0 i)))
          (let ((seg (or (loop :for s :from 0 :below (1- k) :when (>= r (aref rets (1+ s))) :return s) (- k 2))))
            (let* ((r0 (aref rets seg)) (r1 (aref rets (1+ seg)))
                   (tt (if (= r0 r1) 0d0 (/ (- r r1) (- r0 r1)))))
              (dotimes (i n) (setf (aref w i) (+ (* tt (aref port seg i)) (* (- 1d0 tt) (aref port (1+ seg) i)))))))))
    (let ((c (frontier-covariance frontier)) (mu (frontier-mu frontier)))
      (values w
              (loop :for i :below n :sum (* (aref mu i) (aref w i)))
              (loop :for i :below n :sum (* (aref w i) (loop :for j :below n :sum (* (aref c i j) (aref w j)))))))))

(defun mean-covariance (data &key (scale 1))
  "The sample mean vector and covariance matrix (divisor n - 1) of DATA, an n x p matrix with
one observation per row, e.g. periodic returns; both are multiplied by SCALE (12 turns monthly
returns into annual ones).  Returns (values MEAN COVARIANCE), ready for CLA."
  (let* ((x (%plain-matrix data "MEAN-COVARIANCE")) (n (array-dimension x 0)) (p (array-dimension x 1))
         (mean (make-array p :element-type 'double-float))
         (cov (make-array (list p p) :element-type 'double-float)))
    (when (< n 2) (error "MEAN-COVARIANCE needs at least two observations"))
    (dotimes (j p) (setf (aref mean j) (/ (loop :for i :below n :sum (aref x i j)) n)))
    (dotimes (j p)
      (dotimes (k (1+ j))
        (let ((s (/ (loop :for i :below n :sum (* (- (aref x i j) (aref mean j)) (- (aref x i k) (aref mean k))))
                    (- n 1d0))))
          (setf (aref cov j k) (* scale s) (aref cov k j) (* scale s)))))
    (dotimes (j p) (setf (aref mean j) (* scale (aref mean j))))
    (values mean cov)))
