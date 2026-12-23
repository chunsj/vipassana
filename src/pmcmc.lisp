;;;; src/pmcmc.lisp -- :PIMH and :PGIBBS.

(in-package #:vipassana)

;;; ------------------------------------------------------------------
;;; :PIMH and :PGIBBS -- particle MCMC (Andrieu, Doucet & Holenstein 2010)
;;; The chain's state is a whole execution (a finished particle).  Both
;;; algorithms are exact in the limit for any number of particles N >= 2 (>= 1
;;; for :PIMH), unlike SMC, whose results are only consistent as N grows, and
;;; they return complete, jointly correct samples of the query's result, so
;;; early parts of a long path are not hurt by the path degeneracy of SMC.

(defun pimh-query (thunk samples burn-in thin n threshold)
  "Particle independent Metropolis-Hastings: each iteration runs a fresh SMC and
replaces the current sample by a particle drawn from it with probability
min(1, Z'/Z), where Z and Z' are the evidence estimates.  Returns (values
samples statistics)."
  (multiple-value-bind (particles log-z) (smc-run thunk n threshold)
    (let ((current (select-particle particles))
          (current-log-z log-z)
          (steps 0)
          (accepts 0d0))
      (flet ((advance (counting)
               (multiple-value-bind (candidates candidate-log-z)
                   (smc-run thunk n threshold)
                 (let ((accept (if (>= candidate-log-z current-log-z)
                                   1d0
                                   (exp (- candidate-log-z current-log-z)))))
                   (when (< (random 1d0) accept)
                     (setf current (select-particle candidates)
                           current-log-z candidate-log-z))
                   (when counting
                     (incf steps)
                     (incf accepts accept))))))
        (loop :repeat burn-in :do (advance nil))
        (let ((results (loop :repeat samples
                             :do (loop :repeat thin :do (advance t))
                             :collect (particle-result current))))
          (values results
                  (list :acceptance (if (plusp steps) (/ accepts steps) 0d0))))))))

(defun pgibbs-query (thunk samples burn-in thin n threshold)
  "Particle Gibbs (iterated conditional SMC): each sweep reruns SMC with the
current sample as a reference particle that survives every resampling, then
draws the next sample from the final weights.  N must be at least 2.  Returns
(values samples statistics); :REFRESH-RATE is the fraction of sweeps that
changed the sample."
  (when (< n 2) (error ":PGIBBS needs at least 2 particles."))
  (let ((reference (select-particle (smc-run thunk n threshold)))
        (steps 0)
        (refreshed 0))
    (flet ((sweep (counting)
             (let ((new (select-particle (smc-run thunk n threshold
                                                  :reference reference))))
               (when counting
                 (incf steps)
                 (unless (equal (particle-choices new) (particle-choices reference))
                   (incf refreshed)))
               (setf reference new))))
      (loop :repeat burn-in :do (sweep nil))
      (let ((results (loop :repeat samples
                           :do (loop :repeat thin :do (sweep t))
                           :collect (particle-result reference))))
        (values results
                (list :refresh-rate (if (plusp steps) (/ refreshed (dbl steps)) 0d0)))))))
