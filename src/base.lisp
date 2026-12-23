;;;; src/base.lisp -- types and forward declarations used throughout.

(in-package #:vipassana)


;; Functions used before their definition below.
(deftype %dvec () '(simple-array double-float (*)))
(deftype %dim () '(unsigned-byte 28))

(declaim (ftype function %logsumexp-seq %log-pdf-vn %has-node-p %real-array ad-gradient %make-normal-vec %scalarize %gather-range %vtransform %size %vp1 %vtranspose %vrow %vcol %vsubvector %vdiag %vtrace %vouter %vlogdet %vsolve-lower %vcholesky $> $+ $- $log-gamma %vector-arg-p %broadcast-constructor hmc-site hmc-observe hmc-problem hmc-trial-ratio-1 square quantile-of-sorted))
