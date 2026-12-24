(defsystem vipassana
  :name "vipassana"
  :author "Sungjin Chun <chunsj@gmail.com>"
  :version "1.0.0"
  :maintainer "Sungjin Chun <chunsj@gmail.com>"
  :license "GPL3"
  :description "my probabilistic programming utilities"
  :long-description "my probabilistic programming utilities built using claude"
  :serial t
  :components ((:module "src"
                :serial t
                :components ((:file "package")
                             (:file "base")
                             (:file "simd")
                             (:file "simd-avx2")
                             (:file "numerics")
                             (:file "dollar-ops")
                             (:file "array-ops")
                             (:file "linalg")
                             (:file "optimization")
                             (:file "gradients")
                             (:file "distributions")
                             (:file "multivariate")
                             (:file "runtime")
                             (:file "more-distributions")
                             (:file "exact-inference")
                             (:file "hmc")
                             (:file "nuts")
                             (:file "gibbs")
                             (:file "smc")
                             (:file "pmcmc")
                             (:file "advi")
                             (:file "doquery")
                             (:file "diagnostics")
                             (:file "neural-networks")
                             (:file "hmm"))))
  :in-order-to ((test-op (test-op "vipassana/tests"))))

;;; (asdf:test-system :vipassana) runs the scripts in tests/, each in a fresh SBCL,
;;; and signals an error if any of them fails.  The runner needs SBCL and takes a
;;; few minutes.  The example files in examples/ are not part of either system.
(defsystem vipassana/tests
  :description "tests of vipassana: stand-alone scripts run by tests/run-tests.lisp"
  :depends-on ("vipassana")
  :components ((:module "tests"
                :components ((:static-file "run-tests.lisp")
                             (:static-file "support.lisp")
                             (:static-file "ref.lisp")
                             (:static-file "wref.lisp"))))
  :perform (test-op (operation component)
             (let ((*features* (cons :vipassana-tests-no-run *features*)))
               (load (asdf:system-relative-pathname :vipassana "tests/run-tests.lisp")))
             (unless (funcall (find-symbol "RUN" "VIPASSANA-TESTS"))
               (error "Some vipassana tests failed."))))
