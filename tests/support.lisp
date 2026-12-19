;;;; tests/support.lisp -- finds the repository from the location of this file, so
;;;; the tests work wherever the repository is checked out.  Loaded by every test.

(in-package #:cl-user)

(defparameter *vp-root*
  (let ((here (or *load-truename* *default-pathname-defaults*)))
    ;; this file is <root>/tests/support.lisp
    (merge-pathnames (make-pathname :directory '(:relative :up) :name nil :type nil)
                     (make-pathname :name nil :type nil :version nil :defaults here)))
  "The directory that holds vipassana.lisp.")

(defun vp-load-library ()
  "Load vipassana.lisp unless the VIPASSANA package already exists (for example
because ASDF loaded it)."
  (unless (find-package '#:vipassana)
    (load (merge-pathnames "vipassana.lisp" *vp-root*))))

(defun vp-load-example (name)
  "Load examples/NAME."
  (load (merge-pathnames name (merge-pathnames "examples/" *vp-root*))))

(defun vp-load-test-data (name)
  "Load tests/NAME, a file of reference values."
  (load (merge-pathnames name (merge-pathnames "tests/" *vp-root*))))
