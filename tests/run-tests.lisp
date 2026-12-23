;;;; tests/run-tests.lisp -- runs the test scripts, each in a fresh SBCL process,
;;;; and prints one line per script.
;;;;
;;;; From a shell:   sbcl --script tests/run-tests.lisp
;;;;                 sbcl --script tests/run-tests.lisp 3 11     (only tests 3 and 11)
;;;; From the REPL:  (load "tests/run-tests.lisp")
;;;;                 (vipassana-tests:run)                       (all of them)
;;;;                 (vipassana-tests:run '(3 11))               (some of them)
;;;;
;;;; A test passes when its output ends with "failures: 0".  The whole run takes a
;;;; few minutes.  Needs SBCL (the tests are started with SB-EXT:RUN-PROGRAM).
;;;; Loading this file runs all the tests unless :vipassana-tests-no-run is in
;;;; *FEATURES*.

(defpackage #:vipassana-tests
  (:use #:common-lisp)
  (:export #:run))

(in-package #:vipassana-tests)

(defparameter *directory*
  (make-pathname :name nil :type nil :version nil
                 :defaults (or *load-truename* *default-pathname-defaults*)))

(defun test-files ()
  (sort (remove-if-not (lambda (f)
                         (let ((n (pathname-name f)))
                           (and (> (length n) 3) (digit-char-p (char n 0))
                                (digit-char-p (char n 1)) (char= (char n 2) #\-))))
                       (directory (merge-pathnames "*.lisp" *directory*)))
        #'string< :key #'namestring))

(defun test-number (file)
  (parse-integer (pathname-name file) :end 2))

(defun last-line-with (string text)
  (let ((end (length string)))
    (loop :for pos := (position #\Newline string :end end :from-end t)
          :for start := (if pos (1+ pos) 0)
          :do (let ((line (subseq string start end)))
               (when (search text line) (return line)))
             (if pos (setf end pos) (return nil)))))

(defun run-one (file)
  "Run FILE in a new SBCL.  Returns (values passed-p failures seconds output)."
  (let* ((start (get-internal-real-time))
         (out (make-string-output-stream))
         (proc (sb-ext:run-program sb-ext:*runtime-pathname*
                                   (list "--script" (namestring file))
                                   :output out :error out :input nil :wait t))
         (text (get-output-stream-string out))
         (line (last-line-with text "failures:"))
         (failures (and line (parse-integer line :start (+ (search "failures:" line) 9)
                                                 :junk-allowed t)))
         (seconds (/ (- (get-internal-real-time) start) internal-time-units-per-second)))
    (values (and failures (zerop failures) (eql 0 (sb-ext:process-exit-code proc)))
            failures (float seconds) text)))

(defun run (&optional only)
  "Run the tests, all of them or those whose numbers are in ONLY.  Prints a line per
test and returns true when every test passed."
  (let ((all-ok t) (n 0))
    (dolist (file (test-files))
      (when (or (null only) (member (test-number file) only))
        (incf n)
        (multiple-value-bind (ok failures seconds text) (run-one file)
          (format t "~:[FAIL~;ok  ~]  ~a  ~:[crashed or did not finish~;failures: ~:*~a~]  (~d s)~%"
                  ok (pathname-name file) failures (round seconds))
          (unless ok
            (setf all-ok nil)
            ;; show the failing checks, or the end of the output for a crash
            (let ((lines (loop :with s := (make-string-input-stream text)
                               :for l := (read-line s nil) :while l :collect l)))
              (dolist (l (or (remove-if-not (lambda (l) (search "FAIL" l)) lines)
                             (last lines 8)))
                (format t "        ~a~%" l)))))
        (finish-output)))
    (format t "~%~d test file~:p run, ~:[some failed~;all passed~]~%" n all-ok)
    all-ok))

;; True when the debugger is disabled, as under "sbcl --script" or --non-interactive.
;; Only then does the run take its test numbers from the command line and exit
;; with a status, so loading this file in a REPL never ends the session.
;; (Under "sbcl --script file args", *POSIX-ARGV* is ("sbcl" args...).)
(defun script-p ()
  (let ((h sb-ext:*invoke-debugger-hook*))
    (and h (symbolp h) (string= (symbol-name h) "DEBUGGER-DISABLED-HOOK"))))

(unless (member :vipassana-tests-no-run *features*)
  (let* ((numbers (and (script-p)
                       (loop :for a :in (rest sb-ext:*posix-argv*)
                             :for k := (parse-integer a :junk-allowed t)
                             :when k :collect k)))
         (ok (run numbers)))
    (when (and (script-p) (not ok))
      (sb-ext:exit :code 1 :abort t))))
