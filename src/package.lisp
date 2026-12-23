;;;; src/package.lisp -- the package and its exports.

(defpackage #:vipassana (:nicknames #:vp)
            (:use #:cl)
            (:export #:defquery #:sample #:observe #:constrain #:doquery
                     #:distribution #:draw #:log-pdf #:support #:density
                     #:normal #:flip #:categorical #:uniform-dist
                     #:uniform-continuous #:beta #:gamma #:exponential #:inverse-gamma
                     #:scaled-inv-chi-square #:lognormal #:half-normal #:half-cauchy
                     #:student-t #:cauchy #:binomial #:poisson #:dirichlet
                     #:quantile #:quantiles #:credible-interval #:hpd-interval
                     #:dist-quantile #:dist-interval #:doquery-chains #:split-r-hat
                     #:multi-chain-ess #:summarize-chains #:summarize-samples
                     #:iterate-dist #:trace-dists
                     #:propose #:effective-sample-size
                     #:mean #:variance #:frequencies #:prob #:expect #:show
                     #:log-gamma #:log-beta #:log-choose
                     #:$+ #:$- #:$* #:$/ #:$exp #:$log #:$sqrt #:$expt #:$sin #:$cos #:$tan
                     #:$tanh #:$abs #:$log1p #:$sigmoid #:$log-gamma #:$max #:$min
                     #:$< #:$> #:$<= #:$>= #:$= #:$plusp #:$minusp
                     #:$vector #:$matrix #:$identity #:$diag #:$aref #:$length #:$sum #:$dot
                     #:$matvec #:$matmul #:$transpose #:$cholesky #:$solve-lower
                     #:$solve-lower-t #:$log-det-chol
                     #:$zeros #:$ones #:$trace #:$outer #:$subvector #:$row #:$col #:$concat #:$map
                     #:$logsumexp #:$softmax #:$solve #:$inverse #:$cholesky-solve #:$solve-spd #:$logdet #:mvt #:mvt-from-cholesky #:mixture #:categorical-vector #:gp #:$se-kernel #:$matern32-kernel #:$matern52-kernel
                     #:independent #:lkj-cholesky #:wishart #:inverse-wishart #:not-positive-definite #:mvn #:mvn-from-cholesky #:iid #:$gather #:noncentered #:multinomial
                     #:fd-gradient #:cs-gradient #:waic #:loo #:loo-refit #:kfold #:elpd-difference #:ad-gradient #:vad-gradient #:digamma #:hmc-kind
                     #:empirical #:histogram #:kde #:histogram-edges #:histogram-probabilities #:kde-bandwidth
                     #:svd #:qr #:symmetric-eigen #:pinv #:lstsq #:matrix-rank #:condition-number #:matrix-norm #:slogdet #:determinant #:pca
                     #:linear-program #:box-constraints #:quadratic-program #:mean-variance-portfolio
                     #:cla #:efficient-frontier #:frontier-portfolio #:frontier-portfolios #:frontier-returns
                     #:frontier-variances #:frontier-lambdas #:mean-covariance
                     #:$relu #:$leaky-relu #:$softplus #:$gelu #:$swish #:$reshape #:$add-bias
                     #:$log-softmax-rows #:$softmax-rows #:$cross-entropy #:$categorical-logit-lp
                     #:$bernoulli-logit-lp #:potential
                     #:network #:dense #:dropout #:make-network #:network-param-count #:network-output-dim
                     #:network-init #:network-forward #:network-predict #:network-predict-probabilities
                     #:network-classify #:network-loss #:network-gradient #:make-optimizer #:optimizer-step
                     #:fit-network #:bnn-regression #:bnn-classification #:bnn-predict #:bnn-summary))

