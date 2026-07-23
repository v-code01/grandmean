"""The relevant lines of the Hugging Face `evaluate` mahalanobis metric, quoted for verification.

Source: huggingface/evaluate, metrics/mahalanobis/mahalanobis.py (Apache-2.0). The metric centers
the input with a scalar grand mean while inverting a per-feature covariance, so the two terms of the
quadratic form live on incompatible bases. Reproduced with line numbers so the centering and the
covariance can be compared without loading the metric.
"""

# metrics/mahalanobis/mahalanobis.py, class Mahalanobis._compute (line 74):
#
#   docstring (lines 25-26):
#     "Mahalonobis distance is the distance between a point and a distribution ...
#      It is effectively a multivariate equivalent of the Euclidean distance."
#     -> the standard Mahalanobis form D^2 = (x - mu)^T C^-1 (x - mu), mu the per-feature mean.
#
#   X_minus_mu = X - np.mean(reference_distribution)     (line 91)   <-- scalar grand mean
#   cov = np.cov(reference_distribution.T)               (line 92)   <-- per-feature covariance
#   inv_covmat = scipy.linalg.inv(cov)                   (line 93)
#   left_term = np.dot(X_minus_mu, inv_covmat)           (line 97)
#   mahal_dist = np.dot(left_term, X_minus_mu.T).diagonal()  (line 98)

CENTERING_IS_SCALAR_GRAND_MEAN = True   # np.mean(reference_distribution) has no axis => scalar
COVARIANCE_IS_PER_FEATURE = True        # np.cov(reference_distribution.T) => (n_features, n_features)

# The correct centering, consistent with the per-feature covariance and the Mahalanobis definition,
# is the per-feature mean vector: np.mean(reference_distribution, axis=0).
CORRECT_CENTERING_IS_PER_FEATURE_MEAN = True
