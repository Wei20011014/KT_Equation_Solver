"""Exploratory Poisson fits of real KT amplitudes with fixed backgrounds.

Covariances are local, conditional on the supplied Gram matrices and background.
They do not include detector, background, KT-regulator or model uncertainties.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import xlogy

from dpipi.fitting import BinnedBasis


def _observations(counts, background, nbins):
    counts, background = np.asarray(counts, float), np.asarray(background, float)
    if counts.shape != (nbins,) or background.shape != (nbins,):
        raise ValueError("Counts and backgrounds must have one entry per bin.")
    if (np.any(~np.isfinite(counts)) or np.any(counts < 0)
            or np.any(counts != np.rint(counts))):
        raise ValueError("Observed counts must be finite nonnegative integers.")
    if np.any(~np.isfinite(background)) or np.any(background < 0):
        raise ValueError("Fixed backgrounds must be finite and nonnegative.")
    return counts, background


def poisson_deviance(counts, mean):
    """Poisson deviance, including the limits n=mu=0 and n>0, mu=0."""
    counts, mean = np.asarray(counts, float), np.asarray(mean, float)
    if counts.shape != mean.shape or np.any(counts < 0) or np.any(mean < 0):
        raise ValueError("Counts and means must have matching nonnegative entries.")
    if np.any(~np.isfinite(counts)) or np.any(~np.isfinite(mean)):
        raise ValueError("Counts and means must be finite.")
    # Roundoff can make the exact zero at a saturated model slightly negative.
    return max(0., float(2*np.sum(mean-counts+xlogy(counts, counts)-xlogy(counts, mean))))


def _inverse_information(matrix, relative_tolerance=1.e-10):
    matrix = (matrix+matrix.T)/2
    values, vectors = np.linalg.eigh(matrix)
    threshold = relative_tolerance*max(float(np.max(abs(values))), np.finfo(float).tiny)
    good = values > threshold
    inverse = (vectors[:, good]/values[good])@vectors[:, good].T
    return {"eigenvalues": values, "rank": int(np.count_nonzero(good)),
            "covariance": inverse if np.all(good) else None,
            "pseudoinverse": inverse, "weakest_direction": vectors[:, 0],
            "relative_tolerance": relative_tolerance}


class PoissonBasis:
    """Balance columns, then whiten the real total Gram matrix once.

    ``raw_amplitude = transform @ white_amplitude`` and
    ``signal_i = white_amplitude.T @ matrices[i] @ white_amplitude``.
    The squared white-amplitude norm is the signal yield, up to recorded
    whitening roundoff. Exact/rank-deficient directions are rejected rather
    than silently discarded. Reuse an instance for repeated bootstrap fits.
    """

    def __init__(self, matrices, columns=None, rank_tolerance=1.e-12):
        original = matrices if isinstance(matrices, BinnedBasis) else BinnedBasis(matrices)
        if not 0 < rank_tolerance < 1:
            raise ValueError("rank_tolerance must lie between zero and one.")
        selected = np.arange(original.ncoeff) if columns is None else np.asarray(columns)
        if (selected.ndim != 1 or len(selected) == 0 or selected.dtype.kind not in "iu"
                or len(np.unique(selected)) != len(selected)
                or np.any(selected < 0) or np.any(selected >= original.ncoeff)):
            raise ValueError("columns must contain distinct valid column indices.")
        self.columns = selected.astype(int)
        self.raw_matrices = original.matrices[:, selected][:, :, selected].real
        total = self.raw_matrices.sum(axis=0)
        diagonal = total.diagonal()
        if np.any(diagonal <= 0):
            raise ValueError("Total Gram matrix has a zero-intensity column; select independent columns.")
        self.column_norms = np.sqrt(diagonal)
        balanced = self.raw_matrices/self.column_norms[None, :, None]/self.column_norms[None, None, :]
        values, vectors = np.linalg.eigh(balanced.sum(axis=0))
        if values[0] <= rank_tolerance*values[-1]:
            rank = np.count_nonzero(values > rank_tolerance*values[-1])
            raise ValueError(f"Total Gram matrix is rank deficient at working precision ({rank}/{len(values)}); "
                             "select independent columns or justify a different rank_tolerance.")
        white = vectors/np.sqrt(values)[None, :]
        self.transform = white/self.column_norms[:, None]
        self.matrices = np.einsum("ia,bij,jc->bac", white, balanced, white, optimize=True)
        self.matrices = (self.matrices+self.matrices.swapaxes(1, 2))/2
        self.total = self.matrices.sum(axis=0)
        self.ncoeff, self.nbins = len(values), len(self.matrices)
        self.gram_eigenvalues = values
        self.gram_condition = float(values[-1]/values[0])
        self.whitening_error = float(np.max(abs(self.total-np.eye(self.ncoeff))))
        if self.whitening_error > 1.e-4:
            raise ValueError("Total Gram whitening is numerically unstable.")
        self._white_from_balanced = np.sqrt(values)[:, None]*vectors.T

    def _amplitude(self, amplitude):
        amplitude = np.asarray(amplitude, float)
        if amplitude.shape != (self.ncoeff,) or np.any(~np.isfinite(amplitude)):
            raise ValueError("Expected a finite real white-amplitude vector.")
        return amplitude

    def from_coefficients(self, coefficients, signal_yield):
        """Map selected raw coefficients and a nonnegative yield to white coordinates."""
        c = self._amplitude(coefficients)
        if not np.isfinite(signal_yield) or signal_yield < 0:
            raise ValueError("Signal yield must be finite and nonnegative.")
        white = self._white_from_balanced@(self.column_norms*c)
        norm2 = white@self.total@white
        if norm2 <= 0:
            raise ValueError("Initial coefficients have zero signal intensity.")
        return white*np.sqrt(signal_yield/norm2)

    def signal_and_jacobian(self, amplitude):
        a = self._amplitude(amplitude)
        product = self.matrices@a
        signal = np.einsum("bi,i->b", product, a)
        if np.min(signal) < -1.e-9*max(float(a@a), 1.):
            raise ValueError("Negative signal intensity beyond numerical roundoff.")
        return np.maximum(signal, 0), 2*product

    def probabilities_and_jacobian(self, amplitude):
        signal, jac = self.signal_and_jacobian(amplitude)
        total = signal.sum()
        if total <= 0:
            raise ValueError("Shape is undefined at zero signal yield.")
        p = signal/total
        return p, (jac-p[:, None]*jac.sum(axis=0))/total

    def parameter_jacobian(self, amplitude):
        """Jacobian of [signal yield, c1/c0, ...] in white coordinates.

        Returns None at zero signal or outside the selected c0 reporting chart.
        This is a local coordinate conversion, not an identifiability claim.
        """
        a = self._amplitude(amplitude)
        raw = self.transform@a
        norm = np.linalg.norm(self.column_norms*raw)
        if norm == 0 or abs(raw[0])*self.column_norms[0] <= 1.e-12*norm:
            return None
        ratios = (self.transform[1:]*raw[0]-raw[1:, None]*self.transform[0])/raw[0]**2
        return np.vstack((2*self.total@a, ratios))

    def loss_gradient_hessian(self, amplitude, counts, background):
        """Half deviance and its exact first/second white-coordinate derivatives."""
        signal, jac = self.signal_and_jacobian(amplitude)
        mean = signal+background
        if np.any((mean == 0) & (counts > 0)):
            return np.inf, np.full(self.ncoeff, np.nan), np.full((self.ncoeff, self.ncoeff), np.nan)
        ratio = np.divide(counts, mean, out=np.zeros_like(mean), where=mean > 0)
        residual = 1-ratio
        weights = np.divide(ratio, mean, out=np.zeros_like(mean), where=mean > 0)
        loss = .5*poisson_deviance(counts, mean)
        gradient = jac.T@residual
        hessian = (jac.T*weights)@jac+2*np.einsum("b,bij->ij", residual, self.matrices)
        return loss, gradient, hessian

    def diagnostics(self, amplitude, counts, background):
        counts, background = _observations(counts, background, self.nbins)
        signal, jac = self.signal_and_jacobian(amplitude)
        mean = signal+background
        weights = np.divide(1., mean, out=np.zeros_like(mean), where=mean > 0)
        fisher = (jac.T*weights)@jac
        loss, gradient, hessian = self.loss_gradient_hessian(amplitude, counts, background)
        info, observed = _inverse_information(fisher), _inverse_information(hessian)
        conversion = self.parameter_jacobian(amplitude)
        covariance = info["covariance"]
        physical_covariance = None if covariance is None or conversion is None else conversion@covariance@conversion.T
        return {"fisher_white": fisher, "hessian_white": hessian,
                "fisher_eigenvalues": info["eigenvalues"], "fisher_rank": info["rank"],
                "weakest_fisher_direction": info["weakest_direction"],
                "covariance_white": covariance, "covariance_white_pseudoinverse": info["pseudoinverse"],
                "hessian_eigenvalues": observed["eigenvalues"],
                "observed_covariance_white": observed["covariance"],
                "parameter_jacobian": conversion, "parameter_covariance": physical_covariance,
                "parameter_order": ["signal_yield"]+[f"c{j}/c0" for j in range(1, self.ncoeff)],
                "gradient_white": gradient, "signal_jacobian_white": jac,
                "gram_eigenvalues_after_balancing": self.gram_eigenvalues,
                "gram_condition_after_balancing": self.gram_condition,
                "whitening_error": self.whitening_error,
                "covariance_note": "Local fixed-background Fisher covariance; absent when rank deficient or outside c0 chart. "
                                   "Pseudoinverse omits unidentifiable directions and is not their uncertainty."}


def fit_poisson_basis(matrices, counts, backgrounds, *, columns=None, starts=32,
                      seed=73, initial=None, rank_tolerance=1.e-12, maxiter=2000):
    """Fit mu_i = N p_i(c) + b_i with real amplitudes and fixed b_i.

    ``matrices`` may be an array, BinnedBasis, or a reusable PoissonBasis.
    ``initial`` may be raw coefficients in the selected column order, or a
    previous result containing ``white_amplitude``. A dict of ``coefficients``
    and ``signal_yield`` is also accepted. All start endpoints are returned;
    multistart optimization does not guarantee a global optimum.
    """
    if isinstance(matrices, PoissonBasis):
        if columns is not None:
            raise ValueError("Select columns when constructing PoissonBasis, not when reusing it.")
        model = matrices
    else:
        model = PoissonBasis(matrices, columns, rank_tolerance)
    n, b = _observations(counts, backgrounds, model.nbins)
    if not isinstance(starts, (int, np.integer)) or starts < 1:
        raise ValueError("starts must be a positive integer.")
    support = np.trace(model.matrices, axis1=1, axis2=2)
    if np.any((support <= 0) & (b == 0) & (n > 0)):
        raise ValueError("A positive observed bin has zero model and background support.")
    rng = np.random.default_rng(seed)
    estimate = max(float(n.sum()-b.sum()), 1.)
    if initial is None:
        first = model.from_coefficients(np.eye(model.ncoeff)[0], estimate)
    elif isinstance(initial, dict):
        if "white_amplitude" in initial:
            first = model._amplitude(initial["white_amplitude"])
        else:
            first = model.from_coefficients(initial["coefficients"], initial.get("signal_yield", estimate))
    else:
        first = model.from_coefficients(initial, estimate)
    seeds = [first]
    for _ in range(starts-1):
        a = rng.normal(size=model.ncoeff)
        seeds.append(a*np.sqrt(estimate*np.exp(rng.normal(0, .5))/(a@model.total@a)))

    def objective(a):
        loss, gradient, _ = model.loss_gradient_hessian(a, n, b)
        return loss, gradient

    def hessian(a):
        return model.loss_gradient_hessian(a, n, b)[2]

    endpoints = []
    for index, a in enumerate(seeds):
        result = minimize(objective, a, jac=True, method="BFGS",
                          options={"gtol": 1.e-8, "maxiter": maxiter})
        loss, gradient, curvature = model.loss_gradient_hessian(result.x, n, b)
        if np.isfinite(loss) and np.linalg.norm(gradient) > 1.e-6:
            refined = minimize(objective, result.x, jac=True, hess=hessian, method="trust-exact",
                               options={"gtol": 1.e-8, "maxiter": maxiter})
            if np.isfinite(refined.fun) and refined.fun <= loss+1.e-10:
                result = refined
                loss, gradient, curvature = model.loss_gradient_hessian(result.x, n, b)
        white = result.x.copy()
        raw = model.transform@white
        norm = np.linalg.norm(model.column_norms*raw)
        anchor = raw[0] if abs(raw[0])*model.column_norms[0] > 1.e-12*norm else white[np.argmax(abs(white))]
        if anchor < 0:
            white = -white
        signal, _ = model.signal_and_jacobian(white)
        smallest = float(np.linalg.eigvalsh(curvature)[0]) if np.all(np.isfinite(curvature)) else -np.inf
        endpoints.append({"start": index, "white_amplitude": white,
                          "signal_yield": float(signal.sum()), "deviance": float(2*loss),
                          "gradient_norm": float(np.linalg.norm(gradient)),
                          "smallest_hessian_eigenvalue": smallest,
                          "success": bool(np.isfinite(loss) and np.linalg.norm(gradient) < 1.e-5 and smallest > -1.e-6),
                          "optimizer_success": bool(result.success), "message": str(result.message)})
    null_loss = .5*poisson_deviance(n, b)
    if np.isfinite(null_loss):
        endpoints.append({"start": "background_only", "white_amplitude": np.zeros(model.ncoeff),
                          "signal_yield": 0., "deviance": float(2*null_loss), "gradient_norm": 0.,
                          "smallest_hessian_eigenvalue": float(np.linalg.eigvalsh(hessian(np.zeros(model.ncoeff)))[0]),
                          "success": False, "optimizer_success": True, "message": "Explicit zero-signal boundary candidate."})
        endpoints[-1]["success"] = endpoints[-1]["smallest_hessian_eigenvalue"] > -1.e-6
    best = min(endpoints, key=lambda e: e["deviance"] if np.isfinite(e["deviance"]) else np.inf)
    if not np.isfinite(best["deviance"]):
        raise RuntimeError("No finite Poisson fit was found.")
    a = best["white_amplitude"]
    signal, _ = model.signal_and_jacobian(a)
    mean, yield_ = signal+b, float(signal.sum())
    raw = model.transform@a
    conversion = model.parameter_jacobian(a)
    coefficients = raw/raw[0] if conversion is not None else None
    good = mean > 0
    pearson = float(np.sum((n[good]-mean[good])**2/mean[good]))
    minima = []
    for end in sorted(endpoints, key=lambda e: e["deviance"]):
        if not end["success"]:
            continue
        if not any(abs(end["deviance"]-old["deviance"]) < 1.e-6
                   and min(np.linalg.norm(end["white_amplitude"]-old["white_amplitude"]),
                           np.linalg.norm(end["white_amplitude"]+old["white_amplitude"]))
                   < 1.e-4*max(1., np.linalg.norm(end["white_amplitude"])) for old in minima):
            minima.append(end)
    return {"columns": model.columns.copy(), "signal_yield": yield_, "coefficients": coefficients,
            "raw_amplitude": raw, "white_amplitude": a.copy(), "signal": signal, "mu": mean,
            "probabilities": signal/yield_ if yield_ > 0 else None, "backgrounds": b.copy(),
            "deviance": best["deviance"], "pearson_chi2": pearson,
            "negative_log_likelihood": float(np.sum(mean-xlogy(n, mean))),
            "success": best["success"], "gradient_norm": best["gradient_norm"], "message": best["message"],
            "coefficient_chart_valid": coefficients is not None, "start_results": endpoints,
            "local_minima": minima, "diagnostics": model.diagnostics(a, n, b),
            "assumptions": "Real selected coefficients; fixed supplied background; local uncertainty only; "
                           "no detector or KT-theory uncertainty propagation."}
