"""Cached intensities and real-coefficient toy fits with shape scale c[0] = 1."""

import numpy as np
from scipy.optimize import minimize


class BinnedBasis:
    def __init__(self, matrices):
        matrices = np.asarray(matrices, complex)
        if matrices.ndim != 3 or matrices.shape[1] != matrices.shape[2]:
            raise ValueError("Expected (bins, coefficients, coefficients) matrices.")
        scale = max(float(np.max(abs(matrices))), 1.e-30)
        if not np.all(np.isfinite(matrices)):
            raise ValueError("Non-finite intensity matrix.")
        if np.max(abs(matrices-matrices.conj().swapaxes(-1, -2))) > 1.e-10*scale:
            raise ValueError("Intensity matrices must be Hermitian.")
        self.matrices = (matrices+matrices.conj().swapaxes(-1, -2))/2
        if np.min(np.linalg.eigvalsh(self.matrices)) < -1.e-10*scale:
            raise ValueError("Intensity matrices must be positive semidefinite.")
        self.total = self.matrices.sum(axis=0)
        self.ncoeff = matrices.shape[-1]

    @classmethod
    def from_samples(cls, helicities, weights, bins, nbins):
        """Integrate H0/Hperp columns with nonnegative ds dt weights.

        Includes the unpolarized spin average 1/3. Efficiency may multiply
        weights; resolution requires redistribution between bins upstream.
        """
        h = np.asarray(helicities, complex)
        weights, bins = np.asarray(weights, float), np.asarray(bins, int)
        if h.ndim != 3 or h.shape[1] != 2 or weights.shape != h.shape[:1] or bins.shape != weights.shape:
            raise ValueError("Inconsistent sample arrays.")
        if np.any(weights < 0) or np.any((bins < 0) | (bins >= nbins)):
            raise ValueError("Invalid weights or bin indices.")
        matrices = np.zeros((nbins, h.shape[-1], h.shape[-1]), complex)
        for b in np.unique(bins):
            selected = bins == b
            matrices[b] = np.einsum("nhi,nhj,n->ij", h[selected].conj(), h[selected],
                                    weights[selected]/3, optimize=True)
        return cls(matrices)

    def balanced(self):
        """Return unit-norm columns and factors mapping balanced c to raw c."""
        norm = np.sqrt(np.maximum(self.total.diagonal().real, 0))
        if np.any(norm == 0):
            raise ValueError("A basis column has zero integrated intensity.")
        factors = 1/norm
        return BinnedBasis(self.matrices*factors[None, :, None]*factors[None, None, :]), factors

    def probabilities(self, coefficients):
        c = np.asarray(coefficients, complex)
        if c.shape != (self.ncoeff,) or np.any(~np.isfinite(c)):
            raise ValueError("Invalid coefficient vector.")
        rates = np.einsum("i,bij,j->b", c.conj(), self.matrices, c).real
        rates = np.maximum(rates, 0.)
        if not rates.sum() > 0:
            raise ValueError("Zero total intensity.")
        return rates/rates.sum()

    def real_probabilities_and_jacobian(self, x):
        c = np.r_[1., np.asarray(x, float)]
        if c.shape != (self.ncoeff,):
            raise ValueError("Expected ncoeff-1 free real coefficients.")
        product = self.matrices.real@c
        rates = np.einsum("bi,i->b", product, c)
        total = rates.sum()
        if total <= 0:
            raise ValueError("Zero total intensity.")
        probability = np.maximum(rates, 0)/total
        derivative = 2*product[:, 1:]
        jacobian = (derivative-probability[:, None]*derivative.sum(axis=0))/total
        return probability, jacobian

    def fisher(self, coefficients, events):
        c = np.asarray(coefficients, float)
        if c[0] == 0 or events <= 0:
            raise ValueError("Nonzero reference coefficient and positive event count required.")
        p, jac = self.real_probabilities_and_jacobian(c[1:]/c[0])
        good = p > 0
        return events*(jac[good].T/p[good])@jac[good]

    def fit_real_shape(self, counts, initial):
        counts = np.asarray(counts, float)
        if (counts.shape != (len(self.matrices),) or np.any(~np.isfinite(counts))
                or np.any(counts < 0) or counts.sum() <= 0):
            raise ValueError("Invalid bin counts.")
        frequency = counts/counts.sum()
        used = frequency > 0
        # Gram coordinates avoid the ill-conditioning of raw coefficients.
        eigenvalues, vectors = np.linalg.eigh(self.total.real)
        if eigenvalues[0] <= 1.e-13*eigenvalues[-1]:
            raise ValueError("Amplitude Gram matrix is rank deficient at working precision; choose independent directions first.")
        transform = vectors/np.sqrt(eigenvalues)[None, :]
        matrices = np.einsum("ia,bij,jc->bac", transform, self.matrices.real, transform, optimize=True)
        initial_c = np.r_[1., np.asarray(initial, float)]
        v0 = np.sqrt(eigenvalues)*(vectors.T@initial_c)
        v0 /= np.linalg.norm(v0)
        def objective(v):
            product = matrices@v
            rate = np.einsum("bi,i->b", product, v)
            total = rate.sum()
            p = rate/total
            derivative = 2*product
            jac = (derivative-p[:, None]*derivative.sum(axis=0))/total
            p = np.maximum(p, 1.e-300)
            value = np.sum(frequency[used]*np.log(frequency[used]/p[used]))
            gradient = -(frequency[used]/p[used])@jac[used]
            return value, gradient
        result = minimize(objective, v0, jac=True, method="SLSQP",
                          constraints={"type": "eq", "fun": lambda v: np.dot(v, v)-1,
                                       "jac": lambda v: 2*v},
                          options={"ftol": 1.e-14, "maxiter": 2000})
        # Refine around the largest component, then report with c[0]=1.
        anchor = int(np.argmax(abs(result.x)))
        free = np.arange(self.ncoeff) != anchor
        def chart_objective(x):
            v = np.ones(self.ncoeff)
            v[free] = x
            value, gradient = objective(v)
            return value, gradient[free]
        refined = minimize(chart_objective, result.x[free]/result.x[anchor], jac=True,
                           method="BFGS", options={"gtol": 1.e-11, "maxiter": 2000})
        v = np.ones(self.ncoeff)
        v[free] = refined.x
        value, gradient = objective(v)
        c = transform@v
        if abs(c[0]) < 1.e-12*np.linalg.norm(c):
            raise ValueError("Best fit lies outside the c[0]=1 reporting chart.")
        c /= c[0]
        successful = bool(np.linalg.norm(refined.jac) < 1.e-8)
        return {"coefficients": c, "success": successful,
                "message": str(result.message), "iterations": int(result.nit),
                "kl_divergence": float(value),
                "gradient_norm": float(np.linalg.norm(refined.jac)),
                "optimizer_coordinates": "Gram-orthonormal amplitudes; unit sphere then local chart",
                "events": float(counts.sum())}
