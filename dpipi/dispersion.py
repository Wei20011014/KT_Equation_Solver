"""Analytic Cauchy quadrature and Omnes functions for the basis solver."""

import numpy as np
from scipy.linalg import solve_banded


def _log_moments(knots, z, side=1):
    """Endpoint logarithms and interval averages of log(y-z)."""
    knots = np.asarray(knots, float)
    if knots.ndim != 1 or len(knots) < 2 or np.any(np.diff(knots) <= 0):
        raise ValueError("knots must be strictly increasing.")
    z = np.asarray(z, complex)
    side = np.broadcast_to(np.asarray(side, int), z.shape)
    if np.any(~np.isin(side, (-1, 0, 1))) or np.any(~np.isfinite(z)):
        raise ValueError("Invalid argument or rim side.")
    if np.any((z == knots[0]) | (z == knots[-1])):
        raise ValueError("Cauchy integral evaluated at an integration endpoint.")
    d = knots - z[..., None]
    zero = d == 0
    safe = np.where(zero, 1, d)
    logs = np.log(safe)
    real = z.imag == 0
    rim_logs = np.log(np.abs(safe)) - 1j*np.pi*side[..., None]*(d.real < 0)
    logs = np.where(real[..., None], rim_logs, logs)
    primitive = np.where(zero, 0, d*(logs - 1))
    slopes = np.diff(primitive, axis=-1)/np.diff(knots)
    # Use log1p to avoid cancellation across tiny D* phase intervals.
    ratio = np.diff(knots)/safe[..., :-1]
    distant = (abs(ratio) < .1) & ~zero[..., :-1]
    r = ratio[distant]
    correction = np.empty_like(r)
    tiny = abs(r) < .01
    v = r[tiny]
    # For tiny r, sum (-1)^(k+1) r^k/[k(k+1)] avoids log1p roundoff.
    correction[tiny] = v*(.5+v*(-1/6+v*(1/12+v*(-1/20+v*(1/30-v/42)))))
    v = r[~tiny]
    logarithm = np.log1p(v)
    correction[~tiny] = logarithm+(logarithm-v)/v
    slopes[distant] = logs[..., :-1][distant]+correction
    return logs, slopes


def cauchy_weights(knots, z, side=1):
    """Weights for integral f(y)/(y-z) dy with linear f between knots.

    Integration by parts is regular at interior knots. side=+1/-1/0 selects
    upper/lower/PV for real z. Complex z uses its own half-plane.
    """
    logs, slopes = _log_moments(knots, z, side)
    result = np.zeros(logs.shape, complex)
    result[..., :-1] += slopes
    result[..., 1:] -= slopes
    result[..., 0] -= logs[..., 0]
    result[..., -1] += logs[..., -1]
    return result


def cubic_cauchy_weights(knots, z, side=1):
    """Exact natural-cubic Cauchy weights, regular at interior knots."""
    knots, z = np.asarray(knots, float), np.asarray(z, complex)
    logs, _ = _log_moments(knots, z, side)
    result = cauchy_weights(knots, z, side)
    if len(knots) < 3:
        return result
    h = np.diff(knots)
    w = (z[..., None]-knots[:-1])/h
    A, B = np.empty_like(w), np.empty_like(w)
    far = abs(w) > 8
    v = 1/w[far]
    # A = integral r(1-r)^2/(r-w); B = integral (r^3-r^2)/(r-w).
    sa, sb = np.zeros_like(v), np.zeros_like(v)
    for j in range(17, -1, -1):
        sa = -2/((j+2)*(j+3)*(j+4))+v*sa
        sb = 1/((j+3)*(j+4))+v*sb
    A[far], B[far] = v*sa, v*sb
    v = w[~far]
    L = (logs[..., 1:]-logs[..., :-1])[~far]
    A[~far] = 1/3-1.5*v+v*v+v*(1-v)**2*L
    B[~far] = -1/6-.5*v+v*v+v*v*(v-1)*L
    moments = np.zeros_like(result)
    moments[..., :-1] += h*h/6*(-2*A+B)
    moments[..., 1:] += h*h/6*(-A+2*B)
    count = len(knots)-2
    band = np.zeros((3, count))
    band[1] = 2*(h[:-1]+h[1:])
    band[0, 1:] = band[2, :-1] = h[1:-1]
    # Symmetry lets us solve for weights instead of density derivatives.
    correction = solve_banded((1, 1), band, moments[..., 1:-1].reshape(-1, count).T,
                              check_finite=False).T.reshape(moments.shape[:-1]+(count,))
    result[..., :-2] += 6*correction/h[:-1]
    result[..., 1:-1] -= 6*correction*(1/h[:-1]+1/h[1:])
    result[..., 2:] += 6*correction/h[1:]
    return result


class AnalyticOmnes:
    """Exact Omnes function for a tabulated linear phase plus constant tail."""
    supports_complex_contour = True

    def __init__(self, x, delta, tail):
        self.x = np.asarray(x, float)
        self.delta = np.asarray(delta, float)
        self.tail = float(tail)
        if self.x.shape != self.delta.shape or not np.all(np.isfinite(self.delta)):
            raise ValueError("Invalid phase table.")
        self._zero_logs, self._zero_slopes = _log_moments(self.x, 0)
        self._phase_increments = np.diff(self.delta)

    def phase(self, x):
        return np.interp(x, self.x, self.delta, left=0, right=self.tail)

    def evaluate_boundary(self, z, side=1):
        z = np.asarray(z, complex)
        sides = np.broadcast_to(np.asarray(side, int), z.shape)
        logs, slopes = _log_moments(self.x, z, sides)
        # Phase differences avoid cancellation on the post-D* plateau.
        value = -(slopes-self._zero_slopes)@self._phase_increments
        value += self.delta[-1]*(logs[..., -1]-self._zero_logs[-1])
        value -= self.delta[0]*(logs[..., 0]-self._zero_logs[0])
        value /= np.pi
        arg = 1-z/self.x[-1]
        log_tail = np.log(arg)
        log_tail = np.where(z.imag == 0,
                            np.log(np.abs(arg))-1j*np.pi*sides*(arg.real < 0), log_tail)
        result = np.exp(value-self.tail/np.pi*log_tail)
        return complex(result) if result.ndim == 0 else result

    def __call__(self, z):
        return self.evaluate_boundary(z, 1)


class ConstantOmnes:
    supports_complex_contour = True

    def __init__(self, threshold, index):
        self.threshold, self.index = float(threshold), int(index)

    def phase(self, x):
        return np.zeros_like(np.asarray(x, float))+self.index*np.pi

    def __call__(self, z):
        z = np.asarray(z, complex)
        result = (1-z/self.threshold)**(-self.index)
        return complex(result) if result.ndim == 0 else result

    def evaluate_boundary(self, z, side=1):
        return self(z)
