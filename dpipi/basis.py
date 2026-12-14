"""Nine-SVF KT solver: analytic density integrals at M_D1² + i epsilon.

All twelve subtraction directions share one operator. Grid and regulator
convergence must be established before treating the result as physical.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import lu_factor, lu_solve

from dpipi.crossing import (
    C_S_FROM_T, C_S_FROM_U, C_T_FROM_S, C_T_FROM_U, C_U_FROM_S, C_U_FROM_T,
)
from dpipi import kinematics as kin
from dpipi.dispersion import cauchy_weights, cubic_cauchy_weights, AnalyticOmnes, ConstantOmnes
from dpipi.phases.omnes_inputs import build_omnes
from dpipi.channels import WAVES, ORDERS, FREE_POWERS, PARAMETERS, PARAMETER_NAMES

SCHEMA_VERSION = 1
_PACKAGE = Path(__file__).resolve().parent
_PHYSICS_SOURCES = ("basis.py", "channels.py", "dispersion.py", "phases/omnes_inputs.py",
                    "phases/dpi.py", "phases/dpi_pwave.py", "phases/pipi.py", "kinematics.py",
                    "angular_averages.py", "crossing.py", "amplitude.py")
_SOURCE_SHA256 = {f"dpipi/{name}": hashlib.sha256((_PACKAGE/name).read_bytes()).hexdigest()
                  for name in _PHYSICS_SOURCES}


@dataclass(frozen=True)
class Settings:
    grid_size: int = 36
    angular_points: int = 24
    epsilon: float = 0.04  # imaginary parent mass squared, GeV^2
    s_cutoff: float = 2.25
    dpi_cutoff: float = 5.75  # below D eta; covers both deformation windows
    edge_fraction: float = 1.e-4
    contour_clearance: float = 0.04  # x0 = threshold - clearance, GeV^2
    phase_points: int = 500
    pipi_fit: str = "I"
    pipi_match_energy: float = 1.70
    pipi_tail_energy: float = 2.00
    dpi_match_energy: float = 2.40
    dpi_tail_energy: float = 3.50
    contour_refinement: bool = True  # subdivide near cuts and the narrow D* phase rotation
    resonance_refinement: bool = True  # resolve crossed D* endpoint features in the hats
    density_interpolation: str = "cubic"

    def __post_init__(self):
        if self.density_interpolation not in ("linear", "cubic"):
            raise ValueError("density_interpolation must be linear or cubic.")
        if self.grid_size < 8 or self.angular_points < 4 or self.phase_points < 32:
            raise ValueError("Insufficient grid, angular or phase resolution.")
        if self.epsilon <= 0 or self.contour_clearance <= 0:
            raise ValueError("epsilon and contour_clearance must be positive.")
        if not 0 < self.edge_fraction < .01:
            raise ValueError("edge_fraction must lie between zero and .01.")
        if not (kin.s_threshold < self.s_cutoff < self.pipi_match_energy**2):
            raise ValueError("s cutoff must lie inside the fitted phase interval.")
        if not (kin.t_threshold < self.dpi_cutoff < self.dpi_match_energy**2):
            raise ValueError("Dpi cutoff must lie inside the elastic phase interval.")
        if not self.pipi_match_energy < self.pipi_tail_energy:
            raise ValueError("Invalid pipi tail interval.")
        if not self.dpi_match_energy < self.dpi_tail_energy:
            raise ValueError("Invalid Dpi tail interval.")


def make_grid(threshold, cutoff, count, special, epsilon):
    """Real collocation grid with additional resolution near moving singularities."""
    angles = np.pi*(np.arange(count)+.5)/count
    points = list((threshold+cutoff)/2+(cutoff-threshold)/2*np.cos(angles))
    for center, width in special:
        offsets = np.sinh(np.linspace(-np.arcsinh(8), np.arcsinh(8), max(13, count//2+1)))
        for offset in offsets:
            value = center+offset*max(width*epsilon, 1.e-5)
            if threshold < value < cutoff:
                points.append(value)
    return np.unique(points)


class BasisSystem:
    """Hats = kernel @ hats + source @ coefficients, with shared t/u SVFs."""

    def __init__(self, settings=Settings(), omega=None):
        self.settings = settings
        self.source_sha256 = dict(_SOURCE_SHA256)
        self.source_capture = "module import"
        if omega is None:
            self.omega, self.provenance = build_omnes(settings)
        else:
            self.omega, self.provenance = tuple(omega), {}
        self.mass2 = kin.m_D1**2+1j*settings.epsilon
        self.parent = np.sqrt(self.mass2)
        self.sigma = self.mass2+kin.m_D**2+2*kin.m_pi**2
        self.delta1 = self.mass2-kin.m_pi**2
        self.deltaD = kin.m_D**2-kin.m_pi**2
        self.delta_product = self.delta1*self.deltaD
        edge_s = settings.edge_fraction*(settings.s_cutoff-kin.s_threshold)
        edge_d = settings.edge_fraction*(settings.dpi_cutoff-kin.t_threshold)
        self.limits = ((kin.s_threshold+edge_s, settings.s_cutoff-edge_s),
                       (kin.t_threshold+edge_d, settings.dpi_cutoff-edge_d))
        specials = [[(kin.s_parent_lower, (kin.m_D1-kin.m_D)/kin.m_D1),
                     (kin.s_contour_start_dpi, .15)],
                    [(kin.dpi_parent_lower, (kin.m_D1-kin.m_pi)/kin.m_D1),
                     (kin.dpi_contour_start_pipi, .5)]]
        pwave, self.resonance_center = self.omega[4], None
        self.resonance_features = []
        if isinstance(pwave, AnalyticOmnes):
            crossings = np.flatnonzero((pwave.delta[:-1] < np.pi/2)
                                      & (pwave.delta[1:] >= np.pi/2))
            if len(crossings):
                j = crossings[0]
                center = float(np.interp(np.pi/2, pwave.delta[j:j+2], pwave.x[j:j+2]))
                width = float(np.diff(pwave.x[j:j+2])[0]/np.diff(pwave.delta[j:j+2])[0])
                self.resonance_center = center
                def mapped_endpoints(x):
                    K = self.recoil(x, kin.m_pi)*np.sqrt(kin.kallen(x, kin.m_D**2, kin.m_pi**2))/x
                    s = (self.sigma-x-self.delta_product/x+np.array([-1, 1])*K)/2
                    return s, self.sigma-x-s
                locations = mapped_endpoints(center)
                lower, upper = mapped_endpoints(center-width), mapped_endpoints(center+width)
                for channel in range(2):
                    for branch in range(2):
                        point = locations[channel][branch]
                        spread = abs(point.imag)+abs(upper[channel][branch]-lower[channel][branch])/2
                        self.resonance_features.append({"channel": "s" if channel == 0 else "Dpi",
                            "center_GeV2": float(point.real), "width_GeV2": float(spread)})
                        near_existing = any(abs(point.real-c) < .05*max(w*settings.epsilon, spread)
                                            for c, w in specials[channel])
                        if settings.resonance_refinement and not near_existing:
                            specials[channel].append((float(point.real), float(spread/settings.epsilon)))
        gs = make_grid(*self.limits[0], settings.grid_size, specials[0], settings.epsilon)
        gd = make_grid(*self.limits[1], settings.grid_size, specials[1], settings.epsilon)
        self.grids = (gs, gs, gs, gd, gd, gd, gd, gd, gd)
        self.offsets = np.r_[0, np.cumsum([len(g) for g in self.grids])]
        self.size = int(self.offsets[-1])
        self.quad_nodes, self.quad_weights = leggauss(settings.angular_points)
        self.threshold_quad = leggauss(3*settings.angular_points) if settings.contour_refinement else None
        self.contour_landmarks = {
            "s": [kin.s_threshold, kin.s_parent_lower, kin.s_contour_start_dpi,
                  settings.s_cutoff, .9914**2],
            "t": [kin.t_threshold, kin.dpi_parent_lower, kin.dpi_contour_start_pipi,
                  settings.dpi_cutoff],
        }
        if self.resonance_center is not None:
            self.contour_landmarks["t"].append(self.resonance_center)
        self.dispersive_data = []
        for i, grid in enumerate(self.grids):
            low, high = self.limits[int(i >= 3)]
            # Extrapolate the driving density over only the endpoint gaps.
            knots = np.r_[low, grid, high]
            interpolation = np.zeros((len(knots), len(grid)))
            interpolation[1:-1] = np.eye(len(grid))
            for row, x, a, b in ((0, low, 0, 1), (-1, high, len(grid)-2, len(grid)-1)):
                ratio = (x-grid[a])/(grid[b]-grid[a])
                interpolation[row, a], interpolation[row, b] = 1-ratio, ratio
            sine = np.sin(self.omega[i].phase(grid))
            sine[abs(sine) < 1.e-14] = 0.
            weights = sine/(grid**ORDERS[i]*abs(self.omega[i](grid)))
            self.dispersive_data.append((knots, interpolation*weights))
        self.kernel = self.source = None

    def recoil(self, q, spectator):
        return np.sqrt((self.parent-spectator)**2-q)*np.sqrt((self.parent+spectator)**2-q)

    def geometry(self, target, source, q):
        if target == "s":
            K = self.recoil(q, kin.m_D)*np.sqrt(kin.kallen(q, kin.m_pi**2, kin.m_pi**2))/q
            C, eta, threshold = self.sigma-q, (-1 if source == "t" else 1), kin.t_threshold
        else:
            K = self.recoil(q, kin.m_pi)*np.sqrt(kin.kallen(q, kin.m_D**2, kin.m_pi**2))/q
            if source == "s":
                C, eta, threshold = self.sigma-q-self.delta_product/q, 1, kin.s_threshold
            else:
                C, eta, threshold = self.sigma-q+self.delta_product/q, -1, kin.t_threshold
        minus, plus = (C-K)/2, (C+K)/2
        pivot = threshold-self.settings.contour_clearance
        vertices = [minus, pivot, plus]
        if self.settings.contour_refinement:
            # Move cut approaches away from the rim without changing sheets.
            height = self.settings.contour_clearance
            corners = [complex(v.real, np.copysign(max(abs(v.imag), height), v.imag))
                       for v in (minus, plus)]
            vertices = [minus, corners[0], pivot, corners[1], plus]
            if minus.imag*plus.imag > 0 or max(minus.real, plus.real) < threshold:
                # With no enclosed cut, a direct path avoids cancellation at small K.
                vertices = [minus, plus]
        nodes, weights = [], []
        quad_nodes, quad_weights = self.quad_nodes, self.quad_weights
        if self.threshold_quad is not None and target != "s" and q < kin.t_threshold+.06:
            # Near the Dpi threshold the mapped endpoints approach the cut
            # together, amplifying cancellation in the P-wave projectors.
            quad_nodes, quad_weights = self.threshold_quad
        for a, b in zip(vertices[:-1], vertices[1:]):
            if abs(b-a) < 1.e-15:
                continue
            breaks = [0., 1.]
            if self.settings.contour_refinement:
                vector = b-a
                landmarks = list(self.contour_landmarks["s" if source == "s" else "t"])
                landmarks.extend(v.real for v in (a, b) if v.real >= threshold)
                for landmark in landmarks:
                    projection = float(np.real((landmark-a)/vector))
                    closest = np.clip(projection, 0., 1.)
                    distance = max(abs(a+closest*vector-landmark)/abs(vector), 1.e-7)
                    if distance < .3:
                        scales = distance*2.**np.arange(0, int(np.ceil(np.log2(2/distance)))+1)
                        breaks.extend(np.clip(np.r_[closest, closest-scales, closest+scales], 0., 1.))
            breaks = np.unique(breaks)
            # Avoid panels smaller than floating-point resolution after union.
            breaks = breaks[np.r_[True, np.diff(breaks) > 1.e-13]]
            for ra, rb in zip(breaks[:-1], breaks[1:]):
                left, right = a+(b-a)*ra, a+(b-a)*rb
                nodes.append((left+right)/2+(right-left)/2*quad_nodes)
                weights.append((right-left)/K*quad_weights)  # dz, oriented
        x, w = np.concatenate(nodes), np.concatenate(weights)
        return x, eta*(2*x-C)/K, w, K

    def evaluation_rows(self, i, z, side=1, *, cache=None):
        """Rows multiplying [hat samples, free subtraction coefficients]."""
        z = np.atleast_1d(np.asarray(z, complex))
        rows = np.zeros((len(z), self.size+len(PARAMETERS)), complex)
        block, polynomials = self._evaluation_blocks(i, z, side, cache=cache)
        if block is not None:
            rows[:, self.offsets[i]:self.offsets[i+1]] = block
        for alpha, values in polynomials.items():
            rows[:, self.size+alpha] = values
        return rows

    def _evaluation_blocks(self, i, z, side=1, *, cache=None):
        """Only the nonzero density block and subtraction columns."""
        z = np.atleast_1d(np.asarray(z, complex))
        block, polynomials = None, {}
        # Reuse only for identical arguments/rims and shared phases/grids.
        om_key = ("omega", id(self.omega[i]))
        om = None if cache is None else cache.get(om_key)
        if om is None:
            om = self.omega[i].evaluate_boundary(z, side)
            if cache is not None:
                cache[om_key] = om
        knots, density = self.dispersive_data[i]
        if np.any(density):
            kernel_key = ("cauchy", int(i >= 3))
            kernel = None if cache is None else cache.get(kernel_key)
            if kernel is None:
                rule = cubic_cauchy_weights if self.settings.density_interpolation == "cubic" else cauchy_weights
                kernel = rule(knots, z, side)
                if cache is not None:
                    cache[kernel_key] = kernel
            # Only endpoint extrapolations mix samples; avoid dense multiplication.
            weighted = kernel[:, 1:-1]*np.diagonal(density[1:-1])[None, :]
            weighted[:, :2] += kernel[:, :1]*density[0, :2]
            weighted[:, -2:] += kernel[:, -1:]*density[-1, -2:]
            block = (om*z**ORDERS[i]/np.pi)[:, None]*weighted
        # Dimensionless polynomial convention: c_p * (x/M_D1^2)^p.
        for alpha, (wave, power) in enumerate(PARAMETERS):
            if wave == i:
                polynomials[alpha] = om*(z/kin.m_D1**2)**power
        return block, polynomials

    def _source_factors(self, source, s, t, u, iso, mass2=None):
        mass2 = self.mass2 if mass2 is None else mass2
        delta_product = (mass2-kin.m_pi**2)*self.deltaD
        zero, one = np.zeros_like(s), np.ones_like(s)
        if source == "s":
            return [(0, one, zero)] if iso == 0 else [
                (1, (u-t)/mass2, zero), (2, zero, one)]
        x = t if source == "t" else u
        other = u if source == "t" else t
        offset = 3+3*iso
        cross = (x*(s-other)+delta_product)/mass2**2
        sign = 1 if source == "t" else -1
        return [(offset, one, -sign*one), (offset+1, cross, -sign*cross),
                (offset+2, -(self.deltaD-3*x)/(2*mass2),
                 sign*(self.deltaD+x)/(2*mass2))]

    def _project(self, target, q, z, w, K, fa, fb):
        return self._node_projectors(target, q, z, K, fa, fb) @ w

    def _node_projectors(self, target, q, z, K, fa, fb):
        """Polynomial coefficients multiplying dz and a source SVF."""
        if target == "s":
            lam = kin.kallen(q, self.mass2, kin.m_D**2)
            energy = q+self.mass2-kin.m_D**2
            return np.array([.5*(fa-energy*K/lam*z*fb),
                3*self.mass2/(2*K)*z*fa+3*self.mass2*energy/(4*lam)*(1-3*z*z)*fb,
                .75*(1-z*z)*fb])
        lam = kin.kallen(q, self.mass2, kin.m_pi**2)
        plus, minus = fa+fb, fa-fb
        if target == "u":
            plus, minus = minus, plus
        a, b = (q-self.deltaD)/(2*q), (q+self.delta1)*K/(2*lam)
        return np.array([.25*(minus-(a+b*z)*plus),
            3*self.mass2**2/(4*q*K)*z*(minus-a*plus)
            +3*self.mass2**2*(q+self.delta1)/(16*q*lam)*(1-3*z*z)*plus,
            3*self.mass2/(8*q)*(1-z*z)*plus])

    def _pole_correction(self, target, source, q, iso, wave, x, z, w, K):
        """Integrate the constant-pi threshold pole exactly along the V contour.

        All remaining factors are polynomials. Subtracting their value at the
        pole leaves a polynomial integrand, integrated exactly by Gauss rules.
        Separate log ratios preserve the winding of each straight segment.
        """
        result = np.zeros((3, self.size+len(PARAMETERS)), complex)
        om = self.omega[wave]
        if not isinstance(om, ConstantOmnes) or om.index != 1:
            return result
        threshold = om.threshold
        eta = (-1 if source == "t" else 1) if target == "s" else (1 if source == "s" else -1)
        C = 2*x[0]-eta*K*z[0]
        minus, plus = (C-K)/2, (C+K)/2
        pivot = threshold-self.settings.contour_clearance
        exact = 2/K*(np.log((pivot-threshold)/(minus-threshold))
                     +np.log((plus-threshold)/(pivot-threshold)))
        error = exact-np.sum(w/(x-threshold))
        zp = eta*(2*threshold-C)/K
        if target == "s":
            sp = q
            tp = threshold if source == "t" else self.sigma-q-threshold
            up = self.sigma-sp-tp
        elif target == "t":
            tp = q
            sp = threshold if source == "s" else self.sigma-q-threshold
            up = self.sigma-sp-tp
        else:
            up = q
            sp = threshold if source == "s" else self.sigma-q-threshold
            tp = self.sigma-sp-up
        for which, fa, fb in self._source_factors(source, np.asarray(sp), np.asarray(tp), np.asarray(up), iso):
            if which == wave:
                weights = self._node_projectors(target, q, zp, K, fa, fb)
                for alpha, (i, power) in enumerate(PARAMETERS):
                    if i == wave:
                        result[:, self.size+alpha] = -threshold*(threshold/kin.m_D1**2)**power*weights*error
        return result

    def angular_rows(self, target, q):
        """Explicit nine-SVF angular projectors, linear in each crossed source."""
        nout = 3 if target == "s" else 6
        result = np.zeros((nout, self.size+len(PARAMETERS)), complex)
        # Bose symmetry makes the two crossed s-channel projections equal.
        sources = ("t",) if target == "s" else tuple(x for x in ("s", "t", "u") if x != target)
        for source in sources:
            x, z, w, K = self.geometry(target, source, q)
            cache = {}
            if target == "s":
                s = np.full_like(x, q)
                t = x if source == "t" else self.sigma-q-x
                u = self.sigma-s-t
                crossing = C_S_FROM_T if source == "t" else C_S_FROM_U
            elif target == "t":
                t = np.full_like(x, q)
                s = x if source == "s" else self.sigma-q-x
                u = self.sigma-s-t
                crossing = C_T_FROM_S if source == "s" else C_T_FROM_U
            else:
                u = np.full_like(x, q)
                s = x if source == "s" else self.sigma-q-x
                t = self.sigma-s-u
                crossing = C_U_FROM_S if source == "s" else C_U_FROM_T
            for iso in range(2):
                for wave, fa, fb in self._source_factors(source, s, t, u, iso):
                    block, polynomials = self._evaluation_blocks(wave, x, cache=cache)
                    if block is None and not polynomials:
                        continue
                    node_weights = self._node_projectors(target, q, z, K, fa, fb)*w
                    projected = np.zeros((3, self.size+len(PARAMETERS)), complex)
                    if block is not None:
                        projected[:, self.offsets[wave]:self.offsets[wave+1]] = node_weights@block
                    for alpha, values in polynomials.items():
                        projected[:, self.size+alpha] = node_weights@values
                    projected += self._pole_correction(target, source, q, iso, wave, x, z, w, K)
                    if target == "s":
                        result[0] += crossing[0, iso]*projected[0]
                        result[1:] += crossing[1, iso]*projected[1:]
                    else:
                        for target_iso in range(2):
                            result[3*target_iso:3*target_iso+3] += crossing[target_iso, iso]*projected
        return 2*result if target == "s" else result

    def assemble(self, progress=None):
        all_rows = np.zeros((self.size, self.size+len(PARAMETERS)), complex)
        for target, grid, first in (("s", self.grids[0], 0), ("t", self.grids[3], 3)):
            for j, q in enumerate(grid):
                rows = self.angular_rows(target, q)
                for k, row in enumerate(rows):
                    all_rows[self.offsets[first+k]+j] = row
                if progress and (j % 20 == 0 or j == len(grid)-1):
                    progress(f"Assembling {target}: {j+1}/{len(grid)}")
        self.kernel, self.source = all_rows[:, :self.size], all_rows[:, self.size:]
        return self.kernel, self.source

    def solve(self, progress=None):
        if self.kernel is None:
            self.assemble(progress)
        active = np.concatenate([np.arange(self.offsets[i], self.offsets[i+1])
                                 for i, (_, density) in enumerate(self.dispersive_data)
                                 if np.any(density)]) if any(np.any(d) for _, d in self.dispersive_data) else np.array([], int)
        matrix = np.eye(len(active))-self.kernel[np.ix_(active, active)]
        factor = lu_factor(matrix)
        active_hats = lu_solve(factor, self.source[active])
        hats = self.source+self.kernel[:, active]@active_hats
        hats[active] = active_hats
        residual = hats-self.kernel@hats-self.source
        relative = np.max(abs(residual), axis=0)/np.maximum(1, np.max(abs(self.source), axis=0))
        if not np.all(np.isfinite(hats)) or np.max(relative) > 1.e-8:
            raise RuntimeError(f"Linear solve failed: maximum relative residual {max(relative)}")
        combined = np.vstack([hats, np.eye(len(PARAMETERS))])
        state = [self.evaluation_rows(i, grid)@combined for i, grid in enumerate(self.grids)]
        # A separately solved, deterministic complex RHS checks linearity.
        rng = np.random.default_rng(20261104)
        coefficients = rng.normal(size=len(PARAMETERS))+1j*rng.normal(size=len(PARAMETERS))
        active_direct = lu_solve(factor, self.source[active]@coefficients)
        direct = self.source@coefficients+self.kernel[:, active]@active_direct
        direct[active] = active_direct
        superposition_error = float(np.max(abs(direct-hats@coefficients))/max(1, np.max(abs(direct))))
        bose_errors = []
        for q in np.linspace(*self.limits[1], 7)[1:-1]:
            t, u = self.angular_rows("t", q)@combined, self.angular_rows("u", q)@combined
            bose_errors.append(float(np.max(abs(t-u))/max(1, np.max(abs(t)))))
        diagnostics = {"linear_residual_per_basis": relative.tolist(),
                       "superposition_relative_error": superposition_error,
                       "bose_relative_error": max(bose_errors),
                       "unknown_hat_samples": self.size,
                       "active_linear_system_size": len(active),
                       "basis_columns": len(PARAMETERS),
                       "status": "finite-regulator collocation solution; not an epsilon-limit result"}
        return BasisResult(self, hats, state, diagnostics)


class BasisResult:
    def __init__(self, system, hats, state, diagnostics):
        self.system, self.hats, self.state, self.diagnostics = system, hats, state, diagnostics

    def evaluate(self, wave, z, coefficients=None, side=1):
        i = WAVES.index(wave) if isinstance(wave, str) else wave
        shape = np.shape(z)
        sides = np.broadcast_to(np.asarray(side, int), shape).reshape(-1)
        rows = self.system.evaluation_rows(i, np.asarray(z).reshape(-1), sides)
        values = rows@np.vstack([self.hats, np.eye(len(PARAMETERS))])
        if coefficients is not None:
            values = values@np.asarray(coefficients, complex)
            return values.reshape(shape)
        return values.reshape((*shape, len(PARAMETERS)))

    def isospin_form_factor_basis(self, s, t, u=None, *, real_mass=False,
                                 chunk_size=128):
        """Map isospin '0'/'1' to (F_A, F_B), each shaped (..., 12).

        Columns follow PARAMETER_NAMES and share one coefficient vector.
        Defaults to the continued parent mass; real_mass=True changes only
        external kinematics, leaving the regulator in the saved SVFs.
        Arguments are in GeV²; real arguments use the upper cut rim.
        """
        if not isinstance(chunk_size, (int, np.integer)) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer.")
        mass2 = kin.m_D1**2 if real_mass else self.system.mass2
        sigma = mass2+kin.m_D**2+2*kin.m_pi**2
        s, t = np.asarray(s, complex), np.asarray(t, complex)
        if u is None:
            s, t = np.broadcast_arrays(s, t)
            u = sigma-s-t
        else:
            s, t, u = np.broadcast_arrays(s, t, np.asarray(u, complex))
        if any(np.any(~np.isfinite(x)) for x in (s, t, u)):
            raise ValueError("Mandelstam variables must be finite.")
        if np.any(abs(s+t+u-sigma) > 2.e-9*max(1., abs(sigma))):
            raise ValueError("s+t+u must match the selected parent-mass convention; "
                             "omit u to derive it, or set real_mass=True for real kinematics.")
        shape = s.shape
        s, t, u = (x.reshape(-1) for x in (s, t, u))
        values = np.zeros((s.size, 2, 2, len(PARAMETERS)), complex)
        for start in range(0, s.size, chunk_size):
            end = start+chunk_size
            sp, tp, up = s[start:end], t[start:end], u[start:end]
            for source, x, crossing in (("s", sp, np.eye(2)),
                                       ("t", tp, C_S_FROM_T),
                                       ("u", up, C_S_FROM_U)):
                for iso in range(2):
                    for wave, fa, fb in self.system._source_factors(
                            source, sp, tp, up, iso, mass2=mass2):
                        svfs = self.evaluate(wave, x)
                        for component, factor in enumerate((fa, fb)):
                            values[start:end, :, component, :] += (
                                crossing[None, :, iso, None]
                                *factor[:, None, None]*svfs[:, None, :])
        return {str(iso): tuple(values[:, iso, component, :].reshape(
                    (*shape, len(PARAMETERS))) for component in range(2))
                for iso in range(2)}

    def physical_form_factor_basis(self, s, t, u=None, *, process,
                                   real_mass=False, chunk_size=128):
        """Charge-channel (F_A, F_B) columns; contract each with the same c."""
        from dpipi.amplitude import PROCESS_ORDER, physical_form_factors_from_fixed
        if process not in PROCESS_ORDER:
            raise ValueError(f"Unknown process {process!r}; choose one of {PROCESS_ORDER}.")
        fixed = self.isospin_form_factor_basis(s, t, u, real_mass=real_mass,
                                              chunk_size=chunk_size)
        return physical_form_factors_from_fixed(fixed, process)

    def combine(self, coefficients, *, allow_regulated=False):
        """Return shared M/N/R evaluators accepted by amplitude.py.

        Deliberately require acknowledgment of finite-regulator results before
        sending them to the real-mass observable layer. No KT solve is repeated.
        """
        if not allow_regulated:
            raise ValueError("This is a finite-epsilon benchmark. Set allow_regulated=True "
                             "only for explicitly labeled numerical diagnostics.")
        coefficients = np.asarray(coefficients, complex)
        if coefficients.shape != (len(PARAMETERS),) or np.any(~np.isfinite(coefficients)):
            raise ValueError(f"Expected {len(PARAMETERS)} finite coefficients.")
        def evaluator(i):
            def value(x):
                return self.evaluate(i, x, coefficients)
            def boundary(x, side):
                return self.evaluate(i, x, coefficients, side)
            value.evaluate_boundary = boundary
            value.supports_complex_contour = True
            return value
        M = {"0": {name: evaluator(i) for i, name in enumerate(WAVES[:3])}}
        D = {iso: {name: evaluator(first+j) for j, name in enumerate(("D0", "D1", "Dtilde1"))}
             for iso, first in (("1/2", 3), ("3/2", 6))}
        return {"interpolators": {"M": M, "N": D, "R": D},
                "grids": {"M": self.system.grids[0], "N": self.system.grids[3], "R": self.system.grids[3]},
                "finite_parent_mass_epsilon_GeV2": self.system.settings.epsilon,
                "ready_for_fitting": False}

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {"schema_version": SCHEMA_VERSION, "settings": asdict(self.system.settings),
                    "parameters": PARAMETER_NAMES, "waves": WAVES, "orders": ORDERS,
                    "polynomial_convention": "P_i(x)=sum c_i,p*(x/M_D1^2)^p",
                    "masses_GeV": {"D1": kin.m_D1, "D": kin.m_D, "pi": kin.m_pi},
                    "provenance": self.system.provenance, "source_sha256": self.system.source_sha256,
                    "source_capture": self.system.source_capture,
                    "crossed_resonance_features": self.system.resonance_features,
                    "diagnostics": self.diagnostics}
        arrays = {"metadata": np.array(json.dumps(metadata)), "hats": self.hats}
        for i, (grid, state, om) in enumerate(zip(self.system.grids, self.state, self.system.omega)):
            arrays[f"grid_{i}"] = grid
            arrays[f"state_{i}"] = state
            if isinstance(om, AnalyticOmnes):
                arrays[f"phase_x_{i}"] = om.x
                arrays[f"phase_delta_{i}"] = om.delta
                arrays[f"phase_tail_{i}"] = np.array(om.tail)
            else:
                arrays[f"constant_index_{i}"] = np.array(om.index)
        np.savez_compressed(path, **arrays)
        path.with_suffix(".json").write_text(json.dumps(metadata, indent=2)+"\n")

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"]))
            if metadata["schema_version"] != SCHEMA_VERSION:
                raise ValueError("Unsupported basis archive version.")
            current = {"D1": kin.m_D1, "D": kin.m_D, "pi": kin.m_pi}
            if current != metadata["masses_GeV"]:
                raise ValueError("Archive masses differ from the current kinematics.")
            omega = []
            for i in range(len(WAVES)):
                if f"phase_x_{i}" in data:
                    omega.append(AnalyticOmnes(data[f"phase_x_{i}"], data[f"phase_delta_{i}"],
                                              float(data[f"phase_tail_{i}"])))
                else:
                    omega.append(ConstantOmnes(kin.t_threshold, int(data[f"constant_index_{i}"])))
            settings = dict(metadata["settings"])
            # Old archives must reconstruct their ORIGINAL sampling grids.
            settings.setdefault("contour_refinement", False)
            settings.setdefault("resonance_refinement", False)
            settings.setdefault("density_interpolation", "linear")
            system = BasisSystem(Settings(**settings), omega=omega)
            system.provenance = metadata["provenance"]
            system.source_sha256 = metadata["source_sha256"]
            system.source_capture = metadata.get("source_capture", "archive-provided")
            for i, grid in enumerate(system.grids):
                if not np.array_equal(grid, data[f"grid_{i}"]):
                    raise ValueError("Archive grid incompatible with current implementation.")
            return cls(system, data["hats"].copy(),
                       [data[f"state_{i}"].copy() for i in range(len(WAVES))], metadata["diagnostics"])
