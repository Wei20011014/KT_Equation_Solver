"""Compare reconstructed amplitudes, including the narrow D* region.

Real external kinematics are a diagnostic at finite parent epsilon. These
checks do not turn a regulated basis into a physical epsilon-limit solution.
"""

import numpy as np

from dpipi import amplitude, kinematics as kin
from dpipi.channels import PARAMETER_NAMES, ORDERS, WAVES
from dpipi.phases.dpi_pwave import DStarPWave


def comparison_points():
    return (np.linspace(kin.s_threshold+.004, kin.s_decay_max-.004, 60),
            np.linspace(kin.t_threshold+.02, kin.t_decay_max-.02, 60))


def compare(left, right):
    """Per-wave/basis relative maximum difference on a common physical grid."""
    points = comparison_points()
    errors = []
    for i in range(len(WAVES)):
        a, b = left.evaluate(i, points[int(i >= 3)]), right.evaluate(i, points[int(i >= 3)])
        errors.append(np.max(abs(a-b), axis=0)/np.maximum(1.e-8, np.max(abs(b), axis=0)))
    errors = np.array(errors)
    return {"max_relative_SVF_change": float(errors.max()),
            "max_change_per_wave": dict(zip(WAVES, np.max(errors, axis=1).tolist())),
            "max_change_per_basis": dict(zip(PARAMETER_NAMES, np.max(errors, axis=0).tolist()))}


def physical_form_factors(result):
    """Sample isospin columns with the saved parent-mass continuation."""
    s, z = np.meshgrid(np.linspace(kin.s_threshold+.005, kin.s_decay_max-.005, 12),
                       np.linspace(-.9, .9, 7), indexing="ij")
    fixed = result.isospin_form_factor_basis(s, kin.t_of_s_z(s, z))
    values = np.stack([np.stack(fixed[iso], axis=-2) for iso in ("0", "1")], axis=-3)
    return values.reshape(-1, len(PARAMETER_NAMES))


def sampled_rank(result):
    values = physical_form_factors(result)
    norms = np.linalg.norm(values, axis=0)
    singular = np.linalg.svd(values/np.maximum(norms, 1.e-30), compute_uv=False)
    return {"column_normalized_singular_values": singular.tolist(),
            "relative_singular_values": (singular/singular[0]).tolist(),
            "description": "Sampled reconstruction diagnostic, not proof of gauge independence."}


def compare_form_factors(left, right):
    a, b = physical_form_factors(left), physical_form_factors(right)
    errors = np.max(abs(a-b), axis=0)/np.maximum(1.e-12, np.max(abs(b), axis=0))
    return {"max_relative_form_factor_change": float(errors.max()),
            "per_basis": dict(zip(PARAMETER_NAMES, errors.tolist())),
            "description": "Maximum complex change per basis column, normalized by its maximum sampled form factor."}


def sample_points():
    """Interior Dalitz samples and extra points across both D* bands."""
    s, z = np.meshgrid(np.linspace(kin.s_threshold+.001, kin.s_decay_max-.001, 28),
                       np.linspace(-.98, .98, 15), indexing="ij")
    t = kin.t_of_s_z(s, z)
    result = {"interior": (s.ravel(), t.ravel())}
    resonance = DStarPWave(m_d=kin.m_D, m_pi=kin.m_pi).resonance
    center = resonance["phase_half_pi_t_GeV2"]
    width = resonance["denominator_half_width_t_GeV2"]
    x = center+width*np.r_[-100., -20., -5., -2., -1., -.5, 0., .5, 1., 2., 5., 20., 100.]
    t, z = np.meshgrid(x, np.linspace(-.95, .95, 11), indexing="ij")
    s = kin.s_of_t_z(t, z)
    result["Dstar_bands"] = (np.r_[s.ravel(), s.ravel()],
                              np.r_[t.ravel(), (kin.Sigma-s-t).ravel()])
    return result


def helicity_columns(result, s, t):
    """All six processes, two independent helicities, then coefficient axis."""
    fixed = result.isospin_form_factor_basis(s, t, real_mass=True)
    columns = []
    s, t = np.broadcast_arrays(s, t)
    for process in amplitude.PROCESS_ORDER:
        fa, fb = amplitude.physical_form_factors_from_fixed(fixed, process)
        sp, tp = (np.broadcast_to(v[..., None], fa.shape) for v in (s, t))
        h = amplitude.helicity_amplitudes_s(sp, tp, kin.Sigma-sp-tp, fa, fb)
        columns.append(np.stack((h["H0"], h["Hperp"]), axis=-2))
    return np.stack(columns, axis=-3)


def compare_amplitudes(left, right):
    """Resolution changes for every basis and several coherent mixtures."""
    report = {"convention": "real external masses; regulated SVFs; no epsilon extrapolation",
              "regions": {}}
    for name, (s, t) in sample_points().items():
        a, b = helicity_columns(left, s, t), helicity_columns(right, s, t)
        flat_a, flat_b = a.reshape(-1, 12), b.reshape(-1, 12)
        scale = np.maximum(np.max(abs(flat_b), axis=0), 1.e-20)
        changes = np.max(abs(flat_a-flat_b), axis=0)/scale
        mixtures = []
        rng = np.random.default_rng(713)
        # Explicitly balanced numerical probes, not fitted physical constants.
        for c in rng.normal(size=(4, 12))+1j*rng.normal(size=(4, 12)):
            c /= scale
            ia, ib = np.sum(abs(a@c)**2, axis=-1)/3, np.sum(abs(b@c)**2, axis=-1)/3
            mixtures.append(float(np.max(abs(ia-ib))/max(np.max(ib), 1.e-30)))
        normalized = flat_b/np.maximum(np.linalg.norm(flat_b, axis=0), 1.e-30)
        singular = np.linalg.svd(normalized, compute_uv=False)
        report["regions"][name] = {
            "points": len(s), "maximum_relative_amplitude_change": float(max(changes)),
            "per_basis": dict(zip(PARAMETER_NAMES, changes.tolist())),
            "coherent_intensity_relative_changes": mixtures,
            "column_normalized_singular_values": (singular/singular[0]).tolist(),
        }
    report["rank_note"] = "Sampled amplitude rank is not an experimental identifiability test."
    return report


def off_grid_equation_check(result, samples=12):
    """Check interpolated driving densities against independently projected hats.

    All points lie between collocation nodes. This checks the integral
    equation beyond the linear-system residual at its own sample points.
    """
    from scipy.interpolate import CubicSpline
    system = result.system
    combined = np.vstack([result.hats, np.eye(len(PARAMETER_NAMES))])
    errors = {}
    for target, first in (("s", 0), ("t", 3)):
        grid = system.grids[first]
        midpoints = (grid[:-1]+grid[1:])/2
        indices = list(np.linspace(0, len(midpoints)-1, samples, dtype=int))
        centers = [kin.s_parent_lower, kin.s_contour_start_dpi] if first == 0 else [kin.dpi_parent_lower, kin.dpi_contour_start_pipi]
        centers += [f["center_GeV2"] for f in system.resonance_features
                    if f["channel"] == ("s" if first == 0 else "Dpi")]
        for center in centers:
            indices.append(int(np.argmin(abs(midpoints-center))))
        q = midpoints[np.unique(indices)]
        projected = np.asarray([system.angular_rows(target, x)@combined for x in q])
        for j in range(3 if first == 0 else 6):
            i = first+j
            knots, density = system.dispersive_data[i]
            if not np.any(density):
                continue
            values = density@result.hats[system.offsets[i]:system.offsets[i+1]]
            if system.settings.density_interpolation == "cubic":
                interpolated = CubicSpline(knots, values, bc_type="natural")(q)
            else:
                interpolated = np.stack([np.interp(q, knots, values[:, k]) for k in range(len(PARAMETER_NAMES))], axis=-1)
            prefactor = np.sin(system.omega[i].phase(q))/(q**ORDERS[i]*abs(system.omega[i](q)))
            expected = prefactor[:, None]*projected[:, j]
            relative = np.max(abs(interpolated-expected), axis=0)/np.maximum(np.max(abs(expected), axis=0), 1.e-14)
            errors[WAVES[i]] = {"points": len(q), "max_relative_density_defect": float(max(relative)),
                                "per_basis": dict(zip(PARAMETER_NAMES, relative.tolist()))}
    return {"waves": errors, "description": "Off-grid driving-density defects; these are not observable errors."}


def pseudothreshold_interpolation_probe(result, z=.15+.02j):
    """Isolate interpolation error for an analytic pseudothreshold test density.

    This is not a KT amplitude. The maximal inverse-root power in the
    longitudinal P projector motivates f(x)=(a-x)^(-5/2), where a is the
    continued s-channel pseudothreshold. Compare the exact density integral,
    its spline integral, and independently integrated spline values.
    """
    from numpy.polynomial.legendre import leggauss
    from scipy.integrate import quad_vec
    from scipy.interpolate import CubicSpline
    from dpipi.dispersion import cauchy_weights, cubic_cauchy_weights

    if not np.isfinite(z) or np.imag(z) == 0:
        raise ValueError("The test point must be finite and off the real axis.")
    system = result.system
    knots = system.dispersive_data[1][0]
    branch = (system.parent-kin.m_D)**2
    density = lambda x: (branch-x)**(-2.5)
    points = branch.real+branch.imag*np.array([-16, -8, -4, -2, -1, 0, 1, 2, 4, 8, 16])
    points = points[(points > knots[0]) & (points < knots[-1])]
    exact, estimate = quad_vec(lambda x: density(x)/(x-z), knots[0], knots[-1],
                               points=points, epsabs=1.e-8, epsrel=1.e-11)
    values = density(knots)
    if system.settings.density_interpolation == "cubic":
        weights = cubic_cauchy_weights(knots, z)
        interpolator = CubicSpline(knots, values, bc_type="natural")
    else:
        weights = cauchy_weights(knots, z)
        interpolator = lambda x: np.interp(x, knots, values)
    integrated = weights@values
    nodes, gauss = leggauss(32)
    lengths = np.diff(knots)[:, None]
    q = (knots[:-1]+knots[1:])[:, None]/2+lengths/2*nodes
    independent = np.sum(interpolator(q)/(q-z)*lengths/2*gauss)
    return {"description": "Synthetic (a-x)^(-5/2) driving density; not a KT amplitude.",
            "epsilon_GeV2": system.settings.epsilon,
            "grid_size": system.settings.grid_size, "knots": len(knots),
            "interpolation": system.settings.density_interpolation,
            "branch_point_GeV2": [float(branch.real), float(branch.imag)],
            "test_point_GeV2": [float(np.real(z)), float(np.imag(z))],
            "exact_density_integral": [float(exact.real), float(exact.imag)],
            "quadrature_error_estimate": float(estimate),
            "relative_interpolation_error": float(abs(integrated-exact)/abs(exact)),
            "spline_quadrature_relative_difference": float(abs(integrated-independent)/abs(independent))}
