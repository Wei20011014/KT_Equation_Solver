"""Ideal-detector, real-coefficient shape-fit diagnostic from a saved KT basis.

Finite-epsilon use requires an explicit flag. This is not a Belle analysis:
there is no production polarization, efficiency, resolution, background or veto.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

from dpipi import amplitude, kinematics as kin
from dpipi.basis import BasisResult
from dpipi.channels import PARAMETER_NAMES
from dpipi.fitting import BinnedBasis
from dpipi.phases.dpi_pwave import DStarPWave


def dalitz_quadrature(order=6, ns=8, nt=12):
    """Integrate ds dt, resolving both D* bands and all histogram boundaries."""
    if order < 2 or ns < 1 or nt < 1:
        raise ValueError("Invalid quadrature or bin count.")
    nodes, weights = leggauss(order)
    se = np.linspace(kin.s_threshold, kin.s_decay_max, ns+1)
    te = np.linspace(kin.t_threshold, kin.t_decay_max, nt+1)
    resonance = DStarPWave(m_d=kin.m_D, m_pi=kin.m_pi).resonance
    center, width = (resonance[k] for k in ("phase_half_pi_t_GeV2", "denominator_half_width_t_GeV2"))
    offsets = width*2.**np.arange(-2, 17)
    special = np.r_[center-offsets, center, center+offsets]
    breaks = np.unique(np.r_[te, special[(special > te[0]) & (special < te[-1])]])
    sp, tp, wp, bp = [], [], [], []
    midpoint, radius = (te[0]+te[-1])/2, (te[-1]-te[0])/2
    for a, b in zip(breaks[:-1], breaks[1:]):
        # A cosine map removes square-root endpoint behavior from phase space.
        aa, bb = np.arccos(np.clip((midpoint-np.array([a, b]))/radius, -1, 1))
        theta = (aa+bb)/2+(bb-aa)/2*nodes
        ts = midpoint-radius*np.cos(theta)
        tw = radius*np.sin(theta)*(bb-aa)/2*weights
        for t, wt in zip(ts, tw):
            smin, smax = kin.s_limits_at_t(t)
            umin, umax = kin.Sigma-t-smax, kin.Sigma-t-smin
            interior = np.r_[special, kin.Sigma-t-se]
            ubreaks = np.unique(np.r_[umin, interior[(interior > umin) & (interior < umax)], umax])
            for ua, ub in zip(ubreaks[:-1], ubreaks[1:]):
                u = (ua+ub)/2+(ub-ua)/2*nodes
                s = kin.Sigma-t-u
                si = np.clip(np.searchsorted(se, s, side="right")-1, 0, ns-1)
                ti = np.clip(np.searchsorted(te, t, side="right")-1, 0, nt-1)
                sp.extend(s)
                tp.extend(np.full(order, t))
                wp.extend(wt*(ub-ua)/2*weights)
                bp.extend(si*nt+ti)
    return tuple(np.asarray(x) for x in (sp, tp, wp, bp)), se, te


def make_cache(basis, process, order, progress=print):
    (s, t, weights, bins), se, te = dalitz_quadrature(order)
    matrices = np.zeros(((len(se)-1)*(len(te)-1), len(PARAMETER_NAMES), len(PARAMETER_NAMES)), complex)
    for first in range(0, len(s), 256):
        sl = slice(first, first+256)
        fa, fb = basis.physical_form_factor_basis(s[sl], t[sl], process=process, real_mass=True)
        sp, tp = (np.broadcast_to(v[sl, None], fa.shape) for v in (s, t))
        h = amplitude.helicity_amplitudes_s(sp, tp, kin.Sigma-sp-tp, fa, fb)
        hs = np.stack((h["H0"], h["Hperp"]), axis=1)
        matrices += BinnedBasis.from_samples(hs, weights[sl], bins[sl], len(matrices)).matrices
        if progress and first % 2048 == 0:
            progress(f"Caching intensity: {first}/{len(s)} quadrature points", flush=True)
    return BinnedBasis(matrices), {"quadrature_points": len(s), "quadrature_order": order,
                                  "s_edges_GeV2": se.tolist(), "t_edges_GeV2": te.tolist()}


def closure(model, events, seeds=(73, 74, 75), starts=32):
    model, factors = model.balanced()
    truth = np.r_[1., np.random.default_rng(12).uniform(-.7, .7, model.ncoeff-1)]
    probability = model.probabilities(truth)
    information = model.fisher(truth, events)
    eigenvalues, directions = np.linalg.eigh(information)
    def fit(counts, seed):
        rng = np.random.default_rng(seed)
        attempts = [model.fit_real_shape(counts, rng.normal(0, .6, model.ncoeff-1))
                    for _ in range(starts)]
        best = min(attempts, key=lambda x: x["kl_divergence"])
        frequency = counts/counts.sum()
        used = frequency > 0
        truth_kl = float(np.sum(frequency[used]*np.log(frequency[used]/probability[used])))
        best["random_starts"] = starts
        best["truth_kl_divergence"] = truth_kl
        best["fit_better_than_truth"] = bool(best["kl_divergence"] <= truth_kl+1.e-10)
        best["coefficient_relative_error"] = float(np.linalg.norm(best["coefficients"]-truth)/np.linalg.norm(truth))
        best["max_bin_probability_error"] = float(np.max(abs(model.probabilities(best["coefficients"])-probability)))
        best["coefficients"] = best["coefficients"].tolist()
        return best
    return {
        "status": "numerical self-consistency diagnostic; not physical parameter inference",
        "coefficient_assumption": f"{model.ncoeff} real coefficients; balanced c[0]=1 fixes shape scale and sign",
        "true_balanced_coefficients": truth.tolist(), "raw_coefficient_factors": factors.tolist(),
        "fisher_eigenvalues": eigenvalues.tolist(), "weakest_fisher_direction": directions[:, 0].tolist(),
        "asimov": fit(events*probability, 1),
        "pseudo_experiments": [dict(seed=int(seed), **fit(np.random.default_rng(seed).multinomial(events, probability), seed))
                               for seed in seeds],
        "caution": "Weak Fisher directions need stability and data checks before interpreting coefficient errors.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--basis", type=Path)
    source.add_argument("--cache", type=Path, help="Reuse intensities; evaluate no KT amplitudes.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--process", choices=amplitude.PROCESS_ORDER, default="D10_to_D0_pip_pim")
    parser.add_argument("--order", type=int, default=6)
    parser.add_argument("--events", type=int, default=100000)
    parser.add_argument("--allow-regulated", action="store_true")
    args = parser.parse_args(argv)
    if not args.allow_regulated:
        parser.error("Saved bases retain finite epsilon; --allow-regulated is required for this diagnostic.")
    if args.events < 1:
        parser.error("--events must be positive.")
    if args.cache:
        with np.load(args.cache, allow_pickle=False) as stored:
            cache = BinnedBasis(stored["matrices"])
            metadata = json.loads(str(stored["metadata"]))
        metadata["cache_source"] = str(args.cache.resolve())
    else:
        basis = BasisResult.load(args.basis)
        cache, quadrature = make_cache(basis, args.process, args.order)
        metadata = {"basis": str(args.basis.resolve()), "basis_sha256": hashlib.sha256(args.basis.read_bytes()).hexdigest(),
                    "process": args.process, "epsilon_GeV2": basis.system.settings.epsilon,
                    "parameters": PARAMETER_NAMES, "ready_for_fitting": False,
                    "kinematics": "real external masses; finite-epsilon SVFs", **quadrature}
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output/"intensity_cache.npz", matrices=cache.matrices,
                        metadata=np.array(json.dumps(metadata)))
    report = {**metadata, **closure(cache, args.events)}
    (args.output/"closure.json").write_text(json.dumps(report, indent=2)+"\n")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
