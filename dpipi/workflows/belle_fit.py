"""Exploratory Belle Fig. 2 mass fit with a fixed digitized background.

This explicitly uses finite-epsilon KT amplitudes, real coefficients and flat
acceptance. It is not a reproduction of the experimental likelihood.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

from dpipi import amplitude, kinematics as kin
from dpipi.basis import BasisResult
from dpipi.channels import PARAMETER_NAMES
from dpipi.fitting import BinnedBasis
from dpipi.paths import DATA_DIR, OUTPUT_DIR


PROCESS = "D10_to_D0_pip_pim"
DELTA_DSTAR = .1454258  # D*+ - D0, GeV; PDG 2024 charm summary table.
VETO_HALF_WIDTH = .006


def mass_quadrature(edges, mass_order=6, t_order=16, delta_dstar=DELTA_DSTAR):
    """Positive ds dt quadrature, with exact t-veto and mass-bin boundaries.

    In this charge channel t=(D0 pi+)^2; u is NOT vetoed. The experimental
    mass-difference cut is transplanted to the common KT D mass. Additional
    breaks resolve the accepted D* tail. No decay-width prefactor is needed
    for normalized shapes. A sine map smooths dipion endpoint square roots.
    """
    edges = np.asarray(edges, float)
    if edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("Mass edges must be strictly increasing.")
    if min(mass_order, t_order) < 2:
        raise ValueError("Quadrature orders must be >= 2.")
    mn, mw = leggauss(mass_order)
    tn, tw = leggauss(t_order)
    veto = (kin.m_D+delta_dstar+np.array([-1., 1.])*VETO_HALF_WIDTH)**2
    special_s = []
    for cut in veto:
        if kin.t_threshold < cut < kin.t_decay_max:
            special_s.extend(kin.s_limits_at_t(cut))
    special_m = np.sqrt(np.asarray(special_s))
    lower, upper = 2*kin.m_pi, kin.m_D1-kin.m_D
    mid, rad = (lower+upper)/2, (upper-lower)/2
    sp, tp, wp, bp = [], [], [], []
    for ib, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        a, b = max(a, lower), min(b, upper)
        if b <= a:
            continue
        breaks = np.unique(np.r_[a, special_m[(special_m > a) & (special_m < b)], b])
        for ma, mb in zip(breaks[:-1], breaks[1:]):
            aa, bb = np.arccos(np.clip((mid-np.array([ma, mb]))/rad, -1, 1))
            th = (aa+bb)/2+(bb-aa)/2*mn
            masses = mid-rad*np.cos(th)
            weights_s = 2*masses*rad*np.sin(th)*(bb-aa)/2*mw
            for m, ws in zip(masses, weights_s):
                s = m*m
                tlo, thi = kin.t_of_s_z(s, 1.), kin.t_of_s_z(s, -1.)
                accepted = ((tlo, min(thi, veto[0])), (max(tlo, veto[1]), thi))
                for ta, tb in accepted:
                    if tb <= ta:
                        continue
                    interior = veto[1]+np.array([.015, .05, .15, .4])
                    tbreaks = np.unique(np.r_[ta, interior[(interior > ta) & (interior < tb)], tb])
                    for x, y in zip(tbreaks[:-1], tbreaks[1:]):
                        t = (x+y)/2+(y-x)/2*tn
                        sp.extend(np.full(t_order, s))
                        tp.extend(t)
                        wp.extend(ws*(y-x)/2*tw)
                        bp.extend(np.full(t_order, ib, dtype=int))
    return tuple(np.asarray(x) for x in (sp, tp, wp, bp))


def make_mass_cache(basis_path, edges, mass_order=6, t_order=16,
                    delta_dstar=DELTA_DSTAR, progress=print):
    basis = BasisResult.load(basis_path)
    s, t, weights, bins = mass_quadrature(edges, mass_order, t_order, delta_dstar)
    matrices = np.zeros((len(edges)-1, len(PARAMETER_NAMES), len(PARAMETER_NAMES)), complex)
    for start in range(0, len(s), 256):
        sl = slice(start, start+256)
        fa, fb = basis.physical_form_factor_basis(s[sl], t[sl], process=PROCESS, real_mass=True)
        # Broadcast invariants over the twelve coefficient columns.
        ss = np.broadcast_to(s[sl, None], fa.shape)
        tt = np.broadcast_to(t[sl, None], fa.shape)
        h = amplitude.helicity_amplitudes_s(ss, tt, kin.Sigma-ss-tt, fa, fb)
        hs = np.stack((h["H0"], h["Hperp"]), axis=1)
        matrices += BinnedBasis.from_samples(hs, weights[sl], bins[sl], len(matrices)).matrices
        if progress and start % 4096 == 0:
            progress(f"Mass integrals: {start}/{len(s)} points", flush=True)
    metadata = {
        "basis": str(Path(basis_path).resolve()),
        "basis_sha256": hashlib.sha256(Path(basis_path).read_bytes()).hexdigest(),
        "process": PROCESS, "parameters": list(PARAMETER_NAMES),
        "mass_edges_GeV": np.asarray(edges).tolist(), "mass_order": mass_order,
        "t_order": t_order, "quadrature_points": len(s),
        "epsilon_GeV2": basis.system.settings.epsilon,
        "grid_size": basis.system.settings.grid_size,
        "delta_Dstar_D0_GeV": delta_dstar, "veto_half_width_GeV": VETO_HALF_WIDTH,
        "veto": "abs(sqrt(t)-mD_common-delta_Dstar_D0)>0.006; no u veto",
        "masses_GeV": {"D1": kin.m_D1, "D": kin.m_D, "pi": kin.m_pi},
        "acceptance": "constant within accepted Dalitz region",
        "ready_for_physical_parameter_inference": False,
    }
    return matrices, metadata


def load_data(path):
    with Path(path).open() as stream:
        rows = list(csv.DictReader(stream))
    return (np.r_[[float(r["bin_low"]) for r in rows], float(rows[-1]["bin_high"])],
            np.array([int(r["count"]) for r in rows]),
            np.array([float(r["background_expected_digitized"]) for r in rows]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basis", type=Path, default=OUTPUT_DIR / "kt_basis_dstar/stable_256/basis.npz")
    parser.add_argument("--data", type=Path, default=DATA_DIR / "belle_2005_fig2/fig2_left_m_pipi.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--subbins", type=int, default=5)
    parser.add_argument("--mass-order", type=int, default=6)
    parser.add_argument("--t-order", type=int, default=16)
    parser.add_argument("--delta-dstar", type=float, default=DELTA_DSTAR)
    parser.add_argument("--allow-regulated", action="store_true")
    args = parser.parse_args(argv)
    if not args.allow_regulated:
        parser.error("--allow-regulated is required for this finite-epsilon exploratory fit.")
    if args.subbins < 1:
        parser.error("--subbins must be positive.")
    edges, counts, background = load_data(args.data)
    fine_edges = np.r_[np.concatenate([np.linspace(a, b, args.subbins+1)[:-1]
                                     for a, b in zip(edges[:-1], edges[1:])]), edges[-1]]
    fine, metadata = make_mass_cache(args.basis, fine_edges, args.mass_order,
                                     args.t_order, args.delta_dstar)
    matrices = fine.reshape(len(counts), args.subbins, len(PARAMETER_NAMES), len(PARAMETER_NAMES)).sum(axis=1)
    metadata.update({"subbins": args.subbins, "data": str(args.data.resolve()),
                     "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest()})
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output/"mass_cache.npz", matrices=matrices, fine_matrices=fine,
                        edges=edges, fine_edges=fine_edges, counts=counts, background=background,
                        metadata=np.array(json.dumps(metadata)))
    (args.output/"cache_metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()
