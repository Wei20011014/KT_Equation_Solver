"""Plot form-factor basis slices and Dalitz maps without solving KT.

External kinematics are real; stored SVFs retain their regulator.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from dpipi.paths import OUTPUT_DIR

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dpipi-plot-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize, SymLogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np

from dpipi import kinematics as kin
from dpipi.basis import BasisResult, PARAMETER_NAMES
from dpipi.plotting.style import coefficient_label, setup_style, REAL_COLOR, IMAG_COLOR


COMPONENTS = (("0", 0, "A"), ("0", 1, "B"), ("1", 0, "A"), ("1", 1, "B"))


def t_coordinate(s, z):
    # The exact threshold collapses the angular range, despite Kallen roundoff.
    return kin.t_of_s_z(s, np.where(np.asarray(s) == kin.s_threshold, 0, z))


def evaluate(basis, s, t):
    values = basis.isospin_form_factor_basis(s, t, real_mass=True)
    stacked = np.stack([values[iso][component] for iso, component, _ in COMPONENTS], axis=-2)
    if not np.all(np.isfinite(stacked)):
        raise RuntimeError("Non-finite reconstructed form factor.")
    return stacked


def collect_data(basis, ns, nz):
    # Evaluate at cell centers; cell edges follow the real-mass Dalitz boundary.
    s_edges = np.linspace(kin.s_threshold, kin.s_decay_max, ns+1)
    z_edges = np.linspace(-1., 1., nz+1)
    s_centers = (s_edges[1:]+s_edges[:-1])/2
    z_centers = (z_edges[1:]+z_edges[:-1])/2
    s, z = np.meshgrid(s_centers, z_centers, indexing="ij")
    t = t_coordinate(s, z)
    print(f"Evaluating {s.size} Dalitz points, all twelve basis columns...", flush=True)
    maps = evaluate(basis, s, t)
    # t <-> u corresponds to z_s <-> -z_s on this grid.
    parities = np.array([1, -1, -1, 1])[None, None, :, None]
    error = np.max(abs(maps-parities*maps[:, ::-1]), axis=(0, 1))
    scale = np.maximum(1., np.max(abs(maps), axis=(0, 1)))
    bose_error = float(np.max(error/scale))
    if bose_error > 2.e-10:
        raise RuntimeError(f"Bose symmetry check failed: {bose_error}")
    grid = basis.system.grids[0]
    low, high = grid[0], kin.s_decay_max-1.e-6
    line_s = np.unique(np.r_[np.linspace(low, high, 500),
                            grid[(grid >= low) & (grid < high)]])
    line_t = t_coordinate(line_s, .5)
    print("Evaluating z_s=0.5 line slices...", flush=True)
    lines = evaluate(basis, line_s, line_t)
    return {"s_edges": s_edges, "z_edges": z_edges, "s": s, "t": t,
            "u": kin.Sigma-s-t, "maps": maps, "line_s": line_s,
            "line_t": line_t, "lines": lines}, bose_error


def component_label(k, alpha=None):
    iso, _, letter = COMPONENTS[k]
    sub = rf"{letter},{alpha+1}" if alpha is not None else rf"{letter},i"
    return rf"F_{{{sub}}}^{{({iso})}}"


def footers(fig, epsilon, page, extra):
    fig.text(.5, .048, extra, ha="center", fontsize=9)
    fig.text(.5, .027,
             rf"Real external kinematics; saved SVFs at $\epsilon={epsilon:g}\,\mathrm{{GeV}}^2$."
             " Regulator convergence pending.", ha="center", fontsize=9)
    fig.text(.5, .010, r"$P_a(x)=\sum_p c_{a,p}(x/M_{D_1}^2)^p$; one coefficient is one, all others zero.",
             ha="center", fontsize=8)
    fig.text(.98, .010, str(page), ha="right", fontsize=8)


def draw_curve(ax, x, y):
    ax.axhline(0, color="#89929b", lw=.5)
    ax.plot(x, y.real, color=REAL_COLOR, lw=1.4)
    ax.plot(x, y.imag, color=IMAG_COLOR, ls=(0, (5, 3)), lw=1.35)
    ax.set_xlim(kin.s_threshold, kin.s_decay_max)
    ax.set_xlabel(r"$s\;[\mathrm{GeV}^2]$")
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    fmt = ScalarFormatter(useMathText=True)
    fmt.set_powerlimits((-3, 4)); fmt.set_useOffset(False)
    ax.yaxis.set_major_formatter(fmt)
    ax.grid(alpha=.22)
    ax.margins(y=.1)


def overview(data, k, epsilon, page):
    fig, axes = plt.subplots(4, 3, figsize=(12, 13.4))
    fig.subplots_adjust(left=.085, right=.975, bottom=.12, top=.825, hspace=.73, wspace=.33)
    fig.suptitle(rf"KT form-factor basis: ${component_label(k)}$", fontsize=19, y=.98)
    fig.text(.5, .926, r"Physical-region slice: $z_s=0.5$,  $t=(\Sigma_0-s-\kappa_s z_s)/2$,  $u=\Sigma_0-s-t$",
             ha="center", fontsize=11)
    fig.text(.5, .902, "Complete s + t + u reconstruction in each panel", ha="center", fontsize=10)
    fig.legend(handles=[Line2D([0], [0], color=REAL_COLOR, lw=1.6, label="Real part"),
                        Line2D([0], [0], color=IMAG_COLOR, lw=1.6, ls="--", label="Imaginary part")],
               loc="upper center", bbox_to_anchor=(.5, .888), ncol=2, frameon=False)
    for alpha, ax in enumerate(axes.flat):
        draw_curve(ax, data["line_s"], data["lines"][:, k, alpha])
        ax.set_title(rf"{alpha+1:02d}   ${coefficient_label(alpha)}$", fontsize=12, pad=11)
        if alpha % 3 == 0:
            ax.set_ylabel(rf"${component_label(k, alpha)}$")
    footers(fig, epsilon, page, "Independent panel scales; no amplitude rescaling or smoothing.")
    return fig


def map_norm(values):
    maximum = float(max(np.max(abs(values.real)), np.max(abs(values.imag))))
    typical = float(np.quantile(np.r_[abs(values.real).ravel(), abs(values.imag).ravel()], .9))
    maximum = maximum or 1.e-12
    if typical > 0 and maximum > 30*typical:
        linthresh = 10.**np.floor(np.log10(typical))
        return SymLogNorm(linthresh=linthresh, vmin=-maximum, vmax=maximum, base=10), linthresh
    return Normalize(-maximum, maximum), None


def dalitz_page(data, alpha, epsilon, page):
    fig, axes = plt.subplots(4, 2, figsize=(11.7, 14.8))
    fig.subplots_adjust(left=.09, right=.84, bottom=.12, top=.85, hspace=.70, wspace=.23)
    fig.suptitle(rf"Form-factor basis {alpha+1:02d}:  ${coefficient_label(alpha)}$", fontsize=18, y=.982)
    fig.text(.5, .927, "Real and imaginary parts over the physical Dalitz region", ha="center", fontsize=12)
    fig.text(.5, .902, r"Both isospins; complete s + t + u reconstruction; $u=\Sigma_0-s-t$",
             ha="center", fontsize=10)
    s_edge, z_edge = np.meshgrid(data["s_edges"], data["z_edges"], indexing="ij")
    t_edge = t_coordinate(s_edge, z_edge)
    boundary_s = np.linspace(kin.s_threshold, kin.s_decay_max, 500)
    for k in range(4):
        values = data["maps"][:, :, k, alpha]
        norm, linthresh = map_norm(values)
        for j, component in enumerate((values.real, values.imag)):
            ax = axes[k, j]
            artist = ax.pcolormesh(s_edge, t_edge, component, cmap="RdBu_r", norm=norm,
                                   shading="flat", rasterized=True)
            for z in (-1, 1):
                ax.plot(boundary_s, t_coordinate(boundary_s, z), color="#404850", lw=.65)
            ax.set_xlim(kin.s_threshold, kin.s_decay_max)
            ax.set_ylim(kin.t_threshold, kin.t_decay_max)
            ax.set_xlabel(r"$s\;[\mathrm{GeV}^2]$")
            ax.set_ylabel(r"$t\;[\mathrm{GeV}^2]$")
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            part = r"\operatorname{Re}" if j == 0 else r"\operatorname{Im}"
            ax.set_title(rf"${part}\,{component_label(k, alpha)}$", fontsize=13, pad=9)
        box = axes[k, 1].get_position()
        cax = fig.add_axes([.87, box.y0, .018, box.height])
        cb = fig.colorbar(artist, cax=cax)
        cb.ax.tick_params(labelsize=8)
        if linthresh is None:
            fmt = ScalarFormatter(useMathText=True)
            fmt.set_powerlimits((-3, 3)); fmt.set_useOffset(False)
            cb.formatter = fmt; cb.locator = MaxNLocator(5); cb.update_ticks()
            cb.ax.set_title("linear", fontsize=8, pad=10)
        else:
            cb.ax.set_title("symlog", fontsize=8, pad=10)
            cb.set_label(rf"linear for $|F|<{linthresh:g}$", fontsize=8, labelpad=5)
    footers(fig, epsilon, page, "Each row shares one color scale. Full sampled range retained; boundary values excluded.")
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUTPUT_DIR/"kt_basis_dstar/stable_256/basis.npz")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR/"kt_basis_dstar/form_factor_plots")
    parser.add_argument("--pdf", type=Path, default=OUTPUT_DIR/"pdf/kt_basis_dstar_form_factors.pdf")
    parser.add_argument("--s-points", type=int, default=160)
    parser.add_argument("--z-points", type=int, default=81)
    parser.add_argument("--dpi", type=int, default=160)
    parser.add_argument("--reuse", action="store_true", help="Reuse saved plotted values for layout changes.")
    args = parser.parse_args(argv)
    if args.s_points < 40 or args.z_points < 21:
        parser.error("Use at least 40 s cells and 21 angular cells.")
    args.output.mkdir(parents=True, exist_ok=True); args.pdf.parent.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256(args.input.read_bytes()).hexdigest()
    basis = BasisResult.load(args.input)
    cache = args.output/"plotted_values.npz"
    if args.reuse:
        with np.load(cache, allow_pickle=False) as saved:
            if str(saved["source_sha256"]) != source_hash:
                raise ValueError("Cached values belong to a different KT archive.")
            data = {key: saved[key].copy() for key in saved.files if key not in ("source_sha256", "bose_error")}
            bose_error = float(saved["bose_error"])
        if data["maps"].shape[:2] != (args.s_points, args.z_points):
            raise ValueError("Cached plotting grid differs from requested grid.")
    else:
        data, bose_error = collect_data(basis, args.s_points, args.z_points)
        np.savez_compressed(cache, **data, source_sha256=np.array(source_hash), bose_error=bose_error)
    setup_style()
    pages = []
    with PdfPages(args.pdf, metadata={"Title": "KT basis form factors: twelve subtraction directions",
                                     "Author": "Dpipi numerical project",
                                     "Subject": "Real external kinematics with finite-regulator SVFs"}) as pdf:
        for k, (iso, _, letter) in enumerate(COMPONENTS):
            fig = overview(data, k, basis.system.settings.epsilon, len(pages)+1)
            name = f"overview_F{letter}_I{iso}_slice"
            pdf.savefig(fig)
            fig.savefig(args.output/f"{name}.png", dpi=args.dpi)
            fig.savefig(args.output/f"{name}.svg")
            pages.append(name); plt.close(fig)
        for alpha, name in enumerate(PARAMETER_NAMES):
            fig = dalitz_page(data, alpha, basis.system.settings.epsilon, len(pages)+1)
            pdf.savefig(fig, dpi=args.dpi)
            fig.savefig(args.output/f"{alpha+1:02d}_{name}_dalitz.png", dpi=args.dpi)
            pages.append(name); plt.close(fig)
        print(f"Saved {len(pages)} pages of reconstructed form factors.", flush=True)
    metadata = {"source_archive": str(args.input.resolve()), "source_sha256": source_hash,
                "epsilon_GeV2": basis.system.settings.epsilon,
                "external_kinematics": "real masses; s+t+u=Sigma; upper-rim SVFs retain saved epsilon",
                "parameter_order": PARAMETER_NAMES, "component_order": [list(c) for c in COMPONENTS],
                "map_shape": list(data["maps"].shape), "slice_z_s": .5,
                "bose_relative_error": bose_error, "pages": pages, "pdf": str(args.pdf.resolve()),
                "color_scales": "one symmetric scale per row, linear or explicitly labeled symlog; no clipping",
                "status": "finite-regulator benchmark; not an epsilon-limit result"}
    (args.output/"plots.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(f"Bose reconstruction check: {bose_error:.3g}", flush=True)
    print(args.pdf.resolve(), flush=True)


if __name__ == "__main__":
    main()
