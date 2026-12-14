"""Plot six Omnes functions over physical and full KT integration ranges.

Uses the phase factory and infinite tails, without a KT solve or parent regulator.
"""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dpipi-plot-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np
from numpy.polynomial.legendre import leggauss

from dpipi import kinematics as kin
from dpipi.basis import Settings
from dpipi.dispersion import AnalyticOmnes
from dpipi.paths import OUTPUT_DIR, PROJECT_ROOT
from dpipi.phases import pipi
from dpipi.phases.dpi_pwave import DStarPWave
from dpipi.phases.omnes_inputs import build_omnes
from dpipi.plotting.style import setup_style, REAL_COLOR, IMAG_COLOR


# Rows: pi-pi S/P, D-pi S in both isospins, D-pi P in both isospins.
CHANNELS = (
    ("pipi_S0", 0, r"\Omega_{\pi\pi,0}^{0}", r"$\pi\pi$: S wave, $I=0$"),
    ("pipi_P1", 1, r"\Omega_{\pi\pi,1}^{1}", r"$\pi\pi$: P wave, $I=1$"),
    ("dpi_S_half", 3, r"\Omega_{D\pi,0}^{1/2}", r"$D\pi$: S wave, $I=1/2$"),
    ("dpi_S_threehalf", 6, r"\Omega_{D\pi,0}^{3/2}", r"$D\pi$: S wave, $I=3/2$"),
    ("dpi_P_half", 4, r"\Omega_{D\pi,1}^{1/2}", r"$D\pi$: P wave, $I=1/2$"),
    ("dpi_P_threehalf", 7, r"\Omega_{D\pi,1}^{3/2}", r"$D\pi$: P wave, $I=3/2$"),
)


def sample_grid(is_pipi, settings, count, pwave=None):
    threshold = np.sqrt(kin.s_threshold if is_pipi else kin.t_threshold)
    endpoint = np.sqrt(kin.s_decay_max if is_pipi else kin.t_decay_max)
    cutoff = np.sqrt(settings.s_cutoff if is_pipi else settings.dpi_cutoff)
    anchors = [endpoint, cutoff]
    if is_pipi:
        anchors += [.775, .98, np.sqrt(pipi.S_KK)]
    if pwave is not None:
        anchors = np.r_[anchors, np.sqrt(pwave.resonance_grid(
            (threshold+1.e-4)**2, cutoff**2, count))]
    return np.unique(np.r_[np.linspace(threshold+1.e-4, cutoff, count),
                           np.linspace(threshold+1.e-4, endpoint, count//2),
                           threshold+np.geomspace(1.e-4, .03, 100), anchors])


def evaluate(omega, x, side=1):
    return np.concatenate([omega.evaluate_boundary(x[j:j+64], side)
                           for j in range(0, len(x), 64)])


def independent_pv(omega, x):
    """Independent PV quadrature: 32 Gauss nodes per interval, exact infinite tail.

    Split at x and phase-table knots; no cauchy_weights are used.
    """
    knots = np.unique(np.r_[omega.x, x])
    nodes, weights = leggauss(32)
    a, b = knots[:-1, None], knots[1:, None]
    y = (a+b)/2+(b-a)/2*nodes
    phase = omega.phase(x)
    at_x = phase/x
    integrand = (omega.phase(y)/y-at_x)/(y-x)
    principal = np.sum((b-a)/2*weights*integrand)
    principal += at_x*np.log((omega.x[-1]-x)/(x-omega.x[0]))
    exponent = x/np.pi*principal-omega.tail/np.pi*np.log1p(-x/omega.x[-1])+1j*phase
    return np.exp(exponent)


def calculate(settings, samples, channels=CHANNELS):
    print(f"Building phase inputs: {settings.phase_points} points before tail matching...", flush=True)
    waves, provenance = build_omnes(settings)
    coarse_settings = replace(settings, phase_points=settings.phase_points//2)
    coarse, _ = build_omnes(coarse_settings)
    pwave = DStarPWave(m_d=kin.m_D, m_pi=kin.m_pi)
    data, checks = {}, {}
    for name, index, _, _ in channels:
        print(f"Evaluating {name}...", flush=True)
        omega = waves[index]
        e = sample_grid(index < 3, settings, samples, pwave if index == 4 else None)
        x = e**2
        values = evaluate(omega, x)
        comparison = evaluate(coarse[index], x)
        lower = evaluate(omega, x, -1)
        phase = omega.phase(x)
        continuous_arg = np.angle(values)+2*np.pi*np.rint((phase-np.angle(values))/(2*np.pi))
        norm_error = float(abs(omega(0)-1))
        phase_error = float(np.max(abs(values/abs(values)-np.exp(1j*phase))))
        rim_error = float(np.max(abs(lower-values.conjugate())/np.maximum(abs(values),1.e-30)))
        if not np.all(np.isfinite(values)) or max(norm_error,phase_error,rim_error)>2.e-10:
            raise RuntimeError(f"Omnes normalization/rim/phase check failed for {name}.")
        if isinstance(omega, AnalyticOmnes):
            check_energies = [.35, .775, .99115, 1.25] if index < 3 else [2.02,2.15,2.30,2.39]
            if index == 4:
                center = pwave.resonance["phase_half_pi_t_GeV2"]
                width = pwave.resonance["denominator_half_width_t_GeV2"]
                check_energies += list(np.sqrt(center+width*np.array([-1., 0., 1.])))
            quadrature = [abs(omega(e0**2)-independent_pv(omega,e0**2))/abs(omega(e0**2))
                          for e0 in check_energies]
            if max(quadrature) > 2.e-8:
                raise RuntimeError(f"Independent PV check failed for {name}: {quadrature}")
            data[f"{name}_phase_x"] = omega.x
            data[f"{name}_phase_delta"] = omega.delta
            tail_index = omega.tail/np.pi
        else:
            expected = (1-x/kin.t_threshold)**(-omega.index)
            np.testing.assert_allclose(values, expected, rtol=2.e-12, atol=2.e-12)
            quadrature, tail_index = [0.], omega.index
        relative = abs(values-comparison)/np.maximum(abs(values),1.e-30)
        physical = e <= np.sqrt(kin.s_decay_max if index < 3 else kin.t_decay_max)
        asymptotic_error = abs(omega(-2.e7)/omega(-1.e7)-2.**(-tail_index))
        data[f"{name}_energy"] = e
        data[f"{name}_x"] = x
        data[f"{name}_omega"] = values
        data[f"{name}_arg"] = continuous_arg
        data[f"{name}_grid_relative_change"] = relative
        checks[name] = {
            "Omega_at_zero": [float(omega(0).real),float(omega(0).imag)],
            "normalization_error": norm_error, "upper_rim_phase_error": phase_error,
            "conjugate_rim_relative_error": rim_error,
            "independent_PV_relative_error": float(max(quadrature)),
            "grid_refinement_max_relative_change": float(relative.max()),
            "grid_refinement_physical_max_relative_change": float(relative[physical].max()),
            "grid_refinement_worst_energy_GeV": float(e[np.argmax(relative)]),
            "asymptotic_index": float(tail_index),
            "spacelike_asymptotic_ratio_error": float(asymptotic_error),
        }
        if index == 4:
            fit_mask = x <= settings.dpi_match_energy**2
            checks[name]["phase_interpolation_max_error_rad"] = float(
                np.max(abs(phase[fit_mask]-pwave.phase(x[fit_mask]))))
    return data, checks, provenance


def draw(data, settings, metric, physical):
    fig, axes = plt.subplots(3,2,figsize=(11.5,11.8))
    fig.subplots_adjust(left=.10,right=.97,bottom=.13,top=.81,hspace=.67,wspace=.30)
    descriptions = {"real_imaginary":"Real and imaginary parts", "modulus":"Modulus", "phase":"Continuous phase"}
    fig.suptitle("Six Omnès functions", fontsize=20,y=.982)
    fig.text(.5,.935,descriptions[metric]+" | "+("Physical decay ranges" if physical else "Full KT integration ranges"),
             ha="center",fontsize=12)
    fig.text(.5,.907,r"$\pi\pi$: Global Fit "+settings.pipi_fit+r"; $D\pi$: central S waves and notebook $D^*$ P wave",
             ha="center",fontsize=10)
    handles=[]
    if metric=="real_imaginary":
        handles=[Line2D([0],[0],color=REAL_COLOR,lw=1.7,label=r"$\mathrm{Re}\,\Omega$"),
                 Line2D([0],[0],color=IMAG_COLOR,lw=1.7,ls="--",label=r"$\mathrm{Im}\,\Omega$")]
    if not physical:
        handles.append(Patch(facecolor="#e6ecf2",label="Physical decay range"))
    if handles:
        fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,.889),frameon=False,ncol=len(handles))
    for ax,(name,index,symbol,description) in zip(axes.flat,CHANNELS):
        is_pipi=index<3
        threshold=kin.s_threshold if is_pipi else kin.t_threshold
        decay_end=kin.s_decay_max if is_pipi else kin.t_decay_max
        end=decay_end if physical else (settings.s_cutoff if is_pipi else settings.dpi_cutoff)
        mask=data[f"{name}_x"] <= end+1.e-12
        x=data[f"{name}_x"][mask]; values=data[f"{name}_omega"][mask]
        variable="s" if is_pipi else "t"
        if not physical:
            ax.axvspan(threshold,decay_end,color="#e6ecf2",zorder=0)
            ax.axvline(decay_end,color="#7c8792",lw=.8,ls=":")
        if metric=="real_imaginary":
            ax.plot(x,values.real,color=REAL_COLOR,lw=1.6)
            ax.plot(x,values.imag,color=IMAG_COLOR,lw=1.5,ls=(0,(5,3)))
            ax.set_ylabel(rf"$\Omega({variable}+i0)$")
            ax.axhline(0,color="#89929b",lw=.5,zorder=0)
        elif metric=="modulus":
            ax.plot(x,abs(values),color=REAL_COLOR,lw=1.7)
            ax.set_ylabel(rf"$|\Omega({variable}+i0)|$")
        else:
            ax.plot(x,np.rad2deg(data[f"{name}_arg"][mask]),color=REAL_COLOR,lw=1.7)
            ax.set_ylabel(r"$\arg\Omega\;[\mathrm{deg}]$")
        if index==4:
            if metric=="modulus":
                ax.set_yscale("log")
            elif metric=="real_imaginary":
                ax.set_yscale("symlog",linthresh=1)
            ax.text(.96,.79,r"$D^*$ resonance"+("\nlog scale" if metric=="modulus" else "\nsymlog scale" if metric=="real_imaginary" else ""),
                    transform=ax.transAxes,ha="right",va="top",fontsize=9,
                    bbox={"facecolor":"white","alpha":.85,"edgecolor":"none","pad":2})
        else:
            ax.yaxis.set_major_locator(MaxNLocator(5))
            fmt=ScalarFormatter(useMathText=True);fmt.set_useOffset(False);fmt.set_powerlimits((-3,4))
            ax.yaxis.set_major_formatter(fmt)
        if index==7:
            ax.text(.96,.79,r"$\delta=0$: $\Omega=1$",transform=ax.transAxes,ha="right",fontsize=10)
            ax.set_ylim((-.05,.05) if metric=="phase" else ((.9,1.1) if metric=="modulus" else (-.1,1.1)))
        ax.set_xlim(threshold,end)
        ax.set_title(rf"${symbol}$"+"\n"+description,fontsize=12,pad=10)
        ax.set_xlabel(rf"${variable}\;[\mathrm{{GeV}}^2]$")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(alpha=.22);ax.margins(y=.10)
    fig.text(.5,.064,r"$\Omega(0)=1$; upper-rim values. Constant high-energy tails are integrated to infinity.",ha="center",fontsize=9)
    fig.text(.5,.040,"Five phase-integral functions; the I=3/2 P wave has zero input phase. No parent-mass regulator is used.",ha="center",fontsize=9)
    fig.text(.5,.018,"Threshold endpoints excluded; first plotted energy is 0.1 MeV above threshold. Independent panel scales.",ha="center",fontsize=8)
    return fig


def draw_resonance(data, provenance):
    """A linear-scale close-up exposes the finite-width D* phase rotation."""
    model = provenance["dpi_P_half_model"]
    center = model["phase_half_pi_t_GeV2"]
    width = model["denominator_half_width_t_GeV2"]
    low, high = center-15*width, center+15*width
    x = data["dpi_P_half_x"]
    mask = (x >= low) & (x <= high)
    x, values = x[mask], data["dpi_P_half_omega"][mask]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    fig.subplots_adjust(left=.08, right=.98, bottom=.18, top=.87, wspace=.38)
    for j, ax in enumerate(axes):
        quantity = "phase" if j == 2 else "Omnès"
        ax.set_title(rf"$D\pi$ {quantity} $I=1/2$ Pwave", fontsize=12)
    axes[0].plot(x, values.real, color=REAL_COLOR, label=r"$\mathrm{Re}\,\Omega$")
    axes[0].plot(x, values.imag, color=IMAG_COLOR, ls="--", label=r"$\mathrm{Im}\,\Omega$")
    axes[0].set_ylabel(r"$\Omega(t+i0)$")
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].plot(x, abs(values), color=REAL_COLOR)
    axes[1].set_ylabel(r"$|\Omega(t+i0)|$")
    axes[2].plot(x, np.rad2deg(data["dpi_P_half_arg"][mask]), color=REAL_COLOR)
    axes[2].set_ylabel(r"$\arg\Omega\;[\mathrm{deg}]$")
    axes[2].set_yticks([0,45,90,135,180]); axes[2].set_ylim(0,180)
    for ax in axes:
        ax.set_xlim(low,high)
        ax.set_xlabel(r"$t\;[\mathrm{GeV}^2]$")
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.ticklabel_format(axis="x",style="plain",useOffset=False)
        ax.grid(alpha=.22)
    return fig


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUTPUT_DIR/"omnes")
    parser.add_argument("--pdf",type=Path,default=OUTPUT_DIR/"pdf/omnes_functions.pdf")
    parser.add_argument("--phase-points",type=int,default=11200)
    parser.add_argument("--samples",type=int,default=1200)
    parser.add_argument("--fit",choices=("I","II","III"),default="I")
    parser.add_argument("--dpi",type=int,default=160)
    args=parser.parse_args(argv)
    if args.phase_points<64 or args.samples<100:
        parser.error("Use at least 64 phase points and 100 plot samples.")
    settings=Settings(phase_points=args.phase_points,pipi_fit=args.fit)
    data,checks,provenance=calculate(settings,args.samples)
    args.output.mkdir(parents=True,exist_ok=True);args.pdf.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output/"omnes_functions.npz",**data)
    setup_style()
    pages=[]
    with PdfPages(args.pdf,metadata={"Title":"Six Omnes functions for D1 to D pi pi",
                                    "Subject":"Current scalar phase inputs; normalized upper-rim Omnes functions"}) as pdf:
        for physical in (False,True):
            for metric in ("real_imaginary","modulus","phase"):
                fig=draw(data,settings,metric,physical)
                name=f"{metric}_{'physical' if physical else 'kt_range'}"
                pdf.savefig(fig);fig.savefig(args.output/f"{name}.png",dpi=args.dpi)
                pages.append(name);plt.close(fig)
        fig = draw_resonance(data, provenance)
        pdf.savefig(fig); fig.savefig(args.output/"dpi_pwave_resonance.png", dpi=args.dpi)
        pages.append("dpi_pwave_resonance"); plt.close(fig)
    sources={name:hashlib.sha256((PROJECT_ROOT/name).read_bytes()).hexdigest() for name in
             ("dpipi/dispersion.py","dpipi/phases/omnes_inputs.py",
              "dpipi/phases/pipi.py","dpipi/phases/dpi.py","dpipi/phases/dpi_pwave.py",
              "notebooks/DPi_Pwave.ipynb","dpipi/kinematics.py")}
    metadata={"settings":asdict(settings),"provenance":provenance,"validation":checks,
              "channel_order":[x[0] for x in CHANNELS],"pages":pages,"pdf":str(args.pdf.resolve()),
              "normalization":"Omega(0)=1","boundary":"upper rim x+i0",
              "plot_abscissa":{"pipi":"s [GeV^2]","dpi":"t [GeV^2]; identical function in u"},
              "phase_refinement":[args.phase_points//2,args.phase_points],
              "parent_mass_regulator_used":False,"source_sha256":sources,
              "notes":["Phase models and tails match the current KT factory; only phase-table resolution is refined.",
                       "These calculations do not update the existing KT basis archives.",
                       "Single-channel phase model with specified high-energy continuation; no coupled-channel Omnes matrix."]}
    (args.output/"metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps(checks,indent=2),flush=True)
    print(f"Saved {args.pdf.resolve()}",flush=True)


if __name__=="__main__":
    main()
