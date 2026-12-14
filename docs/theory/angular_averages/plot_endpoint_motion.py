"""Complex-plane endpoint trajectories on the parent-mass +i0 sheet."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


M, m, pion = 2.420, 1.867, 0.13957039
Sigma = M**2 + m**2 + 2*pion**2
Delta = (M**2-pion**2)*(m**2-pion**2)
s_pipi, s_dpi = 4*pion**2, (m+pion)**2


def cases():
    """The three distinct crossed sources; t and u share their geometry."""
    return [
        dict(title=r"$s\leftarrow D\pi$", variable="s", recoil=m,
             daughters=(pion, pion), threshold=s_dpi, threshold_label=r"s_{D\pi}",
             qc=pion*(M**2-m**2)/(m+pion), qd=Sigma-2*s_dpi,
             center=lambda q: Sigma-q),
        dict(title=r"$t,u\leftarrow\pi\pi$", variable="t,u", recoil=pion,
             daughters=(m, pion), threshold=s_pipi, threshold_label=r"s_{\pi\pi}",
             qc=(M**2+m**2-2*pion**2)/2,
             qd=(Sigma-2*s_pipi+np.sqrt((Sigma-2*s_pipi)**2-4*Delta))/2,
             center=lambda q: Sigma-q-Delta/q),
        dict(title=r"$t,u\leftarrow D\pi$", variable="t,u", recoil=pion,
             daughters=(m, pion), threshold=s_dpi, threshold_label=r"s_{D\pi}",
             qc=(m*(M**2-pion**2)-pion*(m**2-pion**2))/(m+pion),
             qd=(Sigma-2*s_dpi+np.sqrt((Sigma-2*s_dpi)**2+4*Delta))/2,
             center=lambda q: Sigma-q+Delta/q),
    ]


def endpoints(q, case):
    """Separate Kallen roots give K=+|K|, +i|K|, -|K| across a_q,b_q."""
    q = np.asarray(q, dtype=float)
    a, b = (M-case["recoil"])**2, (M+case["recoil"])**2
    parent = np.sqrt((a-q).astype(complex))*np.sqrt((b-q).astype(complex))
    m1, m2 = case["daughters"]
    final = np.sqrt(np.maximum((q-(m1+m2)**2)*(q-(m1-m2)**2), 0))
    K = parent*final/q
    C = case["center"](q)
    return (C+K)/2, (C-K)/2


def arrow(ax, points, fraction, color):
    i = int(fraction*(len(points)-1))
    j = min(i+12, len(points)-1)
    ax.annotate("", xy=points[j], xytext=points[i],
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1,
                                mutation_scale=10, shrinkA=0, shrinkB=0), zorder=7)


def draw(ax, points, dotted=False, arrows=()):
    points = np.asarray(points)
    ax.plot(points[:, 0], points[:, 1], color=".16", lw=1.3,
            ls=(0, (1.2, 1.6)) if dotted else "-", zorder=5)
    for fraction in arrows:
        arrow(ax, points, fraction, ".16")


def line(ax, start, end, dotted=False, arrows=(.5,)):
    draw(ax, np.linspace(start, end, 200), dotted, arrows)


def main(separate=False):
    plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 10,
                         "mathtext.fontset": "stix", "pdf.fonttype": 42,
                         "savefig.facecolor": "white"})
    fig, axes = plt.subplots(3, 1, figsize=(6.3, 7.2))
    fig.subplots_adjust(left=.055, right=.975, top=.91, bottom=.10, hspace=.35)
    fig.legend(handles=[Line2D([], [], color=".16", lw=1.3, label=r"$x_+(q)$"),
                        Line2D([], [], color=".16", lw=1.3, ls=(0, (1.2, 1.6)), label=r"$x_-(q)$"),
                        Line2D([], [], color=".68", lw=2.8, label="Crossed-channel cut")],
               loc="upper center", ncol=3, bbox_to_anchor=(.5, .99), frameon=False,
               handlelength=2.2, columnspacing=1.8, fontsize=11)
    for row, (ax, case) in enumerate(zip(axes, cases())):
        # Schematic real positions preserve the ordering of all critical points.
        xb, threshold, xa, start, maximum = -3., 0., .70, 1.75, 2.70
        zero = -4.05 if row == 2 else -1.45
        height, rim, upper = (1.03 if row < 2 else .87), .085, .18
        ax.set(xlim=(-4.65, 3.65), ylim=(-1.45, 1.45))
        ax.set_axis_off()
        ax.text(0, 1.02, case["title"], transform=ax.transAxes, fontsize=12)
        ax.annotate("", xy=(3.55, 0), xytext=(-4.55, 0),
                    arrowprops=dict(arrowstyle="->", color=".28", lw=.6), zorder=1)
        ax.annotate("", xy=(zero, 1.36), xytext=(zero, -1.30),
                    arrowprops=dict(arrowstyle="->", color=".40", lw=.6), zorder=1)
        ax.text(3.56, -.23, r"Re $x$", ha="right", fontsize=10)
        ax.text(zero+.06, 1.24, r"Im $x$", fontsize=10)
        ax.plot([threshold, 3.38], [0, 0], color=".70", lw=2.8, zorder=3,
                solid_capstyle="butt")

        # Straight rim tracks, separated only enough to distinguish their direction.
        line(ax, (start, rim), (maximum, rim), arrows=(.68,))
        theta = np.linspace(-np.pi/2, np.pi/2, 100)
        draw(ax, np.column_stack((maximum+.045*np.cos(theta),
                                  (rim+upper)/2+(upper-rim)/2*np.sin(theta))))
        line(ax, (maximum, upper), (xa, upper), arrows=(.60,))
        line(ax, (start, rim), (threshold, rim), True, arrows=(.75,))
        theta = np.linspace(np.pi/2, 3*np.pi/2, 100)
        draw(ax, np.column_stack((threshold+.045*np.cos(theta), rim*np.sin(theta))), True)
        line(ax, (threshold, -rim), (xa, -rim), True, arrows=(.35,))

        theta = np.linspace(0, np.pi, 800)
        center, radius = (xa+xb)/2, (xa-xb)/2
        for sign, offset in ((1, upper), (-1, rim)):
            xy = np.column_stack((center+radius*np.cos(theta),
                                  sign*(height*np.sin(theta)+offset*(1+np.cos(theta))/2)))
            draw(ax, xy, sign < 0, arrows=(.57,))
        theta_d = np.arccos((threshold-center)/radius)
        yp = height*np.sin(theta_d)+upper*(1+np.cos(theta_d))/2
        ym = -height*np.sin(theta_d)-rim*(1+np.cos(theta_d))/2
        ax.plot([threshold, threshold], [ym, yp], color=".65", lw=.6, ls=":", zorder=2)
        ax.plot([threshold, threshold], [ym, yp], "o", mfc="white", mec=".2", ms=3.3, mew=.7, zorder=8)
        ax.text(.13, yp+.04, r"$q=q_d$", fontsize=9.8)
        ax.text(.13, ym-.18, r"$q=q_d$", fontsize=9.8)

        # Below the cut, the real tails need at most a small visual offset.
        line(ax, (xb, 0), (-4.53, 0), arrows=(.64,))
        ax.text(-4.5, .19, r"$x_+\to-\infty$", fontsize=9.6)
        if row < 2:
            line(ax, (xb, 0), (zero-.04, 0), True, arrows=(.55,))
            ax.text(-2.40, -.28, r"$x_-\to0^-$", fontsize=9.6)
        else:
            turn = xb+.24
            line(ax, (xb, 0), (turn, -rim), True, arrows=())
            theta = np.linspace(-np.pi/2, np.pi/2, 100)
            draw(ax, np.column_stack((turn+.035*np.cos(theta), rim*np.sin(theta))), True)
            line(ax, (turn, rim), (zero+.045, rim), True, arrows=(.53,))
            ax.text(zero-.08, -.28, r"$x_-\to0^+$", ha="right", fontsize=9.6)

        for x, y in ((start, rim), (xa, upper), (xa, -rim), (xb, 0)):
            ax.plot(x, y, "o", color=".16", ms=3.0, zorder=9)
        ax.plot(threshold, 0, "o", color=".5", ms=3.0, zorder=9)
        ax.text(start+.02, -.28, r"$q=q_{\rm th}$", fontsize=10)
        ax.text(xa+.06, -.43, r"$q=a_q$", fontsize=10)
        ax.annotate(r"$q=b_q$", xy=(xb, 0), xytext=(xb-.13, -.61),
                    ha="right", fontsize=10,
                    arrowprops=dict(arrowstyle="-", color=".45", lw=.5), zorder=8)
        ax.annotate(r"$q=q_c$", xy=(threshold, 0), xytext=(-.60, .28),
                    ha="right", fontsize=10,
                    arrowprops=dict(arrowstyle="-", color=".45", lw=.5), zorder=8)
        ax.text(-.06, -.27, rf"${case['threshold_label']}$", ha="right", fontsize=10)
        a, b = (M-case["recoil"])**2, (M+case["recoil"])**2
        assert case["threshold"] < endpoints(a, case)[0].real < endpoints(sum(case["daughters"])**2, case)[0].real
        assert (endpoints(b, case)[0].real > 0) == (row == 2)
        np.testing.assert_allclose(endpoints(case["qc"], case)[1].real, case["threshold"], atol=2e-12)
        np.testing.assert_allclose(endpoints(case["qd"], case)[0].real, case["threshold"], atol=2e-12)
    if separate:
        output = Path(__file__).resolve().parents[3]/"plots"
        output.mkdir(exist_ok=True)
        panel_height = axes[0].get_position().height*fig.get_figheight()
        fig.set_size_inches(6.3, 3.1)
        names = ("endpoint_s_from_dpi", "endpoint_tu_from_pipi", "endpoint_tu_from_dpi")
        for selected, name in zip(axes, names):
            for ax in axes:
                ax.set_visible(ax is selected)
            selected.set_position([.055, .24, .92, panel_height/3.1])
            for extension in ("pdf", "png"):
                fig.savefig(output/f"{name}.{extension}", dpi=320, bbox_inches="tight", pad_inches=.08)
    else:
        output = Path(__file__).resolve().parent
        for extension in ("pdf", "png"):
            fig.savefig(output/f"hat_endpoint_reference.{extension}", dpi=320, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    main(separate="--separate" in sys.argv)
