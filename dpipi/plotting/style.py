"""Labels, coefficient normalization, and Matplotlib style shared by plots."""

import matplotlib.pyplot as plt
from dpipi.channels import PARAMETERS


LABELS = (
    r"\mathcal{M}_0", r"\mathcal{M}_1", r"\widetilde{\mathcal{M}}_1",
    r"\mathcal{D}_0^{1/2}", r"\mathcal{D}_1^{1/2}", r"\widetilde{\mathcal{D}}_1^{1/2}",
    r"\mathcal{D}_0^{3/2}", r"\mathcal{D}_1^{3/2}", r"\widetilde{\mathcal{D}}_1^{3/2}",
)
REAL_COLOR, IMAG_COLOR = "#185b96", "#c45b16"


def coefficient_label(alpha):
    wave, power = PARAMETERS[alpha]
    return rf"c_{{{power}}}^{{{LABELS[wave]}}}=1"


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "mathtext.fontset": "dejavusans", "axes.titlesize": 13,
        "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .7, "grid.linewidth": .4, "grid.alpha": .25,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
    })
