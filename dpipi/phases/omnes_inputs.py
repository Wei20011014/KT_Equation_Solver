"""Build phase tables, asymptotic tails, and Omnes inputs from solver settings."""

import numpy as np
from dpipi import kinematics as kin
from dpipi.dispersion import AnalyticOmnes, ConstantOmnes
from dpipi.phases import dpi, pipi
from dpipi.phases.dpi_pwave import DStarPWave


def _phase_table(threshold, match_energy, tail_energy, phase, tail, count):
    energy = np.linspace(np.sqrt(threshold), match_energy, count)
    delta = np.asarray(phase(energy**2), float)
    delta[0] = 0.0
    extra = np.linspace(match_energy, tail_energy, max(40, count//3)+1)[1:]
    r = (extra-match_energy)/(tail_energy-match_energy)
    blend = r*r*(3-2*r)
    return np.r_[energy, extra]**2, np.r_[delta, delta[-1]+blend*(tail-delta[-1])]


def _dstar_phase_table(model, match_energy, tail_energy, count):
    """Notebook phase with explicit narrow-resonance sampling and a pi tail."""
    x, delta = _phase_table(model.threshold, match_energy, tail_energy,
                            model.phase, np.pi, count)
    local = model.resonance_grid(model.threshold, match_energy**2, count)
    x = np.unique(np.r_[x, local])
    fitted = x <= match_energy**2
    delta = np.empty_like(x)
    delta[fitted] = model.phase(x[fitted])
    r = (np.sqrt(x[~fitted])-match_energy)/(tail_energy-match_energy)
    at_match = model.phase(match_energy**2)
    delta[~fitted] = at_match+r*r*(3-2*r)*(np.pi-at_match)
    return x, delta, np.pi


def build_omnes(settings):
    """Central S waves and notebook D* P wave, using common KT masses.

    Dpi S phases use elastic diagonal S elements below D eta, with modeled
    pi/zero tails. The I=1/2 P phase is arg[-dstaramp]; I=3/2 stays zero.
    """
    model = dpi.central_fit_potential()
    model.mD, model.mpi = 1000*kin.m_D, 1000*kin.m_pi
    model.mDav = (model.mD+model.mDs)/2
    inelastic = (model.mD+model.meta)/1000
    if settings.dpi_match_energy >= inelastic:
        raise ValueError("Dpi phase match must remain below the D eta threshold.")
    energy = np.linspace(np.sqrt(kin.t_threshold)+1.e-10,
                         settings.dpi_match_energy, settings.phase_points)
    delta = []
    max_unitarity_error = 0.
    for iso in (0, 1):
        scattering = []
        for e in energy:
            s = complex((1000*e)**2)
            t = model.TMat_0_12(s)[0, 0] if iso == 0 else model.T_0_32(s)
            rho = np.sqrt(dpi.lam(s, model.mD**2, model.mpi**2))/(16*np.pi*s)
            scattering.append(1-2j*rho*t)
        scattering = np.asarray(scattering)
        max_unitarity_error = max(max_unitarity_error, float(np.max(abs(abs(scattering)-1))))
        values = np.unwrap(np.angle(scattering))/2
        values[0] = 0.
        delta.append(values)
    pp = pipi.kt_phase_shifts(fit=settings.pipi_fit)
    tables = []
    for phase in (pp["S0"], pp["P0"]):
        tables.append((*_phase_table(kin.s_threshold, settings.pipi_match_energy,
                       settings.pipi_tail_energy, phase, np.pi, settings.phase_points), np.pi))
    for values, tail in zip(delta, (np.pi, 0.)):
        phase = lambda x, vals=values: np.interp(np.sqrt(x), energy, vals)
        tables.append((*_phase_table(kin.t_threshold, settings.dpi_match_energy,
                       settings.dpi_tail_energy, phase, tail, settings.phase_points), tail))
    dstar = DStarPWave(m_d=kin.m_D, m_pi=kin.m_pi)
    tables.append(_dstar_phase_table(dstar, settings.dpi_match_energy,
                                     settings.dpi_tail_energy, settings.phase_points))
    om = [AnalyticOmnes(*table) for table in tables]
    result = (om[0], om[1], om[1], om[2], om[4], om[4], om[3],
              ConstantOmnes(kin.t_threshold, 0), ConstantOmnes(kin.t_threshold, 0))
    provenance = {"dpi_source": "dpi_phase_shift.CENTRAL_FIT_PARAMETERS",
                  "dpi_parameters": dpi.CENTRAL_FIT_PARAMETERS,
                  "dpi_model_masses_MeV": {"D": model.mD, "pi": model.mpi,
                                          "Ds": model.mDs, "K": model.mK, "eta": model.meta},
                  "dpi_first_inelastic_energy_GeV": inelastic,
                  "elastic_S_modulus_max_error": max_unitarity_error,
                  "dpi_P_half": "DPi_Pwave.ipynb D* resonance; delta=arg(-dstaramp), zero at threshold",
                  "dpi_P_half_model": {
                      "source": "notebooks/DPi_Pwave.ipynb, cells 0-1",
                      "mass_convention": "common KT D and pion masses; notebook D* mass and coupling",
                      "mD_GeV": dstar.m_d, "mpi_GeV": dstar.m_pi,
                      "mDstar_GeV": dstar.m_star, "q0_GeV": dstar.q0,
                      "gDstarDPi": dstar.coupling, "loop_epsilon_GeV2": dstar.loop_epsilon,
                      "self_energy_subtraction": "3*Sigma1(t)-Re Sigma1(mDstar^2), as in notebook",
                      "phase_match_energy_GeV": settings.dpi_match_energy,
                      "phase_tail_energy_GeV": settings.dpi_tail_energy,
                      **dstar.resonance},
                  "dpi_P_threehalf": "zero phase; Omega=1",
                  "high_energy_model": "smoothstep in energy to constant asymptotic phase"}
    return result, provenance
