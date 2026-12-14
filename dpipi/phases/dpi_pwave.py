"""D* resonance phase from the supplied DPi_Pwave.ipynb (GeV units).

The dressed propagator supplies a resonance-dominance elastic I=1/2 phase,
not a complete scattering model. The positive barrier factor leaves the
phase unchanged; the sign fixes its 0-to-pi branch. No I=3/2 model is supplied.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class DStarPWave:
    """Notebook parameters by default; the KT factory supplies common masses."""

    m_d: float = (1869.66 + 1864.84)/2000.
    m_pi: float = (134.98 + 2*139.57)/3000.
    m_star: float = (2006.86 + 2010.27)/2000.
    q0: float = .5
    coupling: float = 4.877
    loop_epsilon: float = 1.e-9  # notebook's loop boundary prescription, GeV^2

    def __post_init__(self):
        if any(not np.isfinite(v) or v <= 0 for v in
               (self.m_d, self.m_pi, self.m_star, self.q0, self.coupling, self.loop_epsilon)):
            raise ValueError("D* model parameters must be finite and positive.")
        if self.m_star <= self.m_d+self.m_pi:
            raise ValueError("This implementation requires an above-threshold D* model.")

    @property
    def threshold(self):
        return (self.m_d+self.m_pi)**2

    @property
    def pseudothreshold(self):
        return (self.m_d-self.m_pi)**2

    def _loop_I(self, z):
        z = np.asarray(z, complex)
        sp, sm = self.threshold, self.pseudothreshold
        return 2/z/(sp-z)*(np.sqrt((sm-z)*(z-sp))*np.arccos(np.sqrt((z-sp)/(sm-sp)))
                          -1j*np.sqrt(sp*sm)*(1-z/sp)*np.arccos(np.sqrt(complex(sp/(sp-sm)))))

    @cached_property
    def _loop_poles(self):
        sp, sm = self.threshold, self.pseudothreshold
        total = sp+sm-4*self.q0**2
        root = np.sqrt(complex(total**2-4*sp*sm))
        s1, s2 = (total+root)/2, (total-root)/2
        return s1, s2, self._loop_I(s1), self._loop_I(s2)

    def _sigma1(self, t):
        t = np.asarray(t, float)
        sp, sm = self.threshold, self.pseudothreshold
        s1, s2, i1, i2 = self._loop_poles
        q2 = (t-sp)*(t-sm)/(4*t)
        n12 = q2/(self.q0**2+q2)
        return (t-sp)/(16*np.pi**2)*(
            self._loop_I(t+1j*self.loop_epsilon)*n12
            + i1*(s1-sp)*(s1-sm)/(s1-t)/(s1-s2)
            + i2*(s2-sp)*(s2-sm)/(s2-t)/(s2-s1))

    @cached_property
    def _counterterm(self):
        return self._sigma1(self.m_star**2).real

    def self_energy(self, t):
        # Preserve the notebook's 3*Sigma1(t)-Re Sigma1(m_star^2) exactly.
        # Consequently m_star is not exactly the phase's pi/2 crossing mass.
        return self.coupling**2*(3*self._sigma1(t)-self._counterterm)/(2*self.m_star**2)

    def denominator(self, t):
        return np.asarray(t, float)-self.m_star**2+self.m_star*self.self_energy(t)

    def amplitude(self, t):
        """The notebook's dstaramp(t), for real t at/above D-pi threshold."""
        t = np.asarray(t, float)
        if np.any(~np.isfinite(t)) or np.any(t < self.threshold):
            raise ValueError("The D* amplitude requires real t at/above threshold.")
        q2 = (t-self.threshold)*(t-self.pseudothreshold)/(4*t)
        return 1/self.denominator(t)/np.sqrt(1+q2/self.q0**2)

    def phase(self, t):
        """arg[-dstaramp(t)], zero below threshold and continuous from 0 to pi.

        atan2 makes the branch independent of sample order.
        """
        t = np.asarray(t, float)
        if np.any(~np.isfinite(t)):
            raise ValueError("Phase arguments must be finite.")
        phase = np.zeros_like(t)
        above = t > self.threshold
        den = self.denominator(t[above])
        if np.any(den.imag < -1.e-12):
            raise ValueError("D* self-energy has an unexpected upper-rim sign.")
        phase[above] = np.arctan2(np.maximum(den.imag, 0), -den.real)
        return float(phase) if phase.ndim == 0 else phase

    @cached_property
    def resonance(self):
        """Real pi/2 crossing and local denominator half-width in t (GeV^2)."""
        t = brentq(lambda x: self.denominator(x).real, self.threshold,
                   (self.m_star+.02)**2, xtol=1.e-14)
        step = 1.e-7
        slope = (self.denominator(t+step).real-self.denominator(t-step).real)/(2*step)
        half_width = self.denominator(t).imag/abs(slope)
        if half_width <= 0:
            raise ValueError("D* resonance must have positive width.")
        return {"phase_half_pi_t_GeV2": float(t),
                "phase_half_pi_energy_GeV": float(np.sqrt(t)),
                "denominator_half_width_t_GeV2": float(half_width),
                "local_width_energy_GeV": float(half_width/np.sqrt(t))}

    def resonance_grid(self, low, high, count):
        """Resolve the very narrow phase rotation with a sinh-spaced t grid."""
        center = self.resonance["phase_half_pi_t_GeV2"]
        width = self.resonance["denominator_half_width_t_GeV2"]
        if not low < center < high:
            raise ValueError("The phase grid must contain the D* resonance.")
        n = max(65, int(count))
        left = np.linspace(np.arcsinh((low-center)/width), 0, n)
        right = np.linspace(0, np.arcsinh((high-center)/width), n)
        return np.unique(np.clip(center+width*np.sinh(np.r_[left, right]), low, high))
