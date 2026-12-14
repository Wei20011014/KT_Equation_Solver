"""Decay kinematics: masses in GeV, invariants in GeV**2.

Real maps use positive physical roots. Continued maps use the parent-mass
+i0 sheet; they map an angular contour but do not choose that contour.
"""

import numpy as np

# Masses and channel thresholds
m_D1 = 2.420000       # GeV
m_D = 1.867000        # GeV
m_pi = 0.13957039     # GeV
Sigma = (m_D1**2 + m_D**2 + 2.0*m_pi**2)
subtraction_center = Sigma / 3.0


Q_value = (m_D1 - m_D - 2.0*m_pi)
# Mass combinations appearing in z_t and z_u.
Delta_1 = m_D1**2 - m_pi**2
Delta_D = m_D**2 - m_pi**2
Delta_Dpi = Delta_1 * Delta_D

s_threshold = (2.0*m_pi)**2
s_decay_min = s_threshold
s_decay_max = (m_D1 - m_D)**2
# t = (p_D + p_pi1)^2
t_threshold = (m_D + m_pi)**2
t_decay_min = t_threshold
t_decay_max = (m_D1 - m_pi)**2
# u = (p_D + p_pi2)^2
u_threshold = t_threshold
u_decay_min = t_decay_min
u_decay_max = t_decay_max

# Parent-recoil branch points and source-dependent contour windows from
# Sec. "Contour Deformation of the Three-Channel Hat Functions" of Dpipi.tex.
s_parent_lower = s_decay_max
s_parent_upper = (m_D1 + m_D)**2
dpi_parent_lower = t_decay_max
dpi_parent_upper = (m_D1 + m_pi)**2

s_contour_start_dpi = (
    m_pi * (m_D1**2 - m_D**2) / (m_D + m_pi)
)
s_contour_end_dpi = Sigma - 2.0 * t_threshold

dpi_contour_start_pipi = 0.5 * (
    m_D1**2 + m_D**2 - 2.0 * m_pi**2
)
dpi_contour_start_dpi = (
    m_D * (m_D1**2 - m_pi**2)
    - m_pi * (m_D**2 - m_pi**2)
) / (m_D + m_pi)
dpi_contour_end_pipi = 0.5 * (
    Sigma - 8.0 * m_pi**2
    + np.sqrt((Sigma - 8.0 * m_pi**2)**2 - 4.0 * Delta_Dpi)
)
dpi_contour_end_dpi = 0.5 * (
    Sigma - 2.0 * t_threshold
    + np.sqrt((Sigma - 2.0 * t_threshold)**2 + 4.0 * Delta_Dpi)
)


def kallen(x, y, z):
    """Kallen polynomial, with NumPy broadcasting."""
    x, y, z = np.asarray(x), np.asarray(y), np.asarray(z)
    return x**2 + y**2 + z**2 - 2.0*x*y - 2.0*x*z - 2.0*y*z


def physical_sqrt(x, tolerance=1e-12):
    """Positive real root; clip roundoff only. Not for continuation."""
    x = np.asarray(x, dtype=float)
    if np.any(x < -tolerance):
        raise ValueError("The square-root argument is negative. "
                         "The input may lie outside the real physical region.")
    return np.sqrt(np.clip(x, 0.0, None))


def kallen_sqrt_continued(s, M, m):
    """Parent-recoil root for M >= m > 0.

    For real s the M**2+i0 prescription selects +|root| below (M-m)**2,
    +i|root| between (M-m)**2 and (M+m)**2, and -|root| above (M+m)**2.
    Complex arguments use the principal root, valid only in the crossed
    contour domains used here; this is not a general sheet-tracking routine.
    Do not use this for a final-state threshold root.
    """
    s_array = np.asarray(s, dtype=complex)

    M = float(M)
    m = float(m)
    if M < m or m <= 0.0:
        raise ValueError("Require M >= m > 0.")

    if np.any(~np.isfinite(s_array.real)) or np.any(~np.isfinite(s_array.imag)):
        raise ValueError("s must contain only finite values.")

    lower = (M - m) ** 2
    upper = (M + m) ** 2
    result = np.sqrt(kallen(s_array, M**2, m**2).astype(complex))

    # Apply the real-axis sheet entry by entry, including mixed arrays.
    real_mask = np.imag(s_array) == 0.0
    real_values = np.real(s_array)
    magnitude = np.sqrt(np.abs(kallen(real_values, M**2, m**2)))
    real_branch = np.where(real_values <= lower, magnitude, 0.0).astype(complex)
    real_branch = np.where(real_values >= upper, -magnitude, real_branch)
    pseudo_threshold = (real_values > lower) & (real_values < upper)
    real_branch = np.where(pseudo_threshold, 1j * magnitude, real_branch)
    result = np.where(real_mask, real_branch, result)

    if s_array.ndim == 0:
        return complex(result)
    return result


def sigma_pi_continued(s):
    """Continue sigma_pi for complex s; retain its physical real-axis branch."""
    s_array = np.asarray(s)
    if np.iscomplexobj(s_array) and np.any(np.imag(s_array) != 0.0):
        if np.any(~np.isfinite(s_array.real)) or np.any(~np.isfinite(s_array.imag)):
            raise ValueError("s must contain only finite values.")
        return np.sqrt((1.0 - 4.0 * m_pi**2 / s_array).astype(complex))
    return sigma_pi(s)


def q_pi_s_continued(s):
    """Continue q_pi_s for complex s; retain its physical real-axis branch."""
    s_array = np.asarray(s)
    if np.iscomplexobj(s_array) and np.any(np.imag(s_array) != 0.0):
        if np.any(~np.isfinite(s_array.real)) or np.any(~np.isfinite(s_array.imag)):
            raise ValueError("s must contain only finite values.")
        return (
            np.sqrt(kallen(s_array, m_pi**2, m_pi**2).astype(complex))
            / (2.0 * np.sqrt(s_array.astype(complex)))
        )
    return q_pi_s(s)


def K_s_continued(s):
    """K_s on the real dispersion axis: parent root on the +, +i, - sheet."""
    s_array = np.asarray(s, dtype=float)
    if np.any(s_array < s_threshold):
        raise ValueError("K_s_continued requires s >= the pi-pi threshold.")
    result = (
        kallen_sqrt_continued(s_array, m_D1, m_D)
        * physical_sqrt(kallen(s_array, m_pi**2, m_pi**2))
        / s_array
    )
    if s_array.ndim == 0:
        return complex(result)
    return result


def K_dpi_continued(q):
    """K_D on the real dispersion axis: parent root on the +, +i, - sheet."""
    q_array = np.asarray(q, dtype=float)
    if np.any(q_array < t_threshold):
        raise ValueError("K_dpi_continued requires q >= the D-pi threshold.")
    result = (
        kallen_sqrt_continued(q_array, m_D1, m_pi)
        * physical_sqrt(kallen(q_array, m_D**2, m_pi**2))
        / q_array
    )
    if q_array.ndim == 0:
        return complex(result)
    return result


def _positive_s(s):
    s = np.asarray(s, dtype=float)
    if np.any(s <= 0.0):
        raise ValueError("s must be positive.")
    return s


def sigma_pi(s):
    """Two-pion phase-space factor sqrt(1 - 4*m_pi**2/s)."""
    return physical_sqrt(1.0 - 4.0*m_pi**2/_positive_s(s))


def lambda_D1_D_s(s):
    return kallen(s, m_D1**2, m_D**2)


def E_pi_s(s):
    """Pion energy in the pi-pi center-of-mass frame."""
    return np.sqrt(_positive_s(s)) / 2.0


def q_pi_s(s):
    """Pion momentum in the pi-pi center-of-mass frame."""
    s = _positive_s(s)
    return physical_sqrt(kallen(s, m_pi**2, m_pi**2)) / (2.0*np.sqrt(s))


def E_D_s(s):
    """Crossed D energy in the pi-pi center-of-mass frame."""
    s = _positive_s(s)
    return (s + m_D**2 - m_D1**2) / (2.0*np.sqrt(s))


def p_D_s(s):
    """D momentum, also X(s), in the pi-pi center-of-mass frame."""
    s = _positive_s(s)
    return physical_sqrt(kallen(s, m_D1**2, m_D**2)) / (2.0*np.sqrt(s))


def _map_inputs(x, z, name, continued):
    x = np.asarray(x, dtype=float)
    z = np.asarray(z) if continued else np.asarray(z, dtype=float)
    if continued and (np.any(~np.isfinite(z.real)) or np.any(~np.isfinite(z.imag))):
        raise ValueError(f"z_{name} must contain only finite values.")
    if np.any(x <= 0.0):
        raise ValueError(f"{name} must be positive.")
    return x, z


def _s_map(s, z, sign, continued=False):
    s, z = _map_inputs(s, z, "s", continued)
    parent_root = (kallen_sqrt_continued(s, m_D1, m_D) if continued
                   else physical_sqrt(kallen(s, m_D1**2, m_D**2)))
    factor = parent_root * physical_sqrt(kallen(s, m_pi**2, m_pi**2)) / s
    return (Sigma - s + sign*factor*z) / 2.0


def _dpi_map(x, z, sign, name, continued=False):
    x, z = _map_inputs(x, z, name, continued)
    parent_root = (kallen_sqrt_continued(x, m_D1, m_pi) if continued
                   else physical_sqrt(kallen(x, m_D1**2, m_pi**2)))
    factor = parent_root * physical_sqrt(kallen(x, m_D**2, m_pi**2)) / x
    return (Sigma - x + sign*factor*z - sign*Delta_Dpi/x) / 2.0


# z_s = (u-t)/K_s; z_t = (s-u+Delta_Dpi/t)/K_D, and t <-> u.
def t_of_s_z(s, z_s):
    return _s_map(s, z_s, -1)


def u_of_s_z(s, z_s):
    return _s_map(s, z_s, +1)


def t_of_s_z_continued(s, z_s):
    return _s_map(s, z_s, -1, continued=True)


def u_of_s_z_continued(s, z_s):
    return _s_map(s, z_s, +1, continued=True)


def s_of_t_z(t, z_t):
    return _dpi_map(t, z_t, +1, "t")


def u_of_t_z(t, z_t):
    return _dpi_map(t, z_t, -1, "t")


def s_of_t_z_continued(t, z_t):
    return _dpi_map(t, z_t, +1, "t", continued=True)


def u_of_t_z_continued(t, z_t):
    return _dpi_map(t, z_t, -1, "t", continued=True)


def s_of_u_z(u, z_u):
    return _dpi_map(u, z_u, +1, "u")


def t_of_u_z(u, z_u):
    return _dpi_map(u, z_u, -1, "u")


def s_of_u_z_continued(u, z_u):
    return _dpi_map(u, z_u, +1, "u", continued=True)


def t_of_u_z_continued(u, z_u):
    return _dpi_map(u, z_u, -1, "u", continued=True)


def t_limits(s):
    """Physical lower/upper t limits at fixed s."""
    return t_of_s_z(s, 1.0), t_of_s_z(s, -1.0)


def u_limits(s):
    return u_of_s_z(s, -1.0), u_of_s_z(s, 1.0)


def s_limits_at_t(t):
    return s_of_t_z(t, -1.0), s_of_t_z(t, 1.0)


def u_limits_at_t(t):
    return u_of_t_z(t, 1.0), u_of_t_z(t, -1.0)


def s_limits_at_u(u):
    return s_of_u_z(u, -1.0), s_of_u_z(u, 1.0)


def t_limits_at_u(u):
    return t_of_u_z(u, 1.0), t_of_u_z(u, -1.0)
