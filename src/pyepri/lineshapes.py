"""Low-level functions for generating EPR spectra using various
lineshape models (Lorentzian, pseudo-Voigt, Voigt, Robinson)."""

import math
import numpy as np

def robinson(B, A, B0, R2e, theta, Hm, fm, backend, gamma=2.8025e6, normalize=True):
    """Compute Robinson line-shapes.
    
    This function performs a fully vectorized computation of one or
    multiple Robinson profile(s).
    
    Parameters
    ----------
    
    B : array_like
        One-dimensional array with shape ``(len(B), 1)`` corresponding
        to the magnetic field sampling grid (in Gauss, G) over which
        the Lorentzian profiles are evaluated.
    
    A : array_like
        One-dimensional array with shape ``(1, N)`` containing the
        amplitudes (intensity scaling factors) of the Robinson lines
        to generate.
    
    B0 : array_like
        One-dimensional array with shape ``(1, N)`` containing the
        resonance field positions (centers) of the Robinson lines in
        Gauss (G).
    
    R2e : array_like
        One-dimensional array with shape ``(1, N)`` containing the
        effective linewidth values, expressed in Gauss (G), of the
        Robinson lines.
    
    theta : array_like
        One-dimensional array with shape ``(1, N)`` containing the
        microwave bridge phasing parameters, expressed in radian
        (rad), of the Robinson lines.
    
    Hm : array_like
        One-dimensional array with shape ``(1, N)`` containing the
        modulation amplidude values, expressed in Gauss (G), of the
        Robinson lines.
    
    fm : array_like
        One-dimensional array with shape ``(1, N)`` containing the
        modulation frequency values, expressed in Hertz (Hz), of the
        Robinson lines.
    
    gamma : float, optional
        Electron gyromagnetic ratio, expressed in Hertz per Gauss
        (Hz/G).
    
    normalize : bool, optional
        When enabled, numerical integration (using the trapezoidal
        rule) is performed to ensure that the amplitude values `A`
        correspond to the double integral of the generated Robinson
        lines.
    
    
    Returns
    -------
    
    lines : array_like
        A 2D array of shape ``(len(B), N)`` such that ``lines[:, j]``
        corresponds to the Robinson profile sampled at nodes specified
        in ``B`` and generated with amplitude ``A[j]``, center
        ``B0[j]``, effective linewidth ``R2e[j]``, microwave bridge
        phasing ``theta[j]``, modulation amplitude ``Hm[j]`` and
        modulation frequency ``fm[j]``.
    
    """
    a0 = (B - B0) + 1j * R2e
    D = fm / gamma
    a1p = a0 + D
    a1m = a0 - D
    g1p = .5 * a1p * (1 + backend.sqrt(1 - (Hm / (2 * a1p))**2))
    g1m = .5 * a1m * (1 + backend.sqrt(1 - (Hm / (2 * a1m))**2))
    g0 = a0 - (Hm / 4)**2 * (1 / g1p + 1 / g1m)
    S = 1 / (g0 * g1p) + 1 / (g0 * g1m)
    R = backend.imag(S) * backend.cos(theta) + backend.real(S) * backend.sin(theta)
    if normalize:
        R /= backend.trapzprod(B[1:], backend.trapzprod(B, R).cumsum(0)).sum(0)
    else:
        R /= (2. * math.pi)
    return A * R

