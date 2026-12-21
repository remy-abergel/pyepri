"""Low-level functions for generating EPR spectra using the Robinson
model. Other linshapes, (Lorentzian, pseudo-Voigt, Voigt, ...) may be
added in future releases.

"""

import math
import numpy as np

def robinson(B, A, B0, R2e, theta, Hm, fm, backend, gamma=2.8025e6, normalize=True):
    """Compute Robinson line(s).
    
    This function performs a fully vectorized computation of one or
    multiple Robinson profile(s).
    
    Parameters
    ----------
    
    B : array_like (with type `backend.cls`)
        One dimensional array or 2D array with shape ``(len(B), 1)``
        corresponding to the magnetic field sampling grid (in Gauss,
        G) over which the Lorentzian profiles are evaluated.  Note:
        when ``B`` is one-dimensional, the number of elements in
        ``A``, ``B0``, ``R2e``, ``theta``, ``Hm`` and ``fm`` must be
        ``N=1`` (otherwise an error is raised).
    
    A : array_like (with type `backend.cls`)
        Scalar array or array with shape ``(1, N)`` containing the
        amplitudes (intensity scaling factors) of the Robinson lines
        to generate.
    
    B0 : array_like (with type `backend.cls`)
        Scalar array or array with shape ``(1, N)`` containing the
        resonance field positions (centers) of the Robinson lines in
        Gauss (G).
    
    R2e : array_like (with type `backend.cls`)
        Scalar array or array with shape ``(1, N)`` containing the
        effective linewidth values, expressed in Gauss (G), of the
        Robinson lines.
    
    theta : array_like (with type `backend.cls`)
        Scalar array or array with shape ``(1, N)`` containing the
        microwave bridge phasing parameters, expressed in radian
        (rad), of the Robinson lines.
    
    Hm : array_like (with type `backend.cls`)
        Scalar array or array with shape ``(1, N)`` containing the
        modulation amplidude values, expressed in Gauss (G), of the
        Robinson lines.
    
    fm : array_like (with type `backend.cls`)
        Scalar array or array with shape ``(1, N)`` containing the
        modulation frequency values, expressed in Hertz (Hz), of the
        Robinson lines.
    
    backend : <class 'pyepri.backends.Backend'>
        A numpy, cupy or torch backend (see :py:mod:`pyepri.backends`
        module).
    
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
        in ``B`` and generated using
        
        - amplitude ``A`` if ``A`` is a scalar, or ``A[j]`` otherwise;
        - center ``B0`` if ``B0`` is a scalar, or ``B0[j]`` otherwise;
        - effective linewidth ``R2e`` if ``R2e`` is a scalar, or
          ``R2e[j]`` otherwise;
        - microwave bridge phasing ``theta`` if ``theta`` is a scalar,
          or ``theta[j]`` otherwise;
        - modulation amplitude ``Hm`` if ``Hm`` is a scalar, or
          ``Hm[j]`` otherwise;
        - modulation frequency ``fm`` if ``fm`` is a scalar, or
          ``fm[j]`` otherwise.
    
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

