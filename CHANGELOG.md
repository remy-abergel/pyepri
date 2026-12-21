# Changelog

<!--next-version-placeholder-->

## Future v1.2.0

### Code

- added spectrally informed spectral-spatial image reconstruction
  function ``lptv_sissi`` in [processing.py](src/pyepri/processing.py)
  ([#38](../../pull/38)) with new consistency checks
  ([#42](../../pull/42))
  
- added robinson lines generator in
  [lineshapes.py](src/pyepri/lineshapes.py) ([#42](../../pull/43))
  
- minor docstring improvements ([#41](../../pull/41))
  
- increased default precision requested for finufft computations
  because, since finufft v2.6.0, an error is raised when the requested
  precision cannot be achieved (see [Finufft v2.6.0 release
  notes](https://github.com/flatironinstitute/finufft/releases/tag/v2.6.0))
  ([#39](../../pull/39))

- added generic majorize-minimize solver in
  [optimization.py](src/pyepri/optimization.py) ([#37](../../pull/37),
  [#40](../../pull/40))
  
- added positivity option to source separation algorithms
  ([#35](../../pull/35))
  
- added 4D spectral-spatial gradient and divergence operators
  (including sliced variants) in [utils.py](src/pyepri/utils.py) along
  with corresponding unit tests in
  [test_grad_and_div.py](tests/test_grad_and_div.py). Also removed
  memory intermediate view memory accesses in the 1D-3D gradient and
  divergence operators in [utils.py](src/pyepri/utils.py)
  ([#34](../../pull/34))
  
- added support for several functions (minimum, svd, movedim,
  concatenate, unstack, from_seq, from_scal, argmin, argmax,
  trapzprod) in [backends.py](src/pyepri/backends.py)
  ([#33](../../pull/33), [#36](../../pull/36), [#43](../../pull/43))
  
- allow source images to be passed as array-like objects in
  [multisrc.py](src/pyepri/multisrc.py) ([#32](../../pull/32))
  
- added autograd.numpy backend support in
  [backends.py](src/pyepri/backends.py) ([#31](../../pull/31))
  
- removed ``plt.ion()`` in [displayers.py](src/pyepri/displayers.py)
  ([#30](../../pull/30))
  
### Documentation

- added spectrally informed spectral-spatial image reconstruction
  tutorials ([#44](../../pull/44))
  
- added some bibliographic references ([#37](../../pull/37),
  [#44](../../pull/44))
  
- added positivity option to source separation tutorials
  ([#35](../../pull/35))
  
- made the display persistent when the example codes are executed as
  scripts ([#30](../../pull/30))
  
### Packaging

- added missing ``*.pkl`` and ``*.mat`` dataset in
  [setup.py](setup.py) otherwise those files are not included when
  installing PyEPRI using ``pip install
  git+https://github.com/remy-abergel/pyepri.git``
  ([#28](../../pull/28))

## v1.1.1 (December 5th, 2025)

### New features & improvements

- added support for 4D spectral spatial images with integrated
  spectrum along the spectral dimension, that is, images in which each
  voxel contains an EPR absorption profile instead of an EPR spectrum
  ([#19](../../pull/19))
  
- introduced Lipschitz constant estimation using the power iteration
  method to accelerate both single-source and multi-source EPR image
  reconstruction ([#20](../../pull/20)), replacing an incorrect
  Lipschitz constant update introduced in [#19](../../pull/19)
  
- added interactive 3D image displayers ``imshow3d`` and ``isosurf3d``
  in [displayers.py](src/pyepri/displayers.py) ([#23](../../pull/23))
  
### Code

- added mask and positivity options to the ``tv_monosrc`` function in
  [processing.py](src/pyepri/processing.py) (undocumented yet)
  ([#19](../../pull/19))
  
- fixed unit test name ``test_proj2d_and_backproj2d_matrices`` -->
  ``test_proj3d_and_backproj3d_matrices`` ([#18](../../pull/18))
  
- unit test ``test_4d_spectralspatial.py::test_4d_toeplitz_kernel``
  can now perform kernel computations directly on the GPU device
  (cuFINUFFT issues encountered before were fixed in release 2.4.0)
  ([#18](../../pull/18))
  
- fix BES3T dataset loading with non-numpy backends
  ([#22](../../pull/22))
  
- added ``utils.otsu_threshold`` function for automatic isovalue
  computation ([#23](../../pull/23))
  
### Documentation

- minor improvements ([#18](../../pull/18), [#19](../../pull/19),
  [#23](../../pull/23) and [#26](../../pull/26))

- added reference to the recently published paper presenting the
  PyEPRI package ([#18](../../pull/18))

- added tutorial for ``imshow3d``, ``isosurf3d`` and ``imshow4d``
  ([#25](../../pull/25))
  
### Packaging

- require pyvista >= 0.44.0 (due to internal updates of PyVista's
  class ``StructuredGrid``)
  
- removed deprecated license classifiers, declare license using SPDX
  license expression, and require setuptools >= 77
  ([#18](../../pull/18))
  
- require (cu)finufft>=2.4.0 (fixes several CUDA issues, such that
  [FINUFFT issue
  #648](https://github.com/flatironinstitute/finufft/issues/648))
  ([#18](../../pull/18))

## v1.1.0 (June 4th, 2025)

### Code

- improved unitary tests ([#14](../../pull/14))

- added spectral-spatial 4D projection, backprojection and Topelitz
  operators in [spectralspatial.py](src/pyepri/spectralspatial.py)
  ([#13](../../pull/13))

- created
  [test_4d_spectralspatial.py](tests/test_4d_spectralspatial.py) file
  containing unit tests for 4D spectral-spatial operators
  ([#13](../../pull/13))

- added interactive 4D spectral-spatial image displayer in
  [displayers.py](src/pyepri/displayers.py) ([#13](../../pull/13))

- added ``newfig`` option to {mono,multi}src image displayers
  ([#15](../../pull/15))

### Documentation

- added mathematical definitions for spectral-spatial operators
  [#16](../../pull/16)
  
- split mathematical definitions & mathematical processing
  [#16](../../pull/16)
  
- major documentation update (transition to .pkl format for the
  embedded dataset and complete rewrite of the "Getting Started"
  tutorials) ([#13](../../pull/13), [#15](../../pull/15))
  
- minor docstring improvements ([#15](../../pull/15)).

## v1.0.4 (March 7th, 2025)

### Documentation

- improved installation instructions and added videos

### Code 

- removed escape character `\` from class docstrings in
  [backends.py](src/pyepri/backends.py) and
  [displayers.py](src/pyepri/displayers.py) to avoid SyntaxWarning
  ([#8](../../pull/8))

- PyEPRI now require numpy >= 2.0.0, unified FFT functions for `numpy`
  and `cupy` backends and fixed numpy deprecated warning
  ([#7](../../pull/7))

- fixed ruff errors (all checks passed): remove unused variables and
  fixed minor bugs ([#6](../../pull/6))

### Repository 

- shorten installation instructions and refer to the online
  documentation ([#9](../../pull/9))

- added welcome message in the [Discussions](../../discussions)
  section ([#5](../../pull/5))
  
- added Github continuous integration workflow ([#2](../../pull/2))
  and issue templates ([#3](../../pull/3), [#4](../../pull/4))

### Python Packaging

- Fix datasets packaging for pip+git installation
  ([#11](../../pull/11))

## v1.0.3 (February 5th, 2025)

### Packaging

- split [torch] optional dependencies into [torch-cpu] (with finufft)
  and [torch-cuda] (cufinufft) in order to avoid pip install error on
  windows systems

### Documentation

- updated installation instructions

## v1.0.2 (January 3rd, 2025)

### Code

- minor fix for `processing.eprfbp2d` and `processing.eprfbp3d`
  functions (`displayer=None` was not working as expected)

- changed normalization in `processing.eprfbp2d` and
  `processing.eprfbp3d` to get a consistent quadrature scheme

### Documentation

- added the mathematical description of the filtered backrojection
  scheme implemented in the package

- fixed Gaussian derivative normalization factor for demo with
  simulated reference spectra

## v1.0.1 (December 3rd, 2024)

### Code

- temporary fix related to a multithreading issue with FINUFFT (see
  [FINUFFT issue
  #596](https://github.com/flatironinstitute/finufft/issues/596)):
  introduced a decorator in [backends.py](src/pyepri/backends.py) to
  change the default value of the `nthreads` keyword argument of the
  finufft functions according to the number of physical cores (or the
  `OMP_NUM_THREADS` environment variable if set)

- increased to `1E6` the default maximal number of iterations
  (parameter `nitermax`) for optimization schemes and related functions

- fixed type inference for `backend.from_numpy()` (torch backend)

- fixed typo in function name (read_bruker_best3_dataset instead of
  read_bruker_bes3t_dataset), old name was kept available for backward
  compatibility

- fixed sphinx rendering issues in various function headers in
  [multisrc.py](src/pyepri/multisrc.py)

### Documentation

- updated installation instructions to allow cupy installation using
  pip

- fixed bibtex reference [Bar21]

- fixed minor issues in demonstration examples

- fixed pip installation instructions in [README.md](README.md)

## v1.0.0 (October 16, 2024)

- First public release of `pyepri` (imported from private dev repository, tag = v1.0.0).
