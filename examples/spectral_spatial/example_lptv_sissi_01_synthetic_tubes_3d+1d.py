"""
Linewidth mapping of synthetic tubes
====================================

Reconstruction of a 4D spectral-spatial image of synthetic tubes
filled with single line synthetic EPR species with different linewidth
(one linewidth per tube). Application to linewidth mapping.

"""

# %%
# Import needed modules
# ---------------------
import math # for happiness
import numpy as np # for array manipulations
import scipy as sp # additional scientific computing functions
import matplotlib.pyplot as plt # tools for data visualization
import pyepri.backends as backends # to instanciate PyEPRI backends
import pyepri.datasets as datasets # to retrieve the path (on your own machine) of the demo dataset
import pyepri.displayers as displayers # tools for displaying images (with update along the computation)
import pyepri.processing as processing # tools for EPR image reconstruction
import pyepri.io as io # tools for loading EPR datasets (in BES3T or Python .PKL format)
import pyepri.spectralspatial as ss # to synthesize EPR projections from a 4D spectral-spatial image
import pyepri.lineshapes as lineshapes # to synthesize EPR spectra
import pyepri.utils as utils # contain various tools (included Otsu's threshold for automatic threshold computation)

# %%
# Create backend
# --------------
#
# Use one of the following commands to create your backend (we
# recommend using a GPU backend, if available on your system, to
# reduce the computation time).
# 
# **Note**: when this documentation page was generated, this tutorial
# was run using a Torch GPU backend, resulting in an approximately 25x
# speedup over the default NumPy backend.
#

backend = backends.create_numpy_backend() # default numpy backend (CPU)
#backend = backends.create_torch_backend('cpu') # uncomment here for torch-cpu backend (CPU)
#backend = backends.create_cupy_backend() # uncomment here for cupy backend (GPU)
#backend = backends.create_torch_backend('cuda') # uncomment here for torch-gpu backend (GPU)

# sphinx_gallery_start_ignore
try:
    import warnings
    warnings.filterwarnings(
        'ignore',
        message='All-NaN slice encountered',
        category=RuntimeWarning,
    )
    backend = backends.create_torch_backend('cuda') # compile demo using torch-cuda backend
except:
    pass
# sphinx_gallery_end_ignore

# %%
# Create a syntetic 4D phantom made of six tubes with different linewidth
# -----------------------------------------------------------------------
#
# Now let us create a synthetic phantom. We compute six tubes, each
# tube being filled with a synthetic single-line EPR probe (Robinson
# profile) with a specific linewidth in the range [0.2, 0.5] Gauss
# (i.e., [20, 50] mT).
#

# Set synthetic phantom parameters
dtype = 'float32' # choose datatype ('float32' or 'float64')
Nb = 512 # number of samples along the spectral (B) axis of the 4D image
N = 30 # number of samples along each spatial axis (X, Y or Z) of the 4D image
B = backend.linspace(260.16, 275.16, Nb, dtype=dtype) # spectral axis (Gauss)
dB = (B[1] - B[0]).item() # sampling step along the spectral (B) axis (Gauss)
delta = .05 # spatial sampling step (= voxel size) in cm
tube_radii = 3.1 * delta # radii of the tubes (cm)
tube_lengths = 0.75 * N * delta # lengths of the tubes along the z-axis (cm)
r0 = .3 * N * delta # distance from the tube centers to the center of the spatial domain (cm)

# Prepare the spectra for the six tubes (Robinson profiles with
# different linewidths, other parameters are fixed and correspond to
# parameters estimated from real measurements)
B0 = backend.from_scalar(267.741241, dtype=dtype) # magnetic field center in Gauss (G), common to all tubes
A = backend.from_scalar(1., dtype=dtype) # scaling parameter (no unit), common to all tubes
theta_rad = backend.from_scalar(-0.04158, dtype=dtype) # phase angle in radian (rad), common to all tubes
hm = backend.from_scalar(0.908977, dtype=dtype) # modulation amplitude (G), common to all tubes
fm = backend.from_scalar(50000., dtype=dtype) # frequency modulation (Hz), common to all tubes
tube_r2e = backend.from_seq([.2, .26, .32, .38, .44, .5], dtype=dtype) # tubes linewidths (G)
spectra_gt = lineshapes.robinson(B.reshape((-1, 1)), A, B0, tube_r2e, theta_rad, hm, fm, backend=backend)

# Compute the spatial support (or mask) of each tube (mask[i] = 3D
# image mask corresponding to the spatial support of tube with index
# i)
x = (-(N//2) + backend.arange(N, dtype=dtype)) * delta
y = (-(N//2) + backend.arange(N, dtype=dtype)) * delta
z = (-(N//2) + backend.arange(N, dtype=dtype)) * delta
X, Y, Z = backend.meshgrid(x, y, z, indexing='xy')
masks = backend.zeros((6, N, N, N), dtype=dtype)
angles = 2. * math.pi * backend.arange(6, dtype=dtype) / 6
xc, yc = r0 * backend.cos(angles), r0 * backend.sin(angles)
for i in range(6):
    masks[i] = ((X - xc[i])**2 + (Y - yc[i])**2 <= tube_radii**2) * (backend.abs(Z) <= tube_lengths/2)

# Compute the synthetic 4D image (axis 0 = spectral, axes 1, 2, 3 = spatial axes)
w_gt = (masks.reshape((1, 6, N, N, N)) * spectra_gt.reshape((Nb, 6, 1, 1, 1))).sum(1)

# Display tube shapes (spatial support)
ax = plt.figure().add_subplot(projection='3d')
fc = ['#1b699f', '#7c4c42', '#835ba7', '#bd2223', '#278d27', '#e1700c']
for i, m in enumerate(masks):
    ax.voxels(backend.to_numpy(m), facecolors=fc[i])

ax.set_xlabel('y-axis (voxel index)') # axis 0 of the 3D volume corresponds to the y-axis in the image coordinate system
ax.set_ylabel('x-axis (voxel index)') # axis 1 of the 3D volume corresponds to the x-axis in the image coordinate system
ax.set_zlabel('z-axis (voxel index)') # axis 2 of the 3D volume corresponds to the z-axis in the image coordinate system
ax.set_title("Tube shapes (spatial support)")
plt.show() # to keep the display persistent when the code is executed as a script

# Display tubes spectra
plt.figure()
for i in range(6):
    label = f"Tube {i+1} (Re2 = {tube_r2e[i].item():.2f} G)"
    plt.plot(backend.to_numpy(B), backend.to_numpy(spectra_gt[:, i]), color=fc[i], label=label)

plt.xlabel('B: homogeneous magnetic field intensity (G)')
plt.legend()
plt.grid(linestyle=':')
plt.title("Spectra within each tube")
plt.show() # to keep the display persistent when the code is executed as a script

# %%
# Simulate EPR measurements (projections)
# ---------------------------------------
#
# Let us compute synthetic projections of the synthetic 4D spectral
# spatial phantom defined above.

# Select peak signal-to-noise ratio
psnr = 45. # in dB

# Create field gradient vectors
coord = backend.linspace(3, -3, 15, dtype=dtype)
fg = backend.meshgrid(coord, coord, coord) # G / cm
fg = backend.stack(tuple(coord.reshape((-1,)) for coord in fg), dim=0)

# Compute projections
proj_clean = ss.proj4d(w_gt, delta, B, fg, backend=backend)

# Add noise
d = backend.abs(proj_clean).max().item() # signal peak
sigma_noise =  d * 10 ** (-psnr / 20) # standard deviation of the noise
proj = proj_clean + sigma_noise * backend.randn(proj_clean.shape)

# plot zero-gradient spectrum
plt.figure(figsize=(14, 4.8))
plt.subplot(1, 2, 1)
plt.plot(backend.to_numpy(B), backend.to_numpy(proj[proj.shape[0]//2]))
plt.xlabel('B: homogeneous magnetic field intensity (G)')
plt.ylabel('measurements (arb. units)')
plt.title('Zero-gradient spectrum')

# plot synthesized projections
plt.subplot(1, 2, 2)
im_hdl = plt.imshow(backend.to_numpy(proj), extent=(B[0].item(), B[-1].item(), proj.shape[0] - 1, 0), aspect='auto')
cbar = plt.colorbar()
cbar.set_label('measurements (arb. units)')
plt.xlabel('B: homogeneous magnetic field intensity (G)')
plt.ylabel('projection index')
plt.title('Projections (proj)')
plt.show() # to keep the display persistent when the code is executed as a script

# %%
# Perform the spectrally informed 4D image reconstruction
# -------------------------------------------------------
#
# The spectrally informed 4D spectral-spatial image reconstruction
# relies on a family H made of plausible spectra (all spectra of the
# 4D image to be reconstructed are assumed to correspond to linear
# combinations of the elements of H).
#
# We compute and display below a family (H) containing M=26 plausible
# spectra. These spectra are synthesized using the Robinson model,
# with linewidths in the range [0.1, 0.6] Gauss (i.e., [10, 60] mT).
# All other parameters are fixed (and can in practice be estimated
# from the zero-gradient reference spectrum of the sample).

# Compute the H family made of M spectra with linewidth within the
# range [0.01, 0.6] G.
M = 26
r2e_range =  backend.linspace(.1, .6, M, dtype=dtype)
H = lineshapes.robinson(B.reshape((-1, 1)), A, B0, r2e_range, theta_rad, hm, fm, backend=backend)

# Display the H family
plt.figure()
plt.plot(backend.to_numpy(B), backend.to_numpy(H))
plt.xlabel('B: homogeneous magnetic field intensity (G)')
plt.grid(linestyle=':')
plt.title("Spectra within the H family")
plt.show()

# %%
# We are now ready to perform the reconstruction. 

# Set mandatory parameters for the 4D image reconstruction
d = 4 # dimension of the spectral space
p = .5 # p value for the LpTV2 regularizer
lbda = 2e-2 * sigma_noise**2 # regularization parameter (normalized)
spatial_shape = (N, N, N) # shape of the spatial domain

# Optional algorithmic parameters (related to the majorize-minimize scheme)
nitermax_outer = 1000 # maximal number of outer iterations
nitermax_inner = 2000 # maximal number of inner (projected gradient descent) iterations
tol_outer = 5e-2 # tolerance parameter used to stop the outer iterations
tol_inner = 5e-3 # tolerance parameter used to stop the inner iterations
e = 1e-3 # epsilon (smoothing) parameter

# Other optional parameters
verbose = True # enable or disable verbose mode
video = True # enable or disable video mode
eval_energy = True # enable or disable energy computation (enabling
                   # energy evaluation provides valuable insight about
                   # the tuning of lbda but slows down the
                   # computation)
Ndisplay = 500 # refresh display rate (iteration per refresh)

# Configure displayer (when video_mode is enabled): we create here a
# 4D image displayer and configure it to display the reconstructed 4D
# image (along with six spectra, one per tube) along the iteration
# process
Hnp = backend.to_numpy(H)
displayFcn = lambda alpha : (Hnp.reshape(Nb, M, 1, 1, 1) * alpha.reshape(1, M, *alpha.shape[1:])).sum(1)
spec_indexes = (
    (15,  24, 15), # spatial indexes of a spectrum (tube 1) to be displayed
    (23,  19, 15), # spatial indexes of a spectrum (tube 2) to be displayed
    (23,  10, 15), # spatial indexes of a spectrum (tube 3) to be displayed
    (15,   5, 15), # spatial indexes of a spectrum (tube 4) to be displayed
    ( 7,  10, 15), # spatial indexes of a spectrum (tube 5) to be displayed
    ( 7,  20, 15), # spatial indexes of a spectrum (tube 6) to be displayed
)
displayer = displayers.create_spectralspatial_4d_displayer(displayFcn=displayFcn, spec_indexes=spec_indexes)

# Perform reconstruction
out = processing.lptv_sissi(proj=proj, H=H, B=B, fgrad=fg,
                            delta=delta, spatial_shape=spatial_shape,
                            d=d, lbda=lbda, p=p, backend=backend, e=e,
                            tol_outer=tol_outer, tol_inner=tol_inner,
                            nitermax_outer=nitermax_outer,
                            nitermax_inner=nitermax_inner,
                            eval_energy=eval_energy, verbose=verbose,
                            video=video, displayer=displayer,
                            Ndisplay=Ndisplay)
plt.show() # to keep the display persistent when the code is executed as a script

# %%
# Evaluate the quality of the reconstruction
# ------------------------------------------
#
# Now that the 4D image has been reconstructed, let us have a look at the
# spectra it contains.

# Compute intensity support of the reconstructed 4D image (= positions
# of voxels containing meaningful intensity)
im = backend.to_numpy(out['w']).max(0)
thresh = utils.otsu_threshold(im)
mask_valid = im.reshape((-1,)) > .9 * thresh

# eEtract spectra within each tube (normalize each spectrum to set its max to 1)
plt.figure(figsize=(14, 11))
xlim = (264.7, 270.7)
for tubeindex in range(6):
    
    # extract spectra
    m = (backend.to_numpy(masks[tubeindex]).reshape((-1,)) * mask_valid).astype('bool')
    s_gt = backend.to_numpy(spectra_gt[:, tubeindex]) # ground-truth spectrum
    s = backend.to_numpy(out['w'].reshape((Nb, -1)))[:, m] # reconstructed spectra
    s_gt /= np.abs(s_gt).max(0) # normalize ground-truth
    s /= np.abs(s).max(0) # normalize reconstructed spectra
    
    # plot the extracted (and normalized) spectra along with the corresponding ground-truth
    plt.subplot(2, 3, 1+tubeindex)
    for i in range(s.shape[1]):
        _ = plt.plot(backend.to_numpy(B), s[:, i], color=fc[tubeindex], label="reconstructed" if i==0 else "_nolegend_")
    plt.plot(backend.to_numpy(B), s_gt,'k:', label="ground-truth")
    plt.legend()
    plt.title(f'Tube {1+tubeindex} (R2e = {tube_r2e[tubeindex]:.3g} G)')
    plt.xlabel('B: homogeneous magnetic field intensity (G)')
    ax = plt.gca()
    ax.set_xlim(xlim)
    ax.set_ylim((-1.2, 1.2))

plt.suptitle("All reconstructed spectra grouped by tube", weight='demibold')
plt.show() # to keep the display persistent when the code is executed as a script

# %%
# Linewidth mapping
# -----------------
#
# Now, let us perform the 3D linewidth mapping of the reconstructed 4D
# spectral-spatial image. To keep this tutorial simple, we use here a
# simple grid search (each reconstructed spectrum is compared to a
# large number of candidate synthetic spectra with known linewidths;
# the linewidth of the nearest synthetic spectrum is kept as the
# linewidth of the reconstructed spectrum).
#
# The linewidth map obtained this way is then post-processed using a
# median filter to reduce the effect of possible outliers it may
# contain. This processing step is of course optional and left to the
# user's discretion.

# ----------------------------------------------- #
# Configure and run grid search linewidth mapping #
# ----------------------------------------------- #

# prepare synthetic candidate spectra for grid search
r2e_fit_range =  backend.linspace(.1, .6, 1000, dtype=dtype)
Href = lineshapes.robinson(B.reshape((-1, 1)), A, B0, r2e_fit_range, theta_rad, hm, fm, backend=backend)

# perform grid-search for all meaningful voxels
w_flat = out['w'].reshape((Nb, -1))
valid_voxels = backend.from_numpy(np.argwhere(mask_valid).astype('int32'))
r2e_fit = np.nan + backend.zeros((N**3,))
for vox in valid_voxels:
    h = w_flat[:, vox].reshape((-1, 1))
    scale = (h * Href).sum(0) / (Href**2).sum(0) # optimal scale in the l2 sense
    score = ((h - scale * Href)**2).sum(0)
    idopt = backend.argmin(score)
    r2e_fit[vox] = r2e_fit_range[idopt]

# post-process linewidth map using a median filter (keep invalid (nan)
# voxel values in place and ignore invalid (nan) voxel values when
# computing the median value of a neighborhood)
r2e_fit = backend.to_numpy(r2e_fit.reshape((N, N, N)))
r2e_fit_median = sp.ndimage.vectorized_filter(r2e_fit, np.nanmedian, size=3)
r2e_fit_median[np.isnan(r2e_fit)] = np.nan

# ---------------------------------------------- #
# Comparison with the ground-truth linewidth map #
# ---------------------------------------------- #

# compute ground-truth linewidth map
r2e_gt = backend.to_numpy((masks * tube_r2e.reshape((6, 1, 1, 1))).sum(0))
r2e_gt.reshape((-1,))[backend.to_numpy(masks).sum(0).reshape((-1,)) == 0] = np.nan

# display one slice of each linewidth map (reconstructed without/with median filter & ground truth)
plt.figure(figsize=(17.9, 4.8))
plt.suptitle(f"Linewidth maps (slice Z = {z[N//2].item()} cm)", weight='demibold')
origin='lower'
clim = (r2e_fit_range[0].item(), r2e_fit_range[-1].item())
extent = (x[0].item(), x[-1].item(), y[0].item(), y[-1].item())

plt.subplot(1, 3, 1)
plt.imshow(r2e_fit[:, :, N//2], extent=extent, origin=origin, clim=clim)
plt.colorbar(label="R2e (G)")
plt.xlabel("X (cm)")
plt.ylabel("Y (cm)")
plt.title("Reconstructed")

plt.subplot(1, 3, 2)
plt.imshow(r2e_fit_median[:, :, N//2], extent=extent, origin=origin, clim=clim)
plt.colorbar(label="R2e (G)")
plt.xlabel("X (cm)")
plt.ylabel("Y (cm)")
plt.title("Reconstructed + median filter")

plt.subplot(1, 3, 3)
plt.imshow(r2e_gt[:, :, N//2], extent=extent, origin=origin, clim=clim)
plt.colorbar(label="R2e (G)")
plt.xlabel("X (cm)")
plt.ylabel("Y (cm)")
plt.title("Ground-truth")
plt.show()

# %%
# 
# We can also look at the distribution of the computed linewidth
# within each tube (plain lines = distribution of the reconstructed
# linewidth, dotted lines = ground-truth linewidth value).
#

# Select linewidth mapping (r2e_fit or r2e_fit_median)
res = r2e_fit_median

# Display histograms
plt.figure(figsize=(19.5, 9.2))
plt.title("Linewidth distribution within each tube", weight='semibold')
dr2e = 5e-3 # bins width in Gauss (5e-3 G = .5 µT)
edges = -(dr2e/2) + np.arange(.1, .6+dr2e, dr2e, dtype=dtype)
DAT = []
for tubeindex in range(6):
    mgt = backend.to_numpy(masks[tubeindex]).reshape((-1,))
    m = ((res.reshape((-1,)) > 0) * mgt).astype('bool')
    dat = res.reshape((-1,))[m]
    DAT.append(dat)
    plt.hist(dat, edges, histtype='step', color=fc[tubeindex])

ylim = plt.gca().get_ylim()
for tubeindex in range(6):
    r2e = tube_r2e[tubeindex].item()
    plt.plot([r2e, r2e], ylim, '--', color=fc[tubeindex])

plt.gca().set_ylim(ylim)
plt.gca().set_xlim(clim)
plt.xlabel("Linewidth (G)")
plt.ylabel("voxel count")
plt.show() # to keep the display persistent when the code is executed as a script

# Compute & display statistics within each tubes
msg  = f"|--------+-----------------------------------------------------|\n"
msg += f"|{'':^8}| {'Linewidth (G)':^52}|\n"
msg += f"|--------+-----------------------------------------------------|\n"
msg += f"|{'Tube':^8}|{'ground-truth':^14}|{'first decile':^15}|{'mean':^8}|{'last decile':^13}|\n"
msg += f"|--------+--------------+---------------+--------+-------------|\n"
for tubeindex in range(6):
    dat = DAT[tubeindex]
    m = dat.mean()
    d1 = np.quantile(dat, .1)
    d9 = np.quantile(dat, .9)
    strid = f"Tube {1+tubeindex}"
    msg += f"|{strid:^8}|{tube_r2e[tubeindex]:^14.3f}|{d1:^15.4f}|{m:^8.4f}|{d9:^13.4f}|\n"

print(msg)
