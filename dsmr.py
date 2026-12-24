import numpy as np
from numba import jit


@jit(nopython=True)
def valnan(u, i, j):
    """Read a pixel or return NaN outside the image."""
    sz = u.shape
    out = np.nan
    if i >= 0 and j >= 0 and i < sz[-1] and j < sz[-2]:
        out = u[j, i]
    return out


@jit(nopython=True)
def downsample2x_(u, out):
    """Write local averages of finite pixels to the half-size buffer."""
    sz = u.shape

    for j in range(sz[0]):
        for i in range(sz[1]):
            v = 0
            count = 0
            vout = np.nan
            for k in range(2):
                for l in range(2):
                    t = valnan(u, i + k, j + l)
                    if np.isfinite(t):
                        v = v + t
                        count = count + 1
            if count > 0:
                vout = v / count
            out[j // 2, i // 2] = vout
    return out


def downsample2x(u):
    """Downsample the image by a factor of two."""
    sz = u.shape
    out = np.zeros([int(np.ceil(sz[0] / 2)), int(np.ceil(sz[1] / 2))])
    return downsample2x_(u, out)


@jit(nopython=True)
def mean_std(u, v, dx=0, dy=0):
    """Compute means, standard deviations and covariance over valid pixel pairs."""
    sz = u.shape
    muu = 0
    muv = 0
    sigu = 0
    sigv = 0
    xcorr = 0
    count = 0

    for j in range(sz[0]):
        for i in range(sz[1]):
            vu = valnan(u, i, j)
            vv = valnan(v, i + dx, j + dy)
            if np.isfinite(vu) and np.isfinite(vv):
                muu = muu + vu
                muv = muv + vv
                count = count + 1
    muu = muu / count
    muv = muv / count

    for j in range(sz[0]):
        for i in range(sz[1]):
            vu = valnan(u, i, j) - muu
            vv = valnan(v, i + dx, j + dy) - muv
            if np.isfinite(vu) and np.isfinite(vv):
                sigu = sigu + vu * vu
                sigv = sigv + vv * vv
                xcorr = xcorr + vu * vv
    sigu = np.sqrt(sigu / count)
    sigv = np.sqrt(sigv / count)
    xcorr = xcorr / count

    return muu, muv, sigu, sigv, xcorr


def ncc(u, v, dx=0, dy=0):
    """Compute normalized cross-correlation at the given offset."""
    muu, muv, sigu, sigv, xcorr = mean_std(u, v, dx, dy)

    return xcorr / (sigu * sigv)


def compute_ncc(u, v, irange, initdx, initdy):
    """Find the offset with the highest local correlation."""
    dx = initdx
    dy = initdy
    maxv = -np.inf
    for y in range(initdy - irange, initdy + irange + 1):
        for x in range(initdx - irange, initdx + irange + 1):
            corr = ncc(u, v, x, y)
            if corr > maxv:
                dx, dy = x, y
                maxv = corr
    return dx, dy


def recursive_ncc(u, v, irange=5, dx=0, dy=0):
    """Estimate the offset from coarse to fine scales."""
    sz = u.shape
    if min(sz[0], sz[1]) > 100:
        su = downsample2x(u)
        sv = downsample2x(v)
        dx = dx // 2
        dy = dy // 2
        dx, dy = recursive_ncc(su, sv, irange, dx, dy)
        dx = dx * 2
        dy = dy * 2

    dx, dy = compute_ncc(u, v, irange, dx, dy)
    return dx, dy


@jit(nopython=True)
def apply_shift_(v, out, dx, dy, a, b, c, d):
    """Shift the raster and apply the height correction."""
    sz = v.shape

    for j in range(sz[0]):
        for i in range(sz[1]):
            out[j, i] = a * valnan(v, i + dx, j + dy) + b + c * i + d * j

    return out


def compute_shift(dsm_ref, dsm_sec, scaling=True):
    """Estimate the horizontal shift, height scale and height offset."""
    dx, dy = recursive_ncc(dsm_ref, dsm_sec)

    muu, muv, sigu, sigv, xcorr = mean_std(dsm_ref, dsm_sec, dx, dy)

    a = sigu / sigv if scaling else 1
    b = muu - muv * a

    return dx, dy, a, b


def apply_shift(in_dsm, dx=0, dy=0, a=1, b=0, c=0, d=0):
    """Apply the horizontal shift and height correction to a DSM."""
    out = np.zeros_like(in_dsm)

    return apply_shift_(in_dsm, out, dx, dy, a, b, c, d)
