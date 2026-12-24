# -*- coding: utf-8 -*-
# @Author: wuzida
# @Date:   2018-12-28 15:20:54
# @Last Modified by:   wuzida
# @Last Modified time: 2018-12-29 16:49:16
import numpy as np
a = 6378137
b = 6356752.3142
f = (a - b) / a
e_sq = f * (2-f)
pi = 3.14159265359


def geodetic_to_ecef(lat, lon, h):
    """Convert geodetic coordinates (latitude, longitude, height) to ECEF coordinates."""
    a = 6378137
    b = 6356752.3142
    f = (a - b) / a
    e_sq = f * (2 - f)

    lamb = np.radians(lat)
    phi = np.radians(lon)
    s = np.sin(lamb)
    N = a / np.sqrt(1 - e_sq * s * s)

    sin_lambda = np.sin(lamb)
    cos_lambda = np.cos(lamb)
    sin_phi = np.sin(phi)
    cos_phi = np.cos(phi)

    x = (h + N) * cos_lambda * cos_phi
    y = (h + N) * cos_lambda * sin_phi
    z = (h + (1 - e_sq) * N) * sin_lambda

    return x, y, z


def ecef_to_enu(x, y, z, lat0, lon0, h0):
    """Convert ECEF coordinates to local east, north and up in meters."""
    lamb = np.radians(lat0)
    phi = np.radians(lon0)
    s = np.sin(lamb)
    N = a / np.sqrt(1 - e_sq * s * s)

    sin_lambda = np.sin(lamb)
    cos_lambda = np.cos(lamb)
    sin_phi = np.sin(phi)
    cos_phi = np.cos(phi)

    x0 = (h0 + N) * cos_lambda * cos_phi
    y0 = (h0 + N) * cos_lambda * sin_phi
    z0 = (h0 + (1 - e_sq) * N) * sin_lambda

    xd = x - x0
    yd = y - y0
    zd = z - z0

    t = -cos_phi * xd - sin_phi * yd

    xEast = -sin_phi * xd + cos_phi * yd
    yNorth = t * sin_lambda + cos_lambda * zd
    zUp = cos_lambda * cos_phi * xd + cos_lambda * sin_phi * yd + sin_lambda * zd

    return np.stack([xEast, yNorth, zUp], axis=1)


def sun_dir_ecef_to_enu(ecef_vector, lat, lon):
    lat = np.radians(lat)
    lon = np.radians(lon)

    t = np.array([
        [-np.sin(lon), np.cos(lon), 0],
        [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)],
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    ])

    sun_enu_dir = np.dot(t, ecef_vector)
    return sun_enu_dir


def enu_to_ecef(xEast, yNorth, zUp, lat0, lon0, h0):
    """Convert ENU (East, North, Up) coordinates to ECEF coordinates."""
    a = 6378137
    f = (a - 6356752.3142) / a
    e_sq = f * (2 - f)

    lamb = np.radians(lat0)
    phi = np.radians(lon0)
    s = np.sin(lamb)
    N = a / np.sqrt(1 - e_sq * s * s)

    sin_lambda = np.sin(lamb)
    cos_lambda = np.cos(lamb)
    sin_phi = np.sin(phi)
    cos_phi = np.cos(phi)

    # Compute reference point in ECEF
    x0 = (h0 + N) * cos_lambda * cos_phi
    y0 = (h0 + N) * cos_lambda * sin_phi
    z0 = (h0 + (1 - e_sq) * N) * sin_lambda

    t = cos_lambda * zUp - sin_lambda * yNorth

    zd = sin_lambda * zUp + cos_lambda * yNorth
    xd = cos_phi * t - sin_phi * xEast
    yd = sin_phi * t + cos_phi * xEast

    x = xd + x0
    y = yd + y0
    z = zd + z0

    return x, y, z


def ecef_to_geodetic(x, y, z):
    """Convert ECEF positions to WGS84 latitude, longitude and height."""
    a = 6378137.0000  # earth radius in meters
    b = 6356752.3142  # earth semiminor in meters
    e = np.sqrt(1 - (b / a) ** 2)
    b2 = b * b
    e2 = e ** 2
    ep = e * (a / b)

    x2 = x ** 2
    y2 = y ** 2
    z2 = z ** 2

    r = np.sqrt(x2 + y2)
    r2 = r ** 2
    E2 = a ** 2 - b2
    F = 54 * b2 * z2
    G = r2 + (1 - e2) * z2 - e2 * E2
    c = (e2 * e2 * F * r2) / (G * G * G)
    s = (1 + c + np.sqrt(c * c + 2 * c)) ** (1 / 3)
    P = F / (3 * (s + 1 / s + 1) ** 2 * G * G)
    Q = np.sqrt(1 + 2 * e2 * e2 * P)
    ro = -(P * e2 * r) / (1 + Q) + np.sqrt((a * a / 2) * (1 + 1 / Q) - (P * (1 - e2) * z2) / (Q * (1 + Q)) - P * r2 / 2)
    tmp = (r - e2 * ro) ** 2
    U = np.sqrt(tmp + z2)
    V = np.sqrt(tmp + (1 - e2) * z2)
    zo = (b2 * z) / (a * V)

    height = U * (1 - b2 / (a * V))

    lat = np.arctan((z + ep * ep * zo) / r)

    long = np.arctan2(y, x)

    lat0 = lat * (180 / np.pi)
    lon0 = long * (180 / np.pi)
    h0 = height

    return lat0, lon0, h0


def geodetic_to_enu(lat, lon, h, lat_ref, lon_ref, h_ref):
    x, y, z = geodetic_to_ecef(lat, lon, h)

    return ecef_to_enu(x, y, z, lat_ref, lon_ref, h_ref)


def enu_to_geodetic(xEast, yNorth, zUp, lat_ref, lon_ref, h_ref):
    x, y, z = enu_to_ecef(xEast, yNorth, zUp, lat_ref, lon_ref, h_ref)

    return ecef_to_geodetic(x, y, z)
