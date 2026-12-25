"""Recombination of 3 bosons with a>0 in the zero-range theory, from the scattering of an atom and a shallow molecule.
Units hbar=m=a=1, so the binding energy is 1. The equation of Skorniakov and Ter-Martirosian is solved on a path in the lower half plane,
S_J = 1+2ik t_J(k), 3k^2/4 = E+1, and K_J(E) = 144 sqrt3 pi^2 (2J+1)(1-|S_J|^2)/E^2 is the recombination rate, L3 = K/2 averaged."""
import numpy as np
from numpy.polynomial.legendre import leggauss
s0 = 1.00623782510278


def Q(J, z):
    """Legendre functions of the second kind, by the recursion downwards (z far from the cut) or upwards"""
    z = np.asarray(z, complex); q0 = .5 * np.log((z + 1) / (z - 1))
    if J == 0: return q0
    up = [q0, z * q0 - 1]
    for l in range(1, J): up.append(((2 * l + 1) * z * up[l] - l * up[l - 1]) / (l + 1))
    # series for large z
    s = 0; c = 1.
    for l in range(1, J + 1): c *= l / (2 * l + 1.)
    t = c / z ** (J + 1); n = 0; ser = np.zeros_like(z)
    for n in range(60): ser = ser + t; t = t * (J + 2 * n + 1) * (J + 2 * n + 2) / ((2 * n + 2) * (2 * J + 2 * n + 3)) / z ** 2
    return np.where(abs(z) > 2.5, ser, up[J])


def path(k, cut, phi, n=44):
    """0 -> B e^{-i phi} -> cut on the real axis, Gauss points"""
    B = 3 * k + 3; x, w = leggauss(n); q = []; W = []; e = np.exp(-1j * phi)
    for a, b in ((0, .5 * k), (.5 * k, 1.5 * k), (1.5 * k, B)): q.append((a + (b - a) * (x + 1) / 2) * e); W.append(w * (b - a) / 2 * e)
    if cut > 4 * B:
        m = 2 * B; q.append(B * e + (m - B * e) * (x + 1) / 2); W.append(w * (m - B * e) / 2)
        for i in range(3):
            a, b = m * (cut / m) ** (i / 3), m * (cut / m) ** ((i + 1) / 3); t = np.log(a) + np.log(b / a) * (x + 1) / 2; q.append(np.exp(t) + 0j); W.append(w * np.log(b / a) / 2 * np.exp(t))
    return np.concatenate(q), np.concatenate(W)


def S(J, E, cut, phi=None):
    k = np.sqrt(4 * (E + 1) / 3); phi = min(.6 * np.arctan(2 / k), .4) if phi is None else phi
    q, W = path(k, cut, phi)
    M = lambda p, qq: 4 / 3 * (1 + np.sqrt(3 * p * p / 4 - E + 0j)) * (-1) ** J * 2 / (p * qq) * Q(J, (p * p + qq * qq - E) / (p * qq))
    A = np.eye(len(q)) - 2 / np.pi * M(q[:, None], q[None, :]) * W * q * q / (q * q - k * k)
    t = np.linalg.solve(A, M(q, k)); kk = M(np.array([k + 0j]), k)[0] + 2 / np.pi * (M(np.array([[k + 0j]]), q[None, :])[0] * W * q * q / (q * q - k * k) * t).sum()
    return 1 + 2j * k * kk


def K(J, E, cut): return 144 * 3 ** .5 * np.pi ** 2 * (2 * J + 1) * (1 - abs(S(J, E, cut)) ** 2) / E ** 2


# ---- finite range: k cot(delta) = -1+rho k^2/2, with rho = r_e/a < 1/2. The molecule has the energy kb^2, and there is a second pole k2, without
# physical meaning, so the integrals are cut below it. The 3-body parameter is a constant H which is added to the kernel for J=0.
def poles(rho):
    """kb and k2, such that the cross section is 8 pi a^2/((1+k^2/kb^2)(1+k^2/k2^2))"""
    q = np.sqrt(1 - 2 * rho); return (1 - q) / rho, (1 + q) / rho


def cut(rho): return min(1.08 * poles(rho)[1], 40.)


def Sr(J, E, rho, H=0., L=None, phi=None, n=48):
    """the path goes below the pole at k, and above the singularities of the kernel at k/2 - i kb"""
    kb = poles(rho)[0]; L = cut(rho) if L is None else L; k = np.sqrt(4 * (E + kb * kb) / 3); phi = min(.6 * np.arctan(2 * kb / k), .5) if phi is None else phi; z = min(1.6 * k, (k + L) / 2) * np.exp(-1j * phi); x, w = leggauss(n)
    pts = (0, z / 3, z * .8, z, abs(z) ** .5 * L ** .5 * np.exp(-.5j * phi), L); k = k + 0j
    q = np.concatenate([(a + b) / 2 + (b - a) / 2 * x for a, b in zip(pts, pts[1:])]); W = np.concatenate([(b - a) / 2 * w for a, b in zip(pts, pts[1:])])
    ka = np.sqrt(3 * q * q / 4 - E + 0j); D = W * q * q / (ka - 1 - rho * ka ** 2 / 2)
    G = lambda p, s: (-1) ** J * 2 / (p * s) * Q(J, (p * p + s * s - E) / (p * s)) + (H if J == 0 else 0)
    B = np.linalg.solve(np.eye(len(q)) - 2 / np.pi * G(q[:, None], q[None, :]) * D, G(q, k)); Bk = G(np.array([k]), k)[0] + 2 / np.pi * (G(np.array([[k]]), q[None, :])[0] * D * B).sum()
    return 1 + 2j * k * 8 / 3 * kb / (1 - rho * kb) * Bk


if __name__ == '__main__':
    print('unitarity below the threshold:', [round(abs(S(J, -.5, 300.)), 8) for J in range(4)])
    print('independence of the path:', [np.round(S(J, 2., 300., p), 7) for J in (0, 2) for p in (.1, .2, .3)])
    Kmax = 6 * 768 * np.pi ** 2 * (4 * np.pi - 3 * 3 ** .5) / np.sinh(np.pi * s0) ** 2 / 6
    print('K_max=%.1f, C_max=%.2f' % (Kmax, Kmax / 6))
    e = np.linspace(1.5, 6, 46); v = [K(2, x, 300.) / Kmax for x in e]; i = int(np.argmax(v)); print('J=2: largest rate %.4f at E=%.1f' % (v[i], e[i]))
    print('J=1,3,4 at E=1,10:', [[round(K(J, x, 300.) / Kmax, 5) for x in (1., 10.)] for J in (1, 3, 4)])
    # position of the minimum: C(cut) = C_max sin^2(s0 ln(cut/b))
    cs = np.exp(np.linspace(np.log(200), np.log(200 * np.exp(np.pi / s0)), 25)); c = [K(0, .003, x) / 6 for x in cs]
    print('threshold C over one period: min %.3f max %.3f' % (min(c), max(c)))
    print('finite range: rho, kb^2, unitarity below the threshold, independence of the path')
    for r in (.001, .1, .3, .36): kb = poles(r)[0]; print('  %g %.4f' % (r, kb * kb), '%.1e' % max(abs(abs(Sr(J, -.5 * kb * kb, r, .1)) - 1) for J in range(4)), [np.round(Sr(0, x, r, .3, phi=f), 5) for x, f in ((1., .3), (1., .5), (8., .2), (8., .4))])
    print('largest C at the threshold for rho=.3607, and 3 places where the integrals are cut')
    for L in (3.6, 4.2, 4.6): print('  %.1f  %.2f' % (L, max(144 * 3 ** .5 * np.pi ** 2 * (1 - abs(Sr(0, .02, .3607, h, L)) ** 2) / .02 ** 2 / 6 for h in np.tan(np.linspace(-1.55, 1.55, 201)) * .5)))
