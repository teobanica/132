"""The price of cooling, P = -dlnN/dlnQ, at the best density and depth, as a function of y1 = eps Q and y2 = beta C Q.
The energies have the distribution D exp(-E/kT), cut at the depth eta kT of the trap, with exact averages, and Q = 27 N^4 (hbar omega)^3/E^3."""
import numpy as np
from scipy.special import gammainc as Pg


def shape(e):
    """q, g: rate of evaporation over n s v, and growth of Q per evaporated atom; w: 3-body loss over L3 n^2/3^1.5,
    k: loss of Q per atom lost by recombination; ct: energy per atom over kT. Here n = D/lambda^3"""
    p3, p4, p5 = Pg(3, e), Pg(4, e), Pg(5, e); V = e - 4 * p4 / p3; ct = 3 * p4 / p3; q = np.exp(-e) * V; g = 3 * (e + 1 - p5 / p3 / V) / ct - 4
    s = (np.arange(2000) + .5) / 2000 * np.sqrt(e); x = s * s; W = 2 * x; n = Pg(1.5, e - x) * np.exp(-x); K = x + 1.5 * Pg(2.5, e - x) / np.maximum(Pg(1.5, e - x), 1e-300)
    N3 = (n ** 3 * W).sum(); w = 3 ** 1.5 * N3 / (n * W).sum(); return q, g, w, 4 - 3 * (n ** 3 * W * K).sum() / N3 / ct, ct


eta = np.arange(1.2, 16, .05); tab = np.array([shape(e) for e in eta]).T; DQ = (Pg(4, eta) ** 3 / Pg(3, eta) ** 4)      # D/Q


def best(y1, y2=0., z=np.linspace(.2, 4, 191)):
    """1/P, and the ratio 3-body/background, the depth, and the ratio X = n s v/background; z = L3 n^2/(3^1.5 Gamma)"""
    q, g, w, k, ct = tab; z = z[:, None]; X = 32 * np.pi * (3 ** .5 * z) ** (2 / 3) / (y1 * DQ) ** (1 / 3)
    heat = y2 * DQ * X / (64 * 3 ** .5 * np.pi ** 2) * w / ct; r = (g * q * X - heat - 1 - k * w * z) / (q * X + 1 + w * z)
    i = np.unravel_index(np.argmax(r), r.shape); return r[i], z[i[0], 0] * w[i[1]], eta[i[1]], k[i[1]]


if __name__ == '__main__':
    print('depth: q, g, w, k, energy'); [print('  %g' % e, np.round(shape(e), 4)) for e in (3, 5, 7, 10)]
    print('eps Q   price   3-body/background  2(1+P)/(1+kP)   depth')
    for y in 10. ** np.arange(-9, 1): e, z, et, k = best(y, z=np.linspace(.8, 2.4, 1601)); print('%.0e  %.3f  %.3f  %.3f  %.2f' % (y, 1 / e, z, 2 * (1 + e) / (k + e), et))
