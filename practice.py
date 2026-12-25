"""Practical numbers: Ca46 with a density which is not too small, gravity, thickness of the clouds, and the experiments with Ca40."""
from multiprocessing import Pool
import numpy as np
from scipy.optimize import brentq
from scipy.special import erfc
import isotopes as I
from cooling import Qc


def trap(Q, N, T): w = (Q / N) ** (1 / 3) * I.kB * T / I.hb; return w / 2 / np.pi, 9.81 / w ** 2 * 1e3


def clouds(A, rec):
    """largest number of atoms at the end, such that on the whole path the thickness is at most 1: for the cross section 6 pi a^2,
    and for the evaporated atoms, with their cross section, where the energy in the center of mass is half of the depth"""
    m, a = I.iso[A][0] * I.u, I.iso[A][1] * I.a0; r = np.array(rec); Ea = I.hb ** 2 / (m * a * a); e = r[:, 9] / 2 / Ea; s = 8 / 6 / ((1 - I.erange(*I.iso[A]) * e / 2) ** 2 + e); f = r[-1, 1] / r[:, 1] / (27 * np.pi ** 3 * a ** 6 * r[:, 2] ** 2); return f.min(), (f / s ** 3).min()


def hit(chi):
    """probability of a collision for an atom which is born in a Gaussian cloud with the weight n^3"""
    t = (np.arange(400) + .5) / 400; z = np.linspace(-5, 5, 801); A = np.exp(-z * z / 2) / np.sqrt(2 * np.pi) * (z[1] - z[0])
    return 1 - (3 * t[:, None] ** 2 * np.exp(-chi * t[:, None] * erfc(z / 6 ** .5)) * A).sum() / 400


if __name__ == '__main__':
    out = I.json.load(open(I.os.path.join(I.here, 'isotopes.json')))
    print('46Ca, optimal paths: price, time, atoms at the end for thickness 1 (6 pi a^2, evaporated atoms), and for 50000 atoms: frequency (Hz), sag (mm)')
    for k, (v, c, r) in out.items():
        if k.split()[1] == '46' and k.endswith('leave'): q = r[-1]; print('  %-32s %.1f  %.1f s  %.1e %.1e  %.1f Hz %.2f mm' % (k, v, q[6], *clouds(46, r), *trap(Qc, 5e4, q[3])))
    print('40Ca, 42Ca, 44Ca: the same for the largest C'); [print('  %-32s' % k, '%.1e %.1e  %.1f Hz %.3f mm' % (*clouds(int(k.split()[1]), r), *trap(Qc, 5e4, r[-1][3]))) for k, (v, c, r) in out.items() if 'largest' in k and k.endswith('leave') and k.split()[1] != '46']
    keys = [(n, c, mode) for n in (3e11, 1e12) for c in I.cases(46) for mode in ('leave', 'stay')]
    with Pool(2) as p: res = p.map(I.cool, [(*I.iso[46], x, e, 56., mode, dict(nmin=n * 1e6)) for n, (_, x, e), mode in keys], chunksize=1)
    print('46Ca, 56 s, density at least n (per cm^3): price, time, T (nK), frequency and sag for 50000 atoms, atoms for thickness 1')
    for (n, c, mode), (v, z, r) in zip(keys, res): q = r[-1]; print('  %.0e %-11s eta=%.1f %-5s  %.1f  %.2f s  %.0f nK  %.1f Hz %.2f mm  %.1e %.1e' % (n, c[0], c[2], mode, v, q[6], q[3] * 1e9, *trap(Qc, 5e4, q[3]), *clouds(46, r)))
    print('40Ca, 4 s, from Q=2e-4 and 7.6e-4, zero range estimate')
    x = I.equiv(308.5 / I.rvdw(39.9626), 'zero range')
    for Q0 in (2e-4, 7.6e-4): print('  %.1e' % Q0, ['%.1f' % I.cool((*I.iso[40], x, 0., 4., mode, dict(Q0=Q0)))[0] for mode in ('leave', 'stay')])
    n, T = 3.7e12, 22e-6; print('n lambda^3 for 3.7e12 cm^-3 and 22 uK: %.1e' % (n * 1e6 * (2 * np.pi * I.hb ** 2 / (I.iso[40][0] * I.u * I.kB * T)) ** 1.5))
    print('46Ca atoms if the trap takes 5e6 atoms of 40Ca: natural %.0f, 30 per cent %.1e' % (5e6 * .00004 / .96941, 5e6 * .3 / .96941))
    print('collision of an atom born with the weight n^3: probability %.4f for thickness log 2, 1/2 for thickness %.3f' % (hit(np.log(2)), brentq(lambda c: hit(c) - .5, .1, 4)))
    s = np.sqrt(I.kB * 1e-6 / I.iso[40][0] / I.u) / (3282 * 3220 * 638) ** (1 / 3); a = 308.5 * I.a0; print('40Ca, 1 uK, 200000 atoms: thickness for the density 1e13 cm^-3 %.2f, for the density of 200000 atoms %.2f' % tuple(6 * np.pi * a * a * n * np.sqrt(np.pi / 2) * s for n in (1e19, 2e5 / (2 * np.pi) ** 1.5 / s ** 3)))
    from cascade import run
    print('energy which remains there, for depth 7 kT, a/a_+ = 1, 2.2, 4.76, 10:', [[round(float(run(o, 7 / 76.7, x)[0]), 3) for o in (.5, 1.4)] for x in (1.0001, 2.2, 4.76, 10)])
    from phase import fr, M, ab
    ph = 41 + fr(308.5, 40); mu = 2 * M[40] * M[46] / (M[40] + M[46]); print('Phi(Ca40)/pi=%.4f; pair 40-46: mass %.2f, a=%.0f' % (ph, mu, .955978 * I.rvdw(mu) * (1 - np.tan(np.pi * (ph * np.sqrt(mu / M[40]) - 1 / 8)))))
