"""The bosonic isotopes of calcium with a>0: the constants, and the best cooling with the kinetic equation of cooling.c.
Start at Q = 2e-4 and at most 22 microkelvin, end at Q = 1.647. For each case the 4 numbers which describe the path are optimized."""
import json, os, sys
from multiprocessing import Pool
import numpy as np
from recombination import C, Cmax, s0, get
hb, kB, a0, u = 1.054572e-34, 1.380649e-23, 5.29177e-11, 1.66054e-27; here = os.path.dirname(os.path.abspath(__file__))
C6 = 1.0348e7 / 219474.63 / .529177 ** 6                # atomic units
iso = {40: (39.9626, 308.5), 42: (41.9586, 297.), 44: (43.9555, 399.), 46: (45.9537, 1970.)}
minima = {'model': (1.41, 27.7), 'zero range': (2.05, 46.5), 'experiments': (2.50, 39.3)}  # of the recombination, in van der Waals lengths
peak = float(np.exp(np.pi / 2 / s0)); G14 = 3.625609908221908


def rvdw(m): return .5 * (m * 1822.888 * C6) ** .25


def binding(m, a):
    """energy of the shallow molecule over hbar^2/ma^2, for van der Waals forces (Gribakin-Flambaum, Gao)"""
    b = 4 * np.pi / G14 ** 2 * rvdw(m); g1 = G14 ** 4 / 6 / np.pi ** 2 - 2; g2 = 1.25 * g1 ** 2 - 2; e = b / (a - b); return (a / (a - b)) ** 2 * (1 + g1 * e + g2 * e * e)


def erange(m, a):
    """effective range over a, for van der Waals forces (Flambaum, Gribakin and Harabati)"""
    b = 4 * np.pi / G14 ** 2 * rvdw(m) / a; return G14 ** 4 / 6 / np.pi ** 2 * b * (1 - 2 * b + 2 * b * b)


def equiv(y, name):
    """for y = a/r the number a/a_+ to be used in the zero range formula: the phase grows by pi between the 2 minima, and as s0 ln a after the second one"""
    b, c = minima[name]; return float(np.exp(np.pi / s0 * np.log(y / b) / np.log(c / b)) if y < c else y / c * np.exp(np.pi / s0))


def table(x, eta, rho=0.):
    l = np.linspace(np.log(1e-3), np.log(60), 80); v = np.array([C(x, np.exp(q), eta, rho) for q in l]); t = v.sum(1); return np.array([v[:, 0], t, np.gradient(np.log(t), l)]), l[0], l[1] - l[0]


def C0(x, eta=0., rho=0.): return get(rho)[5] / Cmax * C00(x, eta)


def C00(x, eta): return Cmax * np.exp(-2 * eta) * (np.sin(s0 * np.log(x)) ** 2 + np.sinh(eta) ** 2) + 16.84 * (1 - np.exp(-4 * eta))


def cool(job):
    """job = (mass, a in Bohr radii, a/a_+, eta_*, lifetime, mode, options)"""
    from cooling import best
    mm, a, x, eta, tau, mode, kw = job; m = mm * u; al = a * a0; Eb = hb ** 2 / (m * al * al) * binding(mm, a)
    rho = erange(mm, a); c, (v, rec, f) = best(m, al, tau, Eb, table(x, eta, rho), mode, rho=rho, start=(8., -.5, .2, 0.) if mode == 'leave' else (8.5, -2.5, 0., .3), **kw); return v, list(c), rec.tolist()


def atoms(a, rec):
    """atoms at the end for a cloud of thickness 1, at the end, and if the thickness is at most 1 on the whole path"""
    r = np.array(rec); N = 1 / (27 * np.pi ** 3 * (a * a0) ** 6 * r[:, 2] ** 2); return N[-1], (N * r[-1, 1] / r[:, 1]).min()


def cases(A):
    v = [('largest', peak, 0.)] + [(q, equiv(iso[A][1] / rvdw(iso[A][0]), q), e) for q in minima for e in ((0., .2) if A == 46 else (0.,))]
    return v


if __name__ == '__main__':
    print('C6 = %.0f a.u.' % C6)
    for A, (mm, a) in iso.items():
        r = rvdw(mm); m = mm * u; al = a * a0; Ea = hb ** 2 / (m * al * al * kB) * 1e6; rho = erange(mm, a); Cm = get(rho)[5]; z = [[C0(equiv(a / r, q), e, rho) for q in minima] for e in (0, .2)]
        print('Ca%d r_e/a=%.4f largest C=%.2f r=%.1f a/r=%.1f E_a=%.1f uK, E_b/E_a=%.3f, E_b=%.2f uK, sqrt(hbar/(m Gamma)) for 4 s = %.0f um, C at T=0 for the 3 estimates (model, zero range, experiments), eta=0:' % (A, rho, Cm, r, a / r, Ea, binding(mm, a), Ea * binding(mm, a), np.sqrt(hb / m * 4) * 1e6), np.round(z[0], 1), 'eta=.2:', np.round(z[1], 1), ' eps for the largest C at 4, 56 s: %.1e %.1e' % tuple(Cm ** 2 * al ** 2 * m / hb / t for t in (4, 56)))
    print('measured for Ca40: 1.601(7) MHz = %.2f uK' % (6.62607e-34 * 1.601e6 / kB * 1e6))
    print('Ca40 at 29 uK: C(T) and L3 in 1e-27 cm^6/s, for the 3 estimates, 3 or 2 lost atoms')
    m, a = iso[40][0] * u, iso[40][1] * a0; Ea = hb ** 2 / (m * a * a * kB); unit = hb / m * a ** 4 * 1e12
    r40 = erange(*iso[40]); w = [sum(C(np.exp(q / s0), 29e-6 / Ea, 0., r40)) for q in np.linspace(0, np.pi, 181)]; print('   for all the phases: C(T) between %.1f and %.1f, zero range %.1f and %.1f' % (min(w), max(w), C(1., 29e-6 / Ea)[0], C(peak, 29e-6 / Ea)[0]))
    for q in minima: v = sum(C(equiv(308.5 / rvdw(iso[40][0]), q), 29e-6 / Ea, 0., r40)); print('   %s: C(T)=%.1f  L3=%.1f  %.1f' % (q, v, 3 * v * unit * 1e27, 2 * v * unit * 1e27))
    print('   measured 3.5 means C=%.1f with 3 atoms, %.1f with 2;  kT/E_a=%.2f' % (3.5e-27 / unit / 3, 3.5e-27 / unit / 2, 29e-6 / Ea), flush=True)
    keys = [(tau, A, *c, mode) for tau in (4., 56.) for A in iso for c in cases(A) for mode in ('leave', 'stay')]
    for A in iso: get(erange(*iso[A]))
    with Pool(2) as p: res = p.map(cool, [(*iso[A], x, e, tau, mode, {}) for tau, A, n, x, e, mode in keys], chunksize=1)
    out = {'%g %d %s %g %s' % (tau, A, n, e, mode): r for (tau, A, n, x, e, mode), r in zip(keys, res)}; json.dump(out, open(os.path.join(here, 'isotopes.json'), 'w'))
    for i in range(0, len(keys), 2):
        tau, A, n, x, e, mode = keys[i]; (v, c, r), (v2, c2, r2) = res[i:i + 2]; q = r[-1]
        if i in (0, len(keys) // 2): print('\ntau = %g s; N0/N if the products leave, and if their energy stays | time; at the end: n (cm^-3), T (nK), depth, f(0), C | atoms for thickness 1, at the end and on the whole path | the 4 numbers of the path' % tau)
        print('Ca%d %-11s eta=%.1f | %5.1f %6.1f | %5.1f s  %.1e %4.0f %.1f %.1f C=%.1f | %.1e %.1e |' % (A, n, e, v, v2, q[6], q[2] / 1e6, q[3] * 1e9, q[4], q[5], q[7], *atoms(iso[A][1], r)), np.round(c, 2), np.round(c2, 2))
