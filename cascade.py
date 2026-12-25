"""Which part f of the binding energy remains in the gas? The atom (2/3) and the molecule (1/3) fly through a Gaussian cloud and hit atoms at rest.
Units: E_b=1, width of the cloud=1. Thickness O = 6 pi a^2 int n dr from the center. An atom stays if its energy is below the depth d of the trap."""
import json, os, sys
import numpy as np
from atomdimer import S
from recombination import d as tab, s0
rng = np.random.default_rng(46)


def sigma_ad(e, x):
    """cross section atom-molecule, in units of a^2, for a molecule of energy e hitting an atom at rest; x=a/a_+"""
    k2 = 4 * e / 9; k = np.sqrt(k2); cut = tab['b'] * x * np.exp(3 * np.pi / s0); E = .75 * k2 - 1
    return 4 * np.pi / k2 * sum((2 * J + 1) * abs((S(J, E, cut if J == 0 else 300.) - 1) / 2) ** 2 for J in range(4))


def unit(n):
    v = rng.normal(size=(n, 3)); return v / np.linalg.norm(v, axis=1)[:, None]


def run(O, d, x=1., n=40000):
    """mean energy which remains, and mean number of lost atoms (the molecule counts for 2)"""
    eg = np.linspace(.004, 1 / 3, 25); sg = np.array([sigma_ad(e, x) for e in eg])
    n0 = O / (6 * np.pi * np.sqrt(np.pi / 2)); top = max(8 * np.pi, sg.max()) * n0
    r = rng.normal(size=(n, 3)) / np.sqrt(3); u = unit(n)
    # particles: position, velocity (E = m v^2/2 with m=1 or 2), mass
    pos = np.r_[r, r]; m = np.r_[np.ones(n), 2 * np.ones(n)]; v = np.r_[u * np.sqrt(4 / 3), -u * np.sqrt(1 / 3)]; kept = 0.; lost = 0.
    while len(m):
        e = m * (v ** 2).sum(1) / 2; stay = e < d * m
        kept += e[stay].sum(); lost += 2 * (m[stay] == 2).sum(); go = ~stay; pos, v, m, e = pos[go], v[go], m[go], e[go]
        if not len(m): break
        sp = np.linalg.norm(v, axis=1); pos = pos + v / sp[:, None] * rng.exponential(1 / top, len(m))[:, None]
        rr = (pos ** 2).sum(1); out = (rr > 25) & ((pos * v).sum(1) > 0); lost += m[out].sum(); go = ~out; pos, v, m, e, rr = pos[go], v[go], m[go], e[go], rr[go]
        s = np.where(m == 1, 8 * np.pi / (1 + e / 2), np.interp(e, eg, sg)); hit = rng.random(len(m)) < s * n0 * np.exp(-rr / 2) / top
        w = v[hit]; mm = m[hit][:, None]; cm = w * mm / (mm + 1); q = np.linalg.norm(w, axis=1)[:, None] * unit(hit.sum())
        v[hit] = cm + q / (mm + 1); pos = np.r_[pos, pos[hit]]; v = np.r_[v, cm - q * mm / (mm + 1)]; m = np.r_[m, np.ones(hit.sum())]
    return kept / n, lost / n


if __name__ == '__main__':
    print('sigma atom-molecule at 1/3 of E_b, units of a^2, for a/a_+ = 1, 2.2, 4.76, 10:', [round(sigma_ad(1 / 3, x), 1) for x in (1.0001, 2.2, 4.76, 10)], ' atom-atom at 2/3: 6 pi = %.1f' % (6 * np.pi))
    out = {}
    for d in (.05, .2):
        for O in (.1, .2, .5, .693, 1, 2, 3, 5, 10, 20): out['%g %g' % (d, O)] = run(O, d)
        print('depth %g E_b: thickness, f, lost atoms' % d, [(O, round(out['%g %g' % (d, O)][0], 3), round(out['%g %g' % (d, O)][1], 2)) for O in (.1, .2, .5, .693, 1, 2, 3, 5, 10, 20)])
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cascade.json'), 'w'))
    print('other positions of the minimum: a/a_+, depth, (thickness, f, lost atoms)')
    for x in (1.0001, 2.2, 4.76, 10):
        for d in (.05, .1): print('  %.2f %.2f' % (x, d), [(o,) + tuple(round(float(v), 3) for v in run(o, d, x)) for o in (.693, 1.4, 3, 5, 7)])
