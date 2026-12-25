"""Coordinates for the pictures of the paper, from the results of the other programs. Each line is: name, and then the points."""
import json, os
import numpy as np
import isotopes as I
from price import tab, DQ
from recombination import C
from cooling import path
here = I.here
def pt(name, x, y, k=3): print(name, ' '.join('(%.4g,%.*g)' % (a, k, b if abs(b) > 1e-9 else 0) for a, b in zip(x, y)), flush=True)
load = lambda f: json.load(open(os.path.join(here, f)))
if __name__ == '__main__':
    # price against a: x = log10 a, y = log10 price
    for tau in (4., 56.):
        for mode in ('leave', 'stay'): v = [(a, p) for t, a, m, p in load('scan.json') if t == tau and m == mode]; pt('scan%g%s' % (tau, mode), np.log10([a for a, p in v]), np.log10([p for a, p in v]))
    # efficiency for eps Q = 1e-5 when the density is kappa times the best one
    q, g, w, k, ct = tab
    def e(z): X = 32 * np.pi * (3 ** .5 * z) ** (2 / 3) / (1e-5 * DQ) ** (1 / 3); return ((g * q * X - 1 - k * w * z) / (q * X + 1 + w * z)).max()
    zz = np.linspace(1, 2.5, 1501); zb = zz[np.argmax([e(z) for z in zz])]; K = np.log10([.05, .1, .2, .3, .5, .7, 1, 1.5, 2, 3, 5, 7, 10]); pt('efficiency', K, [e(zb * 100 ** t) for t in K], 4)
    # the forbidden region: x = log10 D, y = log10 eps
    D = np.linspace(-4, 3, 36); pt('forbidden', D, np.log10(64 * np.pi ** 5 / 3 * (1 + 10 ** D) ** 3 / 10 ** D), 4)
    s = load('selfsimilar.json')
    for n in ('shape20', 'shape0.03', 'shape1'): f = np.array(s[n]); x = (np.arange(len(f)) + .5) / len(f); X = np.linspace(0, 1, 21); pt(n, X, np.exp(np.interp(X, np.r_[0, x, 1], np.r_[0, np.log(f), 1.5 * np.log(f[-1]) - .5 * np.log(f[-2])])))
    pt('heat', [a for a, b, c in s['heat']], [b for a, b, c in s['heat']]); pt('heatexp', [a for a, b, c in s['heat'] if 0 < c < 1.7], [c for a, b, c in s['heat'] if 0 < c < 1.7])
    # a against the mass
    from phase import M, ab, fr
    ph = 41 + fr(308.5, 40); af = lambda A: ab(40) / M[40] ** .25 * A ** .25 * (1 - np.tan(np.pi * (ph * np.sqrt(A / M[40]) - 1 / 8)))
    pole = [M[40] * ((k + 5 / 8) / ph) ** 2 for k in range(40, 45)]; pt('poles', pole, [0] * 5, 1)
    for j, (lo, hi) in enumerate(zip([39.3] + pole, pole + [48.4])):
        A = np.linspace(lo, hi, 4001)[1:-1]; v = af(A); ok = abs(v) < 2300; A, v = A[ok], v[ok]
        l = np.r_[0, np.cumsum(np.hypot(np.diff(A) * 1.42, np.diff(v) * .0019))]; i = np.unique(np.searchsorted(l, np.linspace(0, l[-1], 26))); print('branch%d' % j, ' '.join('(%.3f,%.0f)' % t for t in zip(A[i], v[i])))
    X = np.linspace(np.log10(4), 2, 41); R = np.linspace(0, .45, 16); CM = np.array([I.get(r)[5] for r in R]); b = 4 * np.pi / I.G14 ** 2 / 10 ** X; rr = I.G14 ** 4 / 6 / np.pi ** 2 * b * (1 - 2 * b + 2 * b * b)
    for n, q in zip(('Cmodel', 'Czero', 'Cexp'), I.minima): pt(n, X, [I.C0(I.equiv(10 ** t, q)) for t in X] * np.interp(rr, R, CM) / I.Cmax)
    t = np.geomspace(.004, 4, 22)
    for n, x in (('CTmin', 1.), ('CTslope', 2.2), ('CTmax', 4.76)): pt(n, np.log10(t), [C(x, q)[0] for q in t])
    t2 = np.geomspace(.004, .64, 16); r40 = I.erange(*I.iso[40]); pt('CTmin40', np.log10(t2), [C(1., q, 0., r40)[0] for q in t2]); pt('CTmax40', np.log10(t2), [C(4.76, q, 0., r40)[0] for q in t2])
    pt('Crange', R, CM)
    # energy which remains, against the thickness
    if os.path.exists(os.path.join(here, 'remains.json')): r = load('remains.json')
    else:
        from cascade import run
        r = {str(d): [(o, float(run(o, d, 2.2)[0])) for o in (.1, .3, .7, 1, 1.5, 2, 3, 4, 5, 7, 10)] for d in (.05, .1, .2)}; json.dump(r, open(os.path.join(here, 'remains.json'), 'w'))
    for d in r: pt('remains%s' % d, [a for a, b in r[d]], [b for a, b in r[d]])
    # paths: x = log10 Q, y = log10 N/N0
    o = load('isotopes.json')
    for n, key in (('path40', '4 40 zero range 0 leave'), ('path46', '4 46 largest 0 leave'), ('path46slow', '56 46 experiments 0.2 leave')): r = np.array(o[key][2])[::4]; pt(n, np.log10(r[:, 0]), np.log10(r[:, 1]))
    # log10 f(E) on the path of 46Ca, 4 s, largest C, at 3 values of Q
    mm, a = I.iso[46]; m = mm * I.u; al = a * I.a0; c = o['4 46 largest 0 leave'][1]; Eb = I.hb ** 2 / (m * al * al) * I.binding(mm, a); L = np.log(1.6467556546615107 / 2e-4)
    for n, Q in (('f1', 2e-3), ('f2', .1), ('f3', 1.6467)):
        l = np.log(Q / 2e-4) / L; d = [c[0], c[1] * l, c[2], c[3] * l]; v, rec, f = path(m, al, 4., Eb, I.table(I.peak, 0., I.erange(mm, a)), 'leave', d, Q1=Q, M=128, rho=I.erange(mm, a)); x = (np.arange(128) + .5) / 128; f0 = 1.5 * f[0] - .5 * f[1]; X = np.linspace(0, 1, 21)
        pt(n, X, np.log10(np.exp(np.interp(X, np.r_[0, x, 1], np.log(np.r_[f0, f, f[-1] ** 1.5 / f[-2] ** .5])))))
