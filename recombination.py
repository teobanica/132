"""The recombination coefficient at nonzero temperature, for the effective range rho=r_e/a. L3 = 3 C(T) hbar a^4/m, C(T) = <K>/6, mean value with weight E^2 exp(-E/kT).
J=0 depends on a/a_+, by S = s22 + s12^2 u/(1-s11 u), u = exp(2i s0 ln(a/a_+) - 2 eta), where eta is for the deep molecules."""
import json, os, sys
import numpy as np
from scipy.optimize import least_squares
from atomdimer import S, Sr, K, s0, cut, poles
here = os.path.dirname(os.path.abspath(__file__)); name = os.path.join(here, 'recombination.json')
Cmax = 768 * np.pi ** 2 * (4 * np.pi - 3 * 3 ** .5) / np.sinh(np.pi * s0) ** 2 / 6
F0 = 144 * 3 ** .5 * np.pi ** 2


def tables():
    E = np.concatenate([np.geomspace(.004, .2, 22), np.linspace(.25, 3, 28), np.geomspace(3.2, 200, 36)])
    # b with C(cut) = Cmax sin^2(s0 ln(cut/b)) at the threshold
    e0 = .0015; cs = 200 * np.exp(np.arange(24) / 24 * np.pi / s0); c = np.array([K(0, e0, x) / 6 for x in cs])
    A = np.c_[np.ones(24), np.cos(2 * s0 * np.log(cs)), np.sin(2 * s0 * np.log(cs))]; p = np.linalg.lstsq(A, c, rcond=None)[0]
    b = np.exp((np.arctan2(-p[2], -p[1])) / (2 * s0)); tab = []
    # 3 values of the cut give s22, s12^2, s11
    for x in E:
        cu = [b * np.exp((np.pi * m + t) / s0) for m, t in ((3, .3), (3, 1.35), (3, 2.4))]; u = [np.exp(2j * s0 * np.log(q / b)) for q in cu]; v = [S(0, x, q) for q in cu]
        # v(1-s11 u) = s22 (1-s11 u) + s12^2 u : v = X + Y u + Z u v
        X, Y, Z = np.linalg.solve(np.array([[1, a, a * w] for a, w in zip(u, v)]), np.array(v)); tab.append((X, Y + X * Z, Z))
    hi = [sum(K(J, x, 300.) for J in range(1, 13)) for x in E]
    d = dict(b=b, E=list(E), s22=[[t[0].real, t[0].imag] for t in tab], s12s=[[t[1].real, t[1].imag] for t in tab], s11=[[t[2].real, t[2].imag] for t in tab], high=hi, fit=[float(q) for q in p])
    json.dump(d, open(name, 'w')); return d


d = json.load(open(name)) if os.path.exists(name) else tables()
E = np.array(d['E']); cx = lambda k: np.array([a + 1j * b for a, b in d[k]]); s22, s12s, s11, high = cx('s22'), cx('s12s'), cx('s11'), np.array(d['high'])


zero = (E, s22, s12s, s11, high); memo = {0.: zero + (Cmax, 0.)}


def phase(rho):
    """for the constant H: (H0, al, be) with C(H) = C_max sin^2 t at the threshold, tan t = al h/(1+be h), h=H-H0; and C_max"""
    e0 = .003; f = lambda H: F0 * (1 - abs(Sr(0, e0, rho, H)) ** 2) / e0 ** 2 / 6; Hs = np.tan((np.arange(40) + .5) / 40 * np.pi - np.pi / 2) * 3 / cut(rho) ** 2; c = np.array([f(H) for H in Hs])
    def model(p, H): h = H - p[0]; t = p[1] * h; return p[3] * t * t / (t * t + (1 + p[2] * h) ** 2)
    best = None
    for i in np.argsort(c)[:3]:
        j = int(np.argmax(c))
        for al in (.3, 1., 3., 10.): z = least_squares(lambda p: (model(p, Hs) - c) / c.max(), (Hs[i], al * cut(rho) ** 2 / 3, -1 / (Hs[j] - Hs[i] + 1e-9), c.max()), x_scale=(abs(Hs[i]) + .01, 1., 1., 10.)); best = z if best is None or z.cost < best.cost else best
    return best.x, np.abs(model(best.x, Hs) - c).max()


def finite(rho, sign=1):
    """the same functions of E, for the effective range rho"""
    p, err = phase(rho); kb = poles(rho)[0]; L = cut(rho); top = .75 * (.8 * L) ** 2 - kb * kb; e = np.r_[np.geomspace(.004, .2, 14), np.geomspace(.25, top, 46)]; out = []; hi = []
    ts = np.array([.3, 1.35, 2.4]); u = np.exp(2j * ts); Hs = [p[0] + np.tan(sign * t) / (abs(p[1]) - np.sign(p[1]) * p[2] * np.tan(sign * t)) * np.sign(p[1]) for t in ts]
    for x in e:
        v = np.array([Sr(0, x, rho, H) for H in Hs]); X, Y, Z = np.linalg.solve(np.array([[1, a, a * w] for a, w in zip(u, v)]), v); out.append((X, Y + X * Z, Z)); hi.append(sum(F0 * (2 * J + 1) * (1 - abs(Sr(J, x, rho)) ** 2) / x ** 2 for J in range(1, 13)))
    o = np.array(out); return e, o[:, 0], o[:, 1], o[:, 2], np.array(hi), p[3], err


def get(rho):
    """the functions for rho, from the file finite.json if they are there; the good sign is the one for which s11 is small at the threshold"""
    r = round(float(rho), 5); f = os.path.join(here, 'finite.json')
    if r not in memo:
        old = json.load(open(f)) if os.path.exists(f) else {}
        if str(r) not in old:
            v = finite(r)
            if abs(v[3][0]) > .1: v = finite(r, -1)
            old = json.load(open(f)) if os.path.exists(f) else {}; old[str(r)] = [list(v[0])] + [[[z.real, z.imag] for z in w] for w in v[1:4]] + [list(v[4]), float(v[5]), float(v[6])]; json.dump(old, open(f, 'w'))
        v = old[str(r)]; memo[r] = (np.array(v[0]), *[np.array(w)[:, 0] + 1j * np.array(w)[:, 1] for w in v[1:4]], np.array(v[4]), v[5], v[6])
    return memo[r]


def rates(x, eta=0., rho=0.):
    """K_shallow(E), K_deep(E) for x = a/a_+"""
    E, s22, s12s, s11, high = get(rho)[:5]; u = np.exp(2j * s0 * np.log(x) - 2 * eta); D = 1 - s11 * u; de = 1 - np.exp(-4 * eta); a12 = abs(s12s)
    deep = F0 / E ** 2 * de * (1 - abs(s11) ** 2 - a12) / abs(D) ** 2
    return F0 / E ** 2 * (1 - abs(s22 + s12s * u / D) ** 2 - de * a12 / abs(D) ** 2) + high, deep


def C(x, t, eta=0., rho=0.):
    """(shallow, deep) parts of C at the temperature t, in units of hbar^2/ma^2"""
    E = get(rho)[0]; sh, de = rates(x, eta, rho); t = max(t, .004)
    e = np.linspace(0, min(25 * t, max(200., E[-1])), 4001)[1:]; w = e ** 2 * np.exp(-e / t); w /= w.sum()
    return tuple(float((np.interp(np.log(e), np.log(E), y) * w).sum() / 6) for y in (sh, de))


if __name__ == '__main__':
    print('b=%.4f, C_max=%.3f, fit' % (d['b'], Cmax), np.round(d['fit'], 3))
    print('max |s11|, |s22| at the threshold:', abs(s11[0]), abs(s22[0]))
    for eta in (0, .1): print('eta=%g' % eta, 'threshold deep', C(1., .005, eta)[1], 16.84 * (1 - np.exp(-4 * eta)))
    print('C at temperature kT/E_b, for a/a_+ = 1 (minimum), 2.2, 4.76 (maximum)')
    for t in (.001, .01, .03, .1, .2, .4, .64, 1, 2): print('  %.3f' % t, ['%.2f' % C(x, t)[0] for x in (1, 2.2, np.exp(np.pi / 2 / s0))])
    print('test: the same for rho=.002, from the equation with the effective range')
    for t in (.01, .1, .64): print('  %.3f' % t, ['%.2f' % C(x, t, 0., .002)[0] for x in (1, 2.2, np.exp(np.pi / 2 / s0))])
    print('rho, largest C at zero temperature, 67.12(1-2 rho), error of the law sin^2, and C at kT/E_a=.64 for a/a_+ = 1, 4.76')
    for r in (.05, .1, .15, .2, .25, .3, .35, .4): v = get(r); print('  %.2f  %.2f  %.2f  %.1e ' % (r, v[5], Cmax * (1 - 2 * r), v[6]), ['%.2f' % C(x, .64, 0., r)[0] for x in (1, np.exp(np.pi / 2 / s0))], flush=True)
