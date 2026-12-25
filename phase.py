"""The 6 scattering lengths from one number. For a potential with a van der Waals tail a = abar (1 - tan(Phi - pi/8)), abar = 0.95598 r,
and the phase Phi is proportional to sqrt(m). The unknown integer is the number of levels in the potential."""
import numpy as np
from isotopes import rvdw
M = {40: 39.9625909, 42: 41.9586178, 43: 42.9587664, 44: 43.9554815, 46: 45.9536877, 48: 47.9525228}
known = {40: 308.5, 42: 297., 43: 43.7, 44: 399., 46: 1970., 48: -281.}
ab = lambda A: .955978 * rvdw(M[A])
fr = lambda a, A: np.arctan(1 - a / ab(A)) / np.pi + 1 / 8      # Phi/pi modulo 1
if __name__ == '__main__':
    base = fr(308.5, 40); res = []
    for k in range(30, 50):
        ph = base + k; e = 0; row = {}
        for A in known:
            p = ph * np.sqrt(M[A] / M[40]); row[A] = ab(A) * (1 - np.tan(np.pi * (p - 1 / 8))); q = p - fr(known[A], A); e += (q - round(q)) ** 2
        res.append((np.sqrt(e / 5), k, ph, row))
    for e, k, ph, row in sorted(res)[:3]: print('integer %d, Phi/pi=%.3f, error of the phase %.4f:' % (k, ph, e), {A: round(v) for A, v in row.items()})
    e, k, ph, row = min(res); print('number of levels [Phi/pi - 1/8 + 1/2] =', {A: int(np.floor(ph * np.sqrt(M[A] / M[40]) - 1 / 8 + .5)) for A in M})
    # best real phase, near this one
    P = np.linspace(ph - .6, ph + .6, 24001); err = np.zeros_like(P)
    for A in known: q = P * np.sqrt(M[A] / M[40]) - fr(known[A], A); err += (q - np.round(q)) ** 2
    p = P[np.argmin(err)]; print('best phase %.3f, error %.4f' % (p, np.sqrt(err.min() / 6)), {A: round(float(ab(A) * (1 - np.tan(np.pi * (p * np.sqrt(M[A] / M[40]) - 1 / 8))))) for A in M})
    for s in (-.01, .01): print('46Ca if the phase of 46 changes by %g pi:' % s, round(float(ab(46) * (1 - np.tan(np.pi * (fr(1970, 46) + s - 1 / 8))))))
