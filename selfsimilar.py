"""Self-similar states of the kinetic equation: tests, the limits c(r) for the growth, the price P, and some shapes."""
import json, os
import numpy as np
from scipy.optimize import minimize_scalar
from price import best, shape
from cooling import collide, steady, cheapest
here = os.path.dirname(os.path.abspath(__file__))


def limit(r, rho=0., D=0., M=192):
    """largest eps D (if rho>0, with 3-body/background fixed by rho), or largest beta C D (if rho=0), for which D grows"""
    lo, hi = 1., 8000. * (1 + D) ** 3; f = None
    for _ in range(26):
        y = (lo * hi) ** .5; v, res, f = steady(*((y, 0.) if rho else (1e-12, y)), r, rho if rho else 1., D, 0, M, f)
        if res[0] > 0: lo = y
        else: hi = y
    return lo


if __name__ == '__main__':
    print('test: evaporation of a truncated exponential, kinetic equation over textbook formula, rate and energy')
    for M in (48, 96, 192):
        for e in (6., 8., 10.):
            x = (np.arange(M) + .5) / M; f = np.exp(-e * x); o = collide(f)[1]; N = (x * x / 2 * f).sum() / M; q, g, w, k, ct = shape(e)
            print('  %d cells, depth %g: %.5f %.5f' % (M, e, o[0] / N * e * e / q, o[1] / o[0] * e / ((g + 4) * ct / 3)))
    print('ramp r: limits of eps D (best density) and of beta C D')
    for r in (.01, .03, .1, .3, 1., 3., 10., 100.):
        h = float(np.exp(minimize_scalar(lambda t: -limit(r, np.exp(t), M=48), bounds=(np.log(4.), np.log(400.)), method='bounded', options=dict(xatol=.05)).x)); print('  %g  %.0f (%.3g)  %.1f' % (r, limit(r, h), h, limit(r)), flush=True)
    print('limits %.1f %.1f' % (64 * np.pi ** 5 / 3, 96 * np.pi ** 3 / 7))
    print('with Bose factors, r=100: eps D/(1+D)^3'); print(' ', [(D, round(limit(100., 4.5, D, 96) / (1 + D) ** 3)) for D in (.1, .5, 3.)])
    out = dict(y=[], heat=[]); s = (-10., 8.6); print('eps Q, price: kinetic equation, truncated exponential, 3-body/background')
    for y in 10. ** np.arange(-6, 2):
        s, (v, res, f) = cheapest(y, 0., tuple(s)); out['y'].append((y, v)); print('  %.0e  %.4f  %.4f  %.3f' % (y, v, 1 / best(y)[0], res[2]), flush=True)
    s = (-10., 8.6); print('beta C Q, price for eps Q=1e-9: kinetic equation, truncated exponential')
    for y in (1., 2., 5., 10., 20., 30., 40., 60., 80., 110., 140., 200.):
        s, (v, res, f) = cheapest(1e-9, y, tuple(s)); e = best(1e-9, y)[0]; out['heat'].append((y, v, 1 / e if e > 0 else -1)); print('  %g  %.4f  %.4f' % out['heat'][-1], flush=True)
        if y == 20.: out['shape20'] = list(f)
    for r in (.03, 1.): out['shape%g' % r] = list(steady(1e-12, limit(r, M=96), r, 1., 0., 0, 128)[2])
    json.dump(out, open(os.path.join(here, 'selfsimilar.json'), 'w'))
