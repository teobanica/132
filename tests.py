"""Tests of cooling.c: the rate of evaporation with a cross section which depends on the energy, against a direct integration over 2 atoms,
the equilibrium with Bose factors, and the dependence of the price on the number of cells and on the statistics."""
import json, os
import numpy as np
import isotopes as I
from cooling import collide, path


def direct(eta, t, rho=0., n=60):
    """evaporation rate for the cross section 1/((1-rho k^2/2)^2+k^2), a=1, over the one for 1, t = kT/E_a. Two atoms below the depth eta, at the same point with potential
    energy u, with energies u+(p+x)/2 +- sqrt(p x) cos, where p, x are the kinetic energies of the center of mass and of the relative motion. All energies over kT."""
    r, w = np.polynomial.legendre.leggauss(n); r, w = (1 + r) / 2, w / 2; x = 2 * eta * r[:, None, None] ** 2; u = (eta - x / 2) * r[None, :, None] ** 2
    d = 2 * (eta - u); lo, hi = (np.sqrt(d) - np.sqrt(x)) ** 2, d - x; p = lo + (hi - lo) * r[None, None, :]; A = (d - p - x) / (2 * np.sqrt(p * x))
    W = w[:, None, None] * r[:, None, None] * w[None, :, None] * r[None, :, None] * (eta - x / 2) * w[None, None, :] * (hi - lo) * np.sqrt(u * p) * x * A * (1 - A) * np.exp(-2 * u - p - x)
    return (W / ((1 - rho * t * x / 2) ** 2 + t * x)).sum() / W.sum()


if __name__ == '__main__':
    print('depth, kT/E_a: rate of evaporation over the one for constant cross section, kinetic equation (128 cells) and direct integration')
    x = (np.arange(128) + .5) / 128
    for e in (6., 7.5, 9.):
        f = np.exp(-e * x); o = collide(f)[1][0]; [print('  %g, r_e/a=%g' % (e, r), [(t, round(float(collide(f, t * e, 0, r)[1][0] / o), 5), round(float(direct(e, t, r)), 5)) for t in ((.05, 1., 22.4) if r < .3 else (.05, .48))]) for r in (0., .0775, .361)]
    f = 1 / (np.exp(20 * x + .2) - 1); print('Bose-Einstein distribution, largest change %.1e, for terms of size %.1e' % (abs(collide(f, .5, 1)[0][:80]).max(), (x * x * f).max()))
    res = json.load(open(os.path.join(I.here, 'isotopes.json'))); print('price with 64, 128, 256 cells, and without the factors 1+f (128 cells)')
    for tau, A, n, x, e in ((4., 40, 'largest', I.peak, 0.), (4., 46, 'largest', I.peak, 0.), (56., 46, 'experiments', I.cases(46)[-1][1], .2)):
        mm, a = I.iso[A]; m = mm * I.u; al = a * I.a0; arg = (m, al, tau, I.hb ** 2 / (m * al * al) * I.binding(mm, a), I.table(x, e, I.erange(mm, a)))
        for mode in ('leave', 'stay'): c = res['%g %d %s %g %s' % (tau, A, n, e, mode)][1]; print('  %g s, Ca%d, %s, %s:' % (tau, A, n, mode), [round(path(*arg, mode, c, M=M, rho=I.erange(mm, a))[0], 2) for M in (64, 128, 256)], round(path(*arg, mode, c, M=128, bose=0, rho=I.erange(mm, a))[0], 2), flush=True)
