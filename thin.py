"""Ca46 for 56 s, with 50000 atoms at the end, such that on the whole path the evaporated atoms leave the cloud without collisions:
the thickness for their cross section is at most 1. The cheapest path of this kind, for the predicted recombination."""
from multiprocessing import Pool
import numpy as np
from scipy.optimize import minimize
import isotopes as I
from cooling import path, Qc
from practice import clouds, trap


def run(job):
    x, eta, mode, N = job; mm, a = I.iso[46]; m = mm * I.u; al = a * I.a0; rho = I.erange(mm, a); arg = (m, al, 56., I.hb ** 2 / (m * al * al) * I.binding(mm, a), I.table(x, eta, rho), mode)
    def cost(c, M=48):
        if not 4 < c[0] < 14 or not 4 < c[0] + c[1] < 14 or abs(c[2]) > 7 or abs(c[2] + c[3]) > 7: return 50.
        v, r, f = path(*arg, c, M=M, rho=rho); return np.log(v) + 3 * max(np.log(N / clouds(46, r)[1]), 0) if v > 0 else 20 - np.log(max(-v, 1e-9))
    s = np.array((7.5, 0., -2., 1.))
    for step in ((1., .5, .8, .8), (-.6, .6, -.5, .7), (.4, -.6, .5, -.8), (-.4, .4, .4, .4)): s = minimize(cost, s, method='Nelder-Mead', options=dict(initial_simplex=np.vstack([s] + [s + d for d in np.diag(step)]), xatol=.03, fatol=2e-3, maxfev=90)).x
    v, r, f = path(*arg, s, M=128, rho=rho); return v, list(s), r.tolist()


if __name__ == '__main__':
    print('price, time, n (per cm^3) at the start and at the end, T at the start (uK) and at the end (nK), frequency (Hz) and sag (mm) at the end, atoms for thickness 1')
    keys = [(c, mode) for c in I.cases(46)[1:] for mode in ('leave', 'stay')]
    with Pool(2) as p: res = p.map(run, [(c[1], c[2], mode, 5e4) for c, mode in keys], chunksize=1)
    for (c, mode), (v, s, r) in zip(keys, res): q = r[-1]; print('  %-11s eta=%.1f %-5s %.1f  %.1f s  %.1e %.1e  %.2f %.1f  %.1f %.1f  %.1e' % (c[0], c[2], mode, v, q[6], r[0][2] / 1e6, q[2] / 1e6, r[0][3] * 1e6, q[3] * 1e9, *trap(Qc, 5e4, q[3]), clouds(46, r)[1]), np.round(s, 2), flush=True)
