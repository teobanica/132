"""The price N0/N of the cooling as a function of a, for an atom with the mass of Ca40 and with the largest recombination."""
import json, os
from multiprocessing import Pool
from isotopes import cool, peak, here, get, erange, a0, u, hb
if __name__ == '__main__':
    aa = (250, 300, 400, 600, 800, 1200, 1600, 2400, 3200, 4800, 6400, 9600, 12800, 25600); keys = [(tau, a, mode) for tau in (4., 56.) for a in aa for mode in ('leave', 'stay')]
    for a in aa: get(erange(39.9626, a))
    with Pool(2) as p: res = p.map(cool, [(39.9626, float(a), peak, 0., tau, mode, {}) for tau, a, mode in keys], chunksize=1)
    json.dump([(*k, r[0]) for k, r in zip(keys, res)], open(os.path.join(here, 'scan.json'), 'w'))
    for i in range(0, len(keys), 2): tau, a, mode = keys[i]; q = res[i][2][-1]; print('tau=%g a=%d  leave %.2f stay %.2f  C_max=%.1f eps=%.1e  n=%.1e T=%.1f nK' % (tau, a, res[i][0], res[i + 1][0], get(erange(39.9626, a))[5], get(erange(39.9626, a))[5] ** 2 * (a * a0) ** 2 * 39.9626 * u / hb / tau, q[2] / 1e6, q[3] * 1e9))
