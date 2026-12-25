"""Interface of cooling.c: the price N0/N of the cooling, followed in time with the kinetic equation, and its minimum over 4 numbers,
for the depth of the trap and for the density. The progress is Q = 27 N^4 (hbar omega)^3/E^3, and the gas condenses, if it is left
to itself, when Q > zeta(3)^4/zeta(4)^3 = 1.647."""
import ctypes, os, subprocess, tempfile
import numpy as np
from scipy.optimize import minimize
from scipy.special import zeta
here = os.path.dirname(os.path.abspath(__file__)); so = os.path.join(tempfile.gettempdir(), 'libcool%d.so' % os.getpid())
subprocess.run(['gcc', '-O3', '-march=native', '-ffast-math', '-shared', '-fPIC', os.path.join(here, 'cooling.c'), '-o', so, '-lm'], check=True)
lib = ctypes.CDLL(so); os.remove(so); dp = ctypes.POINTER(ctypes.c_double); P = lambda v: v.ctypes.data_as(dp)
lib.path.restype = ctypes.c_double; lib.path.argtypes = [ctypes.c_int, dp, dp, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int, dp, dp]
lib.kernel_range.argtypes = [ctypes.c_int, ctypes.c_double, ctypes.c_double, dp]; lib.collide.argtypes = [ctypes.c_int, dp, dp, ctypes.c_int, dp, dp, dp]
Qc = zeta(3) ** 4 / zeta(4) ** 3
modes = {'leave': 0, 'stay': 1, 'nothing': 2}


def kernel(M, t, rho=0.): W = np.zeros(2 * M * M); lib.kernel_range(M, t, rho, P(W)); return W


def collide(f, t=0., bose=0, rho=0.):
    M = len(f); net, fr, o = np.zeros(M), np.zeros(M), np.zeros(2); lib.collide(M, P(kernel(M, t, rho)), P(f), bose, P(net), P(o), P(fr)); return net / M ** 3, o / M ** 3


def path(m, a, tau, Eb, tab, mode, c, Q0=2e-4, Q1=Qc, Tmax=22e-6, nmin=0., bose=1, const=0, C=0., rho=0., M=48, nr=41):
    """c = (eta0, eta1, ln z0, ln z1); tab = (C table, first log t, step)"""
    p = np.array([m, a, 1 / tau, Eb, modes[mode], Q0, Q1, Tmax, *c, nmin, bose, const, C, rho], float); T, l0, dl = tab; T = np.ascontiguousarray(T, float); rec = np.zeros((nr, 11)); f = np.zeros(M)
    return lib.path(M, P(p), P(T), T.shape[1], l0, dl, nr, P(rec), P(f)), rec, f


def best(*args, start=(8., -.5, .4, -.2), M=48, fine=128, tol=2e-3, **kw):
    """minimum over the 4 numbers, with a small grid, and then the same path with a finer one"""
    def cost(c):
        if not 4 < c[0] < 14 or not 4 < c[0] + c[1] < 14 or abs(c[2]) > 4 or abs(c[2] + c[3]) > 5: return 50.
        v = path(*args, c, M=M, **kw)[0]; return np.log(v) if v > 0 else 20 - np.log(max(-v, 1e-9))
    s = np.array(start, float)
    for step in ((1.2, 1.2, .5, .5), (-.8, .8, -.4, .6), (.5, -1., .5, -.8)):       # 3 rounds, each one starts from the best point
        r = minimize(cost, s, method='Nelder-Mead', options=dict(initial_simplex=np.vstack([s] + [s + d for d in np.diag(step)]), xatol=.03, fatol=tol, maxfev=80)); s = r.x
    return s, path(*args, s, M=fine, **kw)


lib.steady.restype = ctypes.c_double; lib.steady.argtypes = [ctypes.c_int] + [ctypes.c_double] * 5 + [ctypes.c_int, dp, dp]


def steady(y, yh, r, rho, D=0., useq=1, M=96, phi=None):
    f = np.zeros(M) if phi is None else phi.copy(); res = np.zeros(5); v = lib.steady(M, y, yh, r, rho, D, useq, P(f), P(res)); return v, res, f


def cheapest(y, yh, start=(-8., 3.), M=64, fine=128):
    """smallest price of a self-similar state for y = eps Q, yh = beta C Q, over the speed r and the density"""
    keep = [None]
    def cost(c):
        v, res, f = steady(y, yh, np.exp(c[0]), np.exp(c[1]), M=M, phi=keep[0])
        if res[0] > 0 and np.isfinite(v): keep[0] = f; return np.log(v)
        keep[0] = None; return 10.
    r = minimize(cost, start, method='Nelder-Mead', options=dict(initial_simplex=np.array([start, (start[0] + 1, start[1]), (start[0], start[1] + 1)]), xatol=.01, fatol=1e-5)); return r.x, steady(y, yh, *np.exp(r.x), M=fine)
