"""Particle-mesh N-body simulation of cosmic structure formation (256^3 particles,
LambdaCDM-like power spectrum, comoving 160 Mpc/h box, a=0.05 -> 1). Gives the cosmic web."""
import numpy as np, scipy.fft as sf, time
from numba import njit, prange
from common import DATA
N, L, OM = 256, 160., .31
rng = np.random.default_rng(11)
k1 = 2*np.pi*np.fft.fftfreq(N, L/N).astype(np.float32); kz = 2*np.pi*np.fft.rfftfreq(N, L/N).astype(np.float32)
KX, KY, KZ = k1[:, None, None], k1[None, :, None], kz[None, None]
k2 = KX**2+KY**2+KZ**2; k2[0, 0, 0] = 1; k = np.sqrt(k2)
q = k/.21                                       # BBKS transfer function
T = np.log(1+2.34*q)/(2.34*q)*(1+3.89*q+(16.1*q)**2+(5.46*q)**3+(6.71*q)**4)**-.25
P = k**.96*T**2
def s8():
    x = k*8; w = 3*(np.sin(x)-x*np.cos(x))/x**3
    m = np.full(k.shape, 2.); m[..., 0] = 1; m[..., -1] = 1; m[0, 0, 0] = 0
    return np.sqrt((P*w*w*m).sum()/L**3)
A = (.85/s8())**2
f = sf.rfftn(rng.standard_normal((N,)*3).astype(np.float32), workers=4)*np.sqrt(A*P*N**3/L**3); f[0, 0, 0] = 0
E = lambda a: np.sqrt(OM/a**3+1-OM)
def D(a):
    x = np.linspace(1e-4, a, 4000); return E(a)*np.trapezoid(1/(x*E(x))**3, x)
a = .05; g = D(a)/D(1.); psi = [sf.irfftn(1j*K/k2*f, (N,)*3, workers=4).astype(np.float32)*g for K in (KX, KY, KZ)]
G = (np.arange(N, dtype=np.float32)+.5)*L/N
X = np.stack([(q+p).ravel() for q, p in zip(np.meshgrid(G, G, G, indexing='ij'), psi)], 1).astype(np.float32)
# momentum p = a^2 dx/dt (H0=1);   growing mode: dx/dt = f H psi
V = np.stack([p.ravel() for p in psi], 1).astype(np.float32)*np.float32((OM/a**3/E(a)**2)**.55*E(a)*a*a)
@njit(parallel=True, fastmath=True)
def cic(X, N, s):
    B = np.zeros((4, N, N, N), np.float32); n = len(X)
    for t in prange(4):
        for i in range(t*n//4, (t+1)*n//4):
            x, y, z = X[i, 0]*s % N, X[i, 1]*s % N, X[i, 2]*s % N; a, b, c = int(x), int(y), int(z); u, v, w = x-a, y-b, z-c
            for d in range(8):
                p, q, r = d & 1, d >> 1 & 1, d >> 2
                B[t, (a+p) % N, (b+q) % N, (c+r) % N] += (u if p else 1-u)*(v if q else 1-v)*(w if r else 1-w)
    return B
@njit(parallel=True, fastmath=True)
def kick(X, V, F, ax, N, s, dt):
    for i in prange(len(X)):
        x, y, z = X[i, 0]*s % N, X[i, 1]*s % N, X[i, 2]*s % N; a, b, c = int(x), int(y), int(z); u, v, w = x-a, y-b, z-c; g = 0.
        for d in range(8):
            p, q, r = d & 1, d >> 1 & 1, d >> 2
            g += F[(a+p) % N, (b+q) % N, (c+r) % N]*(u if p else 1-u)*(v if q else 1-v)*(w if r else 1-w)
        V[i, ax] += g*dt
s = np.float32(N/L); t0 = time.time(); steps = np.exp(np.linspace(np.log(.05), 0, 46))
for a0, a1 in zip(steps[:-1], steps[1:]):
    am = np.sqrt(a0*a1); da = a1-a0
    X += V*np.float32(.5*da/(am**3*E(am))); X %= np.float32(L)
    rho = cic(X, N, s).sum(0)-1
    d = sf.rfftn(rho, workers=4)*(-1.5*OM/am)/k2; d[0, 0, 0] = 0
    for ax, K in enumerate((KX, KY, KZ)):
        F = sf.irfftn(-1j*K*d, (N,)*3, workers=4).astype(np.float32); kick(X, V, F, ax, N, s, np.float32(da/(am*E(am))))
    X += V*np.float32(.5*da/(am**3*E(am))); X %= np.float32(L)
rho = cic(X, N, s).sum(0)
np.save(f"{DATA}/web_x.npy", X); np.save(f"{DATA}/web_rho.npy", rho); print("rho max", rho.max(), rho.std(), time.time()-t0)
