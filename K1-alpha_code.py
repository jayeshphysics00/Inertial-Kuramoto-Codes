import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

try:
    from numba import njit, prange
except ImportError:
    def njit(*a, **k):
        return (lambda f: f) if not (len(a) == 1 and callable(a[0])) else a[0]
    prange = range

INC, SYN, CLU, PSY, OSC = 1, 2, 4, 8, 16
COL = {INC: "#ffd700", SYN: "#4a8fe7", CLU: "#e0531a", PSY: "#9acd32", OSC: "#8e44ad"}
NAME = {INC: "Incoherent", SYN: "Full sync", CLU: "Two-cluster",
        PSY: "Partial sync (steady)", OSC: "Oscillating r1"}


def make_omega(N, omega0, sigma, seed=12345, regular=False):
    """Gaussian natural frequencies, mean omega0, std sigma."""
    if sigma == 0:
        return np.full(N, float(omega0))
    if regular:
        from statistics import NormalDist
        q = (np.arange(N) + 0.5)/N
        w = np.array([NormalDist().inv_cdf(p) for p in q])
    else:
        w = np.random.default_rng(seed).standard_normal(N)
    return omega0 + sigma*w


@njit(cache=True)
def order_params(th, N):
    """r1, psi1, r2, psi2 from z1 = <e^{i th}>, z2 = <e^{2i th}> (serial sums)."""
    z1r = z1i = z2r = z2i = 0.0
    for i in range(N):
        c = np.cos(th[i]); s = np.sin(th[i])
        z1r += c; z1i += s
        z2r += c*c - s*s; z2i += 2*c*s
    z1r /= N; z1i /= N; z2r /= N; z2i /= N
    return np.hypot(z1r, z1i), np.arctan2(z1i, z1r), np.hypot(z2r, z2i), np.arctan2(z2i, z2r)


@njit(cache=True)
def _deriv(y, dy, N, omega, K1, K2, alpha, m, gamma0, c, s):
    """dy for y = (theta, v) (m > 0) or y = theta (m == 0).
    Lab frame (no -Omega term; Omega = psi1' is measured in run_one).
    Returns r1, psi1, r2, psi2 of the input state."""
    z1r = z1i = z2r = z2i = 0.0
    for i in range(N):
        c[i] = np.cos(y[i]); s[i] = np.sin(y[i])
        z1r += c[i]; z1i += s[i]
        z2r += c[i]*c[i] - s[i]*s[i]; z2i += 2*c[i]*s[i]
    z1r /= N; z1i /= N; z2r /= N; z2i /= N
    r1 = np.hypot(z1r, z1i); psi1 = np.arctan2(z1i, z1r)
    r2 = np.hypot(z2r, z2i); psi2 = np.arctan2(z2i, z2r)
    gamma = 2.0*psi1 - psi2
    if gamma0:
        RcA = (K1 + K2*r2)*r1
        RsA = 0.0
    else:
        RcA = K1*r1 + K2*r1*r2*np.cos(gamma)        # R cos A
        RsA = K2*r1*r2*np.sin(gamma)                # R sin A
    ph = psi1 - alpha
    cp, sp = np.cos(ph), np.sin(ph)
    for i in range(N):
        sx = s[i]*cp - c[i]*sp                      # sin(th_i - psi1 - alpha)
        cx = c[i]*cp + s[i]*sp                      # cos(th_i - psi1 - alpha)
        f = omega[i] - (RcA*sx + RsA*cx)
        if m == 0.0:
            dy[i] = f
        else:
            dy[i] = y[N + i]
            dy[N + i] = (f - y[N + i])/m
    return r1, psi1, r2, psi2


@njit(cache=True)
def run_one(K1, K2, alpha, m, gamma0, omega, N, ic, seed, T, Ttrans, dt_out,
            rtol, atol):
    """Adaptive Dormand-Prince RK5(4) with FSAL, landing exactly on t_k = k*dt_out.
    Returns <r1>, std r1, <r2>, <cos gamma>, <Omega> = <dpsi1/dt>, <dpsi2/dt>,
    std(Omega)."""
    np.random.seed(seed)
    n2 = N if m == 0.0 else 2*N
    y = np.zeros(n2)
    for i in range(N):
        if ic == 0:
            y[i] = np.random.uniform(-np.pi, np.pi)
        elif ic == 1:
            y[i] = 0.1*np.random.randn()
        else:
            y[i] = (0.0 if i < N//2 else np.pi) + 0.1*np.random.randn()
    c = np.empty(N); s = np.empty(N)
    k1 = np.empty(n2); k2 = np.empty(n2); k3 = np.empty(n2); k4 = np.empty(n2)
    k5 = np.empty(n2); k6 = np.empty(n2); k7 = np.empty(n2)
    yt = np.empty(n2); yn = np.empty(n2)

    a21 = 1/5
    a31, a32 = 3/40, 9/40
    a41, a42, a43 = 44/45, -56/15, 32/9
    a51, a52, a53, a54 = 19372/6561, -25360/2187, 64448/6561, -212/729
    a61, a62, a63, a64, a65 = 9017/3168, -355/33, 46732/5247, 49/176, -5103/18656
    b1, b3, b4, b5, b6 = 35/384, 500/1113, 125/192, -2187/6784, 11/84
    e1, e3, e4, e5, e6, e7 = 71/57600, -71/16695, 71/1920, -17253/339200, 22/525, -1/40

    r1, psi1, r2, psi2 = _deriv(y, k1, N, omega, K1, K2, alpha, m, gamma0, c, s)
    t = 0.0
    h = min(0.01, dt_out)
    nsamp = int(T/dt_out)
    ntr = int(Ttrans/dt_out)
    s_r1 = s_r1sq = s_r2 = s_cg = 0.0
    nav = 0
    ncg = 0
    s_W = s_Wsq = 0.0
    nW = 0
    dpsi1 = dpsi2 = 0.0
    p1_prev = p2_prev = 0.0
    maxsteps = 5000000
    nsteps = 0
    for ks in range(1, nsamp + 1):
        t_end = ks*dt_out
        while t < t_end - 1e-12 and nsteps < maxsteps:
            nsteps += 1
            hh = min(h, t_end - t)
            for i in range(n2):
                yt[i] = y[i] + hh*a21*k1[i]
            _deriv(yt, k2, N, omega, K1, K2, alpha, m, gamma0, c, s)
            for i in range(n2):
                yt[i] = y[i] + hh*(a31*k1[i] + a32*k2[i])
            _deriv(yt, k3, N, omega, K1, K2, alpha, m, gamma0, c, s)
            for i in range(n2):
                yt[i] = y[i] + hh*(a41*k1[i] + a42*k2[i] + a43*k3[i])
            _deriv(yt, k4, N, omega, K1, K2, alpha, m, gamma0, c, s)
            for i in range(n2):
                yt[i] = y[i] + hh*(a51*k1[i] + a52*k2[i] + a53*k3[i] + a54*k4[i])
            _deriv(yt, k5, N, omega, K1, K2, alpha, m, gamma0, c, s)
            for i in range(n2):
                yt[i] = y[i] + hh*(a61*k1[i] + a62*k2[i] + a63*k3[i] + a64*k4[i] + a65*k5[i])
            _deriv(yt, k6, N, omega, K1, K2, alpha, m, gamma0, c, s)
            for i in range(n2):
                yn[i] = y[i] + hh*(b1*k1[i] + b3*k3[i] + b4*k4[i] + b5*k5[i] + b6*k6[i])
            w1, wp1, w2, wp2 = _deriv(yn, k7, N, omega, K1, K2, alpha, m, gamma0, c, s)
            err = 0.0
            for i in range(n2):
                ei = hh*(e1*k1[i] + e3*k3[i] + e4*k4[i] + e5*k5[i] + e6*k6[i] + e7*k7[i])
                sc = atol + rtol*max(abs(y[i]), abs(yn[i]))
                err += (ei/sc)**2
            err = np.sqrt(err/n2)
            if err <= 1.0:
                t += hh
                for i in range(N):               # keep theta in [-pi, pi]
                    yn[i] -= 2*np.pi*np.round(yn[i]/(2*np.pi))
                for i in range(n2):
                    y[i] = yn[i]
                    k1[i] = k7[i]                # FSAL
                r1, psi1, r2, psi2 = w1, wp1, w2, wp2
            fac = 0.9*(1.0/max(err, 1e-10))**0.2
            h = hh*min(5.0, max(0.2, fac))
            h = min(h, dt_out)
        if ks > ntr:
            if r1 > 0.05:                         # instantaneous Omega = psi1'
                ph = 0.0                          # k1 holds dy at current y (FSAL),
                for i in range(N):                # and dy[:N] = theta' for any m
                    ph += k1[i]*np.cos(y[i] - psi1)
                Wt = ph/(N*r1)
                s_W += Wt; s_Wsq += Wt*Wt
                nW += 1
            if nav > 0:
                d = (psi1 - p1_prev + np.pi) % (2*np.pi) - np.pi
                dpsi1 += d
                d = (psi2 - p2_prev + np.pi) % (2*np.pi) - np.pi
                dpsi2 += d
            p1_prev = psi1; p2_prev = psi2
            s_r1 += r1; s_r1sq += r1*r1; s_r2 += r2
            if r1 > 0.05 and r2 > 0.05:          # gamma only meaningful if both defined
                s_cg += np.cos(2*psi1 - psi2)
                ncg += 1
            nav += 1
    r1m = s_r1/nav
    r1sd = np.sqrt(max(s_r1sq/nav - r1m*r1m, 0.0))
    tw = max(nav - 1, 1)*dt_out
    cg = s_cg/ncg if ncg > 0 else np.nan
    if nW > 1:
        Wm = s_W/nW
        Wsd = np.sqrt(max(s_Wsq/nW - Wm*Wm, 0.0))
    else:
        Wsd = np.nan
    return r1m, r1sd, s_r2/nav, cg, dpsi1/tw, dpsi2/tw, Wsd


@njit(parallel=True, cache=True)
def sweep(alphas, K1s, K2, m, gamma0, omega, N, T, Ttrans, dt_out, rtol, atol):
    """Parallel over independent (initial condition, K1, alpha) runs only."""
    na, nk = alphas.shape[0], K1s.shape[0]
    out = np.zeros((3, nk, na, 7))
    for idx in prange(3*nk*na):
        ic = idx // (nk*na)
        rem = idx % (nk*na)
        ik, ia = rem // na, rem % na
        r = run_one(K1s[ik], K2, alphas[ia], m, gamma0, omega, N, ic, 1000 + idx,
                    T, Ttrans, dt_out, rtol, atol)
        for q in range(7):
            out[ic, ik, ia, q] = r[q]
    return out


def classify(r1, sd, r2):
    fl = np.zeros(r1.shape, dtype=int)
    low = r1 <= 0.2
    fl[low & (r2 <= 0.5)] = INC
    fl[low & (r2 > 0.5)] = CLU
    big = ~low
    osc = big & (sd > 0.08)
    fl[osc] = OSC
    st = big & ~osc
    fl[st & (r1 > 0.9)] = SYN
    fl[st & (r1 <= 0.9)] = PSY
    return fl


def stripes(flagstack, up=8, stripe=6):
    nic, ny, nx = flagstack.shape
    F = np.repeat(np.repeat(flagstack, up, axis=1), up, axis=2)
    NY, NX = F.shape[1:]
    ii, jj = np.meshgrid(np.arange(NY), np.arange(NX), indexing="ij")
    img = np.ones((NY, NX, 3))
    mask = np.zeros((NY, NX), dtype=int)
    for k in range(nic):
        mask |= F[k]
    for v in np.unique(mask):
        sts = [s_ for s_ in (INC, SYN, CLU, PSY, OSC) if v & s_]
        if not sts:
            continue
        m_ = mask == v
        idx = ((ii + jj)//stripe) % len(sts)
        for k, s_ in enumerate(sts):
            img[m_ & (idx == k)] = to_rgb(COL[s_])
    return img


def check_rhs(K1=0.7, K2=-1.3, alpha=0.4, m=1.0, N=500, seed=3):
    """Compare the numba RHS with the model equation written out term by term."""
    rng = np.random.default_rng(seed)
    th = rng.normal(0, 1.0, N); v = rng.normal(0, 0.3, N)
    omega = rng.normal(0, 1.0, N)
    z1, z2 = np.mean(np.exp(1j*th)), np.mean(np.exp(2j*th))
    r1, r2, p1, p2 = abs(z1), abs(z2), np.angle(z1), np.angle(z2)
    g = 2*p1 - p2
    acc = (omega + K1*r1*np.sin(p1 - th - alpha)
           + K2*r2*r1*np.sin(p2 - p1 - th - alpha) - v)/m
    y = np.concatenate([th, v]); dy = np.empty(2*N)
    _deriv(y, dy, N, omega, K1, K2, alpha, m, False, np.empty(N), np.empty(N))
    # Omega = psi1' : formula vs finite difference of arg z1 along theta' = v
    W = np.sum(v*np.cos(th - p1))/(N*r1)
    eps = 1e-6
    Wfd = (np.angle(np.mean(np.exp(1j*(th + eps*v)))) - p1)/eps
    return np.max(abs(dy[N:] - acc)), np.max(abs(dy[:N] - v)), abs(W - Wfd)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--K2", type=float, default=4.0)
    ap.add_argument("--m", type=float, default=1.0, help="inertia (0 = first-order)")
    ap.add_argument("--sigma", type=float, default=1.0, help="std of Gaussian omega_i")
    ap.add_argument("--omega0", type=float, default=0.0, help="mean of omega_i")
    ap.add_argument("--regular", action="store_true",
                    help="deterministic Gaussian quantiles instead of a random draw")
    ap.add_argument("--wseed", type=int, default=12345, help="seed of the omega draw")
    ap.add_argument("--gamma0", action="store_true", help="impose gamma = 0 (comparison only)")
    ap.add_argument("--NA", type=int, default=51)
    ap.add_argument("--NK", type=int, default=51)
    ap.add_argument("--N", type=int, default=500)
    ap.add_argument("--T", type=float, default=1500.0)
    ap.add_argument("--Ttrans", type=float, default=800.0)
    ap.add_argument("--dtout", type=float, default=0.1)
    ap.add_argument("--rtol", type=float, default=1e-10)
    ap.add_argument("--atol", type=float, default=1e-10)
    ap.add_argument("--K1max", type=float, default=6.0)
    ap.add_argument("--K1min", type=float, default=None, help="default: -K1max")
    ap.add_argument("--amin", type=float, default=-1.0, help="alpha min, in units of pi")
    ap.add_argument("--amax", type=float, default=1.0, help="alpha max, in units of pi")
    ap.add_argument("--replot", action="store_true", help="reuse K1_alpha_sweep_m0_gauss.npz")
    a, _unknown = ap.parse_known_args()
    if a.m < 0:
        ap.error("m must be >= 0")

    print("checks (accel, vel, Omega formula vs finite diff):", check_rhs())
    if a.replot:
        d = np.load("K1_alpha_sweep_m4_gauss.npz")
        alphas, K1s, out, omega = d["alphas"], d["K1s"], d["out"], d["omega"]
        a.K2, a.m, a.sigma = float(d["K2"]), float(d["m"]), float(d["sigma"])
        a.N = omega.shape[0]
    else:
        omega = make_omega(a.N, a.omega0, a.sigma, a.wseed, a.regular)
        alphas = np.linspace(a.amin*np.pi, a.amax*np.pi, a.NA)
        K1s = np.linspace(-a.K1max if a.K1min is None else a.K1min, a.K1max, a.NK)
        out = sweep(alphas, K1s, a.K2, a.m, a.gamma0, omega, a.N, a.T, a.Ttrans,
                    a.dtout, a.rtol, a.atol)
        np.savez("K1_alpha_sweep_m4_gauss.npz", alphas=alphas, K1s=K1s, out=out, K2=a.K2, m=a.m,
                 sigma=a.sigma, omega=omega, gamma0=a.gamma0)
    # out[ic, iK1, ialpha, q]:  q = 0 <r1>, 1 std r1, 2 <r2>, 3 <cos gamma>,
    #                          4 <Omega>=<psi1'>, 5 <psi2'>, 6 std(Omega)

    ext = [alphas[0], alphas[-1], K1s[0], K1s[-1]]
    ic_names = ["random IC", "near-sync IC", "two-cluster IC"]
    fig, axs = plt.subplots(2, 4, figsize=(21, 9))
    for k in range(3):
        im = axs[0, k].imshow(out[k, :, :, 0], origin="lower", aspect="auto", extent=ext,
                              vmin=0, vmax=1, cmap="viridis")
        axs[0, k].set_title(rf"$\langle r_1\rangle$, {ic_names[k]}")
        plt.colorbar(im, ax=axs[0, k])
    flags = np.array([classify(out[k, :, :, 0], out[k, :, :, 1], out[k, :, :, 2])
                      for k in range(3)])
    axs[1, 0].imshow(stripes(flags), origin="lower", aspect="auto",
                     interpolation="nearest", extent=ext)
    axs[1, 0].set_title("states (hatched = coexisting across ICs)")
    axs[1, 0].legend(handles=[Patch(color=COL[s], label=NAME[s]) for s in NAME],
                     loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8,
                     frameon=False)
    Wlim = np.nanmax(abs(out[:2, :, :, 4])) or 1.0
    for (r, c_, k) in ((0, 3, 1), (1, 1, 0)):
        im = axs[r, c_].imshow(out[k, :, :, 4], origin="lower", aspect="auto", extent=ext,
                               cmap="coolwarm", vmin=-Wlim, vmax=Wlim)
        axs[r, c_].set_title(rf"$\Omega=\langle\dot\psi_1\rangle$, {ic_names[k]}")
        plt.colorbar(im, ax=axs[r, c_])
    cmap = plt.get_cmap("PuOr").copy(); cmap.set_bad("lightgray")
    im = axs[1, 2].imshow(out[1, :, :, 3], origin="lower", aspect="auto", extent=ext,
                          vmin=-1, vmax=1, cmap=cmap)
    axs[1, 2].set_title(r"$\langle\cos\gamma\rangle$, near-sync IC (gray: undefined)")
    plt.colorbar(im, ax=axs[1, 2])
    cmap2 = plt.get_cmap("magma").copy(); cmap2.set_bad("lightgray")
    im = axs[1, 3].imshow(out[1, :, :, 6], origin="lower", aspect="auto", extent=ext,
                          cmap=cmap2)
    axs[1, 3].set_title(r"std$(\Omega)$, near-sync IC (0 = stationary frame)")
    plt.colorbar(im, ax=axs[1, 3])
    for ax in axs.ravel():
        ticks = np.linspace(alphas[0], alphas[-1], 5)
        ax.set_xticks(ticks)
        ax.set_xticklabels([rf"${t/np.pi:.2g}\pi$" for t in ticks])
        ax.set_xlabel(r"$\alpha$"); ax.set_ylabel(r"$K_1$")
    fig.suptitle(rf"$m={a.m:g}$, $K_2={a.K2:g}$, $\omega_i\sim\mathcal{{N}}(0,{a.sigma:g}^2)$, "
                 rf"$N={a.N}$, $\Omega=\dot\psi_1$ (measured)", fontsize=14)
    fig.tight_layout()
    fig.savefig("K1_alpha_sweep_m4_gauss.png", dpi=150)
    print("saved K1_alpha_sweep_m4_gauss.npz, K1_alpha_sweep_m4_gauss.png")
    plt.show()
