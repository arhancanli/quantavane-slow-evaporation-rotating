#!/usr/bin/env python3
"""Interval bounds for the number chi (torque at first order in the rotation) and a lower bound for lambda_H.

Every number below is a ball or an exact number of python-flint (Arb); no floating point value enters a bound.
Notation of Appendix A of the paper (mu and eps are called xi and beta there): M = 1, x = r - 2, L = l(l+1), k = omega after differentiation,
  (Delta R')' + G R = 0,  Delta = x(x+2),  x G = omega^2 (x^3+6x^2+12x) + 8k^2 - L x.
For nu = |R|^2:  mu = Delta nu'/2,  eps = Delta mu' + Delta G nu,  Psi = nu eps - mu^2 - f^2 = 0,  f = Delta |Im(conj(R) R')|.
Any positive polynomial nu gives a point (mu + i f)/nu of the upper half plane, whose hyperbolic distance from the true one is at
most the integral of |Psi|/(Delta nu f), however large this is. The polynomials are found by recurrences, their radii are thrown away, and Psi is then
bounded from the exact polynomials. They are polynomials in t = x - c and in delta = omega - omega_c, so that a whole interval of
frequencies is treated at once. The second member of each pair (name ends in k) is the derivative in k.

usage: chi_interval.py            everything (all windows, outside parts, controls), prints one RESULT line
       chi_interval.py l a b      one window only
"""
import sys, math, time
from flint import arb, acb, arb_poly, arb_series, ctx
ctx.prec = 192
PI = arb.pi()
DEG = 20                    # degree in delta
NT = 42                     # degree in t of a Taylor step (plus 6 for each l)
NH = 84                     # degree in x of the series at the horizon, used for 0 <= x <= 1
NU = 16                     # degree in 1/r of the series at infinity
ZERO = arb_poly([])
ctx.cap = DEG + 1

# ---------------------------------------------------------------- polynomials in delta, lists of them = polynomials in t or u
def cut(p):                 # exact polynomial: degree at most DEG, radii thrown away
    return arb_poly([p[i].mid() for i in range(min(len(p), DEG+1))])
def inv(p):                 # power series of 1/p up to degree DEG (used only to find polynomials)
    s = 1/arb_series(p); return arb_poly([s[i] for i in range(DEG+1)])
def at(p, i):
    return p[i] if 0 <= i < len(p) else ZERO
def nrm(p, h):              # upper bound of |p| for |delta| <= h
    s = arb(0)
    for i in range(len(p)-1, -1, -1): s = s*h + abs(p[i])
    return s.upper()
def sup(q, T, h):           # upper bound of |sum q_i t^i| for |t| <= T, |delta| <= h
    s = arb(0)
    for p in reversed(q): s = s*T + nrm(p, h)
    return s.upper()
def val(q, t):              # value at t, a polynomial in delta
    s = ZERO
    for p in reversed(q): s = s*t + p
    return s
def low(q, t0, t1, h):      # positive lower bound for t0 <= t <= t1, |delta| <= h
    for m, n in ((4, 2), (8, 4), (16, 8), (32, 16), (64, 32)):
        best = None
        for i in range(n):
            d = arb(h*(2*i+1-n)/n, (h/n).upper()); co = [p(d) if len(p) else arb(0) for p in q]
            for j in range(m):
                t = arb(t0+(t1-t0)*(2*j+1)/(2*m), ((t1-t0)/(2*m)).abs_upper()); s = arb(0)
                for c in reversed(co): s = s*t + c
                b = s.lower(); best = b if best is None or b < best else best
        if best > 0: return best
    raise ArithmeticError("no positive lower bound")
class Err:
    """eta: hyperbolic distance; zet: distance of the k-derivatives, without the factor exp(eta); Z: size of the k-derivative"""
    def __init__(self): self.eta = arb(0); self.zet = arb(0); self.Z = arb(0)
    def grow(self, a): self.eta = (self.eta+a).upper(); return (self.eta.exp()-1).upper()

# ---------------------------------------------------------------- the equation around x = c
def coeffs(L, om, c):
    W = om*om
    G = [W*(c*c*c+6*c*c+12*c+8)-L*c, W*(3*c*c+12*c+12)-L, W*(3*c+6), W]                 # x G
    A = [G[0]*(c+2), G[1]*(c+2)+G[0], G[2]*(c+2)+G[1], G[3]*(c+2)+G[2], G[3]]           # Delta G = (x+2) x G
    return G, A, 16*om, [16*om*(c+2), 16*om]                                            # and the derivatives in k
def operators(L, om, c, nu, nk):
    """mu, eps, x Lambda (Lambda = eps' + 2 G mu) and their k-derivatives for given polynomials nu, nk; complete, no truncation"""
    G, A, Gk, Ak = coeffs(L, om, c); D0 = c*(c+2); D1 = 2*c+2; n = len(nu)
    dl = lambda p, i: at(p, i+1)*(D0*(i+1)) + at(p, i)*(D1*i) + at(p, i-1)*(i-1)        # (Delta p')_i
    mu = [dl(nu, i)*arb(0.5) for i in range(n+1)]; mk = [dl(nk, i)*arb(0.5) for i in range(n+1)]
    ep = []; ek = []
    for i in range(n+4):
        s = dl(mu, i); q = dl(mk, i)
        for j in range(5): s = s+A[j]*at(nu, i-j); q = q+A[j]*at(nk, i-j)
        q = q+Ak[0]*at(nu, i)+Ak[1]*at(nu, i-1); ep.append(s); ek.append(q)
    la = []; lk = []
    for i in range(n+4):
        s = at(ep, i+1)*(c*(i+1)) + at(ep, i)*i; q = at(ek, i+1)*(c*(i+1)) + at(ek, i)*i
        for j in range(4): s = s+2*G[j]*at(mu, i-j); q = q+2*G[j]*at(mk, i-j)
        q = q+2*Gk*at(mu, i); la.append(s); lk.append(q)
    return mu, mk, ep, ek, la, lk

# ---------------------------------------------------------------- horizon: 0 <= x <= 1, nu(0) = 1, f = 4k
def horizon(L, oc, h, bad=None):
    om = arb_poly([oc, 1]); W = om*om; G, A, Gk, Ak = coeffs(L, om, arb(0))
    if bad is not None: G = [G[0]*(1-bad)]+G[1:]                                        # control: a wrong equation in the recurrence
    nu = [arb_poly([1])]; mu = [ZERO]; nk = [ZERO]; mk = [ZERO]
    for i in range(1, NH+1):
        a = nu[i-1]*(arb(1-i)/(2*i)); ak = nk[i-1]*(arb(1-i)/(2*i))
        z = -(A[0]*a)-mu[i-1]*(i-1); y = -(A[0]*ak)-mk[i-1]*(i-1)-Ak[1]*nu[i-1]
        for j in range(1, 5): z = z-A[j]*at(nu, i-j); y = y-A[j]*at(nk, i-j)
        for j in range(1, 4): z = z-G[j]*at(mu, i-j)*(arb(2)/i); y = y-G[j]*at(mk, i-j)*(arb(2)/i)
        iv = inv(2*G[0]+A[0]+2*i*i)*i; m = cut(z*iv); v = cut(m*(arb(1)/i)+a)
        y = y-Gk*m*(arb(2)/i)-Ak[0]*v; q = cut(y*iv)
        mu.append(m); nu.append(v); mk.append(q); nk.append(cut(q*(arb(1)/i)+ak))
    mu, mk, ep, ek, la, lk = operators(L, om, arb(0), nu, nk)
    for p in (mu[0], mk[0], la[0], lk[0], nu[0]-1, nk[0]): assert nrm(p, h) == 0
    assert nrm(ep[0]-16*W, h) < 1e-40 and nrm(ek[0]-32*om, h) < 1e-40                   # Psi(0) = Psi_k(0) = 0 (identities)
    one = arb(1); S1, Sk = sup(nu, one, h), sup(nk, one, h); la1, lk1 = sup(la[1:], one, h), sup(lk[1:], one, h)
    P = S1*la1; Pk = Sk*la1+S1*lk1                                                      # |Psi| <= P x, |Psi_k| <= Pk x
    v = low(nu, arb(0), one, h); f0 = 4*(oc-h); f1 = 4*(oc+h); E = Err()
    q = E.grow(P/(2*v*f0)); Z = (sup(mk, one, h)+4+(sup(mu, one, h)+f1)*Sk/v)/f0
    E.zet = (Pk/(2*v*f0)+P*Sk/(v*v*f0)+f1/v*Z*q).upper(); E.Z = Z.upper()
    return [val(p, one) for p in (nu, mu, nk, mk)], E

# ---------------------------------------------------------------- infinity: n = r^2 nu as a polynomial in u = 1/r, D = d/dy = -(1-2u) u^2 d/du
def infinity(L, oc, h, R0):
    om = arb_poly([oc, 1]); W = om*om; w2 = inv(2*W); half = arb(0.5)
    lam = [ZERO]*(NU+8); lak = [ZERO]*(NU+8); n = []; nk = []
    def put(lst, i, v):                                                                 # adds n'''/2 + 2 Q n' + Q' n for n = v u^i
        for j, c in ((1, W*(-2*i)), (2, W*(4*i)), (3, half*(-i*(i+1)*(i+2))+2*L*i+2*L),
                     (4, arb(i*(i+1)*(i+2)+i*(2*i+3)*(i+3)-4*L*i-2*(2*L-2)*i-(10*L-6))),
                     (5, arb(-2*i*(2*i+3)*(i+3)-2*i*(i+2)*(i+4)+4*(2*L-2)*i-8*i+12*L-28)), (6, arb(4*i*(i+2)*(i+4)+16*i+32))):
            lst[i+j] = lst[i+j]+v*c
    for j in range(NU+1):
        a = arb_poly([1]) if j == 0 else cut(lam[j+1]*w2*(arb(1)/j)); b = ZERO if j == 0 else cut(lak[j+1]*w2*(arb(1)/j))
        n.append(a); nk.append(b); put(lam, j, a); put(lak, j, b); e = 16*(2*j+3)*om*a; lak[j+4] = lak[j+4]-e; lak[j+5] = lak[j+5]+2*e
    def D(p): return [at(p, i-1)*(1-i)+at(p, i-2)*(2*(i-2)) for i in range(len(p)+2)]
    def add(p, q, s=1): return [at(p, i)+at(q, i)*s for i in range(max(len(p), len(q)))]
    def mul(Q, p):
        c = [ZERO]*(len(Q)+len(p)-1)
        for i, a in enumerate(Q):
            for j, b in enumerate(p): c[i+j] = c[i+j]+a*b
        return c
    Q = [W, ZERO, arb_poly([-L]), arb_poly([2*L-2]), arb_poly([4])]; Qk = [ZERO, ZERO, ZERO, 16*om]
    hf = lambda p: [q*half for q in p]
    m = hf(D(n)); mk = hf(D(nk)); e = add(D(m), mul(Q, n)); ek = add(add(D(mk), mul(Q, nk)), mul(Qk, n))
    la = add(D(e), mul(Q, m), 2); lk = add(add(D(ek), mul(Q, mk), 2), mul(Qk, m), 2)
    for p in (la[0], la[1], la[2], lk[0], lk[1], lk[2], n[0]-1, n[1], nk[0], nk[1], m[0], m[1], mk[0], mk[1]): assert nrm(p, h) == 0
    u0 = 1/arb(R0); c = 1/(1-2*u0); o0 = oc-h; o1 = oc+h
    N1 = sup(n, u0, h); v = (2-N1).lower(); Nk = sup(nk, u0, h); assert v > 0           # n >= 2 - sup since n_0 = 1
    s2 = arb(0); k2 = arb(0)
    for i in range(3, max(len(la), len(lk))): g = u0**(i-2)/((i-1)*(i-2)); s2 += nrm(at(la, i), h)*g; k2 += nrm(at(lk, i), h)*g
    E = Err(); q = E.grow(N1*c*c/(o0*v)*s2)                                             # integral of |Psi|/(n omega) dy
    zz = (sup(mk[2:], u0, h)+(sup(m, u0, h)+o1)*sup(nk[2:], u0, h)/v)/o0
    E.zet = (c*c/(o0*v)*(N1*k2+Nk*s2+2*Nk/v*N1*s2)+2*o1/v*q*zz*u0*c).upper(); E.Z = (zz*u0*u0).upper()
    r = arb(R0); a, b, e, ak, bk, ek = [val(p, u0) for p in (n, m, e, nk, mk, ek)]
    tr = lambda a, b, e: [a*(u0*u0), b-a*((r-2)*u0*u0), e*(r*r)-b*(2*(r-2))+a*((r-2)*u0)**2]    # nu, mu, eps from n, n'/2, |chi'|^2
    return tr(a, b, e)+tr(ak, bk, ek), E

# ---------------------------------------------------------------- Taylor steps inwards, f = omega (omega/omega_c)^(2l)
def step(L, oc, h, c, T, st, E, f, o0, o1, nt):
    """f: the constant f as a polynomial in delta, o0 <= f <= o1; nt: degree in t"""
    om = arb_poly([oc, 1]); G, A, Gk, Ak = coeffs(L, om, c); D0 = c*(c+2); D1 = 2*c+2
    nu, mu, ep, nk, mk, ek = [[cut(p)] for p in st]
    for i in range(nt):
        a = 1/(D0*(i+1)); b = 1/(c*(i+1))
        z = ep[i]-mu[i]*(D1*i)-at(mu, i-1)*(i-1); y = ek[i]-mk[i]*(D1*i)-at(mk, i-1)*(i-1)-Ak[0]*nu[i]-Ak[1]*at(nu, i-1)
        s = ep[i]*(-i); q = ek[i]*(-i)-2*Gk*mu[i]
        for j in range(5): z = z-A[j]*at(nu, i-j); y = y-A[j]*at(nk, i-j)
        for j in range(4): s = s-2*G[j]*at(mu, i-j); q = q-2*G[j]*at(mk, i-j)
        nu.append(cut((2*mu[i]-nu[i]*(D1*i)-at(nu, i-1)*(i-1))*a)); nk.append(cut((2*mk[i]-nk[i]*(D1*i)-at(nk, i-1)*(i-1))*a))
        mu.append(cut(z*a)); mk.append(cut(y*a)); ep.append(cut(s*b)); ek.append(cut(q*b))
    mu, mk, ep, ek, la, lk = operators(L, om, c, nu, nk); xl = c-T
    Nn, Nk, Nm, Mk = [sup(p, T, h) for p in (nu, nk, mu, mk)]; l1 = sup(la, T, h)/xl; l2 = sup(lk, T, h)/xl
    P = nrm(nu[0]*ep[0]-mu[0]*mu[0]-f*f, h)+T*Nn*l1; Pk = nrm(nk[0]*ep[0]+nu[0]*ek[0]-2*mu[0]*mk[0], h)+T*(Nk*l1+Nn*l2)
    v = low(nu, -T, arb(0), h); Dm = xl*(xl+2)
    a, b, ak, bk = [nrm(p-q, h) for p, q in ((nu[0], st[0]), (mu[0], st[1]), (nk[0], st[3]), (mk[0], st[4]))]     # change at the common end point
    v1 = (v-a).lower(); V = Nn+a; m1 = Nm+b+o1; n1 = Nk+ak; assert v1 > 0
    q = E.grow(V/o0*(b/v1+m1*a/v1**2)+T*P/(Dm*v*o0))
    jz = V/o0*(bk/v1+(Mk+bk)*a/v1**2+b*n1/v1**2+m1*ak/v1**2+2*m1*n1*V*a/v1**4)
    Z = (Mk+(Nm+o1)*Nk/v)/o0
    E.zet = (E.zet+jz+T/(Dm*v*o0)*(Pk+2*P*Nk/v)+2*T/Dm*o1/v*Z*q).upper(); E.Z = Z.upper()
    return [val(p, -T) for p in (nu, mu, ep, nk, mk, ek)]
def right(l, oc, h, kap):
    """nu = |R_+|^2 at x = 1, times (omega/omega_c)^(2l). This factor changes no point of the half plane, and it makes nu almost
    independent of omega inside the barrier, where |R_+|^2 grows like omega^(-2l)."""
    L = l*(l+1)
    while True:
        R0 = max(10.0, math.ceil(16*kap/float(oc-h))/16.0)                              # exact binary number
        try:
            st, E = infinity(L, oc, h, R0)
            if E.eta < 1e-8 and E.zet < 1e-6: break
        except AssertionError: pass
        kap *= 1.2
        if kap > 400: raise ArithmeticError("no start radius")
    n = max(1, math.ceil(math.log(R0-2)/math.log(1.5))); pts = [R0-2]+[(R0-2)**(1-i/n) for i in range(1, n)]+[1.0]
    om = arb_poly([oc, 1]); s = arb_poly([1])
    for i in range(2*l): s = s*(om*(1/oc))
    f = om*s; o0 = ((oc-h)*(1-h/oc)**(2*l)).lower(); o1 = ((oc+h)*(1+h/oc)**(2*l)).upper(); st = [p*s for p in st]
    for c, d in zip(pts[:-1], pts[1:]): st = step(L, oc, h, arb(c), arb(c)-arb(d), st, E, f, o0, o1, NT+6*l)
    return [st[0], st[1], st[3], st[4]], E, f, kap, R0

# ---------------------------------------------------------------- one block of frequencies
def bose(w): return 1/((8*PI*w).exp()-1)
class Block:
    def __init__(self, l, a, b, kap, bad=None):
        self.oc = (arb(a)+arb(b))/2; self.h = (arb(b)-arb(a))/2; assert self.oc.is_exact() and self.h.is_exact()
        self.lf, e1 = horizon(l*(l+1), self.oc, self.h, bad); self.rt, e2, self.f2, self.kap, self.R0 = right(l, self.oc, self.h, kap)
        self.eta = (e1.eta+e2.eta).upper(); ex = self.eta.exp(); self.q = (ex-1).upper(); self.parts = (float(e1.eta), float(e2.eta))
        self.Z = (e1.Z+e2.Z).upper(); self.th = (3*ex*(e1.zet+e2.zet)+3*self.Z*self.q*ex).upper()
    def gam(self, z):       # Gamma and d Gamma/dk of the approximate solutions at omega = oc + z
        w = z+self.oc; e = self.f2(z); a, b, ak, bk = [p(z) for p in self.lf]; c, d, ck, dk = [p(z) for p in self.rt]
        C = b*c-d*a; Ck = bk*c+b*ck-dk*a-d*ak; f = w*4; B = a*c; Bk = ak*c+a*ck
        A = C*C+f*f*c*c+e*e*a*a; Ak = 2*C*Ck+8*f*c*c+2*f*f*c*ck+2*e*e*a*ak              # f = 4k, e = the constant f of the right side
        nm = 4*f*e*B; nk = 16*e*B+4*f*e*Bk; den = A+nm/2; g = nm/den
        return g, (nk-g*(Ak+nk/2))/den, w
    def point(self, z):     # enclosures of the true Gamma and d Gamma/dk at a real point
        g, gk, w = self.gam(z); return g*arb(1, self.q), gk+arb(0, (abs(g)*(self.th*(1+self.q)+self.q*self.Z)).upper())
    def integrals(self, lum=False):
        def fA(z, _): g, gk, w = self.gam(z); n = bose(w); return 8*PI*g*n*(1+n)
        def fT(z, _): g, gk, w = self.gam(z); n = bose(w); return n*(8*PI*g*(1+n)-gk)
        def fE(z, _): g, gk, w = self.gam(z); return w*g*bose(w)
        def go(f, t): return acb.integral(f, acb(-self.h), acb(self.h), rel_tol=arb(t), abs_tol=arb("1e-60")).real
        if lum: return go(fE, 1e-9)*arb(1, self.q)
        IA = go(fA, 1e-5).upper(); IT = go(fT, 1e-10)
        return IT+arb(0, (self.q*IA+IA/(8*PI)*(self.th*(1+self.q)+self.q*self.Z)).upper())
def cells(a, b, l):
    """end points of the blocks (exact binary numbers; neighbours share them)"""
    r = 0.2 if l <= 2 else 0.6/(l+1); pts = [a]
    while pts[-1] < b:
        s = min(r*pts[-1], 0.07); pts.append(b if pts[-1]+1.4*s >= b else pts[-1]+s)
    return pts
def window(l, a, b, lum=False, verbose=False):
    """encloses X_l over [a,b], the integral of N d_omega Gamma at fixed k; with lum: the integral of omega Gamma N"""
    pts = cells(a, b, l); s = arb(0); kap = 9.0+2*l; em = 0.0
    for p, q in zip(pts[:-1], pts[1:]):
        B = Block(l, p, q, kap); kap = max(9.0, B.kap/1.2); v = B.integrals(lum); s = s+v; em = max(em, float(B.eta), float(B.th))
        if verbose: print("  l %d [%.6f, %.6f] part %s eta %.1e %.1e theta %.1e R0 %.0f" % (l, p, q, v.str(12), *B.parts, float(B.th), B.R0), flush=True)
        if p == a and not lum: s = s-B.point(-B.h)[0]*bose(arb(a))
        if q == b and not lum: s = s+B.point(B.h)[0]*bose(arb(b))
    assert pts[0] == a and pts[-1] == b
    return s, len(pts)-1, em

# ---------------------------------------------------------------- everything outside the windows, with absolute values
def V(L, r, drop=False): return (1-2/r)*(L/r**2+(0 if drop else 2/r**3))
G3 = 2*arb(3).log()-arb(4)/3                                                            # integral of 8/r^3 dy from r = 3 to infinity
G2 = 2*arb(7).log()+arb(4)/3-arb(40)/21                                                 # the same from r = 2.1 to r = 3
def chain(L, w, R, drop=False):
    """lower bounds of n(3), n_+(3), P(3) for 0 < omega <= w (w^2 <= 0.0187 L): comparison with a'' = K a on cells"""
    w2 = arb(w)**2
    def go(rr):             # rr: points in the direction of growth
        a = arb(1); d = arb(0)
        for p, q in zip(rr[:-1], rr[1:]):
            K = (min(V(L, p, drop).lower(), V(L, q, drop).lower())-w2).lower()
            if not K > 0: a = arb(1); d = arb(0); continue
            y = abs(q-p+2*((q-2)/(p-2)).log()); k = K.sqrt(); c, s = (k*y).cosh(), (k*y).sinh()
            a, d = a*c+d/k*s, a*k*s+d*c                                                 # balls: d/a has to be a lower bound too
        return (a*a).lower(), (d/a).lower()
    n, p = go([2+arb(1.08**(-i)) for i in range(100, 0, -1)]+[arb(3)])
    q, pp = go([arb(R)]+[arb(3*(R/3)**(i/100)) for i in range(99, 0, -1)]+[arb(3)])
    return n, q, (p+pp).lower()
def legendre(l, z):
    a, b = arb(1), z
    for j in range(1, l): a, b = b, ((2*j+1)*z*b-j*a)/(j+1)
    return b
def cl(l): return arb(l*(l+1)*(2*l+1))/(24*PI)
def n1(l): return ((arb(21)/20*legendre(l, arb(11)/10))**2).upper()                     # bound of n(2.1)
def below(l, a):
    """bound of |integral over (0,a)|"""
    L = l*(l+1); n, q, P = chain(L, a, math.sqrt(L)/a); a = arb(a); G0 = 4/(n*q*P*P)
    return (G0*a*a*bose(a)+G0*a/(8*PI)*(1+2*n1(l)**2)+a*a/(2*PI*P*P)*(G2/q+G3/n)).upper()
def above(l, b):
    s = arb(l*(l+1)).sqrt(); C = arb(100) if l <= 3 else 40+arb(837)/100*(arb(3695)/1000+arb(2359)/1000*s)**2
    return (bose(arb(b))*(1+C/(8*PI))).upper()
def barrier(l, b, M=24):
    """bound of |integral over (0,b)| for l >= 7, b^2 <= 0.016 L, on M cells"""
    L = l*(l+1); a = 0.05; S = below(l, a); st = n1(l); G = None; pts = [a+(b-a)*i/M for i in range(M)]+[b]
    for lo, hi in zip(pts[:-1], pts[1:]):
        n, q, P = chain(L, hi, math.sqrt(L)/hi); o, w = arb(lo), arb(hi); G = 4*w*w/(n*q*P*P); v = (V(L, arb(21)/10)/(o*o)).upper(); m = st
        if v < 1: m = min(m, (1/(1-v)).upper())
        N = bose(o); S = S+(w-o)*N*(8*PI*G*(1+N)+2*G*m*m/o+8*w*w/(P*P)*(G2/q+G3/n))
    return (S+G*bose(arb(b))).upper()
def bl(l): return math.sqrt(0.016*l*(l+1))*(1-1e-9)                                     # just below sqrt(0.016 L)
def large(l0):
    """bound of the sum over l >= l0 of everything (constants per unit of s = sqrt(L), term 2/r^3 of V dropped)"""
    s = arb(l0*(l0+1)).sqrt(); n, q, P = chain(arb(l0*(l0+1)), bl(l0), 7.9, True)
    sm = (n.log()/(2*s)).lower(); sp = (q.log()/(2*s)).lower(); e = (arb(11)/10).acosh()
    be = arb(16)/1000; be = be.sqrt(); b = be*s; bm = b*(1-arb(1)/10**8); tot = arb(0); grow = (arb(l0+2)/l0)**3    # grow >= c(l+1)/c(l), (s'/s)^3
    G0 = 4/(n*q*P*P); m = arb(441)/400*(2*e*l0).exp(); MM = (arb(3695)/1000+arb(2359)/1000*s)**2
    for t, rate in ((G0*b/(8*PI)*2, 2*(sm+sp)), (G0*b/(8*PI)*2*m*m, 2*(sm+sp)-4*e), (b*b/(2*PI*P*P)*G2/q, 2*sp), (b*b/(2*PI*P*P)*G3/n, 2*sm),
                    (bose(bm)*(1+(40+arb(837)/100*MM)/(8*PI)), 8*PI*be*(1-arb(1)/10**8))):
        ratio = (grow*grow*(-rate).exp()).upper(); assert ratio < 1; tot = tot+cl(l0)*t/(1-ratio)
    return tot.upper(), float(sm), float(sp), float((P/s).lower())
WIN = {1: (0.002, 0.9), 2: (0.004, 0.9), 3: (0.008, 0.9), 4: (0.015, 1.3), 5: (0.03, 1.3), 6: (0.05, 1.3), 7: (0.9, 1.3)}
def outside(verbose=True):
    lo = arb(0); up = arb(0)
    for l, (a, b) in WIN.items():
        z = cl(l)*(below(l, a) if l <= 6 else barrier(l, a)); lo = lo+z; w = cl(l)*above(l, b); up = up+w
        if verbose: print("  l %d: below %.3f at most %.2e, above %.1f at most %.2e" % (l, a, float(z.upper()), b, float(w.upper())), flush=True)
    s1 = arb(0); s2 = arb(0)
    for l in range(8, 101): s1 = s1+cl(l)*barrier(l, bl(l)); s2 = s2+cl(l)*above(l, bl(l))
    s3, sm, sp, ps = large(101)
    if verbose: print("  8 <= l <= 100: below %.2e, above %.2e; l >= 101: %.2e (exponents %.4f %.4f, P/s %.4f)" % (float(s1.upper()), float(s2.upper()), float(s3), sm, sp, ps))
    return (lo+up+s1+s2+s3).upper()

# ---------------------------------------------------------------- controls
def controls():
    ok = True
    def rep(name, good):
        nonlocal ok; ok = ok and bool(good); print(("OK     " if good else "FAILED ")+name, flush=True)
    B = Block(1, 0.1875, 0.2125, 11.0); z = arb(0.2)-B.oc; g, gk = B.point(z); print("  Gamma_1(0.2) =", g.str(14), " d_k Gamma_1 =", gk.str(10))
    rep("Gamma_1(0.2) agrees with 0.03437005 of the floating point programs", abs(g-arb("0.0343700525")).upper() < 1e-9)
    rep("control: a value larger by 0.01 per cent is excluded", not g.overlaps(arb("0.034373489")))
    B2 = Block(1, 0.1875, 0.2125, 17.0); g2, k2 = B2.point(z)
    rep("another start radius (%.0f, %.0f): the enclosures overlap" % (B.R0, B2.R0), B2.R0 > B.R0 and g.overlaps(g2) and gk.overlaps(k2))
    B3 = Block(1, 0.1875, 0.2125, 11.0, bad=arb("1e-6"))
    rep("control: an equation wrong by 1e-6 in the recurrence is noticed (error bound %.1e instead of %.1e)" % (float(B3.eta), float(B.eta)), B3.eta > 10*B.eta and B3.eta > 1e-7)
    rep("and the larger error bound still covers the right value", B3.point(z)[0].overlaps(g))
    h = arb(1)/1024; a, _ = B.point(z-h); b, _ = B.point(z+h); d = ((b-a)/(2*h)-gk)/g/4
    print("  (1/4) d ln Gamma_1/d omega at fixed k, omega = 0.2, difference quotient:", d.str(6))
    rep("agrees with 6.314 of the floating point program within 1 per cent", abs(d/arb("6.314")-1).upper() < 0.01)
    C = Block(0, 0.009, 0.011, 11.0); g0, _ = C.point(arb(0.01)-C.oc); y = 4*PI*arb(0.01)
    rep("Gamma_0(0.01)/(16 omega^2) is the Coulomb factor up to 1 per cent", abs(g0/(16*arb(0.01)**2)*(1-(-y).exp())/y-1).upper() < 0.01)
    return ok

if __name__ == "__main__":
    t = time.time()
    if len(sys.argv) == 4:
        l, a, b = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]); s, nb, em = window(l, a, b, verbose=True)
        print("WINDOW l %d [%s, %s]: X in %s, part of chi between %s and %s, %d blocks, error bound %.1e, %.0f s" % (l, a, b, s.str(12),
              (cl(l)*s).lower().str(9, radius=False), (cl(l)*s).upper().str(9, radius=False), nb, em, time.time()-t)); sys.exit(0)
    ok = controls(); print("time %.0f s" % (time.time()-t), flush=True); lo = arb(0); hi = arb(0)
    for l, (a, b) in WIN.items():
        s, nb, em = window(l, a, b); s = s*cl(l); lo = lo+s.lower(); hi = hi+s.upper()
        print("  l %d window [%s, %s]: part of chi between %s and %s; %d blocks, error bound %.1e, time %.0f s" % (l, a, b,
              s.lower().str(8, radius=False), s.upper().str(8, radius=False), nb, em, time.time()-t), flush=True)
    out = outside(); lo = (lo-out).lower(); hi = (hi+out).upper()
    print("  all parts outside of the windows: at most %.3e; time %.0f s" % (float(out), time.time()-t))
    lam = arb(0)
    for l in (0, 1): s, nb, em = window(l, 0.02, 0.6, lum=True); lam = lam+s*(2*l+1)/(2*PI)
    lam = lam.lower()
    print("  chi between %s and %s; lambda_H larger than %s; time %.0f s" % (lo.str(8, radius=False), hi.str(8, radius=False), lam.str(8, radius=False), time.time()-t))
    print("  claim: 8.879e-5 < chi < 8.893e-5, lambda_H > 7.3e-5, hence chi < 2 lambda_H")
    good = ok and lo > arb("8.879e-5") and hi < arb("8.893e-5") and lam > arb("7.3e-5") and hi < 2*lam
    print("RESULT ALL CHECKS PASSED" if good else "RESULT FAILED"); sys.exit(0 if good else 1)
