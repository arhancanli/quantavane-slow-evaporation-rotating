"""Checks for the paper "Slow evaporation of a slowly rotating black hole".
Part 1, exact (sympy): the outgoing Kerr-Schild form of the Kerr metric in the spherical coordinates (u, R, theta, phi) of the
  flat metric and its expansion at large radius; the wave operator of the Kerr metric and the identity of the multiplier 2F d_y + F_y.
Part 2, numerical with 50 digits (mpmath, differences of the metric, no error bounds): the metric is Ricci flat for constant
  parameters; for m(u), J(u) that change slowly the total fluxes of its Einstein tensor are 8 pi m' and -8 pi J' at every radius,
  also when the rotation is not small.  Controls: wrong statements must fail."""
import sympy as sp
import mpmath as mp

good = True
def report(name, ok):
    global good
    good = good and bool(ok)
    print(("OK      " if ok else "FAILED  ") + name, flush=True)

# ---------- Part 1a: the form of the metric ----------
x, a, m, th, R = sp.symbols('x a m theta R', positive=True)
s, c = sp.sin(th), sp.cos(th)
r2 = (R**2 - a**2 + sp.sqrt((R**2 - a**2)**2 + 4*a**2*R**2*c**2))/2      # (X^2+Y^2)/(r^2+a^2) + Z^2/r^2 = 1
r = sp.sqrt(r2)
kR = 1 - r*R*s**2/(r2 + a**2) - R*c**2/r
kth = R**2*s*c*a**2/(r*(r2 + a**2))
kph = -a*R**2*s**2/(r2 + a**2)
H = 2*m*r**3/(r2**2 + a**2*R**2*c**2)
# k is null for the flat metric -du^2 - 2 du dR + R^2 dOmega^2 (inverse: uR = -1, RR = 1, uu = 0)
null = -2*kR + kR**2 + kth**2/R**2 + kph**2/(R**2*s**2)
pts = [(sp.Rational(7, 2), sp.Rational(3, 5), sp.Rational(4, 5)), (5, sp.Rational(9, 10), sp.Rational(1, 3)), (11, sp.Rational(1, 7), 2)]
val = lambda e, p: sp.N(e.subs({R: p[0], a: p[1], th: p[2], m: 1}), 40)
report("k is null for the flat metric (40 digits, 3 points)", all(abs(val(null, p)) < 1e-35 for p in pts))
def order(e, n, lead):                                     # e(R=1/x) = lead x^n + O(x^(n+2))
    q = sp.series(sp.simplify(e.subs(R, 1/x)*x**(-n)), x, 0, 2).removeO()
    return sp.simplify(q - lead) == 0
report("H = 2 m x + O(x^3)", order(H, 1, 2*m))
report("k_phi = - a sin^2 + O(x^2)", order(kph, 0, -a*s**2))
report("k_R = O(x^2)", order(kR, 2, sp.simplify(sp.limit(sp.simplify(kR.subs(R, 1/x)/x**2), x, 0))))
report("k_theta = a^2 sin cos x + O(x^3)", order(kth, 1, a**2*s*c))
report("control: k_phi = - 2 a sin^2 is rejected", not order(kph, 0, -2*a*s**2))

# ---------- Part 1b: wave operator and multiplier identity ----------
t, y, ph, rr, w1 = sp.symbols('t y phi r w1', real=True)
De = rr**2 - 2*m*rr + a**2; Si = rr**2 + a**2*c**2
g = sp.Matrix([[-(1 - 2*m*rr/Si), 0, 0, -2*m*a*rr*s**2/Si], [0, Si/De, 0, 0], [0, 0, Si, 0],
               [-2*m*a*rr*s**2/Si, 0, 0, (rr**2 + a**2 + 2*m*a**2*rr*s**2/Si)*s**2]])
gi = sp.zeros(4); b = g.extract([0, 3], [0, 3]); bd = sp.simplify(b.det())
gi[0, 0], gi[3, 3], gi[0, 3] = b[1, 1]/bd, b[0, 0]/bd, -b[0, 1]/bd
want = {(0, 0): -(rr**2 + a**2)**2/De + a**2*s**2, (0, 3): -(rr**2 + a**2)*a/De + a, (3, 3): -a**2/De + 1/s**2}
report("Kerr wave operator: Delta-part minus square plus sphere part",
       sp.simplify(bd + De*s**2) == 0 and all(sp.simplify(Si*gi[i, j] - v) == 0 for (i, j), v in want.items()))
P = sp.Function('P')(t, y, th, ph); F, w, V, V0 = [sp.Function(n)(y) for n in ('F', 'w', 'V', 'V0')]
D = lambda f: sp.diff(f, t) + w*sp.diff(f, ph)
A = sp.diff(s*sp.diff(P, th), th)/s + sp.diff(P, ph, 2)/s**2 + 2*a*sp.diff(P, t, ph) + a**2*s**2*sp.diff(P, t, 2)
eq = sp.diff(P, y, 2) - D(D(P)) + V*A - V0*P
Pt, Py, Pth, Pph = [sp.diff(P, z) for z in (t, y, th, ph)]
Q = Pth**2 + Pph**2/s**2 + 2*a*Pt*Pph + a**2*s**2*Pt**2
X = 2*F*Py + sp.diff(F, y)*P
bulk = 2*sp.diff(F, y)*Py**2 - F*sp.diff(V, y)*Q + 2*F*sp.diff(w, y)*D(P)*Pph - (F*sp.diff(V0, y) + sp.diff(F, y, 3)/2)*P**2
def div(bk):
    jt = -D(P)*X + V*(a*Pph + a**2*s**2*Pt)*X
    jp = -w*D(P)*X + V*(a*Pt + Pph/s**2)*X
    jth = V*Pth*X
    jy = F*Py**2 + sp.diff(F, y)*P*Py - sp.diff(F, y, 2)*P**2/2 + F*D(P)**2 - F*V*Q - F*V0*P**2
    return sp.diff(jt, t) + sp.diff(jp, ph) + sp.diff(s*jth, th)/s + sp.diff(jy, y)
report("multiplier identity: equation times (2 F d_y + F_y) + bulk = divergence", sp.simplify(sp.expand(eq*X + bulk - div(bulk))) == 0)
wrong = bulk + sp.diff(F, y)*D(P)**2
report("control: an additional term F_y (D Psi)^2 is rejected", sp.simplify(sp.expand(eq*X + wrong - div(wrong))) != 0)

# ---------- Part 2: Einstein tensor of the slowly changing metric ----------
mp.mp.dps = 50
def metric(X, par):                                        # par = (m0, m1, J0, J1): m = m0 + m1 u, J = J0 + J1 u
    u, R_, t_ = X; m_ = par[0] + par[1]*u; a_ = (par[2] + par[3]*u)/m_
    S, C = mp.sin(t_), mp.cos(t_); q = R_**2 - a_**2
    r2_ = (q + mp.sqrt(q*q + 4*a_**2*R_**2*C**2))/2; r_ = mp.sqrt(r2_)
    k = [mp.mpf(1), 1 - r_*R_*S**2/(r2_ + a_**2) - R_*C**2/r_, R_**2*S*C*a_**2/(r_*(r2_ + a_**2)), -a_*R_**2*S**2/(r2_ + a_**2)]
    h = 2*m_*r_**3/(r2_**2 + a_**2*R_**2*C**2)
    G = [[h*k[i]*k[j] for j in range(4)] for i in range(4)]
    G[0][0] -= 1; G[0][1] -= 1; G[1][0] -= 1; G[2][2] += R_**2; G[3][3] += R_**2*S**2
    return mp.matrix(G)
h_ = mp.mpf(10)**(-9)
def einstein_up_R(X, par):                                 # the row G^R_b
    e = lambda i, d: [X[n] + (d if n == i else 0) for n in range(3)]
    g0 = metric(X, par); p = [metric(e(i, h_), par) for i in range(3)]; q = [metric(e(i, -h_), par) for i in range(3)]
    Z = mp.matrix(4)
    d1 = [(p[i] - q[i])/(2*h_) for i in range(3)] + [Z]
    d2 = [[Z]*4 for _ in range(4)]
    for i in range(3):
        d2[i][i] = (p[i] - 2*g0 + q[i])/h_**2
        for j in range(i):
            f = lambda si, sj: metric([X[n] + (si*h_ if n == i else 0) + (sj*h_ if n == j else 0) for n in range(3)], par)
            d2[i][j] = d2[j][i] = (f(1, 1) - f(1, -1) - f(-1, 1) + f(-1, -1))/(4*h_**2)
    I = g0**-1; N = range(4)
    low = [[[(d1[b_][l, c_] + d1[c_][l, b_] - d1[l][b_, c_])/2 for c_ in N] for b_ in N] for l in N]       # Gamma_{l b c}
    up = [[[mp.fsum(I[l, n]*low[n][b_][c_] for n in N) for c_ in N] for b_ in N] for l in N]
    def ric(b_, c_):
        z = mp.mpf(0)
        for l in N:
            for n in N:
                Rm = (d2[b_][l][n, c_] + d2[c_][n][l, b_] - d2[l][n][b_, c_] - d2[b_][c_][n, l])/2         # R_{n b l c}, second derivatives
                Rm += mp.fsum(up[k_][b_][l]*low[k_][n][c_] - up[k_][b_][c_]*low[k_][n][l] for k_ in N)
                z += I[l, n]*Rm
        return z
    Rc = mp.matrix(4)
    for b_ in N:
        for c_ in range(b_ + 1): Rc[b_, c_] = Rc[c_, b_] = ric(b_, c_)
    sc = mp.fsum(I[i, j]*Rc[i, j] for i in N for j in N)
    return [mp.fsum(I[1, n]*Rc[n, b_] for n in N) - (sc/2 if b_ == 1 else 0) for b_ in N], Rc
_, Rc = einstein_up_R([mp.mpf(0), mp.mpf(4), mp.mpf('0.9')], (mp.mpf(1), 0, mp.mpf('0.7'), 0))
report("Ricci flat for constant parameters, J = 0.7 m^2, R = 4", max(abs(Rc[i, j]) for i in range(4) for j in range(4)) < 1e-12)
nodes = [n for n in mp.calculus.quadrature.GaussLegendre(mp.mp).calc_nodes(4, 60)]
def flux(par1, par0, R_):
    e = mp.mpf(10)**(-7); tot = [mp.mpf(0)]*2
    for xi, wt in nodes:
        T_ = mp.acos(xi)
        A_, _ = einstein_up_R([mp.mpf(0), R_, T_], (par0[0], e*par1[0], par0[1], e*par1[1]))
        B_, _ = einstein_up_R([mp.mpf(0), R_, T_], (par0[0], -e*par1[0], par0[1], -e*par1[1]))
        for n, idx in enumerate((0, 3)): tot[n] += 2*mp.pi*wt*R_**2*(A_[idx] - B_[idx])/(2*e)
    return tot
for (m1, J1, J0, R_) in ((1, 0, '0.1', 6), (0, 1, '0.1', 6), (1, mp.mpf('0.3'), '0.6', 5), (1, mp.mpf('0.3'), '0.6', 9)):
    E, L = flux((mp.mpf(m1), mp.mpf(J1)), (mp.mpf(1), mp.mpf(J0)), mp.mpf(R_))
    print("  m' = %s, J' = %s, J = %s, R = %s:  flux_u/(8 pi) = %s, flux_phi/(8 pi) = %s" % (mp.nstr(m1, 3), mp.nstr(J1, 3), J0, R_, mp.nstr(E/(8*mp.pi), 10), mp.nstr(L/(8*mp.pi), 10)))
    report("fluxes are 8 pi m' and - 8 pi J'", abs(E/(8*mp.pi) - m1) < 1e-8 and abs(L/(8*mp.pi) + J1) < 1e-8)
report("control: - 8 pi m a' instead of - 8 pi J' is rejected", abs(L/(8*mp.pi) + (mp.mpf('0.3') - mp.mpf('0.6'))) > 1e-3)
print("RESULT ALL CHECKS PASSED" if good else "RESULT SOMETHING FAILED")
