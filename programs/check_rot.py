"""Checks for the paper "Slow evaporation of a slowly rotating black hole".
Part 1, exact (sympy): the radial equation and the Einstein tensor to first order in the rotation.
Part 2, floating point, no error bounds: luminosity and torque of one massless scalar field from the transmission probabilities.
Controls: wrong statements must fail.  No proof in the paper uses the numbers."""
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

good = True
def report(name, ok):
    global good
    good = good and bool(ok)
    print(("OK      " if ok else "FAILED  ") + name, flush=True)

# ---------- Part 1a: radial equation, mass 1, s = q J ----------
r, w, s, l = sp.symbols('r omega s l')
lhs = (w**2 - 4*s*w/r**3)*r**4/(r*(r - 2))
rhs = lambda k: w**2*(r**2 + 2*r + 4) + 8*k**2/(r - 2)
first = lambda e: sp.simplify(sp.diff(sp.expand(e), s).subs(s, 0))
report("radial equation: only k = omega - s/4 at the horizon changes at first order",
       first(lhs - rhs(w - s/4)) == 0 and sp.simplify((lhs - rhs(w)).subs(s, 0)) == 0)
report("control: k = omega - s/2 is rejected", first(lhs - rhs(w - s/2)) != 0)

# ---------- Part 1b: axial l = 1 perturbation e r^2 sin^2 K(t,r) dt dphi of -N^2 F dt^2 + dr^2/F + r^2 dOmega^2 ----------
t, th, ph, e = sp.symbols('t theta phi e')
F, N, K = sp.Function('F')(r), sp.Function('N')(r), sp.Function('K')(t, r)
X = [t, r, th, ph]; S = sp.sin(th); R4 = range(4)
def tr(z):
    z = sp.expand(z); return z.coeff(e, 0) + e*z.coeff(e, 1)
g = sp.Matrix([[-N**2*F, 0, 0, e*r**2*S**2*K], [0, 1/F, 0, 0], [0, 0, r**2, 0], [e*r**2*S**2*K, 0, 0, r**2*S**2]])
g0i = g.subs(e, 0).inv(); gi = g0i - e*g0i*sp.diff(g, e)*g0i
G = [[[tr(sum(gi[a, m]*(sp.diff(g[m, b], X[c]) + sp.diff(g[m, c], X[b]) - sp.diff(g[b, c], X[m])) for m in R4)/2) for c in R4] for b in R4] for a in R4]
ric = lambda b, c: tr(sum(sp.diff(G[a][b][c], X[a]) - sp.diff(G[a][b][a], X[c]) + sum(G[a][a][m]*G[m][b][c] - G[a][c][m]*G[m][b][a] for m in R4) for a in R4))
Rt, Rr, Rp = ric(0, 3).coeff(e, 1), ric(1, 3).coeff(e, 1), ric(3, 3).coeff(e, 0)
E = -sp.diff(K, r)/N**2                                    # field strength F^{rt} of k = K dt
G_r, G_t = F*Rr, -Rt/(N**2*F) + K/(N**2*F)*Rp              # G^r_phi, G^t_phi
report("G^r_phi", sp.simplify(G_r - S**2/(2*r**2*N)*sp.diff(N*r**4*E, t)) == 0)
report("G^t_phi", sp.simplify(G_t + S**2/(2*r**2*N)*sp.diff(N*r**4*E, r)) == 0)
report("control: weight r^3 instead of r^4 is rejected", sp.simplify(G_t + S**2/(2*r**2*N)*sp.diff(N*r**3*E, r)) != 0)

# ---------- Part 2: transmission probabilities ----------
def amplitudes(om, k, l):
    """in = e^{-iky} at the horizon; returns A, B of A e^{-i om y} + B e^{i om y} at infinity"""
    L = l*(l + 1); rmax = max(400., 60./om); nu = -2j*k; c = [1.0 + 0j]; x0 = 0.02
    for n in range(1, 12):                                 # x(x+2)R'' + (2x+2)R' + [om^2(x^2+6x+12) + 8k^2/x - L]R = 0, x = r-2
        a = nu + n; q = a - 1; v = (q*(q - 1) + 2*q + 12*om**2 - L)*c[n - 1]
        if n >= 2: v += 6*om**2*c[n - 2]
        if n >= 3: v += om**2*c[n - 3]
        c.append(-v/(2*a*(a - 1) + 2*a + 8*k*k))
    R = sum(ci*x0**(nu + i) for i, ci in enumerate(c)); Rp = sum(ci*(nu + i)*x0**(nu + i - 1) for i, ci in enumerate(c))
    f = lambda x, u: [u[1], -((2*x + 2)*u[1] + (om**2*(x*x + 6*x + 12) + 8*k*k/x - L)*u[0])/(x*(x + 2))]
    R, Rp = solve_ivp(f, (x0, rmax), [R, Rp], method='DOP853', rtol=1e-10, atol=1e-13).y[:, -1]
    rr = rmax + 2; u = rr*R/2; du = (1 - 2/rr)*(R + rr*Rp)/2
    V = (1 - 2/rr)*(L/rr**2 + 2/rr**3); p = np.sqrt(om**2 - V + (k*k - om*om)*8/rr**3)
    dV = (1 - 2/rr)*(-2*L/rr**3 + (6*L - 6)/rr**4 + 16/rr**5); z = du - dV/(4*p*p)*u
    return 0.5*np.sqrt(p/om)*(u + 1j*z/p), 0.5*np.sqrt(p/om)*(u - 1j*z/p)
def Gamma(om, k, l):
    A, B = amplitudes(om, k, l); return k/(om*abs(A)**2), (abs(A)**2 - abs(B)**2 - k/om)/abs(A)**2
defects = [abs(Gamma(o, k, l)[1]) for o, k, l in ((.2, .2, 1), (.2, .19, 1), (.4, .4, 2))]
report("conservation of the flux, largest relative defect %.1e" % max(defects), max(defects) < 1e-6)
bose = lambda k: 1/np.expm1(8*np.pi*k)
xs, ws = np.polynomial.legendre.leggauss(24)
def integral(f, a, b): return (b - a)/2*sum(wi*f((a + b)/2 + (b - a)/2*xi) for xi, wi in zip(xs, ws))
lam, chi, h = [], [], 2e-3
for l in (0, 1, 2, 3):
    top = (l + .5)/27**.5; a, b = (0.004, 1.3) if l == 0 else (0.01, 2.2*top)
    lam.append(integral(lambda o: (2*l + 1)/(2*np.pi)*o*Gamma(o, o, l)[0]*bose(o), a, b))
    if l:
        dG = lambda o: (Gamma(o*(1 + h), o, l)[0] - Gamma(o*(1 - h), o, l)[0])/(2*h*o)
        chi.append(l*(l + 1)*(2*l + 1)/(24*np.pi)*integral(lambda o: dG(o)*bose(o), a, b))
    print("  l = %d  luminosity %.4e  torque coefficient %.4e" % (l, lam[-1], chi[-1] if l else 0), flush=True)
LAM, CHI = sum(lam), sum(chi)
print("  lambda = %.4e   chi = %.4e   chi/lambda = %.3f   chi/lambda - 2 = %.3f" % (LAM, CHI, CHI/LAM, CHI/LAM - 2))
report("lambda agrees with 7.44e-5 (Elster; Simkins; Taylor, Chambers, Hiscock)", abs(LAM/7.44e-5 - 1) < 2e-3)
report("chi/lambda - 2 agrees with the value -0.806 of Taylor, Chambers and Hiscock", abs(CHI/LAM - 2 + 0.806) < 2e-3)
report("control: the l = 1 part alone does not give this value", abs(chi[0]/LAM - 2 + 0.806) > 1e-2)
print("RESULT ALL CHECKS PASSED" if good else "RESULT SOMETHING FAILED")
