"""Second, independent computation of the luminosity and of the torque of one massless scalar field on a slowly rotating hole of mass 1.
Floating point, no error bounds.  Differences to check_rot.py: another matching at infinity (asymptotic series instead of phase
integrals), other step sizes and nodes, and the torque is also computed directly, as the flux of angular momentum at a small finite
rotation, without the formula of the paper.  Controls: wrong statements must fail."""
import numpy as np
from scipy.integrate import solve_ivp

good = True
def report(name, ok):
    global good
    good = good and bool(ok)
    print(("OK      " if ok else "FAILED  ") + name, flush=True)

def amplitudes(om, k, l):
    L = l*(l + 1); x0 = 1e-2; nu = -2j*k; c = [1 + 0j]
    for n in range(1, 14):                                 # x(x+2)R'' + (2x+2)R' + [om^2(x^2+6x+12) + 8k^2/x - L]R = 0
        a = nu + n; v = (a - 1)*a*c[n - 1] + (12*om**2 - L)*c[n - 1]
        if n > 1: v += 6*om**2*c[n - 2]
        if n > 2: v += om**2*c[n - 3]
        c.append(-v/(2*a*a + 8*k*k))
    R = sum(ci*x0**(nu + i) for i, ci in enumerate(c)); Rp = sum(ci*(nu + i)*x0**(nu + i - 1) for i, ci in enumerate(c))
    rm = max(60., (30 + 6*l*l)/om)
    f = lambda x, u: [u[1], -((2*x + 2)*u[1] + (om**2*(x*x + 6*x + 12) + 8*k*k/x - L)*u[0])/(x*(x + 2))]
    R, Rp = solve_ivp(f, (x0, rm - 2), [R, Rp], method='DOP853', rtol=1e-11, atol=1e-14).y[:, -1]
    psi = rm*R/2; dpsi = (1 - 2/rm)*(R + rm*Rp)/2
    a = [1 + 0j]; d = 8*(k*k - om*om)                      # psi = exp(-i om y) sum a_n r^-n, cut at the smallest term
    for m in range(1, 16):
        v = ((m - 1)*m - L)*a[m - 1]
        if m > 1: v += (-2*(m - 2)*m - 2)*a[m - 2] + d*sum(2.**j*a[m - 2 - j] for j in range(m - 1))
        a.append(-v/(2j*om*m))
    size = [abs(ai)*rm**-i for i, ai in enumerate(a)]; n = int(np.argmin(size[1:])) + 1
    g = sum(a[i]*rm**-i for i in range(n)); gp = sum(-i*a[i]*rm**(-i - 1) for i in range(n))
    p1, d1 = g, (1 - 2/rm)*gp - 1j*om*g; p2, d2 = np.conj(p1), np.conj(d1); W = p1*d2 - p2*d1
    return (psi*d2 - dpsi*p2)/W, (p1*dpsi - d1*psi)/W
def Gamma(om, k, l):
    A, B = amplitudes(om, k, l); return k/(om*abs(A)**2), (abs(A)**2 - abs(B)**2 - k/om)/abs(A)**2

defects = [abs(Gamma(o, k, l)[1]) for o, k, l in ((.05, .05, 1), (.2, .2, 1), (.2, .19, 1), (.4, .4, 2))]
report("conservation of the flux, largest relative defect %.1e" % max(defects), max(defects) < 1e-9)
xs, ws = np.polynomial.legendre.leggauss(28); bose = lambda k: 1/np.expm1(8*np.pi*k)
def integral(f, a, b): return (b - a)/2*sum(w*f((a + b)/2 + (b - a)/2*x) for x, w in zip(xs, ws))
lam = [integral(lambda o: (2*l + 1)/(2*np.pi)*o*Gamma(o, o, l)[0]*bose(o), 0.004, 1.3) for l in (0, 1, 2)]
chi, direct, h, J = [], [], 1e-3, 0.04
for l in (1, 2):
    dG = lambda o: (Gamma(o*(1 + h), o, l)[0] - Gamma(o*(1 - h), o, l)[0])/(2*h*o)
    chi.append(l*(l + 1)*(2*l + 1)/(24*np.pi)*integral(lambda o: dG(o)*bose(o), 0.006, 1.3))
    P = lambda o, s: Gamma(o, o - s/4, l)[0]*bose(o - s/4)
    direct.append(sum(q/(2*np.pi)*integral(lambda o: P(o, q*J) - P(o, -q*J), 0.0123, 1.3) for q in range(1, l + 1))/J)
    print("  l = %d  luminosity %.4e  torque: formula %.4e, direct flux divided by J = 0.04: %.4e" % (l, lam[l], chi[-1], direct[-1]), flush=True)
LAM, CHI = sum(lam), sum(chi)
print("  lambda = %.4e   chi (l <= 2) = %.4e   chi/lambda = %.3f" % (LAM, CHI, CHI/LAM))
report("lambda agrees with 7.44e-5", abs(LAM/7.44e-5 - 1) < 2e-3)
report("formula and direct flux agree to 3 percent for l = 1 and l = 2", all(abs(d/c - 1) < 0.03 for c, d in zip(chi, direct)))
report("chi/lambda - 2 agrees with the value -0.806 of Taylor, Chambers and Hiscock", abs(CHI/LAM - 2 + 0.806) < 2e-3)
wrong = integral(lambda o: 6/(24*np.pi)*(Gamma(o*(1 + h), o*(1 + h), 1)[0] - Gamma(o*(1 - h), o*(1 - h), 1)[0])/(2*h*o)*bose(o), 0.006, 1.3)
report("control: the derivative of Gamma(omega, omega) instead of the one at fixed k is rejected", abs(wrong/direct[0] - 1) > 0.1)
up = [(np.log(Gamma(o + h, o, 1)[0]/Gamma(o - h, o, 1)[0]))/(2*h) for o in (.1, .2, .3, .45)]
report("l = 1: Gamma grows with omega at fixed k at omega = 0.1, 0.2, 0.3, 0.45", min(up) > 0)
print("RESULT ALL CHECKS PASSED" if good else "RESULT SOMETHING FAILED")
