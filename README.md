# Slow evaporation of a slowly rotating black hole: approximate solutions of the semiclassical Einstein equation along Kerr metrics with changing mass and angular momentum

**Arhan Canli** (Quantavane). Preprint, version 1.0, 31 December 2026: [`paper/main.pdf`](paper/main.pdf). Not peer reviewed.

## The question
In semiclassical gravity the metric is classical, and a quantum field acts on it through the mean value of its stress tensor. A black hole should lose mass by radiation, and a rotating one also angular momentum. The usual way to compute this takes the rates on a Kerr metric that does not change and then changes mass and angular momentum accordingly. Does this give a metric that satisfies the semiclassical Einstein equation up to a small error, during the long time in which the mass really changes, at all distances from the hole?

For a hole without rotation we answered this in [quantavane-slow-evaporation-flat](https://github.com/arhancanli/quantavane-slow-evaporation-flat). This preprint takes a first step with rotation.

## What was known
The physical picture is not ours. Ya. B. Zel'dovich, A. A. Starobinskii and W. G. Unruh found that rotating holes amplify waves and emit particles, S. W. Hawking found the thermal radiation. D. N. Page (1976) computed the loss of mass and angular momentum of Kerr holes for fields with spin. C. M. Chambers, W. A. Hiscock and B. E. Taylor (arXiv:gr-qc/9703018, gr-qc/9801044) did this for the massless scalar field, the field used here. A. Levi, E. Eilon, A. Ori and M. van de Meent (arXiv:1610.04848) computed the stress tensor of this field on a fixed Kerr metric. The proof uses the decay of waves on fixed Kerr metrics, a theorem of M. Dafermos, I. Rodnianski and Y. Shlapentokh-Rothman (arXiv:1402.7034), and an idea of M. Dafermos, G. Holzegel, I. Rodnianski and M. Taylor (arXiv:2212.14093).

## Result
**Setting.** One free massless scalar field with minimal coupling; no cosmological constant; Planck units. M is the initial mass, μ(u) and J(u) are mass and angular momentum at the retarded time u, and α = J/μ².

**Theorem.** Let 0 < θ < 1. There is a small number α₀ > 0 (not computed) such that for all large M the following holds, provided that |J| ≤ α₀ μ² during the whole process, until μ = θM. There is a metric that is regular from r = 1.9 μ (a little inside the hole) to future null infinity and equal to the Kerr metric with the parameters μ(u), J(u) for r ≥ 40 M, where

    dμ/du = − e(α)/μ² ,     dJ/du = − j(α)/μ ,

and e/μ², j/μ are the total fluxes of energy and angular momentum of the stationary late-time state of the field on the momentary Kerr metric. In every Hadamard state that is regular at null infinity on the first slice, all components of the equation hold up to

    M⁻⁴ (M/r)² · [ C₁ α² + C σ^(−1+δ) ]   +   C₀ M⁻⁴ (M/r)⁴  (only for r ≥ 20 M)

at the time Mσ, while the source has the size M⁻⁴ (M/r)². C depends on the state; no constant depends on M.

- **The error C₁α² does not vanish for large M.** It is the price for treating the rotation to first order. The result says something only if J is small compared with μ².
- **Both rates are forced** for metrics of this form: the linearised Einstein equation has a stationary solution only if the total fluxes of energy and of angular momentum match.
- **The mass falls, and so does the horizon area** of the momentary Kerr metric.
- **Angular momentum is lost, but J/μ² grows:** dJ/du = − (χ + O(α²)) J/μ³ with a formula for χ, and 8.879·10⁻⁵ < χ < 8.893·10⁻⁵, χ < 2 e(0). These bounds are proved with interval arithmetic on a computer. All other proofs are by hand.

**What the numbers say.** Numerically χ = 8.88·10⁻⁵ and e(0) = 7.44·10⁻⁵, within 0.2 percent of the table of Taylor, Chambers and Hiscock. (Their printed 8.867·10⁻⁵ for J/M² = 0.01 lies about 0.14 percent below our interval for χ; they give their accuracy as about one percent.) So J falls like μ^1.194, more slowly than μ², and J/μ² *grows* like μ^(−0.806): this hole loses angular momentum but rotates faster in relation to its size. They found this in 1997 and 1998 by numerical computation; this preprint adds error bounds, and with them a proof of the two signs. The effect is special to the scalar field. It is the reason why the hypothesis |J| ≤ α₀ μ² must hold during the whole process and not only at the start; it is enough that J/M² is smaller than α₀ by a factor of about θ^0.806 at the start.

## What is not shown
- **This is an approximate solution with a controlled error, not an exact solution.** Nothing is shown about an exact solution near this metric, or about stability.
- **Fast rotation.** α₀ is small and not computed. For rotation that is not slow the paper contains only a conditional remark.
- A proof without a computer that angular momentum is lost.
- The collapse of a rotating star, the end of the process, the inside of the hole below r = 1.9 μ, and the values of the constants. For no hole in nature do we show that it is large enough or rotates slowly enough.
- Light and gravitational waves, although their effect has the same order.
- A condition on the state at infinity is needed: no steady radiation comes in from far away.
- Quoted, not proved: our preprint on the case without rotation (for the parts of the proof that do not see the rotation), the decay of waves on fixed Kerr metrics, the existence of Hadamard states and their description by wave front sets, locality and conservation of the stress tensor, the change of the stress tensor under a conformal change of the metric, and the Kerr–Schild form of the Kerr metric.

## How it works
Go back from a given moment in steps of the length M and replace the changing metric, step by step, by the Kerr metric that the hole has now. Each step produces a wave, and the wave dies out. With rotation, waves of different angular momentum are coupled, there is no positive conserved energy near the hole, and light is trapped at many radii. The cure is an energy identity in which every relevant term contains one function that vanishes near all trapped light rays. It gives a bound without loss of derivatives, and only a term of low order is missing. This term is supplied by the known theorem on fixed Kerr metrics, used on short windows of time.

## Relation to our other preprints
[quantavane-slow-evaporation-flat](https://github.com/arhancanli/quantavane-slow-evaporation-flat): no rotation, a smaller error, and a prescribed collapse. [quantavane-kerr-radiation-lower-bound](https://github.com/arhancanli/quantavane-kerr-radiation-lower-bound): any rotation, but on a Kerr metric that does not change, a lower bound for the radiated energy in every state.

The search for earlier work was limited; the last section of the paper says what was looked at. We make no claim of priority.

## Programs
The programs (Python 3.12) need less than two minutes each. All contain controls, that is wrong statements that must fail. Only the first one is part of a proof; the other three are checks.
- `programs/chi_interval.py` (python-flint, that is the interval arithmetic of the library Arb by F. Johansson) proves the bounds for χ and e(0) > 7.3·10⁻⁵, as described in Appendix A of the paper. One thread, about 80 seconds, about 40 MB of memory.
- `programs/kerr_form.py` (sympy, mpmath) checks the form of the Kerr metric at large radius, the wave operator and the energy identity by computer algebra, and the two flux laws of the slowly changing Kerr metric numerically with 50 digits, also for J = 0.6 M².
- `programs/check_rot.py` (sympy, numpy, scipy) checks the formulas of first order in the rotation by computer algebra, and computes e(0) and χ in floating-point arithmetic, without error bounds.
- `programs/flux2.py` (numpy, scipy) computes the same numbers in another way, and the torque also directly at a small finite rotation.

```
cd programs
pip install numpy==2.5.4 scipy==1.18.1 sympy==1.14.0 mpmath==1.3.0 python-flint==0.9.0
./run_and_check.sh python3 chi_interval.py
./run_and_check.sh python3 kerr_form.py
./run_and_check.sh python3 check_rot.py
./run_and_check.sh python3 flux2.py
```

## Status
Not peer reviewed, and nobody outside the project has checked it. The proofs have not been formalized in a proof assistant. AI tools were used for assistance in all parts of this work: finding and writing the proofs, the programs, the literature search, the internal checks and the text. The author takes responsibility for the content.

## Licence
Copyright (c) 2026 Arhan Canli (Quantavane). Text: CC BY 4.0 (`LICENSE`). Programs: MIT (`LICENSE-CODE`).
