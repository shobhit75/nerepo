# Paper X - final rebuild status

## Constructed scope

This version is a standalone numerical verification paper for the axially symmetric Abelian-Higgs vortex problem with n=1,2,3. It is deliberately limited to static radial energies and the Bogomolny point.

## Numerical checks included

- Regularized second-order radial boundary-value solver using f=r^n F and a=r^2 A.
- Eight-coupling scan: beta = 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 4.00.
- Direct first-order Bogomolny residuals evaluated in regularized variables, including the origin limit.
- Energy check against E_n=2 pi n at beta=1.
- Flux check against 2 pi n.
- Direct Bogomolny squared-residual contribution.
- Independent first-order shooting solver at beta=1.
- Outer-domain and initial-mesh convergence tests.
- Archived radial profiles and magnetic-field profiles.
- Reproducible figure-generation and validation scripts.

Deliberate non-claims

The paper does not calculate the Hessian spectrum, a negative fluctuation mode, a dynamical growth rate, or the globally minimizing non-axisymmetric n=3 field. The title therefore avoids the word instability.

