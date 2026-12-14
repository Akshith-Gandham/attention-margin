# JEPA-SVM: limit objects for an attention predictor under a regression loss

Status: derivation by the author on 2026-12-14. Not checked against the literature. Not tested numerically. No novelty claim until a prior-art search is done.

## Setup
Tokens x_1..x_T in R^d, p in R^d, weights s_t(p) = softmax(x_t^T p), prediction m(p) = sum_t s_t x_t = E_p[x]. Target y in R^d. Loss L(p) = ||m(p) - y||^2, or the convex dual loss D(p) = log sum_t exp(x_t^T p) - y^T p, whose gradient is m(p) - y.

## Facts used (classical exponential-family theory; to be cited after a search)
- m(p) ranges over the relative interior of conv{x_t}. A zero of m(p) - y exists iff y is in that relative interior; then it is unique up to directions orthogonal to the tokens' affine span, and it gives the maximum-entropy distribution with mean y.
- D is convex. If y is in the relative interior of conv{x_t}, D has a finite minimiser (the moment-matching point). If y is on the boundary, D is bounded below but not attained; minimising sequences diverge with weight concentrating on the minimal face F(y) of the hull containing y.

## Cases
1. **Vertex target, y = x_o.** D(p) = -log s_o(p), the multinomial logistic loss. For separable data (sample-wise constraints (x_o - x_t)^T p >= 1 feasible) GD on D converges in direction to the Att-SVM solution (standard multiclass max-margin result applied to this loss). For squared loss: ||m - y||^2 = ||sum_{t != o} s_t (x_t - x_o)||^2 ~ sum_{t,u} e^{-g_t - g_u} (x_t - x_o).(x_u - x_o) with g_t = (x_o - x_t)^T p; the term with the smallest margin dominates, so the conjecture is the same direction. Cross terms can be negative, so this is a heuristic, to be tested.
2. **Interior target.** Finite limit p*, the unique solution of E_p[x] = y modulo the nullspace. Newton on D finds it; GD on L from p = 0 should reach the same point up to tolerance. No margin object exists. Conjecture: ||p*|| is finite and its size grows as y approaches the boundary.
3. **Face target, y in the relative interior of a face F (minimal face).** p diverges. Conjectured limit direction: the minimiser of ||p|| subject to (x_a - x_t)^T p >= 1 for a in F, t not in F, and (x_a - x_b)^T p = 0 for a, b in F (ties inside the face), plus a finite component inside the face fixed by max-entropy moment matching on F. Finding F is an LP (minimal face containing y).
4. **Many samples, shared p.** Sum over samples of the above. Zero loss exists only if every sample's target is attainable jointly; with noise it generally is not, so the minimiser of L is finite, non-convex, and has no clean limit object. The convex D, summed over samples, has aggregate moment equation sum_i (E_p[x_i] - y_i) = 0, and a finite minimiser iff the targets are jointly interior in the appropriate sense. Vertex targets for all samples give Att-SVM (case 1).

## Consequence for the project
With a planted target plus noise, y is generically not a token, so the Att-SVM direction (case 1) is not the right comparator for noisy targets. The comparators are: moment matching (interior), face-SVM (face), Att-SVM only for noiseless token targets. AMENDMENT 6's J3 is revised accordingly in AMENDMENT 7.

## Planned checks (all before any claim)
- K-a: hand-solvable instance, T = 3, d = 2: the moment-matching solution for an interior y solved by hand or by 1-D root finding; Newton on D matches it.
- K-b: interior targets: GD on L from p = 0 agrees with Newton on D, ||p_GD - p*|| below 1e-6 relative, over 50 random instances.
- K-c: vertex target: cos(p_GD, p_SVM) rises with steps and exceeds 0.95 on a separable multi-sample instance, for both D and L.
- K-d: face target (y the midpoint of two tokens): direction of p_GD matches the face-SVM with tie constraints, cos >= 0.95; normalised weights inside the face approach the max-entropy values.
Failure of K-b..K-d means the corresponding conjecture is false and is reported as such.
