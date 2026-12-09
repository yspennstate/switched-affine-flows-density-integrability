"""One-dimensional checks with Malrieu's explicit beta law (Example 4.6 of
Malrieu, AFST 2015).

Mode i has the field -alpha_i (x - i) and leaves at rate lambda_i.  The joint
stationary densities are
    rho_0 = pi_0 Beta(l0/a0, l1/a1 + 1),   rho_1 = pi_1 Beta(l0/a0 + 1, l1/a1),
    pi_0 = l1/(l0+l1),  pi_1 = l0/(l0+l1).
The script checks
  (1) both stationary forward equations at interior points,
  (2) the last-entry identity
        rho_0(x) = l1 * int_0^inf exp((a0 - l0) t) rho_1(exp(a0 t) x) dt
      by an independent numerical quadrature in t,
  (3) the endpoint exponents that decide L^p and W^{1,p} membership,
      including the example showing that the joint quantifier cannot be
      replaced by a test on the mode's own rate.
Pure Python, no third-party packages.
"""
import math


def beta_fn(a, b):
    return math.exp(math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b))


def densities(a0, a1, l0, l1):
    pi0, pi1 = l1 / (l0 + l1), l0 / (l0 + l1)
    e0, f0 = l0 / a0 - 1, l1 / a1          # rho_0 = c0 x^e0 (1-x)^f0
    e1, f1 = l0 / a0, l1 / a1 - 1          # rho_1 = c1 x^e1 (1-x)^f1
    c0 = pi0 / beta_fn(e0 + 1, f0 + 1)
    c1 = pi1 / beta_fn(e1 + 1, f1 + 1)
    return (c0, e0, f0), (c1, e1, f1)


def value(par, x):
    c, e, f = par
    return c * x**e * (1 - x)**f


def deriv(par, x):
    c, e, f = par
    return c * (e * x**(e - 1) * (1 - x)**f - f * x**e * (1 - x)**(f - 1))


def flux_residuals(a0, a1, l0, l1, xs):
    r0, r1 = densities(a0, a1, l0, l1)
    worst = 0.0
    for x in xs:
        F0, dF0 = -a0 * x, -a0
        F1, dF1 = -a1 * (x - 1), -a1
        # d/dx (F_i rho_i) = lambda_j rho_j - lambda_i rho_i
        eq0 = dF0 * value(r0, x) + F0 * deriv(r0, x) - (l1 * value(r1, x) - l0 * value(r0, x))
        eq1 = dF1 * value(r1, x) + F1 * deriv(r1, x) - (l0 * value(r0, x) - l1 * value(r1, x))
        scale = abs(l0 * value(r0, x)) + abs(l1 * value(r1, x))
        worst = max(worst, abs(eq0) / scale, abs(eq1) / scale)
    return worst


def tanh_sinh(f, a, b, levels=7):
    """Integral of f over (a,b) by the tanh-sinh rule (endpoint singularities allowed)."""
    total, h = 0.0, 1.0
    for level in range(levels + 1):
        h = 2.0 ** (-level)
        s = 0.0
        k = 0 if level == 0 else 1
        step = 1 if level == 0 else 2
        while True:
            t = k * h
            if t > 4.0:
                break
            u = math.pi / 2 * math.sinh(t)
            w = math.pi / 2 * math.cosh(t) / math.cosh(u) ** 2
            if w < 1e-300:
                break
            y = math.tanh(u)
            half = (b - a) / 2
            mid = (a + b) / 2
            for sgn in ((1,) if t == 0 else (1, -1)):
                xx = mid + sgn * half * y
                if a < xx < b:
                    s += w * half * f(xx)
            k += step
        total = total / 2 + h * s if level else h * s
    return total


def last_entry(a0, a1, l0, l1, x):
    r0, r1 = densities(a0, a1, l0, l1)
    tmax = math.log(1 / x) / a0          # exp(a0 t) x reaches 1
    c1, e1, f1 = r1

    def integrand(t):
        y = math.exp(a0 * t) * x
        one_minus_y = -math.expm1(a0 * (t - tmax))   # accurate near y = 1
        if one_minus_y <= 0:
            return 0.0
        return math.exp((a0 - l0) * t) * c1 * y**e1 * one_minus_y**f1
    rhs = l1 * tanh_sinh(integrand, 0.0, tmax)
    return value(r0, x), rhs


if __name__ == "__main__":
    xs = [k / 37 for k in range(1, 37)]
    print("(1)-(2) forward equations and last-entry identity")
    for (a0, a1, l0, l1) in [(1, 1, 0.5, 1.5), (1, 1, 2.0, 0.7), (0.7, 0.7, 1.3, 3.1),
                             (1, 2, 0.25, 8.0)]:
        res = flux_residuals(a0, a1, l0, l1, xs)
        worst = 0.0
        for x in [0.05, 0.2, 0.5, 0.8]:
            lhs, rhs = last_entry(a0, a1, l0, l1, x)
            worst = max(worst, abs(lhs - rhs) / lhs)
        print(f"alpha=({a0},{a1}) lambda=({l0},{l1}): max rel. flux residual {res:.1e}; "
              f"max rel. last-entry error {worst:.1e}")

    print("(3) endpoint exponents, common contraction a=1 (D = chi = 1)")
    a = 1.0
    for (l0, l1) in [(0.25, 8.0), (0.75, 8.0), (2.0, 8.0)]:
        r0, r1 = densities(a, a, l0, l1)
        for p in [2.0]:
            # f ~ x^e near 0, extended by zero to the whole line: f in L^p near 0
            # iff e > -1/p; f in W^{1,p}(R) near 0 iff e - 1 > -1/p or e is a
            # positive integer (e = 0 is a jump, which is not in W^{1,p}(R)).
            def in_lp(e):
                return e > -1 / p
            def in_w1p(par):
                c, e, f = par
                ok0 = (e - 1 > -1 / p) or (e > 0 and float(e).is_integer())
                ok1 = (f - 1 > -1 / p) or (f > 0 and float(f).is_integer())
                return in_lp(e) and in_lp(f) and ok0 and ok1
            print(f"lambda=({l0},{l1}), p={p}: rho_1 in W^1,p: {in_w1p(r1)}; "
                  f"own-rate test lambda_1 > a(1-1/p)+a: {l1 > a*(1-1/p)+a}; "
                  f"joint test min > a(1-1/p)+a: {min(l0,l1) > a*(1-1/p)+a}; "
                  f"rho_0 in W^1,p: {in_w1p(r0)}")
