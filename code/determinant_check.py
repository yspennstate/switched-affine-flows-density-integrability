"""Cross-check the jump-time Jacobian for three different affine systems."""
import cmath
import csv
import math
import sys


def test(a, omega, horizon, first, second):
    z = complex(-a, omega)
    p = 1 + 0j
    b = -z * p

    def displacement(s, t):
        # Initial mode zero, mode one between the two jumps.
        return p * (cmath.exp(z * (horizon - t)) - cmath.exp(z * (horizon - s)))

    h = 1e-5
    v = (displacement(first + h, second) - displacement(first - h, second)) / (2*h)
    w = (displacement(first, second + h) - displacement(first, second - h)) / (2*h)
    measured = (v.conjugate() * w).imag
    formula = abs(b)**2 * math.exp(-a*(2*horizon-first-second)) * math.sin(omega*(second-first))
    assert math.isclose(measured, formula, rel_tol=3e-8, abs_tol=1e-10)
    return a, omega, horizon, first, second, measured, formula


if __name__ == "__main__":
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["a","omega","T","s1","s2","finite_difference_det","analytic_det"])
    for params in [(1,1,3,0.3,1.4), (0.25,-1.8,5,1.2,4.6),
                   (0.75,2,4,0.5,0.5 + math.pi/2)]:
        out.writerow(test(*params))
