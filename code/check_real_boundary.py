"""Independent tests of half-space captures and exact scalar endpoint rates."""
from fractions import Fraction as F
from itertools import product
from math import comb, sqrt

# The computation is done directly in eigen-coordinates (the coordinates given
# by the two dual eigen-forms), with contraction rates (3,1), so that one time
# step of length log(2) multiplies the coordinates by (1/8, 1/2). Switching
# happens only at multiples of log(2). The two centers have opposite signed
# differences on the two forms.
decay=(F(1,8),F(1,2))
p=(F(3),F(-2))
paths=0
translates=0
for bits in product([0,1], repeat=9):
    z=(F(0),F(0))
    for b in bits:
        z=tuple(t*x+(1-t)*b*y for t,x,y in zip(decay,z,p))
    assert all(min(0,v)<=x<=max(0,v) for x,v in zip(z,p))
    for focus in [0,1]:
        center=[focus*v for v in p]
        signs=[1 if (1-2*focus)*v>0 else -1 for v in p]
        for step in [1,3]:
            # All previous points lie in the same box about this focus.
            widths=[abs(v)*t**step for t,v in zip(decay,p)]
            point=[a+t**step*(x-a) for a,t,x in zip(center,decay,z)]
            for j,k in product(range(4),range(3)):
                if not(j or k):
                    continue
                shifted=[x-b*sg*2*w for x,b,sg,w in zip(point,[j,k],signs,widths)]
                assert any(sg*(x-a)<0 for sg,x,a in zip(signs,shifted,center))
                translates+=1
    paths+=1
assert translates==512*2*2*11
print(f"{paths} exact binary control paths; all {translates} nontrivial translated points outside support box.")

# Near focus 0 take rho0(x)=const*x^(lambda0-1)*(1-x)^b, p=2.
# On [0,h] all backwards translates by at least h vanish, hence
# norm there is an exact lower bound on every difference norm.
def scaled_square(h, lam, b, s):
    # integral after x=hu; handles half-integral rates and orders.
    power=int(2*lam-1-2*s)
    ans=sum(F((-1)**j*comb(2*b,j),1)*h**j/(2*lam-1+j) for j in range(2*b+1))
    return h**power*ans
for s in [F(1),F(3,2),F(3)]:
    for offset in [F(-1,2),F(0),F(1,2)]:
        lam=s+F(1,2)+offset
        vals=[scaled_square(F(1,2**j),lam,3,s) for j in [4,8,12,16]]
        print(f"s={s}, lambda0={lam}; h^-s L2 norm on [0,h]:",
              " ".join(f"{sqrt(float(v)):.6g}" for v in vals))
        if offset==0:
            assert abs(float(vals[-1]-1/(2*lam-1)))<.0001
print("Critical limits agree with 1/sqrt(2*lambda0-1), including noninteger smoothness.")
