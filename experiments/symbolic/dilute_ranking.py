"""Exact dilute-limit (O(phi)) ranking results, verified symbolically."""
import sympy as sp
r,g,h,a=sp.symbols('r g h a',positive=True)
C_max=3*(r-1)/(r+2); C_ray=2*(r-1)/(r+1); C_hc6=6*(r-1)/(r+5)
C_rand=(r-1)/3+4*(r-1)/(3*(r+1))
print("C_rand - C_maxwell =",sp.factor(sp.simplify(C_rand-C_max)))
print("C_trans - C_maxwell =",sp.factor(sp.simplify(C_ray-C_max)))
print("C_HC6 - C_maxwell   =",sp.factor(sp.simplify(C_hc6-C_max)))
print("C_rand - C_HC6      =",sp.factor(sp.simplify(C_rand-C_hc6)))
# Murshed family at h=0
Cs0=3*g*(r-1)/(r+2*g); Cc0=2*g*(r-1)/(r+g)
print("Murshed h=0: C_sph - C_cyl =",sp.factor(sp.simplify(Cs0-Cc0)))
print("Murshed h=0: C_sph/C_maxwell =",sp.factor(sp.simplify(Cs0/C_max)))
# printed / corrected to O(phi)
phi=sp.symbols('phi'); al=1+h/(2*a); be=1+h/a
X=(r+2*g); Y=(al**3+be**3-1)*(r-g)
N=g*phi*(r-g)*(2*al**3-be**3+1)+((g-1)*phi*be**3+1)*al**3*(r+2*g)
ratio=sp.series(((al**3*X-phi*Y)/(al**2*X-phi*Y)),phi,0,2).removeO()
print("printed/corrected = ",sp.simplify(ratio.coeff(phi,0)),"+ phi*(",sp.factor(sp.simplify(ratio.coeff(phi,1))),")")
