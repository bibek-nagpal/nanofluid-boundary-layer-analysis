"""Symbolic checks of the Leong/Murshed-type closures used in Sandeep et al. (2026)."""
import sympy as sp
phi,r,g,h,a,kf=sp.symbols('phi r g h a k_f',positive=True)
al=1+h/(2*a); be=1+h/a
def sph(dp):
    num=g*phi*(r-g)*(2*al**3-be**3+1)+((g-1)*phi*be**3+1)*al**3*(r+2*g)
    den=al**dp*(r+2*g)-(al**3+be**3-1)*(r-g)*phi
    return num/den
cyl=(phi*(r-g)*g*(al**2-be**2+1)+(r+g)*al**2*(phi*be**2*(g-1)+1))/((r+g)*al**2-(r-g)*phi*(al**2+be**2-1))
maxw=(r+2+2*phi*(r-1))/(r+2-phi*(r-1))
ray=(r+1+phi*(r-1))/(r+1-phi*(r-1))
print("1. phi=0, printed (alpha^2):  k_nf/k_f =", sp.simplify(sph(2).subs(phi,0)))
print("   phi=0, corrected (alpha^3):", sp.simplify(sph(3).subs(phi,0)))
print("   phi=0, cylinder Eq.(2):    ", sp.simplify(cyl.subs(phi,0)))
print("2. h=0, corrected sphere minus Maxwell:", sp.factor(sp.simplify(sph(3).subs(h,0)-maxw)))
print("   h=0, cylinder minus Rayleigh-2D:   ", sp.factor(sp.simplify(cyl.subs(h,0)-ray)))
print("   h=0 and g=1 (layer = fluid): sphere-Maxwell =",sp.simplify(sph(3).subs({h:0,g:1})-maxw), "; cyl-Rayleigh =",sp.simplify(cyl.subs({h:0,g:1})-ray))
print("   h=0, printed == corrected? ", sp.simplify(sph(2).subs(h,0)-sph(3).subs(h,0))==0)
print("3. phi=1 (all particles), corrected sphere:", sp.factor(sp.simplify(sph(3).subs(phi,1))))
print("4. ratio printed/corrected at phi=0:", sp.simplify(sph(2).subs(phi,0)/sph(3).subs(phi,0)))
C=sp.simplify(sp.diff(sph(3),phi).subs(phi,0))
print("5. dilute coefficient C_sph (corrected) =", sp.simplify(C))
Cc=sp.simplify(sp.diff(cyl,phi).subs(phi,0)); print("   C_cyl =",sp.simplify(Cc))
print("   C_sph(h=0) =",sp.factor(C.subs(h,0)),"  C_cyl(h=0)=",sp.factor(Cc.subs(h,0)))
# dimensional homogeneity: replace r,g by k_p/k_f, k_l/k_f and scale all k by lambda
lam,kp,kl=sp.symbols('lambda k_p k_l',positive=True)
numd=kl*phi*(kp-kl)*(2*al**3-be**3+1)+((kl-kf)*phi*be**3+kf)*al**3*(kp+2*kl)
dend=al**2*(kp+2*kl)-(al**3+be**3-1)*(kp-kl)*phi
print("6. printed Eq.(1) homogeneous of degree 1 in conductivities:",
      sp.simplify((numd/dend).subs({kp:lam*kp,kl:lam*kl,kf:lam*kf})-lam*numd/dend)==0)
