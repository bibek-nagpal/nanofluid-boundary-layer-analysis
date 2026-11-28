"""Symbolic elimination of pressure from Sandeep et al. (2026) Eqs.(11)-(12); compare with printed Eq.(14)."""
import sympy as sp
x,k,A1,A2,A3,A4,M,Gr=sp.symbols('xi kappa A1 A2 A3 A4 M Gr',positive=True)
F=sp.Function('F')(x); H=sp.Function('H')(x)
R=x+k
F1,F2,F3,F4=[F.diff(x,i) for i in (1,2,3,4)]
# Eq.(12):  A1 k/R (F'^2 - F F'' - F F'/R) = -2kP/R - A3 M (F'-1) + A4 Gr H + A2 (F''' + F''/R - F'/R^2)
G = -A1*(k/R)*(F1**2-F*F2-F*F1/R) - A3*M*(F1-1) + A4*Gr*H + A2*(F3+F2/R-F1/R**2)
P = R*G/(2*k)
# Eq.(11): P' = A1 F'^2 / R   ->  residual * R/(2k)... use (2k/R)(P' - A1F'^2/R)
res = sp.expand(sp.simplify((P.diff(x) - A1*F1**2/R)*2*k/R))
printed = (A2*(F4+F1/R**3+2*F3/R-F2/R**2) - A3*M*(F2+(F1-1)/R)
           - A1*(k/R)*(F1*F2-F*F3+(F1**2-F*F2)/R - F*F1/R**2) + A4*Gr*(H.diff(x,2)+H.diff(x)/R))
derived = (A2*(F4+F1/R**3+2*F3/R-F2/R**2) - A3*M*(F2+(F1-1)/R)
           - A1*(k/R)*(F1*F2-F*F3+(F1**2-F*F2)/R + F*F1/R**2) + A4*Gr*(H.diff(x)+H/R))
print("derived - (G'+G/R - ...) :", sp.simplify(res - sp.expand(derived)))
print("printed - derived        :", sp.simplify(sp.expand(printed-derived)))
