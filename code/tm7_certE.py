# Rigorous check that J_E^0(483/50; S) > 0 for all S in (0,1), i.e. theta_E(S) > 9.66 for every S (limit family),
# and (last block) that J_E^0(9.6631575; 0.460788) < 0, i.e. Theta_E <= 9.6631575.
# Num(S) = P1(S) log(1-S) + P2(S) log(1-S/B) + P0(S), B = 483/50; J_E^0(B;S) = Num / (1932 S^2 (1-S)^2 (483-50S)^2). Coefficients from tm7_closedforms.py.
from fractions import Fraction as F
import mpmath as mp
iv=mp.iv; iv.dps=40; mp.mp.dps=40
P1=[225357174,-497372148,235017174,-500000]          # = -2*(250000S^3-117508587S^2+248686074S-112678587), ascending
P2=[-225357174,497372148,-235017174,500000]          # coefficients of log(1-S/B), ascending
P0=[0,202028274,-334413261,41827800]
B=F(483,50)
def poly(c,s): 
    r=0
    for k,a in enumerate(c): r+=a*s**k
    return r
def num_iv(s):  # s an iv interval
    return poly(P1,s)*iv.log(1-s)+poly(P2,s)*iv.log(1-s/iv.mpf(483)*50)+poly(P0,s)
def dnum_iv(s):
    dP=lambda c:[k*c[k] for k in range(1,len(c))]
    return poly(dP(P1),s)*iv.log(1-s)-poly(P1,s)/(1-s)+poly(dP(P2),s)*iv.log(1-s*50/iv.mpf(483))-poly(P2,s)/(iv.mpf(483)/50-s)+poly(dP(P0),s)
# Region A: (0, sA]: exact series a_n, n<=M, plus tail bound
M=60; sA=F(1,10)
def coef(n):  # coefficient of S^n
    a=F(0)
    for j,p in enumerate(P1):
        if n-j>=1: a+=F(p)*F(-1,n-j)
    for j,p in enumerate(P2):
        if n-j>=1: a+=F(p)*F(-1,n-j)/B**(n-j)
    if n<len(P0): a+=P0[n]
    return a
a=[coef(n) for n in range(M+1)]
assert all(a[n]==0 for n in range(3)), a[:3]
C=sum(abs(p) for p in P1)+sum(abs(p) for p in P2)       # |a_n| <= C/(n-3) for n>=4
tail=float(C)*float(sA)**(M+1-3)/(1-float(sA))           # bound on sum_{n>M} |a_n| S^{n-3} for S<=sA
# lower bound of g(S)=sum_{n=3}^M a_n S^{n-3} on [0,sA] by interval subdivision
lo=mp.inf; K=200
for i in range(K):
    s=iv.mpf([float(sA)*i/K, float(sA)*(i+1)/K])
    g=sum(iv.mpf(a[n].numerator)/a[n].denominator*s**(n-3) for n in range(3,M+1))
    lo=min(lo,mp.mpf(g._mpi_[0]))
print('Region A (0,0.1]: min of truncated Num/S^3 >= %.6g, tail <= %.3g, a_3 = %s'%(float(lo),tail,a[3]))
okA=float(lo)>tail
# Region B: [0.1, sC] adaptive bisection with mean-value form
sC=mp.mpf('0.995'); stack=[(mp.mpf('0.1'),sC)]; nint=0; worst=mp.inf
while stack:
    l,r=stack.pop(); c=(l+r)/2; s=iv.mpf([l,r])
    d=dnum_iv(s); D=max(abs(mp.mpf(d._mpi_[0])),abs(mp.mpf(d._mpi_[1])))
    v=num_iv(iv.mpf([c,c]))-iv.mpf(D)*iv.mpf((r-l)/2)
    val=mp.mpf(v._mpi_[0])
    if val>0: nint+=1; worst=min(worst,val)
    else:
        if r-l<mp.mpf('1e-12'): print('FAIL near',c); break
        stack+= [(l,c),(c,r)]
print('Region B [0.1,0.995]: %d intervals certified, min lower bound %.4g'%(nint,float(worst)))
# Region C: [0.995,1): P1<0 there and log(1-S) <= log(0.005)
s=iv.mpf([0.995,1]); p1=poly(P1,s); rest=poly(P2,s)*iv.log(1-s*50/iv.mpf(483))+poly(P0,s)
lowC=(-mp.mpf(p1._mpi_[1]))*(-mp.log(mp.mpf('0.005')))+mp.mpf(rest._mpi_[0])
assert mp.mpf(p1._mpi_[1])<0
print('Region C [0.995,1): P1 in',p1,' lower bound of Num >= %.4g'%float(lowC))
print('CERTIFIED' if okA and lowC>0 and not stack else 'NOT certified')
# Upper end of the bracket.  Closed form of the limit family (any B > 1, 0 < S < 1):
#   J_E^0(B;S) = 2 (L/B) M_1 - T,   L = ln((B-S)/(B(1-S))),
#   M_1 = 1/(1-S) + S/(2(1-S)^2) - 1/(B-S) - S/(2(B-S)^2),
#   T   = -L/(2(B-S)^2) + (1/2)[ L/S^2 + 1/(S(B-S)) - 1/(S(1-S)) - 1/(2(B-S)^2) + 1/(2(1-S)^2) ].
# J_E^0(9.6631575; 0.460788) < 0 and the single crossing of J_E^0 in B give theta_E(0.460788) < 9.6631575.
def JE0_iv(Bs,Ss):
    Bv=iv.mpf(Bs); Sv=iv.mpf(Ss)
    LB=iv.log(Bv-Sv)-iv.log(Bv)-iv.log(1-Sv)
    M1=1/(1-Sv)+Sv/(2*(1-Sv)**2)-1/(Bv-Sv)-Sv/(2*(Bv-Sv)**2)
    T=-LB/(2*(Bv-Sv)**2)+(LB/Sv**2+1/(Sv*(Bv-Sv))-1/(Sv*(1-Sv))-1/(2*(Bv-Sv)**2)+1/(2*(1-Sv)**2))/2
    return 2*LB/Bv*M1-T
ends=lambda v:(mp.nstr(mp.mpf(v._mpi_[0]),14),mp.nstr(mp.mpf(v._mpi_[1]),14))
sq=iv.mpf('0.46'); vN=num_iv(sq)/(1932*sq**2*(1-sq)**2*(483-50*sq)**2); vC=JE0_iv('9.66','0.46')
print('Closed form against Num at B = 9.66, S = 0.46: [%s, %s] and [%s, %s]'%(ends(vC)+ends(vN)))
vL=JE0_iv('9.6631574','0.460788'); vU=JE0_iv('9.6631575','0.460788')
print('J_E^0(9.6631574; 0.460788) in [%s, %s]  positive: %s'%(ends(vL)+(mp.mpf(vL._mpi_[0])>0,)))
print('J_E^0(9.6631575; 0.460788) in [%s, %s]  negative: %s'%(ends(vU)+(mp.mpf(vU._mpi_[1])<0,)))
print('UPPER END CERTIFIED: Theta_E <= 9.6631575' if mp.mpf(vU._mpi_[1])<0 else 'upper end NOT certified')
