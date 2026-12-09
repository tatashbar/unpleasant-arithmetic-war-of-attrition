# Proof check for theta_P(S) > 4 on (0,1): J_P^0(4;S) = N(S)/(12 S^2 (1-S)^3 (4-S)^3),
# N = q(S) ln(4(1-S)/(4-S)) + 96S - 300S^2 + 213S^3 - 45S^4,  q = 33S^4-236S^3+528S^2-480S+128.
# Power series N = sum N_n S^n: N_0..N_3 = 0, N_4 = 81/8, N_n > 0 for all n >= 5 (exact for n<=12; bound for n>=13).
from fractions import Fraction as F
import mpmath as mp
from tm5_lim import JP
q=[128,-480,528,-236,33]; P=[0,96,-300,213,-45]
def u(m): return -(1-F(1,4**m))/m if m>=1 else F(0)       # ln(1-S)-ln(1-S/4) = sum u_m S^m
def Nn(n): return sum(F(q[j])*u(n-j) for j in range(5) if n-j>=1)+(P[n] if n<5 else 0)
print('N_0..N_4:',[Nn(n) for n in range(5)])
print('N_5..N_12 > 0:',all(Nn(n)>0 for n in range(5,13)),[float(Nn(n)) for n in range(5,13)])
# n>=13: N_n = A_n + B_n, A_n = -sum q_j/(n-j) = 3(9n^4-90n^3+303n^2-158n-1024)/(n(n-1)(n-2)(n-3)(n-4)), |B_n| <= 34048 4^{-n}/(n-4)
A=lambda n: F(3*(9*n**4-90*n**3+303*n**2-158*n-1024),n*(n-1)*(n-2)*(n-3)*(n-4))
assert all(A(n)==-sum(F(q[j],n-j) for j in range(5)) for n in range(5,60))
lowA=3*(9-F(90,13)-F(158,13**3)-F(1024,13**4))          # n*A_n >= lowA for n>=13 (denominator <= n^4, -90/n+303/n^2 >= -90/13)
print('n*A_n >= %.4f for n>=13; |n*B_n| <= %.2e at n=13 and decreasing'%(float(lowA),34048*13/4**13/9))
mp.mp.dps=30
for S in [1e-3,0.2,0.5,0.9]:
    Sm=mp.mpf(S); qq=sum(c*Sm**k for k,c in enumerate(q)); N=qq*mp.log(4*(1-Sm)/(4-Sm))+sum(c*Sm**k for k,c in enumerate(P))
    print('S=%g closed form %.12g  quad %.12g'%(S,float(N/(12*Sm**2*(1-Sm)**3*(4-Sm)**3)),JP(4,S)))
