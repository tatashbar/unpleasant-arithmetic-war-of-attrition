from model3 import solve, BASE
P=dict(BASE,cF=0.0,dl=0.04664,mu=0.5332,zM=0.09827,zF=0.04824,h=0.8643,om=1/19,d=0.003144,S=0.4758,bbar=2.399)
r=0.14288
for hs in [1e-3,1e-4]:
    a=solve(r+hs,P); b=solve(r-hs,P)
    print(hs,solve(r,P)['reg'],(a['EPi']-b['EPi'])/(2*hs),(a['pM']-b['pM'])/(2*hs))
for dl in [0,0.01,0.02,0.03,0.04,0.04664]:
    Q=dict(P,dl=dl); a=solve(r+1e-4,Q); b=solve(r-1e-4,Q); o=solve(r,Q)
    print(dl,o['reg'],round((a['EPi']-b['EPi'])/2e-4,4),round((a['pM']-b['pM'])/2e-4,4))
