# Runner: cover a region of (S,c,e,k) by an initial grid, certify each box (bisecting where needed) on 4 cores.
import sys, time, json, itertools, numpy as np
from multiprocessing import Pool
from tm10_box import solve
def job(box):
    t=time.time()
    try: r=solve(box); return box,len(r),min(x[1] for x in r),time.time()-t,None
    except Exception as ex: return box,0,None,time.time()-t,str(ex)
if __name__=='__main__':
    spec=json.loads(sys.argv[1])          # {"S":[lo,hi,n],"c":[...],"e":[...],"k":[...]}
    axes=[np.linspace(spec[d][0],spec[d][1],spec[d][2]+1) for d in 'Scek']
    boxes=[tuple((float(a[i]),float(a[i+1])) for a,i in zip(axes,idx)) for idx in itertools.product(*[range(len(a)-1) for a in axes])]
    tot=0; fmin=9; fails=0; t0=time.time()
    with Pool(4) as p:
        for n,(box,cnt,fm,dt,err) in enumerate(p.imap_unordered(job,boxes)):
            if err: fails+=1; print('FAIL',box,err,flush=True); continue
            tot+=cnt; fmin=min(fmin,fm)
            print('%d/%d %s leaves %d min %.3e %.0fs'%(n+1,len(boxes),box,cnt,fm,dt),flush=True)
    print('REGION',spec,'leaves',tot,'min lower bound %.3e'%fmin,'fails',fails,'time %.0fs'%(time.time()-t0))
    print('CERTIFIED' if fails==0 else 'NOT CERTIFIED')
