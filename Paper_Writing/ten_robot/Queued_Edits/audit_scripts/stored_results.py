import sys; sys.path.insert(0,'.'); sys.path.insert(0,'experiments')
import numpy as np, csv
from scipy import stats
D='experiments/outputs/ten_robot/'
def load(f):
    R=list(csv.DictReader(open(D+f)))
    for r in R:
        for k,v in r.items():
            if v in('True','False'): r[k]=v=='True'
            else:
                try:r[k]=float(v)
                except: pass
    return R
q=lambda a:tuple(np.round(np.percentile(a,[50,25,75,100]),4))
for f in('summary.csv','study_full_noise.csv'):
    R=load(f); print(f,len(R))
    for c in('s1','eddy','front'):
        g=[r for r in R if r['controller']==c]; ok=[r for r in g if r['success']]
        print(c,len(ok),len(g),'settle',q([r['settle_time'] for r in ok]),'rms',q([r['rms_error'] for r in ok]),'worst hold',max(r['worst_hold_error'] for r in ok),'ride',np.nanmin([r['ride_speed'] for r in g]) if c=='front' else '')
        if c=='s1': print({s:sum(r['success'] for r in g if r['start_name']==s) for s in ['S%d'%i for i in range(1,8)]})
F=load('full_noise_failures.csv'); print('failures')
for r in F: print({k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items()})
N=load('study_noise.csv')
print('noise')
for c in('s1','eddy','front'):
  for fit in('cubic','tuned'):
    print(c,fit,[(l,sum(r['success'] for r in N if r['controller']==c and r['fit']==fit and r['noise']==l)) for l in sorted({r['noise'] for r in N})])
St=load('study_strength.csv'); print('strength')
for k in dict.fromkeys((r['controller'],r['fit'],r['strength'],r['noise']) for r in St):
    g=[r for r in St if (r['controller'],r['fit'],r['strength'],r['noise'])==k]; s=[r['settle_time'] for r in g if r['success']]
    print(k,len(s),len(g),'settle med',np.median(s) if s else None,'rms med',round(np.median([r['rms_error'] for r in g]),4), 'max err',round(max(r['worst_hold_error'] for r in g),3))
base=load('summary.csv')
for c in('eddy','front'): print('first 21 full-strength settle',c,np.median([r['settle_time'] for r in [r for r in base if r['controller']==c][:21]]))
O=load('study_observer.csv'); print('observer')
for rb in('ideal','hardware'):
    g=[r for r in O if r['robot']==rb]; print(rb,len(g),{k:(round(np.median([r[k] for r in g]),4),round(max(r[k] for r in g),4)) for k in('off_path','same_time','final')})
C=load('study_crossing.csv'); print('crossing')
for f in dict.fromkeys(r['formation'] for r in C):
    g=[r for r in C if r['formation']==f]; print(f,sum(r['crossed'] for r in g),len(g),'fails',{r['start_name'] for r in g if not r['crossed']},'maxfinal',max(r['final_error'] for r in g if r['crossed']), 'swing',max(r['swing'] for r in g))
G=load('study_gyre.csv'); print('gyre')
for c in('cubic_s1','quad_s1','quad_D','cubic_no_coast'):
  for e in(.05,.1,.15):
    g=[r for r in G if r['controller']==c and r['eps']==e]; L=[abs(r['lost_y']) for r in g if r['lost_y']==r['lost_y']]
    print(c,e,len(g),'reach',round(100*np.mean([r['success'] for r in g]),1),'kept',round(100*np.mean([r['retained'] for r in g]),1),'lost n',len(L),'near',round(100*np.mean(np.array(L)<.1),1) if L else None,{o:sum(r['outcome']==o for r in g) for o in {r['outcome'] for r in g}})
P=np.load(D+'paths.npz'); p=P['paths']; ctl=P['controller']; s1=p[ctl=='s1'][:40]
sw=[np.abs(a[np.abs(a[:,1])<.08,0]).max() for a in s1]; print('swing S1-S4 max',max(sw), 'med S1-3',np.median(sw[:30]))
print('fisher 18/21 vs 21/21',stats.fisher_exact([[18,3],[21,0]])[1],'37/42 vs 42/42',stats.fisher_exact([[37,5],[42,0]])[1])
