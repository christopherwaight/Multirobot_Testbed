import csv,numpy as np
D='experiments/outputs/ten_robot/'
L=lambda f:list(csv.DictReader(open(D+f)))
F=float; st=L('study_strength.csv'); no=L('study_noise.csv'); fn=L('study_full_noise.csv')
for c in('eddy','front'):
    g=[r for r in st if r['controller']==c and r['fit']=='tuned' and F(r['strength'])==.25]
    for k in('final_error','rms_error','worst_hold_error','start_error','ride_speed'): 
        a=np.array([F(r[k]) for r in g]); print(c,'quad full-tuned on quarter strength',k,np.round([a.min(),np.median(a),a.max()],4))
    a=[r for r in st if r['controller']==c and r['fit']=='tuned_weak' and F(r['noise'])==.002]
    b=[r for r in no if r['controller']==c and r['fit']=='cubic' and F(r['noise'])==.002]
    b2=[r for r in no if r['controller']==c and r['fit']=='tuned' and F(r['noise'])==.002]
    print(c,'same starts/headings',all(x['x0']==y['x0'] and x['heading']==y['heading'] for x,y in zip(a,b)),len(a),len(b),'cubic ok',sum(r['success']=='True' for r in b),'weak-tuned',sum(r['success']=='True' for r in a),'strong-tuned',sum(r['success']=='True' for r in b2))
    print('   rms medians cubic/weak',np.median([F(r['rms_error']) for r in b]),np.median([F(r['rms_error']) for r in a]))
for c in('s1','eddy','front'):
    ok=[F(r['rms_error']) for r in fn if r['controller']==c and r['success']=='True']; print(c,'rms quartiles',np.percentile(ok,[25,50,75,100]))
