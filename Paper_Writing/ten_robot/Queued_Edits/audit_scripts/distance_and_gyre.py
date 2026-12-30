import sys; sys.path.insert(0,'.'); sys.path.insert(0,'experiments')
import numpy as np, csv
from src.control.cubic_primitives import *
from src.control import cubic_primitives as C
from src.fields.environments import Convergence_Front as fr, Eddy_In_Stream as ed
from src.fields.environments.Double_Gyre import double_gyre_static as dg
ring=lambda n,r,p:r*np.column_stack([np.cos(p+2*np.pi*np.arange(n)/n),np.sin(p+2*np.pi*np.arange(n)/n)])
form=lambda rho,h:np.vstack([ring(7,rho,np.pi/2+h),ring(3,rho/2,np.pi/2+h+np.pi/21)])
H=np.linspace(0,2*np.pi,24,endpoint=False)
def fit(f,c,rho,h):
    P=form(rho,h); return fit_cubic(P,np.array([f(*(c+p)) for p in P]))
print('EDDY |e| vs true distance (rho .30): exact Newton | fitted min..max, angle err max')
for r in (.02,.05,.1,.2,.3,.4,.5,.6,.8):
    s=.4; ex=min(.3, s*s*r/abs(s*s-r*r)) if r!=s else .3
    L=[];A=[]
    for h in H:
        e=eddy_error(*fit(ed.eddy_in_stream,np.array([r,0]),.3,h),.3); L.append(np.hypot(*e)); A.append(np.degrees(np.arccos(np.clip(-e[0]/L[-1],-1,1))))
    print(r,round(ex,3),'|',round(min(L),3),round(max(L),3),round(max(A),1))
print('FRONT'); al,n=fr.front_frame()
for d in (.02,.05,.1,.2,.3,.4,.5,.6,.8):
    t=np.tanh(d/.4); ex=min(.3,.4*t/abs(3*t*t-1)); L=[];det=[]
    for h in H:
        tu,tv=fit(fr.convergence_front,d*n,.3,h); e,_,dd=front_error(tu,tv,.3); L.append(-e@n); det.append(dd)
    print(d,round(ex,3),'| toward front',round(min(L),3),round(max(L),3),'detected',np.mean(det))
print('S1 steady gyre, distance x=.02...: exact tan(pi x)/pi ; fitted, y=.25')
for x in (.02,.05,.1,.15,.2,.3):
    L=[]
    for h in H:
        e,_=s1_error(*fit(dg,np.array([x,.25]),.15,h),.15); L.append(-e[0])
    print(x,round(min(.15,np.tan(np.pi*x)/np.pi),4),'|',round(min(L),4),round(max(L),4))
print('MOVING GYRE exact derivatives: does correction point toward separatrix?')
def derivs(x,y,t,eps,h=2e-3):
    S=lambda a,b:exact_s1(a,b,t,eps)
    g=np.array([(S(x+h,y)-S(x-h,y)),(S(x,y+h)-S(x,y-h))])/(2*h)
    return g
def Jac(x,y,t,eps,h=1e-5):
    f=lambda a,b:np.array(dg(a,b,t,{'eps':eps}))
    return np.column_stack([(f(x+h,y)-f(x-h,y))/(2*h),(f(x,y+h)-f(x,y-h))/(2*h)])
def exact_s1(x,y,t,eps):
    J=Jac(x,y,t,eps); return np.linalg.eigvalsh((J+J.T)/2)[0]
def xs(t,eps):
    a=eps*np.sin(2*np.pi*t/10); b=1-2*a; return 2/(b+np.sqrt(b*b+4*a))-1
for eps in (.05,.1,.15):
  for y in (.4,.3,.2,.1,.05,.02,-.02,-.05,-.1,-.2,-.3):
    m=[];tilt=[]
    for t in np.linspace(0,10,40,endpoint=False):
        x0=xs(t,eps); J=Jac(x0,y,t,eps); _,E=np.linalg.eigh((J+J.T)/2)
        g=derivs(x0,y,t,eps); sl=np.abs(E.T@g); nn=E[:,np.argmin(sl)]; nn=nn*np.sign(nn[0]) if nn[0]!=0 else nn
        m.append(-(nn@g)); tilt.append(np.degrees(np.arctan2(abs(nn[1]),abs(nn[0]))))
    print(eps,y,'max |s1 slope along n| ON the separatrix',round(max(map(abs,m)),3),'max tilt',round(max(tilt),1))
R=[r for f in('summary.csv','study_full_noise.csv','study_noise.csv','study_strength.csv') for r in csv.DictReader(open('experiments/outputs/ten_robot/'+f))]
print('max formation shape error, all runs',max(float(r['shape_error']) for r in R),len(R))
B=[r for r in csv.DictReader(open('experiments/outputs/ten_robot/summary.csv')) if r['controller']=='s1']
B.sort(key=lambda r:abs(float(r['rate']))); print('rate, final error',[(round(float(r['rate']),3),round(float(r['final_error']),4)) for r in B[:16]],'...',[(round(float(r['rate']),3),round(float(r['final_error']),4)) for r in B[-4:]])
for h in (0,.3): pass
P=form(1,0); print('cond',np.linalg.cond([cubic_basis(*p) for p in P]),'rank ring10',np.linalg.matrix_rank([cubic_basis(*p) for p in ring(10,1,0)]),'ring9+c',np.linalg.matrix_rank([cubic_basis(*p) for p in np.vstack([ring(9,1,0),[[0,0]]])]))
