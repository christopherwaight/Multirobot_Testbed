import sys; sys.path.insert(0,'.')
import numpy as np
from src.control.cubic_primitives import *
from src.fields.environments.Double_Gyre import double_gyre_static as dg
ring=lambda n,r,p:r*np.column_stack([np.cos(p+2*np.pi*np.arange(n)/n),np.sin(p+2*np.pi*np.arange(n)/n)])
form=lambda rho,h:np.vstack([ring(7,rho,np.pi/2+h),ring(3,rho/2,np.pi/2+h+np.pi/21)])
def tangent_ok(x,y,h,rho=.15):
    P=form(rho,h); th=fit_cubic(P,np.array([dg(x+p[0],y+p[1]) for p in P]))
    s1,g,H,E=s1_derivatives(*th); t=E[:,np.argmax(np.abs(E.T@g))]; return abs(t[1])>abs(t[0])
bad=0;n=0;margin=[]
for x in np.linspace(.01,.49,25):
    for y in np.linspace(-.49,.49,50):
        exact=x+abs(y)<.5
        for h in (0,.2,.45,.7):
            n+=1
            if tangent_ok(x,y,h)!=exact: bad+=1; margin.append(abs(x+abs(y)-.5))
print('fit tangent vs |x|+|y|<1/2: disagree',bad,'of',n,'max margin from boundary',max(margin) if margin else 0)
# strength invariance and rotation of formation on eddy/front errors; feature noise gain
from src.fields.environments import Eddy_In_Stream as ed
rng=np.random.default_rng(0); P=form(.3,.3); inv=np.linalg.inv(np.array([cubic_basis(*p) for p in P]))
m=0
for _ in range(200):
    c=rng.uniform(-.8,.8,2); a=rng.uniform(.05,4)
    f=lambda s:eddy_error(*fit_cubic(P,np.array([ed.eddy_in_stream(*(c+p),0,{'omega0':.4*s}) for p in P])),.3)
    m=max(m,np.linalg.norm(f(1)-f(a)))
print('Prop 4 max change of e',m)
# noise std of gradient and Hessian entries at 2 mm/s, radius .15 and .30
for rho in (.15,.3):
    I=np.linalg.inv(np.array([cubic_basis(*p) for p in form(rho,0)])); print(rho,'std per derivative order at 2 mm/s', [float(np.round(.002*np.linalg.norm(I[i],axis=1).max(),4)) for i in ([1,2],[3,4,5],[6,7,8,9])])
