# SPDX-License-Identifier: GPL-3.0-or-later
"""Ringdown frequency, mode ratio and radiated energy of an AthenaK merger run: python nr_merger_check.py RUN_DIR
Expected: M omega = 0.3737 - 0.0890i (non-rotating hole), h22/h20 = -1.2247 (symmetry), both for the head-on run only."""
import glob
import sys

import numpy as np
from scipy.optimize import least_squares
from nr_merger_movie import mode
R = sys.argv[1]
for r in (20,30):
    t,h=mode(R,r,2,2); _,h0=mode(R,r,2,0); k=np.argmax(abs(h)); print('r',r,'peak |rpsi4| %.3e at t=%.1f, end %.1f'%(abs(h[k]),t[k],t[-1]),'ratio at peak',h[k]/h0[k])
    y=h.real
    for a in (10,15,20,25):
      for L in (35,):
        s=(t>t[k]+a)&(t<t[k]+a+L); T=t[s]-t[s][0]; Y=y[s]/abs(y[s]).max()
        best=min((least_squares(lambda p:np.exp(p[1]*T)*(p[2]*np.cos(p[0]*T)+p[3]*np.sin(p[0]*T))-Y,[w,-.09,1,.1]) for w in (.3,.37,.45)),key=lambda q:q.cost)
        print('  from peak+%d: M omega = %.4f %+.4fi  rms %.1e'%(a,best.x[0],best.x[1],np.sqrt(2*best.cost/T.size)))
    # radiated energy: E = r^2/(16 pi) sum |int psi4 dt|^2 dt ; h = r psi4
    E=0
    for l in (2,3,4):
        for m in range(-l,l+1):
            tt,q=mode(R,r,l,m); w=tt>12; q=q[w]; tt=tt[w]; I=np.cumsum((q[1:]+q[:-1])/2*np.diff(tt)); I=I-I[-1]; E+=np.sum(abs(I)**2*np.diff(tt))/(16*np.pi)
    print('  radiated energy / M ~ %.2e'%E)
d=np.loadtxt(glob.glob(R + '/*.z4c.user.hst')[0]); 
for T in (0,1,20,50,75,100,150): i=np.argmin(abs(d[:,0]-T)); print('t %.0f H-norm2 %.2e'%(d[i,0],d[i,3]))
