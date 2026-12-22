"""Do the third star's velocity residuals depend on the phase of the inner pair (line blending with the pair)?"""
import joint_fit as j
import numpy as np
from common import P_IN, RES, T0
D = np.load(RES/"joint.npz"); m = j.model(D["best"][None]); r = j.v - m[1][0]; ph = ((j.tv - T0)/P_IN - .026) % 1
A = np.c_[np.ones(len(r)), np.sin(2*np.pi*ph), np.cos(2*np.pi*ph)]; w = 1/np.hypot(j.ev, 1.3); c = np.linalg.lstsq(A*w[:, None], r*w, rcond=None)[0]; e = np.sqrt(np.diag(np.linalg.inv((A*w[:, None]).T@(A*w[:, None]))))
print("rms %.2f km/s; sin %.2f+-%.2f, cos %.2f+-%.2f; rms after %.2f" % (r.std(), c[1], e[1], c[2], e[2], (r - A@c).std()))
print("lag-1 (same visit) pairs:", [(round(float(j.tv[k])), round(float(r[k]), 1), round(float(r[k+1]), 1)) for k in range(len(r)-1) if j.tv[k+1] - j.tv[k] < .2])
o = np.argsort(ph); print([(round(float(ph[k]), 2), round(float(r[k]), 1)) for k in o])
