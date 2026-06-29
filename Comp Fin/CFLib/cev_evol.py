#!/usr/bin/env python3
# ----------------------------------------

from math import *
import numpy as np
from CFLib.IO_utils import array_show

'''
A selection of CIR evolution algorithm
    cir_euler  ( rand, cir, tf, dt, N):
    QT_cir_evol( rand, cir, tf, dt, N):
    fe_cir_evol( rand, cir, tf, dt, N):
'''

EPS   = 1.e-08
S_eps   = 1.e-08

def euler_step(rand, So, beta, vol, dt, N):
        eta  = rand.normal(size=N)
        Dn   = vol*np.pow(So, (beta-1))*sqrt(dt)
        Sn   = So*np.exp( (-.5*Dn + eta)*Dn)
        Sn   = np.where(Sn < S_eps, S_eps/2., Sn)
        return Sn
# ---------------------------------------------------------------------

def cev_evol( rand, beta, vol, tf, dt, N):

    '''
    @params rand:  random number generator
    @params cev :  the CEB object
    @parmas tf  :  time schedule of the output
    @params dt  :  step size of the cir trajectory simulation
    @params N   :  number of trajectories
    '''

    Nt   = len(tf)
    S    = np.zeros(shape = ( Nt, N ), dtype=np.float64 )
    Sn   = np.full( N, 1.0, dtype=np.float64)
    p    = 0

    S[p] = Sn;
    tn   = tf[0]
    p   += 1

    for tm in tf[1:]:
        t   = tn
        while True:
            if t + dt > tm: break
            So = Sn
            Sn = euler_step( rand, So, beta, vol, dt, N)
            t += dt

        if tm - t >= EPS:
            So = Sn
            eps = tm-t
            Sn = euler_step( rand, So, beta, vol, eps, N)
            t += eps
        tn = t

        S[p] = Sn
        p += 1

    return S
# ----------------------------------------------------------
