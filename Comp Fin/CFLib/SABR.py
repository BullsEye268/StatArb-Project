import math
import cmath
from math import *
import numpy as np
from CFLib.IO_utils import array_show

class SABR:

    def __init__(self, **kwargs):
        self._rho     = kwargs["rho"] 
        self._beta    = kwargs["beta"] 
        self._eta     = kwargs["eta"] 
        self._alpha   = kwargs["alpha"] 
# ----------------------------------------

    @property
    def rho(self): return self._rho
    @property
    def beta(self): return self._beta
    @property
    def eta(self)  : return self._eta
    @property
    def alpha(self) : return self._alpha



count = 0
def sabr_step( rand, fw=1, Vol=.1, beta=1.0, rho=0.0, eta=0.0, dt=.1, N=1):
        Bl   = 1.e-04
        vo   = Vol
        fo   = fw

        z    = rand.normal(size=N)
        w    = rand.normal(size=N)

        mask = ( fw < Bl)
        fo   = np.where(mask,1., fo)
        
        X  = sqrt(dt)*vo*np.exp((beta-1)*np.log(fo));
        fn = fo * np.exp( X*( - .5*X + (sqrt(1.-rho*rho)*z + rho*w) ) );
        vn = vo * np.exp(-.5*pow(eta,2) * dt + eta * sqrt(dt) * w);   

        fn   = np.where(mask,Bl/2, fn)

        return fn, vn



EPS = 1.e-08
def SABR_evol(rand, model, So=1.0, tf=[0.,1.], dt = .1, N = 1):

    '''
    @params rand:  random number generator
    @params cev :  the CEB object
    @parmas tf  :  time schedule of the output
    @params dt  :  step size of the cir trajectory simulation
    @params N   :  number of trajectories
    '''

    Nt   = len(tf)
    S    = np.zeros(shape = ( Nt, N ), dtype=np.float64 )
    Sn   = np.full( N, So, dtype=np.float64)
    Vn   = np.full( N, model.alpha, dtype=np.float64)
    p    = 0

    S[p] = Sn;
    tn   = tf[0]
    p   += 1

    for tm in tf[1:]:
        t   = tn
        while True:
            if t + dt > tm: break
            So = Sn
            Vo = Vn
            Sn, Vn = sabr_step( rand, fw=So, Vol=Vo, beta=model.beta, rho=model.rho, eta=model.eta, dt=dt, N=N)
            t += dt

        if tm - t >= EPS:
            So = Sn
            Vo = Vn
            eps = tm-t
            Sn, Vn = sabr_step( rand, fw=So, Vol=Vo, beta=model.beta, rho=model.rho, eta=model.eta, dt=eps, N=N)
            t += eps
        tn = t

        S[p] = Sn
        p += 1

    return S
# ----------------------------------------------------------
