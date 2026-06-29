from math import *
import numpy as np

def BS_trj(Obj, sigma, tf, J):

    '''
    Generates J trajectories according to the Black+Scholes model
    Each trajectory is described by the tf array

    The output matrix will have the geometry S[len(tf)][J],
    For each trajectory S[0] will hold the initial value.
    '''

    nt = len(tf)-1
    S  = np.ndarray(shape = ( nt+1, J), dtype=np.double)

    DT = tf[1:] - tf[0:-1]

    S[0] = 1.0

    for n in range(nt):
        X      = Obj.normal( -.5*sigma*sigma*DT[n], sigma*sqrt(DT[n]), J)
        S[n+1] = S[n] * np.exp( X )

    return S
