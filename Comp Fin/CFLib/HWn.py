#!/usr/bin/env python3

from sys import stdout as cout
from math import *
from scipy import linalg
import numpy as np
import itertools
try:
    from CFLib.P_0T import Zc
    from CFLib.IO_utils import mat_show, array_show
except ModuleNotFoundError:
    from P_0T import Zc
    from IO_utils import mat_show, array_show

END="\m# ----------\n"
# -----------------------------------------------------

class HWn:
    
    class_name = 'HWn'

    def __init__(self, **kwargs):
        self.rho     = kwargs["rho"] 
        self.hw_list = kwargs["hw_list"] 
        self.nrModels  = len(self.hw_list)

        self.s = np.array( [ x["sigma"] for x in self.hw_list] )
        self.g = np.array( [ x["gamma"] for x in self.hw_list] )

    # --------------------


    def show(self):
        print("@ %-12s: %-8s" %("Info", "rho")); mat_show(self.rho)
        for hw in self.hw_list:
            print(f"Hw: {hw}")
    # --------------------

    def m_X(self, Dt):
        return ( np.exp(-self.g*Dt) - 1 )

    def Cov_X(self, dt):
        '''
        Returns the suqre root of the covariance matrix
        '''
        #
        # S_pq = sigma_p * sigma_q
        #
        S_pq        =  np.array( [ (a*b) for a,b in itertools.product(self.s, self.s)] ).reshape(self.nrModels, self.nrModels)

        #
        # Gamma_{pq} = \gamma_p + \gamma_q
        #
        Gamma_pq  =  np.array( [ (a+b) for a,b in itertools.product(self.g, self.g ) ] ).reshape(self.nrModels, self.nrModels)

        COV = ( S_pq*self.rho/Gamma_pq )* ( 1. - np.exp(-Gamma_pq*dt))
        return COV, linalg.cholesky(COV)
    # -------------------------------------------------------------------------------


    """
    def f_Sigma( self,  T ):

        '''
        The continuum  expression for the variance of 'f(0,T)'
        '''

        #
        # S_pq = sigma_p * sigma_q
        #
        S_pq        =  np.array( [ (a*b) for a,b in itertools.product(self.s, self.s)] ).reshape(self.nrModels, self.nrModels)

        #
        # g^p * g^q
        #
        h_pq  =  np.array( [ p*q  for p,q in itertools.product(self.g, self.g ) ] ).reshape(self.nrModels, self.nrModels)

        #
        # ( 1 - e^{-g^p N dt } )/g^p + ( 1 - e^{-g^q N dt } )/g^q
        #
        H_pq  =  np.array( [ (1 - exp(-p*T) )/p  + (1 - exp(-q*T) )/q  for p,q in itertools.product(self.g, self.g ) ] ).reshape(self.nrModels, self.nrModels)

        #
        # Gamma_{p+q} = \gamma_p + \gamma_q
        #
        Gamma_pq  =  np.array( [ (a+b) for a,b in itertools.product(self.g, self.g ) ] ).reshape(self.nrModels, self.nrModels)

        return ( S_pq*self.rho/h_pq*( T - H_pq + ( 1. - np.exp(-Gamma_pq*T))/Gamma_pq) ).sum()
    """
    # -------------------------------------------------------------------------------

    def m_f(self, Dt, t, T, Xt):
        m = (1 - np.exp( - self.g*(T-t)[:,None,None])) * Xt/(1. - np.exp(-self.g*Dt))
        return Dt*m.sum(axis=2)
    # --------------------------------------------------------------------------------------

    def Sigma_f( self, Dt, T ):

        '''
        The discrete expression for the variance of 'f(0,T)'
        '''

        if isinstance(T, float) or isinstance(T, int):
            T  = np.array([T]).astype(np.float64)

        # E[ zeta^p zeta^q ] =  s^p s^q rho_pq ( 1 - e^{-Gamma_pq dt} )/Gamma_pq
        Cov_Delta, tau = self.Cov_X( Dt) 

        #
        # Gamma_{p+q} = \gamma_p + \gamma_q
        #
        Gamma_pq  =  np.array( [ (a+b) for a,b in itertools.product(self.g, self.g ) ] ) 

        #
        # ( 1 - e^{-g^p dt } ) ( 1 - e^{-g^q dt } )
        #
        h_pq  =  np.array( [ (1 - exp(-p*Dt) )*(1 - exp( -q*Dt))  for p,q in itertools.product(self.g, self.g ) ] )

        #
        # ( 1 - e^{-g^p N dt } )/( 1 - e^{-g^p dt } ) + ( 1 - e^{-g^q N dt } )/( 1 - e^{-g^q dt } )
        #
        H_pq  =  np.array( [ (1 - np.exp(-p*T) )/(1 - exp( -p*Dt))  + (1 - np.exp(-q*T) )/(1 - exp( -q*Dt))  for p,q in itertools.product(self.g, self.g ) ] )

        #
        # ( 1 - e^{-Gamma_pp T } )/( 1 - e^{-Gamma_pq dt } )
        #
        H_gamma = (1 - np.exp(-Gamma_pq[:,None]*T[None,:]) )/(1 - np.exp( -Gamma_pq[:,None]*Dt))  


        return (( ( Dt*Dt * Cov_Delta.reshape(-1) )/h_pq )[:,None] * ( T[None,:]/Dt - H_pq + H_gamma )).sum(axis=0)
    # --------------------------------------------------------------------------------------


    #
    # X.shape   = ( nSteps+1, N, nrModels))
    #
    def BondPriceProcess( self, zc, Dt, t, T, Xt):
        #
        # \int_t^T phi(s) ds
        #
        phi_T = self.IntPhi(zc, Dt, t, T)
        m_f   = self.m_f( Dt, t, T, Xt)
        s2    = self.Sigma_f(Dt, T-t)
        return np.exp( - phi_T[:,None] - m_f + .5*s2[:,None] )
    # -----------------------------------

    def IntPhi( self, zc, Dt, t, T ):
        '''
         \int_0^T phi(s) ds = - log( P(0,T) ) + \Sigma^2(0, T)
        '''
        P_0T = zc.P_0t(T)
        P_0t = zc.P_0t(t) 
        return -np.log( P_0T/P_0t ) + .5*self.Sigma_f(Dt, T) - .5*self.Sigma_f(Dt, t) 
# ----------------------------------------

def HW_n_evol( rand, model, dt, nSteps, N, verbose = False ):
    '''
        model  : HW_n model
        dt     : step size
        nSteps : number of steps for the trajectory
        N      : number of trajectories

        returns: M( nSteps+1, 2, N)
        M[:][0] = short rate
        M[:][1] = integral of the short rate
    '''

    #
    # tau: shape( nrModels, nrModels)
    #
    Cov, tau = model.Cov_X(dt)
    mf  = model.m_X(dt)

    nrModels = model.nrModels

    X_n = np.zeros( shape=(N, nrModels))
    f   = np.zeros( shape=( nSteps+1, N))
    X   = np.zeros( shape=( nSteps+1, N, nrModels))

    for n in range(nSteps):
        w      = rand.normal ( size=( N, nrModels))
        w      = np.dot( w, tau)
        X_n    = X_n + mf*X_n + w
        X[n+1] = X_n
        f[n+1] = f[n] + X[n].sum(axis=1)*dt
        if verbose:
            cout.write("T = %10.4f\r" %(n*dt) ); 
            cout.flush()
    if verbose:
        cout.write("T = %10.4f\n" %((n+1)*dt) ); 
        cout.flush()
    print()

    return X, f
# ============================================================
