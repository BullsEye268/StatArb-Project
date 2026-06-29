#!/usr/bin/env python3

import sys
from math import *
import numpy as np
try:
    from .config import get_input_parms
except ImportError:
    from config import get_input_parms

def usage():
    print("Usage: $> ./bs_greeks.py [options] [parameters]")
    print("Options:")
    print("    %-24s: this output" %("--help"))
    print("Parameters:")
    print("    %-24s: (dbl) starting value of the underlying S_o, defaults to 1.0" %("-s val" ) )
    print("    %-24s: (dbl) volatility, defaults to .10" %("-sgma val" ) )
    print("    %-24s: (dbl) strike, defaults to 1.0" %("-k val" ) )
    print("    %-24s: (dbl) interest rate, defaults to 0.0" %("-r val" ) )
    print("    %-24s: (dbl) dividends, defaults to 0.0" %("-q val" ) )
    print("    %-24s: (dbl) time to maturity expressed in years, defaults to 1.0" %("-T val" ) )
# ---------------------------------------------------

phi = lambda x : np.exp (-.5*x*x)/sqrt(2*pi)

#
# x = Fw/k
# s = sigma*sqrt(t)
#
def __d1( x, s): return  log(x)/s + .5*s ;
def __d2( x, s): return  log(x)/s - .5*s ;


def bs_an_put_vega(k=1, sigma = 0.20, Fw=1.0, t=1.0):

	s     = sqrt(sigma * sigma * t);
	if  s > 3.0e-08 : return __d2(Fw/k, s) * phi( __d1(Fw/k, s) ) / sigma;		
	else:             return 0.0



def bs_cn_put_vega(k=1, sigma = 0.20, Fw=1.0, t=1.0):
	s     = sqrt(sigma * sigma * t);
	if s > 3.0e-08 : return __d1(Fw/k, s) * phi( __d2(Fw/k, s) ) / sigma;		
	else:            return 0.0 



def old_bs_vega(k=1, z=1, sigma = 0.20, Fw=1.0, t=1.0):
    '''
        sigma = volatility
        k     = strike
        q     = dividends
        r     = short rate
        z     = exp(-r t )
        Fw    = So * epx( ( r - q) *t )
    '''
    return z*Fw*( (k/Fw) *bs_cn_put_vega(k=k, sigma=sigma, Fw=Fw, t=t) - bs_an_put_vega(k=k, sigma=sigma, Fw=Fw, t=t))
# --------------------------------------------------------------------------



def bs_put_vega(k=1, q=0.0, sigma = 0.20, So=1.0, r = 0.0, t=1.0):
    '''
        sigma = volatility
        k     = strike
        q     = dividends
        r     = short rate
        z     = exp(-r t )
        Fw    = So * epx( ( r - q) *t )
    '''
    z = exp(-r*t)
    Fw = So*exp( (r-q)*t)
    return old_bs_vega(k=k, z=z, sigma = sigma, Fw=Fw, t=t)
# --------------------------------------------------------------------------

def bs_call_vega(k=1, q=0.0, sigma = 0.20, So=1.0, r = 0.0, t=1.0):
    z = exp(-r*t)
    Fw = So*expt( (r-q)*t)
    return old_bs_vega(k=k, z=z, sigma = sigma, Fw=Fw, t=t)
# --------------------------------------------------------------------------

def Dm(x, s):
    '''
    x = k/F_t
    s = sigma*sqrt(t)
    '''
    return np.log(x)/s - s/2.

def std_bs_vega(T, sigma, k_t):
    t = np.maximum(T, 3.0e-08)
    return np.sqrt(t)*phi( Dm( k_t, sigma*np.sqrt(t)))

def bs_vega(k=1, q=0.0, sigma = 0.20, So=1.0, r = 0.0, t=1.0):
    F_t = So*exp( ( r - q)*t )
    k_t = k/F_t
    return exp(-r*t)*F_t*std_bs_vega(t, k_t) #sqrt(t)*phi( Dm( k_t, sigma*sqrt(t)))
# --------------------------------------------------------------------------



allowed_keys=["prog", "help", "k", "q", "r", "s", "sgma", "T"]

def do_task(argv):

    parms = get_input_parms(argv)
    print("argv: ", argv)
    print("parms: ", parms)

    #
    # keys in parms but not allowed
    #
    rem = set(parms.keys()) - set(allowed_keys)

    if len(rem) > 0:
        print(f'Unknown parameters: {rem}')
        return -1

    if "help" in parms.keys():
        usage()
        return 0

    k    = float(parms.get("k"   , 1.0))
    q    = float(parms.get("q"   , 0.0))
    r    = float(parms.get("r"   , 0.0))
    So   = float(parms.get("s"   , 1.0))
    sgma = float(parms.get("sgma", .10))
    T    = float(parms.get("T"   , 1.0))

    for key, val in parms.items():
        print("%12s: " %key, val)
    print()

    z = exp(-r*T)
    Fw = So*exp( ( r - q) * T )
    v1 =  old_bs_vega(k=k, z=z, sigma = sgma, Fw=Fw, t=T)
    v2 = bs_vega(k=k, q = q, r = r, So=So, sigma = sgma, t = T)
    print(f"bs_call_vega = {v1}, bs_vega = {v2}")
# -------------------------------------

if __name__ == "__main__":
    do_task(sys.argv)
