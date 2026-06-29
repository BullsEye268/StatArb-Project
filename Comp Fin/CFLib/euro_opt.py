#!/usr/bin/env python3

import sys
from sys import stdout as cout
from scipy.stats import norm
import numpy as np
from math import *
try:
    from .config import get_input_parms
except ImportError:
    from config import get_input_parms

def Dp(x, s):
    '''
    x = k/Fw(T)
    s = sigma * sqrt(T)
    '''
    return np.log(x)/s + .5*s 
#---------------------------------------------

def Dm(x, s):
    '''
    x = k/F_t
    s = sigma*sqrt(t)
    '''
    return np.log(x)/s - s/2.
#---------------------------------------------

def cn_put( T, sigma, kT):
    t = np.maximum(T, 3.0e-08)
    val = norm.cdf(Dp(kT, sigma*np.sqrt(t)))
    return val
# ------------------------------------

def an_put( T, sigma, kT):
    t = np.maximum(T, 3.0e-08)
    return norm.cdf(Dm(kT, sigma*np.sqrt(t)))

def an_call( T, sigma, kT):
    return 1. - an_put(T, sigma, kT)
# ------------------------------------

'''
    PUT = exp(-rT)Em[ (K - S(T))^+]
        where
    S(T) = So exp( (r-q)*T)*M
        let
    Fw(T) = So exp( (r-q)*T)
    kT    = K/Fw
        then
    PUT = exp(-rT) Fw Em[ (kT - M)^+]
        = exp(-rT) Fw FwEuroPut( T, sigma, kT)
'''

def std_euro_put(T, vSigma, vKt):
    '''
    Euro put in standard form
    '''
    return ( vKt* cn_put( T, vSigma, vKt) - an_put( T, vSigma, vKt) )

def std_euro_call(T, sigma, vkT):
    '''
    Euro call in standard form
    '''
    return std_euro_put(T, sigma, vkT) + 1. - vkT

def euro_put(So, r, q, T, sigma, k):
    Fw   = So*np.exp( ( r - q) * T)
    kT   = k/Fw
    return np.exp(-r*T) * Fw * std_euro_put( T, sigma, kT)
# -----------------------

def euro_call(So, r, q, T, sigma, k):
    Fw   = So*exp( ( r - q) * T)
    kT   = k/Fw
    return exp(-r*T) * Fw * std_euro_call( T, sigma, kT)
# -----------------------

def impVolFromStdPut(vPrice, T, vKt):

    '''
        i]  vPrice and vKt both scalar
       ii]  vPrice scalar and vKt array
      iii]  vPrice array and vKt scalar
       iv]  vPrice array and vKt array with same shape
    '''
    if isinstance(vPrice, float) : 
        p_scalar = True
        if isinstance(vKt, float):
            k_scalar = True
            vKt = np.array([vKt])
        else:
            k_scalar = False
    else:
        p_scalar = False
        if isinstance(vKt, float):
            k_scalar = True
            vKt = np.full( vPrice.shape[0], vKt)
        else:
            k_scalar = False
            if not vPrice.shape == vKt.shape:
                raise Exception( f"shape mismatch: price = {vPrice.shape}, strike = { vKt.shape}")

    #  Zero volatility
    vSl = np.zeros(vKt.shape[0])

    # the price associated to zero volatility
    vPl = np.maximum(vKt - 1., 0.0)

    vSh = np.ones(vKt.shape[0])
    while True:
        vPh = std_euro_put(T, vSh, vKt)
        if ( vPh > vPrice).all(): break
        vSh = 2*vSh

    # d     := vSh-vSl
    # d/2^N < eps
    # d     < eps* 2^N
    # N     > log(d/eps)/log(2)
    eps = 1.e-08
    d   = vSh[0]-vSl[0]
    N   = 2+int(log(d/eps)/log(2))

    for n in range(N):
        vSm  = .5*(vSh + vSl)
        vPm  = std_euro_put(T, vSm, vKt)
        mask = vPm > vPrice
        vSh[mask] = vSm[mask]
        vSl[~mask] = vSm[~mask]

    
    if ( k_scalar and p_scalar ) : return .5*(vSh + vSl)[0]
    return .5*(vSh + vSl)

# --------------------------------------------
def impVolFromStdCall(vPrice, T, vKt):
    price = vPrice + vKt - 1
    return impVolFromStdPut(price, T, vKt)


def vanilla_options( **keywrds):

    So    = keywrds["So"]
    k     = keywrds["k"]
    r     = keywrds["r"]
    q     = keywrds["q"]
    T     = keywrds["T"]
    sgma  = keywrds["sgma"]
    fp    = keywrds["fp"]

    for key, val in keywrds.items():
        if key == "fp": continue
        fp.write("@ %-24s %8.4f\n" %(key, val))

    Fw   = So*exp((r-q)*T)
    kT   = k/Fw
    cnP  = k*exp(-r*T)*cn_put ( T, sgma, kT)
    anP  = So*exp(-q*T)*an_put ( T, sgma, kT)
    put  = euro_put ( So, r, q, T, sgma, k)
    call = euro_call( So, r, q, T, sgma, k)

    return {"put": put, "call": call, "anP": anP, "cnP": cnP}
# --------------------------
def usage():
    print("Computes the value of european Call/Put options")
    print("and put-cash or nothing and put asset or nothing")
    print("Usage: $> ./euro_opt.py [options]")
    print("Options:")
    print("    %-24s: this output" %("--help"))
    print("    %-24s: output file" %("-out outputFile"))
    print("    %-24s: initial value of the underlying, defaults to 1.0" %("-s So"))
    print("    %-24s: option strike, defaults to 1.0" %("-k strike"))
    print("    %-24s: option strike, defaults to .40" %("-sgma volatility"))
    print("    %-24s: option maturity, defaults to 1.0" %("-T maturity"))
    print("    %-24s: interest rate, defaults to 0.0" %("-r val"))
    print("    %-24s: dividend yield, defaults to 0.0" %("-q val"))
# ----------------------------------

def test_impVol():

    # test scalar inversion:
    So    = 1.0
    r     = 0.05
    q     = 0.10
    T     = 1.0
    sgma  =  .2317
    ko    = 1.1

    Fw    = So*exp( ( r  - q )*T)

    puto   = euro_put ( So, r, q, T, sgma, ko)
    price  = exp(r *T)*puto/Fw 
    impVol = impVolFromStdPut(price, T, ko/Fw )
    print(f"Scalar/Scalar: {impVol}",end="\n# --\n")
    # =================================================================

    d_sgma = .05
    d_k    = .05
    d_t    = 10/252 # 5 days
    v_sgma = np.arange(.1, .1+(16+.5)*d_sgma, d_sgma, dtype=np.float64);
    v_sgma = v_sgma[-1::-1]
    v_k    = np.arange(.8, .8+(16+.5)*d_k,    d_k, dtype=np.float64);
    v_T    = np.arange(0, (16+.5)*d_t,    d_t, dtype=np.float64);
    v_T    = T - v_T # time to maturity

    print("time to maturity: ")
    for s in v_T: print("%5.3f " %s, end=' ')
    print()

    put   = euro_put ( So, r, q, v_T, sgma, ko)
    Fw    = So*np.exp( ( r - q) * v_T )
    print("%10s  %10s  %10s" %("T", "Fw", "price" ))
    for t, f, p in zip(v_T, Fw, put):
        print("%10.4f  %10.4f  %10.4f" %(t, f, p ))
    print()

    price  = np.exp(r *v_T)*put/Fw 
    impVol = impVolFromStdPut(price, v_T, ko/Fw )
    print("%10s  %10s  %10s  %10s" %("T", "Fw", "price", "impVol"))
    for t, f, p, v in zip(v_T, Fw, put, impVol):
        print("%10.4f  %10.4f  %10.4f  %10.4f" %(t, f, p, v ))
    print()

    return


    print("sgma: ")
    for s in v_sgma: print("%5.3f " %s, end=' ')
    print()


    v_put   = euro_put ( So, r , q , T, v_sgma , ko)
    print("v_put: ")
    for s in v_put: print("%5.3f " %s, end=' ')
    print()

    price  = exp(r *T)*v_put/Fw 
    impVol = impVolFromStdPut(price, T, ko/Fw )
    print("vector/scalar impVol: ")
    for s in impVol: print("%5.3f " %s, end=' ')
    print()

    v_put   = euro_put ( So, r , q , T, v_sgma , v_k)
    print("%10s  %10s  %10s" %("sgma", "k", "price" ))
    for s, k, p in zip(v_sgma, v_k, v_put):
        print("%10.4f  %10.4f  %10.4f" %(s, k, p ))
    print()

    price  = exp(r *T)*v_put/Fw 
    impVol = impVolFromStdPut(price, T, v_k/Fw )
    print("vector/vector impVol: ")
    print("%10s  %10s  %10s" %("impVol", "k", "price" ))
    for s, k, p in zip(impVol, v_k, v_put):
        print("%10.4f  %10.4f  %10.4f" %(s, k, p ))
    print()
#-----------------------------------------------------------
    

allowed_keys = ["prog", "help", "out", "r", "q", "So", "sgma"]
def run(args):

    output    = None
    parms  = get_input_parms(args)
    rem = set(parms.keys() ) - set ( allowed_keys )
    if len(rem) > 0:
        print(f"Unknown parameter {rem}")
        usage()
        return -1

    if "help" in parms.keys():
        usage()
        return

    try:
        output = parms["out"]
        fp     = open(output, "w")
    except KeyError:
        fp     = cout

    So    = float( parms.get("So"  , "1.0") )
    k     = float( parms.get("k"   , "1.0") )
    T     = float( parms.get("T"   , "1.0") )
    r     = float( parms.get("r"   , "0.0") )
    q     = float( parms.get("q"   , "0.0") )
    sgma  = float( parms.get("sgma", "0.2") )

    res = vanilla_options(fp=fp, T=T, r =r, q=q, sgma=sgma, k = k, So = So)
    kT = exp((q-r)*T)*k/So
    fwPut = std_euro_put(T, sgma, kT)
    impVol = impVolFromStdPut(fwPut, T, kT)

    fp.write("@ Put %14.10f,  Call %14.10f,  Pcn %14.10f,  Pan %14.10f  ImpVol: %10.6f\n" %(res["put"], res["call"], res["cnP"], res["anP"], impVol))

    test_impVol()


    if output != None: fp.close()
# --------------------------

if __name__ == "__main__":
    run(sys.argv)
