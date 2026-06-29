#!/usr/bin/env python3

from math import *
import itertools
from scipy.stats import norm
from scipy.fft import dst, idst
import numpy as np
import matplotlib.pyplot as plt
# -----------------------------------------------------

def detrend( x, f):
    _s = x[0]
    _e = x[-1]
    return f(_s) * ( _e - x )/( _e - _s ) + f(_e) * ( x - _s)/(_e - _s)


def model_normal( m, sigma):

    def f(x):
        return np.exp( - (x - m)*( x- m )/( 2 * sigma*sigma) )/(sigma*sqrt(2*pi))

    def df( x):
        return -( (x - m)/(sigma*sigma))*np.exp( - (x - m)*( x- m )/( 2 * sigma*sigma) )/(sigma*sqrt(2*pi))

    return f, df

def model_log( m):

    def f(x):
        return np.log(x + m)

    def df( x):
        return  1./(x+m)

    def d2f( x):
        return  -1./((x+m)*(x+m))

    return f, df, d2f

def run_test():
    m     = 1.5
    sigma = 2.0

    xs = 01.
    xe = 8.15
    N  = ( 1 << 5 )
    y = np.linspace( xs, xe, num = N + 2, dtype=np.float64)

    # The domain 
    L = y[-1] - y[0]

    #func, dfunc = model_normal(m, sigma)
    func, dfunc, d2func = model_log(m)

    ll = [ k for k in range(1,N+1)]
    M = np.array( [ s[0]*s[1] for s in itertools.product(ll, ll) ] )
    M = np.reshape( M, (N, -1))
    M = np.cos(pi*M/(N+1))

    print("@ %-12s: %24s %d" %("Info", "len(y)", len(y)) )
    g = func(y)
    lg = detrend(y, func)

    plt.plot(y, g, "r.", markersize='2', label="g")
    plt.plot(y, lg, "g.", markersize='2', label="lg")
    plt.legend(loc="best")
    plt.show()

    x = y[1:-1]
    f = (g - lg)[1:-1]
    print("@ %-12s: %24s %d" %("Info", "len(g)", len(g)) )

    # Fourier transflrm of f
    f_hat = dst(f, type=1)/( N + 1)

    v = np.array([ k for k in range(1, N+1)])*pi/L
    v1 = f_hat * v

    d = np.dot(M,v1) + (lg[-1] - lg[0])/L

    # symmetric finite difference first order derivativ
    dg_dx = (g[2:] - g[0:-2])/( y[2:] - y[0:-2])

    df = dfunc(x)
    plt.plot(x, df , "ro", markersize='4', label="df analitic")
    plt.plot(x, d , "g^", markersize='2', label="ft_df")
    plt.plot(x, dg_dx , "k.", markersize='4', label="fin_diff")
    plt.legend(loc="best")
    plt.title("First order derivative")
    plt.show()
    
    d2f = d2func(x)
    plt.plot(x, d2f , "ro", markersize='4', label="d2f analitic")
    d2g_dx2 = (g[2:] + g[0:-2] - 2*g[1:-1])/( ( y[2:] - y[1:-1]) * ( y[1:-1] - y[0:-2]) )
    plt.plot(x, d2g_dx2 , "k.", markersize='4', label="fin_diff")
    v2 = -f_hat*v*v
    d2 = dst(v2, type=1)/2
    plt.plot(x, d2 , "g^", markersize='2', label="ft $d^2f/dx^2$")
    plt.title("Second order derivative")
    plt.legend(loc="best")
    plt.show()

if __name__ == "__main__":
    run_test()
