import numpy as np
from scipy.special import k1, betaln
from scipy.optimize import brentq
def p_trial(x):  # P(pair avg dB > median + x), two iid Exp
    q=np.log(2)**2*10**(x/5); y=2*np.sqrt(q); return y*k1(y)
def gate(Meff,n,P=0.05):
    k=(n+1)/2; b=n-k+1
    u=np.linspace(1e-6,1-1e-6,20001)
    logpdf=(k-1)*np.log(u)+(b-1)*np.log1p(-u)-betaln(k,b)
    pdf=np.exp(logpdf); pdf/=np.trapezoid(pdf,u)
    m=-np.log1p(-u); err=10*np.log10(m/np.log(2))   # floor error in dB (power)
    f=lambda x: np.trapezoid(pdf*np.minimum(1,Meff*p_trial(x+err)),u)-P
    return brentq(f,0,30)
for T in [1,4]:
    M=3*(7.56-2.5)*T
    W=2*(30-2.5/T)
    g0=brentq(lambda x:M*p_trial(x)-0.05,0,30)
    print(T,'nofloor',round(g0,2),'n=WT',round(gate(M,W*T),2),'n=WT/1.944',round(gate(M,W*T/1.944),2))
