"""Paired call-site and argument evidence. Does not read source labels."""
from collections import defaultdict
import math
import numpy as np

def supports(r,d):
    h=r.head
    n=len(d['paths'])
    keys=['Edge','File','Line','Argument','Guard','Raise','Ground','Aligned','Shift','NoBranch','NoArgument','NoFview','NoLview','TestLink','AnyLink','Explicit','Control']
    values={k:np.zeros(n) for k in keys}
    winners={k:{} for k in keys}

    def update(k,j,value,row):
        if value>values[k][j]:
            values[k][j]=value
            winners[k][j]=row

    for i,j in d['top_edges']:
        if i>=10:continue
        update('Edge',j,h[i],-1)
        update('File',j,math.sqrt(h[i])*min(d['f'][i],d['l'][j]),-1)
    for z,a in enumerate(d['rows']):
        i,j=a['i'],a['j']
        if i>=10:continue
        factor=math.sqrt(h[i])
        flags=a['flags']
        def chain(off=0,kind='Aligned'):
            f=a['call'][off] if kind!='NoFview' else 1.
            def q(t):
                if kind=='NoLview':
                    ok={'target':1,'use':flags['used'],'guard':flags['condition'],'error':flags['raise']}[t]
                    return f*ok
                return min(f,a[t][off])
            line=q('target')
            arg=q('use') if kind!='NoArgument' else line
            guard=q('guard') if kind!='NoBranch' else arg
            branch=q('error') if kind!='NoBranch' else arg
            return factor*(.25*line+.35*arg+.2*guard+.2*branch)
        for name,field in [('Line','target'),('Argument','use'),('Guard','guard'),('Raise','error'),('Ground','named_use')]:
            update(name,j,factor*min(a['call'][0],a[field][0]),z)
        if flags['exception_exact']:
            update('Ground',j,factor*min(a['call'][0],a['error'][0]),z)
        for k in ['Aligned','NoBranch','NoArgument','NoFview','NoLview']:
            update(k,j,chain(kind=k),z)
        update('Shift',j,chain(1),z)
        # A test can supply evidence without losing its own retrieval score.
        if r.tests[i] and not r.tests[j]:
            update('Control',j,h[i],z)
            if flags['used']:
                update('AnyLink',j,chain(),z)
                if flags['arg_report'] or flags['exception_exact']:
                    update('Explicit',j,chain(),z)
                if flags['condition'] or flags['raise']:
                    update('TestLink',j,chain(),z)
    return values,winners


def methods(r,d):
    n=len(d['paths'])
    h=r.head[:n]
    t=r.tests[:n]
    base=h*(1-.9*t)
    sig,winners=supports(r,d)
    scores={'B0':h,'P90':base,'NoF':base+.25*(~t)*np.array(d['l'])*np.array(d['weight'])}
    for k,v in sig.items():
        scores[k]=h+.25*v
    for key in ('Edge','File','Line','Argument','Aligned','Shift','Ground'):
        scores['P90_'+key]=base+.25*sig[key]*(~t)
    # Compete with a matched test only when its caller and receiver are both already in B50.
    for key in ('AnyLink','TestLink','Explicit'):
        x=h.copy()
        for j,z in winners[key].items():
            i=d['rows'][z]['i']
            x[j]=max(x[j],h[i]+.01*sig[key][j])
        scores['Pair_'+key]=x
    # A role-sensitive transfer baseline for environments where tests can be targets.
    scores['P50']=h*(1-.5*t)
    scores['P50_Aligned']=scores['P50']+.25*sig['Aligned']*(~t)
    scores['Protect']=h*(1-.5*t*(~np.array(d['explicit'])))+.25*sig['Aligned']*(~t)
    return scores,winners
