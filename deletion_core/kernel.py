"""KernelSHAP-IQ, Algorithm 1 and Appendix B.1 (Fumagalli et al., ICML 2024).
The sampled and complete-grid solvers share the expensive calls across output columns.
"""
import math
from functools import lru_cache
from math import comb

import numpy as np
from scipy.special import bernoulli

M = 1e6

def geometry(d, library_weights=False):
    n=2**d
    masks=np.arange(n)
    pop=np.array([i.bit_count() for i in range(n)])
    by_order=[np.flatnonzero(pop==j) for j in range(d+1)]
    bern=bernoulli(d)
    designs, boundaries, weights = {}, {}, {}
    for j,S in enumerate(by_order[1:],1):
        m=pop[:,None]
        h=pop[masks[:,None]&S]
        lam=[sum(math.comb(t,u)*bern[j-u] for u in range(1,t+1)) for t in range(j+1)]
        designs[j]=np.array(lam)[h]
        border=(pop<j)|(pop>d-j)
        q=np.zeros((n,len(S)))
        tminus=pop[border,None]-h[border]
        coef=[1/(d-j+1)/math.comb(d-j,int(v)) for v in range(d-j+1)]
        q[border]=(-1.)**(j-h[border])*np.array(coef)[tminus]
        boundaries[j]=(border,q)
        # The paper defines the per-coalition WLS kernel with unit interior
        # scale. shapiq 1.4.1 also divides the interior by (d-2*j+1);
        # with finite M this changes boundary-to-interior relative weights.
        scale=d-2*j+1 if library_weights else 1
        weights[j]=np.array([M if border[t] else 1/(scale*math.comb(d-2*j,int(pop[t])-j))
                             for t in masks])
    return pop,by_order,bern,designs,boundaries,weights


def wls(d, masks, adjust, responses, geom, max_order, minimum_norm=False):
    pop,groups,bern,designs,bounds,weights=geom
    phi=np.zeros((len(pop),responses.shape[1]))
    phi[0]=responses[masks==0][0]
    residual=responses-phi[0]
    # Current k-SII monomial coefficients, including the empty-response baseline.
    co=phi.copy()
    for j in range(1,max_order+1):
        S=groups[j]
        X=designs[j][masks]
        if not minimum_norm and (j<=2 or 2*j<=d) and (len(masks)<len(S) or np.linalg.matrix_rank(X)<len(S)):
            break
        w=adjust*weights[j][masks]
        if j>2:
            border,Q=bounds[j]
            beta=Q[masks].T @ residual
            interior=~border[masks]
            yy=residual*interior[:,None]
        else:
            beta=np.zeros((len(S),responses.shape[1]))
            yy=residual
        if np.any(yy):
            root=np.sqrt(w)[:,None]
            beta+=np.linalg.lstsq(root*X,root*yy,rcond=None)[0]
        residual=residual-X@beta
        # Appendix B.6: add the new degree's SII to all contained lower subsets
        # with the Bernoulli aggregation weights; no change to the intercept.
        for r in range(1,j+1):
            smaller=groups[r]
            if bern[j-r]==0: continue
            if r==j:
                co[S]+=beta
            else:
                incidence=(smaller[:,None]&S)==smaller[:,None]
                co[smaller]+=bern[j-r]*(incidence@beta)
        pred=co.copy()
        for bit in range(d):
            block=pred.reshape(-1,2,1<<bit,pred.shape[1])
            block[:,1]+=block[:,0]
        yield j, pred


@lru_cache(maxsize=64)
def design(d, order):
    masks = np.arange(1 << d)
    count = np.array([int(m).bit_count() for m in masks])
    terms = masks[count == order]
    joint = count[masks[:, None] & terms]
    bern = bernoulli(order)
    values = np.array([sum(comb(h, j)*bern[order-j] for j in range(1, h+1))
                       for h in range(order+1)])
    x = values[joint]
    inside = (count >= order) & (count <= d-order)
    weights = np.array([1/comb(d-2*order, int(t)-order) if valid else 1e6
                        for t, valid in zip(count, inside)])
    boundary = np.zeros_like(x)
    for t in np.unique(count[~inside]):
        for h in range(max(0, order+int(t)-d), min(int(t), order)+1):
            boundary[(count==t)[:, None] & (joint==h)] = (-1)**(order-h)/(
                (d-order+1)*comb(d-order, int(t)-h))
    return terms, x, inside, np.sqrt(weights)[:,None], boundary


def solve(cube, split_from=3):
    """Output at every order of one acquisition and one iterative residual path."""
    d = len(cube).bit_length()-1
    residual = cube-cube[0]
    fit = np.zeros_like(cube)
    fit[0] = cube[0]
    bern = bernoulli(d)
    for order in range(1, d+1):
        terms, x, inside, root_w, boundary = design(d, order)
        if order < split_from:
            phi = np.linalg.lstsq(root_w*x, root_w*residual, rcond=None)[0]
        else:
            phi = boundary.T @ residual
            if inside.any():
                phi += np.linalg.lstsq(root_w*x, root_w*inside[:,None]*residual, rcond=None)[0]
        residual -= x@phi
        for term, value in zip(terms.tolist(), phi):
            subset = term
            while subset:
                fit[subset] += bern[order-subset.bit_count()]*value
                subset = (subset-1) & term
        predicted = fit.copy()
        for bit in range(d):
            block = predicted.reshape(-1, 2, 1 << bit, cube.shape[1])
            block[:,1] += block[:,0]
        yield order, fit, predicted
