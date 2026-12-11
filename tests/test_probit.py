import numpy as np
from scipy.optimize import check_grad
from src.probit import probit_objective

def test_marginal_probit_gradient_matches_finite_differences():
    rng=np.random.default_rng(2026)
    a=np.column_stack([np.ones(20),rng.normal(size=(20,6))])
    factors=rng.normal(size=(20,3,3))
    v=np.einsum('nij,nkj->nik',factors,factors)*.2
    v[::3]=0
    sign=rng.choice([-1,1],20);b=rng.normal(size=7)*.4
    fun=lambda b:probit_objective(b,a,v,sign,.7)[0]
    jac=lambda b:probit_objective(b,a,v,sign,.7)[1]
    assert check_grad(fun,jac,b)<1e-5

def test_pairwise_ranking_gradient_matches_finite_differences():
    from src.rank_model import pairwise_objective
    rng=np.random.default_rng(42);xp=rng.normal(size=(8,5));xn=rng.normal(size=(19,5));b=rng.normal(size=5)
    fun=lambda b:pairwise_objective(b,xp,xn,.02)[0]
    jac=lambda b:pairwise_objective(b,xp,xn,.02)[1]
    assert check_grad(fun,jac,b)<1e-6
