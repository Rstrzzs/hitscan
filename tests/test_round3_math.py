import numpy as np
from scipy.stats import multivariate_normal
from src.round3_generative import conditional_moments,MissingGMM

def test_conditional_gaussian_matches_known_solution():
    a=np.array([[1.,np.nan],[-2.,np.nan]])
    cov=np.array([[1.,.5],[.5,2.]])
    mean,var,logp=conditional_moments(a,np.zeros(2),cov,np.array([True,False]))
    np.testing.assert_allclose(mean,[[1.,.5],[-2.,-1.]])
    np.testing.assert_allclose(var,[[0.,0.],[0.,1.75]])
    np.testing.assert_allclose(logp,multivariate_normal.logpdf(a[:,0],mean=0,cov=1))

def test_complete_gaussian_and_empty_marginal():
    a=np.array([[1.,2.],[-2.,.3]])
    mu=np.array([.3,-.1]);cov=np.array([[1.,.5],[.5,2.]])
    ex,var,logp=conditional_moments(a,mu,cov,np.array([True,True]))
    np.testing.assert_allclose(ex,a);np.testing.assert_allclose(var,0)
    np.testing.assert_allclose(logp,multivariate_normal.logpdf(a,mean=mu,cov=cov))
    ex,var,logp=conditional_moments(np.full_like(a,np.nan),mu,cov,np.array([False,False]))
    np.testing.assert_allclose(ex,np.tile(mu,(2,1)));np.testing.assert_allclose(var,cov);np.testing.assert_allclose(logp,0)

def test_missing_em_preserves_normalized_empty_marginal_and_positive_covariance():
    rng=np.random.default_rng(42);a=rng.normal(size=(300,3));a[rng.random(a.shape)<.1]=np.nan
    model=MissingGMM(k=2,iterations=10).fit(a)
    assert np.isclose(model.weights.sum(),1)
    assert all(np.linalg.eigvalsh(c).min()>0 for c in model.covs)
    np.testing.assert_allclose(model.score_samples(np.full((3,3),np.nan)),0,atol=1e-12)

def test_ard_objective_gradient_and_hessian():
    from scipy.optimize import check_grad
    from src.round3_ard import ridge_objective
    rng=np.random.default_rng(2026);a=np.column_stack([np.ones(25),rng.normal(size=(25,4))]);y=rng.integers(0,2,size=25);b=rng.normal(size=5);alpha=np.array([1e-6,1,2,3,4])
    fun=lambda b:ridge_objective(b,a,y,alpha)[0]
    jac=lambda b:ridge_objective(b,a,y,alpha)[1]
    assert check_grad(fun,jac,b)<1e-5
    h=1e-5;numeric=np.column_stack([(jac(b+np.eye(5)[j]*h)-jac(b-np.eye(5)[j]*h))/(2*h) for j in range(5)])
    np.testing.assert_allclose(ridge_objective(b,a,y,alpha)[2],numeric,rtol=1e-5,atol=1e-6)

def test_direct_auc_gradient_matches_finite_differences():
    from scipy.optimize import check_grad
    from src.round3_direct_auc import smooth_auc_objective
    rng=np.random.default_rng(42);d=rng.normal(size=(100,5));ref=rng.normal(size=5);delta=rng.normal(size=5)*.1
    f=lambda x:smooth_auc_objective(x,d,ref,.5,.1)[0]
    g=lambda x:smooth_auc_objective(x,d,ref,.5,.1)[1]
    assert check_grad(f,g,delta)<1e-6
