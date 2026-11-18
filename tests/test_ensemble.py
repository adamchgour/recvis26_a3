import numpy as np
import pytest
from ensemble import align,centered,scale_from_validation

def test_scale_invariance():
    s=np.random.default_rng(1).normal(size=(100,10))
    shifted=7*s+np.arange(100)[:,None]
    assert np.allclose(centered(s)/scale_from_validation(s),centered(shifted)/scale_from_validation(shifted))

def test_alignment():
    s=np.array([[1,2],[3,4]])
    aligned,labels=align([8,2],[2,8],s,np.array([4,5]))
    assert aligned.tolist()==[[3,4],[1,2]] and labels.tolist()==[5,4]
    with pytest.raises(ValueError):align([8,3],[2,8],s)
