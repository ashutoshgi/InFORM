import numpy as np
from inform.features import build_time_features, preprocess_displacement

def test_features():
    f,n=build_time_features(np.array(['2020-01-01','2020-01-13'],dtype='datetime64[D]'))
    assert f.shape==(2,20)
    assert n[0]=='elapsed_years'

def test_preprocessing():
    x,obs=preprocess_displacement([[2.,4.,np.nan],[np.nan,1.,2.]],0,1,10)
    assert np.allclose(x[0],[0,2,0])
    assert np.allclose(x[1],[0,0,1])
    assert not obs[0,2]
