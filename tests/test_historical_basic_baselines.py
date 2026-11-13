import numpy as np
import pandas as pd
from historical_basic_baselines import pipeline

def test_preprocessing_fit_on_training_only():
    train=pd.DataFrame({'x':[1.,2.,3.,4.],'c':['a','a','b','b']})
    test=pd.DataFrame({'x':[100.,np.nan],'c':['unseen','a']})
    model=pipeline('logistic',['x'],['c']); model.fit(train,[0,0,1,1])
    numeric=model[0].named_transformers_['numeric']
    assert numeric[0].statistics_[0]==2.5
    assert numeric[1].mean_[0]==2.5
    assert len(model.predict(test))==2
