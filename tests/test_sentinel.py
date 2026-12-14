import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
import pytest
from sklearn.base import clone
from sentinel import ROOT, load_skill, feature_agent, make_groups, HoldoutVault, raw_features, split_agent, load_agent, critic_agent

@pytest.fixture
def plan(): return load_skill('plan')[0]

@pytest.fixture
def data(): return pd.read_csv(ROOT/'data/titanic.csv')

@pytest.mark.parametrize('name',['plan','load','split','eda','features','model','critic','evaluate','report'])
def test_skill_contract(name):
    config,digest=load_skill(name); assert isinstance(config,dict) and len(digest)==64

@pytest.mark.parametrize('leak',['Survived','Alive','unknown_proxy'])
def test_leakage_rejected(plan,data,leak):
    p,_=feature_agent(load_skill('features')[0],plan)
    with pytest.raises(ValueError,match='allowlist'): p.fit(data[raw_features(plan)].assign(**{leak:data.Survived}),data.Survived)

def test_group_and_stratified_split(plan,data,tmp_path):
    (dev,vault,audit),_=split_agent(load_skill('split')[0],data,plan,tmp_path)
    assert audit['row_overlap']==audit['group_overlap']==0
    assert abs(audit['development_positive_rate']-audit['holdout_positive_rate'])<.12
    assert len(dev.X)+audit['holdout_rows']==len(data)
    assert vault.open_count==0

def test_holdout_requires_go_and_lock():
    vault=HoldoutVault(pd.DataFrame({'x':[1]}),pd.Series([1]))
    with pytest.raises(ValueError): vault.open({'decision':'STOP'},{'frozen':True})
    with pytest.raises(ValueError): vault.open({'decision':'GO'},{'frozen':False})
    vault.open({'decision':'GO'},{'frozen':True})
    with pytest.raises(ValueError,match='already opened'): vault.open({'decision':'GO'},{'frozen':True})

def test_imputation_fit_only_on_training(plan,data):
    p,_=feature_agent(load_skill('features')[0],plan)
    X=data[raw_features(plan)].iloc[:100]; p.fit(X,data.Survived.iloc[:100]); med=p.named_steps['preprocess'].named_transformers_['num'].named_steps['impute'].statistics_[0]
    assert med==X.Age.median(); p.predict(data[raw_features(plan)].iloc[100:110].assign(Age=9999)); assert med==p.named_steps['preprocess'].named_transformers_['num'].named_steps['impute'].statistics_[0]

def test_invalid_dataset_stops(data,tmp_path):
    p=tmp_path/'bad.csv'; data.assign(Alive=data.Survived).to_csv(p,index=False)
    with pytest.raises(ValueError,match='Schema mismatch'): load_agent(load_skill('load')[0],p,tmp_path)

def test_critic_rejects_bad_split(plan,data,tmp_path):
    (dev,vault,audit),_=split_agent(load_skill('split')[0],data,plan,tmp_path)
    template,_=feature_agent(load_skill('features')[0],plan)
    import hashlib
    (tmp_path/'cv_results.csv').write_text('test')
    lock={'candidate_names':['dummy'],'fold_checks':[{'group_overlap':0,'row_overlap':0,'train_positive_rate':.4,'validation_positive_rate':.4}]*5,'frozen':True,'criterion':plan['primary_metric'],'threshold':.5,'cv_results_sha256':hashlib.sha256((tmp_path/'cv_results.csv').read_bytes()).hexdigest()}
    with pytest.raises(ValueError,match='Critic rejected'): critic_agent(load_skill('critic')[0],dev,template,plan,{**audit,'group_overlap':1},lock,vault,tmp_path)
    assert vault.open_count==0

def test_saved_results_match_lock():
    a=ROOT/'artifacts'; cv=pd.read_csv(a/'cv_results.csv'); lock=json.loads((a/'model_lock.json').read_text()); result=json.loads((a/'evaluation.json').read_text()); trace=json.loads((a/'agent_trace.json').read_text())
    assert lock['winner']==cv.sort_values(['balanced_accuracy_mean','candidate'],ascending=[False,True]).iloc[0].candidate
    assert result['holdout_open_count']==1 and len(result['metrics'])==2
    assert len(trace)==9 and all(r['decision']=='GO' for r in trace)

def test_saved_model_inference(plan,data):
    import joblib
    if not (ROOT/"artifacts/model.joblib").exists(): pytest.skip("Run python run.py to generate model")
    model=joblib.load(ROOT/'artifacts/model.joblib'); pred=model.predict(data[raw_features(plan)].iloc[:3]); assert len(pred)==3 and set(pred)<= {0,1}
