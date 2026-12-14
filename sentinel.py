"""Skill-driven, deterministic multi-agent Titanic workflow. No paid API required."""
from pathlib import Path
import argparse, hashlib, json, platform, time
from dataclasses import dataclass
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

ROOT=Path(__file__).resolve().parent

# All roles read their own SKILL.md. Configuration in the skill is executable policy.
def load_skill(name):
    raw=(ROOT/'skills'/name/'SKILL.md').read_text(encoding='utf-8')
    _,front,body=raw.split('---',2)
    meta=yaml.safe_load(front)
    if meta['name']!=name or 'Decision contract' not in body: raise ValueError('Invalid skill contract')
    return meta['config'], hashlib.sha256(raw.encode()).hexdigest()

def check(ok, message):
    if not ok: raise ValueError(message)

def save_json(path, obj):
    path.write_text(json.dumps(obj,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')

def save_plot(fig,path):
    fig.tight_layout(); fig.savefig(path,dpi=145); plt.close(fig)

class Agent:
    def __init__(self,name,fn):
        self.name=name; self.fn=fn; self.config,self.digest=load_skill(name)
    def run(self,log,**kwargs):
        start=time.monotonic()
        record={'agent':self.name,'skill':f'skills/{self.name}/SKILL.md','skill_sha256':self.digest,'problem':self.fn.__doc__,'inputs':list(kwargs),'checks_performed':[], 'findings':{},'decision':'STOP','risks':[],'next_actions':[], 'artifacts':[]}
        try:
            result,evidence=self.fn(self.config,**kwargs)
            record.update(evidence); record['decision']='GO'
            record['next_actions']=['Pass approved output to the next agent.']
            return result
        except Exception as exc:
            record['risks']=[str(exc)]; record['next_actions']=['Fix the failure before continuing.']; raise
        finally:
            record['seconds']=round(time.monotonic()-start,3); log.append(record)

def evidence(checks,findings,artifacts=(),risks=()):
    return {'checks_performed':checks,'findings':findings,'artifacts':list(artifacts),'risks':list(risks)}

def plan_agent(c,out):
    """Precommit the task and rules."""
    check(c['target']=='Survived' and c['threshold']==.5,'Unexpected target or threshold')
    check(c['primary_metric']=='balanced_accuracy','Unexpected selection metric')
    save_json(out/'plan.json',c)
    return c,evidence(['Target, prediction time, fixed metric, threshold and seed'],c,['plan.json'])

def load_agent(c,path,out):
    """Validate the raw dataset without fitting anything."""
    df=pd.read_csv(path)
    check(set(df.columns)==set(c['required']),'Schema mismatch; unexpected or missing columns')
    check(df.PassengerId.notna().all() and df.PassengerId.is_unique,'Duplicate or missing passenger IDs')
    check(df.Survived.notna().all() and set(df.Survived.unique())=={0,1},'Invalid target')
    for k in ['Age','Fare','SibSp','Parch']:
        check(pd.api.types.is_numeric_dtype(df[k]) and (df[k].dropna()>=0).all(),f'Invalid {k}')
    check(df.Ticket.notna().all() and df.Name.notna().all(),'Missing group identifiers')
    check(df.Pclass.isin([1,2,3]).all() and df.Sex.isin(['male','female']).all() and df.Embarked.dropna().isin(['S','C','Q']).all(),'Invalid categories')
    contract={'rows':len(df),'columns':list(df.columns),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'source':str(path.name),'unique_ids':True}
    save_json(out/'data_contract.json',contract)
    return df,evidence(['Schema, uniqueness, labels, ranges, categories, source hash'],contract,['data_contract.json'])

def make_groups(df):
    # Connected components: shared ticket OR family surname + family size (only families >1).
    # Conservative grouping can combine unrelated passengers; no outcome labels are used.
    parent=list(range(len(df)))
    def find(x):
        while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
        return x
    def union(a,b): parent[find(a)]=find(b)
    seen={}
    for i,(_,r) in enumerate(df.iterrows()):
        keys=['ticket:'+str(r.Ticket).strip().upper()]
        size=r.SibSp+r.Parch+1
        if size>1: keys.append('family:'+str(r.Name).split(',')[0].strip().casefold()+':'+str(int(size)))
        for k in keys:
            if k in seen: union(i,seen[k])
            else: seen[k]=i
    return np.array([find(i) for i in range(len(df))])

@dataclass
class Development:
    X: pd.DataFrame
    y: pd.Series
    groups: np.ndarray

class HoldoutVault:
    def __init__(self,X,y): self.__X=X; self.__y=y; self.open_count=0
    def open(self,approval,lock):
        check(approval.get('decision')=='GO' and lock.get('frozen') is True,'Critic approval and model lock required')
        check(self.open_count==0,'Holdout already opened')
        self.open_count+=1; return self.__X.copy(),self.__y.copy()

def raw_features(plan): return [x for x in plan['numeric'] if x not in ['FamilySize','IsAlone']]+plan['categorical']

def split_agent(c,df,plan,out):
    """Separate development and holdout, keeping linked passengers together."""
    check(c['strategy']=='stratified_group_kfold' and c['group_keys']==['Ticket','Family'],'Unsupported group strategy')
    groups=make_groups(df); y=df[plan['target']]
    tr,te=next(StratifiedGroupKFold(n_splits=plan['holdout_folds'],shuffle=True,random_state=plan['seed']).split(df,y,groups))
    X=df[raw_features(plan)].copy(); dev=Development(X.iloc[tr].copy(),y.iloc[tr].copy(),groups[tr]); vault=HoldoutVault(X.iloc[te].copy(),y.iloc[te].copy())
    audit={'development_rows':len(tr),'holdout_rows':len(te),'development_positive_rate':float(y.iloc[tr].mean()),'holdout_positive_rate':float(y.iloc[te].mean()),'row_overlap':len(set(tr)&set(te)),'group_overlap':len(set(groups[tr])&set(groups[te])),'development_groups':len(set(groups[tr])),'holdout_groups':len(set(groups[te]))}
    pd.DataFrame({'PassengerId':df.PassengerId,'partition':np.where(np.isin(np.arange(len(df)),tr),'development','holdout'),'group':groups}).to_csv(out/'split_manifest.csv',index=False)
    save_json(out/'split_audit.json',audit)
    return (dev,vault,audit),evidence(['Fixed first fold; disjoint row and group IDs; stratification'],audit,['split_manifest.csv','split_audit.json'])

def eda_agent(c,dev,out):
    """Explore only the development set."""
    df=dev.X.copy(); df['Survived']=dev.y
    missing=df.isna().sum(); missing.rename('missing').to_csv(out/'missing_values.csv')
    df.describe(include='all').to_csv(out/'development_summary.csv')
    fig,axs=plt.subplots(2,2,figsize=(10,7))
    dev.y.value_counts().sort_index().plot.bar(ax=axs[0,0],title='Development class counts',rot=0)
    missing[missing>0].plot.bar(ax=axs[0,1],title='Missing values (development)',rot=0)
    df.groupby('Sex').Survived.mean().plot.bar(ax=axs[1,0],title='Survival rate by sex',rot=0,ylim=(0,1))
    df.groupby('Pclass').Survived.mean().plot.bar(ax=axs[1,1],title='Survival rate by class',rot=0,ylim=(0,1))
    save_plot(fig,out/'eda.png')
    fig,ax=plt.subplots(figsize=(7,4)); df.groupby('Survived').Age.plot.hist(ax=ax,alpha=.5,bins=20,legend=True); ax.set_title('Development age distributions'); save_plot(fig,out/'age_distribution.png')
    findings={'rows':len(df),'missing':missing.to_dict(),'survival_by_sex':df.groupby('Sex').Survived.mean().to_dict(),'survival_by_class':df.groupby('Pclass').Survived.mean().to_dict()}
    return findings,evidence(['Development only; descriptive statistics and charts'],findings,['eda.png','age_distribution.png','missing_values.csv','development_summary.csv'])

class RowFeatures(BaseEstimator,TransformerMixin):
    def __init__(self,allowed): self.allowed=allowed
    def fit(self,X,y=None): self._validate(X); self.fitted_=True; return self
    def _validate(self,X): check(set(X.columns)==set(self.allowed),'Feature allowlist rejected input')
    def transform(self,X):
        check_is_fitted(self,'fitted_'); self._validate(X); X=X.copy(); X['FamilySize']=X.SibSp+X.Parch+1; X['IsAlone']=(X.FamilySize==1).astype(int); return X

def feature_agent(c,plan):
    """Build unfitted preprocessing and strict feature allowlist."""
    allowed=raw_features(plan)
    check(not(set(allowed)&set(plan['forbidden'])),'Forbidden feature selected')
    check(c['encoding']=='one_hot' and c['scaling']=='standard','Unsupported preprocessing')
    pre=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy=c['imputation_numeric'])),('scale',StandardScaler())]),plan['numeric']),('cat',Pipeline([('impute',SimpleImputer(strategy=c['imputation_categorical'])),('encode',OneHotEncoder(handle_unknown='ignore'))]),plan['categorical'])])
    template=Pipeline([('features',RowFeatures(tuple(allowed))),('preprocess',pre),('model',DummyClassifier(strategy='most_frequent'))])
    return template,evidence(['Row-wise engineered features; explicit allowlist; unfitted template'],{'raw_features':allowed,'engineered':['FamilySize','IsAlone'],'preprocessing':c})

def make_candidates(c,seed):
    models={}
    if 'dummy' in c['candidates']: models['dummy']=DummyClassifier(strategy='most_frequent')
    if 'logistic' in c['candidates']:
        for v in c['logistic_c']: models[f'logistic_C{v}']=LogisticRegression(C=v,max_iter=2000,random_state=seed)
    if 'random_forest' in c['candidates']:
        for d in c['rf_depth']: models[f'rf_depth{d}']=RandomForestClassifier(n_estimators=c['rf_estimators'],max_depth=d,min_samples_leaf=3,random_state=seed,n_jobs=1)
    return models

def model_agent(c,dev,template,plan,out):
    """Compare candidates on identical development-only group folds, then lock."""
    scoring={m: ('precision' if m=='precision' else m) for m in c['metrics']}
    from sklearn.metrics import make_scorer
    for m,fn in [('precision',precision_score),('recall',recall_score),('f1',f1_score)]: scoring[m]=make_scorer(fn,zero_division=0)
    folds=list(StratifiedGroupKFold(n_splits=plan['cv_folds'],shuffle=True,random_state=plan['seed']).split(dev.X,dev.y,dev.groups))
    fold_checks=[{'row_overlap':len(set(a)&set(b)),'group_overlap':len(set(dev.groups[a])&set(dev.groups[b])),'train_positive_rate':float(dev.y.iloc[a].mean()),'validation_positive_rate':float(dev.y.iloc[b].mean())} for a,b in folds]
    rows=[]; candidates=make_candidates(c,plan['seed'])
    for name,model in candidates.items():
        pipe=clone(template).set_params(model=model)
        scores=cross_validate(pipe,dev.X,dev.y,cv=folds,scoring=scoring,error_score='raise',n_jobs=1)
        row={'candidate':name}
        for m in scoring: row[m+'_mean']=float(np.mean(scores['test_'+m])); row[m+'_std']=float(np.std(scores['test_'+m]))
        rows.append(row)
    table=pd.DataFrame(rows).sort_values([plan['primary_metric']+'_mean','candidate'],ascending=[False,True]); table.to_csv(out/'cv_results.csv',index=False)
    winner=table.iloc[0].candidate
    fitted=clone(template).set_params(model=clone(candidates[winner])).fit(dev.X,dev.y)
    baseline=clone(template).set_params(model=clone(candidates['dummy'])).fit(dev.X,dev.y)
    lock={'frozen':True,'winner':winner,'criterion':plan['primary_metric'],'threshold':plan['threshold'],'candidate_names':list(candidates),'fold_checks':fold_checks,'cv_results_sha256':hashlib.sha256((out/'cv_results.csv').read_bytes()).hexdigest()}
    save_json(out/'model_lock.json',lock)
    fig,ax=plt.subplots(figsize=(8,4)); ax.barh(table.candidate,table.balanced_accuracy_mean,xerr=table.balanced_accuracy_std); ax.invert_yaxis(); ax.set(xlim=(0,1),title='Development CV balanced accuracy (mean +/- SD)'); save_plot(fig,out/'cv_comparison.png')
    return (fitted,baseline,lock),evidence(['Same group folds; all metrics; selection by precommitted metric; model frozen'],lock,['cv_results.csv','cv_comparison.png','model_lock.json'])

def critic_agent(c,dev,template,plan,audit,lock,vault,out):
    """Independent gate: stop on a failed anti-leakage or evaluation check."""
    checks={ 'rows_disjoint':audit['row_overlap']==0,'groups_disjoint':audit['group_overlap']==0,'stratification':abs(audit['development_positive_rate']-audit['holdout_positive_rate'])<=c['max_class_rate_gap'],'cv_groups_disjoint':all(x['group_overlap']==0 and x['row_overlap']==0 for x in lock['fold_checks']),'cv_stratification':all(abs(x['train_positive_rate']-x['validation_positive_rate'])<=c['max_class_rate_gap'] for x in lock['fold_checks']),'all_cv_folds':len(lock['fold_checks'])==plan['cv_folds'],'baseline': 'dummy' in lock['candidate_names'],'pipeline':isinstance(template,Pipeline) and not hasattr(template.named_steps['preprocess'],'transformers_') and not hasattr(template.named_steps['features'],'fitted_'),'allowlist':set(dev.X.columns)==set(raw_features(plan)) and not(set(dev.X.columns)&set(plan['forbidden'])),'holdout_unopened':vault.open_count==0,'model_frozen':lock['frozen'] and lock['criterion']==plan['primary_metric'] and lock['threshold']==plan['threshold'],'cv_artifact_unchanged':lock['cv_results_sha256']==hashlib.sha256((out/'cv_results.csv').read_bytes()).hexdigest()}
    for col in ['Survived','Alive','unknown_proxy']:
        try: clone(template).fit(dev.X.assign(**{col:dev.y}),dev.y); rejected=False
        except ValueError: rejected=True
        checks['reject_'+col]=rejected
    result={'decision':'GO' if all(checks.values()) else 'STOP','checks':checks}
    save_json(out/'critic_report.json',result); check(result['decision']=='GO','Critic rejected: '+str([k for k,v in checks.items() if not v]))
    return result,evidence(list(checks),result,['critic_report.json'],['Family and ticket grouping reduces, but cannot eliminate, all dependence.'])

def score_model(model,X,y,threshold):
    p=model.predict_proba(X)[:,list(model.classes_).index(1)]; pred=(p>=threshold).astype(int)
    return {'accuracy':accuracy_score(y,pred),'balanced_accuracy':balanced_accuracy_score(y,pred),'precision':precision_score(y,pred,zero_division=0),'recall':recall_score(y,pred,zero_division=0),'f1':f1_score(y,pred,zero_division=0),'roc_auc':roc_auc_score(y,p)},pred,p

def evaluate_agent(c,vault,approval,lock,fitted,baseline,out):
    """Evaluate frozen winner and baseline on the one-time holdout."""
    X,y=vault.open(approval,lock); results=[]
    for name,model in [('dummy',baseline),('selected:'+lock['winner'],fitted)]:
        metrics,pred,prob=score_model(model,X,y,lock['threshold']); check(set(metrics)==set(c['metrics']),'Metric contract mismatch'); results.append({'model':name,**metrics})
    metrics,pred,prob=score_model(fitted,X,y,lock['threshold']); pd.DataFrame(results).to_csv(out/'holdout_metrics.csv',index=False)
    fig,ax=plt.subplots(figsize=(5,4)); ConfusionMatrixDisplay(confusion_matrix(y,pred,labels=[0,1]),display_labels=['Not survived','Survived']).plot(ax=ax,colorbar=False); ax.set_title('Frozen model - holdout'); save_plot(fig,out/'confusion_matrix.png')
    fig,ax=plt.subplots(figsize=(6,5)); RocCurveDisplay.from_predictions(y,prob,ax=ax,name=lock['winner']); ax.plot([0,1],[0,1],'--',label='Chance'); ax.legend(); save_plot(fig,out/'roc_curve.png')
    groups=[]
    for feature in c['subgroups']:
        for val in sorted(X[feature].unique()):
            mask=(X[feature]==val).to_numpy(); yy=y.iloc[np.where(mask)[0]]; pp=pred[mask]; groups.append({'feature':feature,'value':val,'n':int(mask.sum()),'accuracy':accuracy_score(yy,pp),'recall':recall_score(yy,pp,zero_division=0) if yy.sum()>0 else None,'actual_positive_rate':float(yy.mean())})
    pd.DataFrame(groups).to_csv(out/'subgroup_metrics.csv',index=False)
    joblib.dump(fitted,out/'model.joblib'); report={'holdout_open_count':vault.open_count,'metrics':results,'confusion_matrix':confusion_matrix(y,pred,labels=[0,1]).tolist()}; save_json(out/'evaluation.json',report)
    return report,evidence(['Single holdout opening; fixed threshold; baseline and winner; subgroup diagnostics'],report,['holdout_metrics.csv','confusion_matrix.png','roc_curve.png','subgroup_metrics.csv','model.joblib','evaluation.json'])

def report_agent(c,out,lock,report,audit,eda):
    """Write a plain English summary of the run without tuning on holdout."""
    rows=report['metrics']; text='# Run report\n\nDevelopment rows: '+str(audit['development_rows'])+'; holdout rows: '+str(audit['holdout_rows'])+'.\n\nSelected on development CV balanced accuracy: `'+lock['winner']+'`. The holdout was opened once after the critic approved the workflow.\n\n| Model | Accuracy | Balanced accuracy | Precision | Recall | F1 | ROC AUC |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for r in rows: text+='| '+r['model']+' | '+' | '.join(f'{r[m]:.3f}' for m in ['accuracy','balanced_accuracy','precision','recall','f1','roc_auc'])+' |\n'
    text+='\nConfusion matrix (rows actual, columns predicted; 0 then 1): '+str(report['confusion_matrix'])+'.\n\n## What we learned\n- The baseline shows how well a simple majority-class guess works.\n- Development EDA shows survival differences across passenger class and sex. These are historical associations, not causal claims.\n- Group separation and fold-local preprocessing reduce leakage.\n- The holdout is small; these results do not prove performance on future populations. Group definitions are imperfect and subgroup sample sizes are small. Do not use this model for real decisions about people.\n- The agents use deterministic Python rules and executable skill metadata, not a language model.\n'
    (out/'RUN_REPORT.md').write_text(text,encoding='utf-8'); return text,evidence(['Report matches frozen evaluation and includes caveats'],{'winner':lock['winner']},['RUN_REPORT.md'])

def run(path=ROOT/'data/titanic.csv',out=ROOT/'artifacts'):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); log=[]
    def invoke(name,fn,**kwargs):
        try: return Agent(name,fn).run(log,**kwargs)
        finally:
            save_json(out/'agent_trace.json',log)
            if log: print(f"{log[-1]['agent']:>10}: {log[-1]['decision']}",flush=True)
    plan=invoke('plan',plan_agent,out=out); df=invoke('load',load_agent,path=Path(path),out=out)
    dev,vault,audit=invoke('split',split_agent,df=df,plan=plan,out=out); del df
    eda=invoke('eda',eda_agent,dev=dev,out=out); template=invoke('features',feature_agent,plan=plan)
    fitted,baseline,lock=invoke('model',model_agent,dev=dev,template=template,plan=plan,out=out)
    approval=invoke('critic',critic_agent,dev=dev,template=template,plan=plan,audit=audit,lock=lock,vault=vault,out=out)
    report=invoke('evaluate',evaluate_agent,vault=vault,approval=approval,lock=lock,fitted=fitted,baseline=baseline,out=out)
    invoke('report',report_agent,out=out,lock=lock,report=report,audit=audit,eda=eda)
    save_json(out/'environment.json',{'python':platform.python_version(),'sklearn':sklearn.__version__,'pandas':pd.__version__,'numpy':np.__version__})
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--data',type=Path,default=ROOT/'data/titanic.csv'); parser.add_argument('--out',type=Path,default=ROOT/'artifacts'); args=parser.parse_args(); run(args.data,args.out)
