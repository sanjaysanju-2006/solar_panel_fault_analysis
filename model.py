import numpy as np,pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,classification_report
from xgboost import XGBClassifier
ROOT=Path(__file__).parent
FEATURES=['irradiance','temperature','voltage','current','power','leakage_ma','dust_pct','shading_pct','crack_score','damage_score']
LABELS=['Cracks','Dust accumulation','Ground fault','Mismatch','Normal','Open circuit','Overheating','Partial shading','Physical damage','Short circuit']
def generate():
 r=np.random.default_rng(42); rows=[]
 for site in range(40):
  gain=r.uniform(.85,1.15); vg=r.uniform(.9,1.1)
  for event in range(30):
   label=r.choice(LABELS,p=[.06,.10,.07,.08,.25,.08,.09,.10,.07,.10]); severity=r.uniform(.25,1); base=r.uniform(250,1050)
   for t in range(15):
    g=np.clip(base+r.normal(0,85),100,1200); temp=25+.025*g+r.normal(0,5); v=360*vg*(1-.003*(temp-25)); i=8*gain*g/1000; leak=abs(r.normal(8,6))
    dust,shade,crack,damage=np.clip(r.normal([10,8,5,5],[9,9,8,8]),0,100)
    if label=='Dust accumulation': dust+=65*severity; i*=1-.45*severity
    if label=='Partial shading': shade+=75*severity; i*=1-.65*severity; v*=1-.12*severity
    if label=='Overheating': temp+=35*severity; v*=1-.15*severity
    if label=='Cracks': crack+=70*severity; i*=1-.35*severity
    if label=='Physical damage': damage+=75*severity; crack+=20*severity; i*=1-.5*severity; v*=1-.2*severity
    if label=='Open circuit': i*=1-.97*severity; v*=1+.15*severity
    if label=='Short circuit': v*=1-.97*severity; i*=1+.15*severity
    if label=='Mismatch': i*=1-.65*severity; v*=1-.18*severity
    if label=='Ground fault': leak+=severity*r.uniform(25,180); v*=1-.35*severity; i*=1-.25*severity
    v=max(0,v+r.normal(0,12)); i=max(0,i+r.normal(0,.35)); p=max(0,v*i*(1+r.normal(0,.025)))
    vals=[g,temp,v,i,p,leak,*np.clip([dust,shade,crack,damage],0,100)]; vals=[round(x,3) if r.random()>.015 else np.nan for x in vals]; rows.append([f'S{site:02}',event,t,*vals,label])
 return pd.DataFrame(rows,columns=['site','event','step',*FEATURES,'condition'])
def train(df):
 a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(df,groups=df.site)); X=df[FEATURES]; y=df.condition.map({v:i for i,v in enumerate(LABELS)}); models={}; results={}
 for name,est in [('Random Forest',RandomForestClassifier(n_estimators=100,n_jobs=2,random_state=42)),('Decision Tree',DecisionTreeClassifier(max_depth=8,random_state=42)),('SVM',SVC(C=3,probability=True,random_state=42)),('Naive Bayes',GaussianNB()),('XGBoost',XGBClassifier(n_estimators=100,max_depth=4,n_jobs=2,random_state=42))]:
  m=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),est); m.fit(X.iloc[a],y.iloc[a]); p=m.predict(X.iloc[b]); models[name]=m; results[name]={'accuracy':accuracy_score(y.iloc[b],p),'f1':f1_score(y.iloc[b],p,average='macro'),'matrix':confusion_matrix(y.iloc[b],p,labels=range(len(LABELS))).tolist(),'report':classification_report(y.iloc[b],p,labels=range(len(LABELS)),target_names=LABELS,zero_division=0)}
 return models,results,a,b
