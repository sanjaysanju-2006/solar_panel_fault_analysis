import streamlit as st,pandas as pd,numpy as np,matplotlib.pyplot as plt
from model import FEATURES,LABELS,train,generate
st.set_page_config(page_title='Solar Panel Fault Analysis Using Machine Learning',layout='wide')
st.title('Solar Panel Fault Analysis Using Machine Learning')
st.warning('Industry-inspired simulation only. Inspection scores require external measurement; no image detection. Not field validated or a substitute for electrical protection.')
@st.cache_resource
def load():
 d=generate(); m,r,_,_=train(d); return d,m,r
with st.spinner('Preparing dataset and training five models (first startup may take several minutes)...'):
 d,m,r=load()
name=st.sidebar.selectbox('Model',list(m)); page=st.sidebar.radio('Navigation',['Dashboard','Diagnosis','Batch monitoring','Evaluation','Dataset','History']); st.session_state.setdefault('history',[])
def predict(x):
 p=m[name].predict_proba(x); out=x.copy(); out['prediction']=[LABELS[i] for i in m[name].predict(x)]; out['model_probability']=p.max(axis=1); out['review_required']=(p.max(axis=1)<.75)|x.isna().any(axis=1); return out
if page=='Dashboard':
 a,b,c=st.columns(3); a.metric('Simulated readings',len(d)); b.metric('Simulated sites',d.site.nunique()); c.metric('Held-out accuracy',f'{r[name]["accuracy"]:.1%}'); st.bar_chart(d.condition.value_counts()); st.caption('Dataset distribution, not live plant status.')
elif page=='Diagnosis':
 with st.form('input'):
  vals=[st.number_input(f,min_value=0.,value=float(v)) for f,v in zip(FEATURES,[800,45,340,6,2040,8,10,8,5,5])]; go=st.form_submit_button('Diagnose')
 if go:
  x=pd.DataFrame([vals],columns=FEATURES); out=predict(x); st.dataframe(out); label=out.prediction.iloc[0]; st.session_state.history.extend(out.to_dict('records')); st.info('Routine monitoring' if label=='Normal' else 'Arrange qualified technician inspection; follow site safety procedures.'); st.caption('Probability is not calibrated; review unfamiliar operating conditions.')
elif page=='Batch monitoring':
 st.download_button('CSV template',d[FEATURES].head(10).to_csv(index=False),'template.csv'); f=st.file_uploader('Upload measurements',type='csv')
 if f:
  try:
   x=pd.read_csv(f)[FEATURES].apply(pd.to_numeric,errors='raise')
   if not len(x) or np.isinf(x.to_numpy()).any() or (x<0).any().any(): raise ValueError('Invalid measurements')
   out=predict(x); st.dataframe(out); st.bar_chart(out.prediction.value_counts()); st.download_button('Export predictions',out.to_csv(index=False),'predictions.csv')
  except Exception as e: st.error(f'Invalid CSV: {e}')
elif page=='Evaluation':
 st.dataframe(pd.DataFrame([{'model':k,'accuracy':v['accuracy'],'macro F1':v['f1']} for k,v in r.items()])); fig,ax=plt.subplots(figsize=(11,8)); mat=np.array(r[name]['matrix']); ax.imshow(mat,cmap='Blues'); ax.set_xticks(range(len(LABELS)),LABELS,rotation=45,ha='right'); ax.set_yticks(range(len(LABELS)),LABELS); ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
 for i in range(len(LABELS)):
  for j in range(len(LABELS)): ax.text(j,i,str(mat[i,j]),ha='center',va='center',color='white' if mat[i,j]>mat.max()/2 else 'black')
 fig.tight_layout(); st.pyplot(fig); st.code(r[name]['report']); plt.close(fig)
elif page=='Dataset':
 st.dataframe(d); st.download_button('Download simulation dataset',d.to_csv(index=False),'dataset.csv'); st.write('Units: W/m², °C, V, A, W, mA respectively. Site and event IDs are excluded from predictors.')
else:
 h=pd.DataFrame(st.session_state.history); st.dataframe(h); st.download_button('Export session history',h.to_csv(index=False),'history.csv')
