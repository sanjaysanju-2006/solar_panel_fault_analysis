import streamlit as st,pandas as pd,numpy as np,matplotlib.pyplot as plt
import altair as alt
from model import FEATURES,LABELS,train,generate
st.set_page_config(page_title='Solar Panel Fault Analysis Using Machine Learning',layout='wide')
st.markdown("""<style>
.stApp {background: radial-gradient(ellipse at top right,#16365a 0%,#0b1220 55%);color:#e6edf7}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#172d49,#101a2c);border-right:1px solid #304969}
[data-testid="stSidebar"] label,[data-testid="stSidebar"] p {color:#e6edf7}
[data-testid="stMetric"] {background:linear-gradient(135deg,#193c59,#12243a);border:1px solid #365b79;border-top:3px solid #38bdf8;border-radius:16px;padding:20px}
[data-testid="stMetricLabel"] p {color:#a5d8f3}
[data-testid="stMetricValue"] {color:#5eead4}
.stButton button,.stDownloadButton button,[data-testid="stFormSubmitButton"] button {background:#0369a1;color:white;border:1px solid #38bdf8;border-radius:10px;font-weight:600}
[data-testid="stForm"] {background:#14243a;border:1px solid #365b79;border-radius:16px;padding:20px}
.solarhero {background:linear-gradient(115deg,#123b67,#0e7490);border:1px solid #38bdf8;border-radius:20px;padding:26px;margin-bottom:20px;color:white}
.solarhero h1 {color:white;font-size:2rem;margin:8px 0}
.solarhero p {color:#dbeafe;margin:0}
[data-testid="stSidebar"] {min-width:0}
[data-testid="stSidebar"] [data-testid="stButton"] button {min-height:66px;width:100%;text-align:left;justify-content:flex-start;padding:12px 16px;background:#203955;border:1px solid #426381;border-radius:12px}
[data-testid="stSidebar"] [data-testid="stButton"] button p {font-size:18px;font-weight:650}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] {background:linear-gradient(110deg,#0369a1,#0e7490);border:2px solid #67e8f9}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {font-size:16px;font-weight:700}
</style><div class="solarhero"><p>☀ SOLAR INTELLIGENCE / MACHINE LEARNING</p><h1>Solar Panel Fault Analysis Using Machine Learning</h1><p>PV diagnostics • 10 operating conditions • 5 classifiers</p></div>""",unsafe_allow_html=True)
st.sidebar.markdown("## ☀ Solar Intelligence")
st.sidebar.caption("PV analytics workspace")
def colorful_counts(counts):
 import altair as alt
 frame=counts.rename_axis('Condition').reset_index(name='Readings')
 chart=alt.Chart(frame).mark_bar(cornerRadiusEnd=5).encode(y=alt.Y('Condition:N',sort='-x',title=None,axis=alt.Axis(labelColor='#e6edf7')),x=alt.X('Readings:Q',axis=alt.Axis(labelColor='#e6edf7',titleColor='#e6edf7',gridColor='#304969')),color=alt.Color('Condition:N',scale=alt.Scale(range=['#38bdf8','#2dd4bf','#fbbf24','#a78bfa','#fb7185','#60a5fa','#34d399','#f97316','#c084fc','#94a3b8']),legend=None),tooltip=['Condition','Readings']).properties(height=max(140,len(frame)*34)).configure_view(stroke=None).configure(background='transparent')
 st.altair_chart(chart,use_container_width=True)

st.warning('Industry-inspired simulation only. Inspection scores require external measurement; no image detection. Not field validated or a substitute for electrical protection.')
@st.cache_resource
def load():
 d=generate(); m,r,_,_=train(d); return d,m,r
with st.spinner('Preparing dataset and training five models (first startup may take several minutes)...'):
 d,m,r=load()
pages={'Dashboard':('📊','Overview & performance'),'Diagnosis':('🔍','Single panel fault analysis'),'Batch monitoring':('📂','CSV upload & bulk prediction'),'Evaluation':('📈','Compare five ML algorithms'),'Dataset':('🗃️','Explore simulated measurements'),'History':('🕒','Review session predictions')}
st.session_state.setdefault('page','Dashboard')
st.session_state.setdefault('history',[])
def navigate(p):
 st.session_state.page=p
with st.sidebar:
 st.markdown('### System overview')
 st.markdown('**● Simulation workspace**')
 st.progress(float(max(v['accuracy'] for v in r.values())),text='Best held-out accuracy')
 st.caption('18,000 readings • 40 simulated sites')
 st.markdown('### Navigation')
 for p,(ico,desc) in pages.items():
  st.button(f'{ico}  {p}',key='nav_'+p,type='primary' if st.session_state.page==p else 'secondary',use_container_width=True,on_click=navigate,args=(p,))
  st.caption(desc)
 st.divider()
 st.markdown('### Model configuration')
 name=st.selectbox('Classification algorithm',list(m))
 st.metric('Held-out accuracy',f'{r[name]["accuracy"]:.1%}')
 st.caption({'Random Forest':'Ensemble of decision trees','Decision Tree':'Rule-based classification tree','SVM':'Nonlinear support vector classifier','Naive Bayes':'Gaussian probabilistic classifier','XGBoost':'Gradient-boosted decision trees'}[name])
 st.divider()
 st.markdown('### Project overview')
 st.markdown(f'**{len(d):,}** simulated readings  ·  **{d.site.nunique()}** sites')
 st.caption('10 conditions • 5 classifiers • Academic prototype')
 st.markdown('### Model performance')
 perf=pd.DataFrame({'Accuracy (%)':{k:round(v['accuracy']*100,2) for k,v in r.items()}}).reset_index(names='Model')
 st.altair_chart(alt.Chart(perf).mark_bar(cornerRadiusEnd=4,color='#2dd4bf').encode(x=alt.X('Accuracy (%):Q',scale=alt.Scale(domain=[0,100])),y=alt.Y('Model:N',sort='-x',title=None),tooltip=['Model','Accuracy (%)']).properties(height=160),use_container_width=True)
 st.markdown('### Dataset composition')
 counts=d.condition.value_counts().rename_axis('Condition').reset_index(name='Readings')
 st.altair_chart(alt.Chart(counts).mark_arc(innerRadius=40).encode(theta='Readings:Q',color=alt.Color('Condition:N',legend=None),tooltip=['Condition','Readings']).properties(height=150),use_container_width=True)
 st.caption('Simulated dataset distribution')
 st.markdown('### Session activity')
 st.metric('Individual diagnoses',len(st.session_state.history))
 st.caption('Session history resets when the session ends.')
page=st.session_state.page
def predict(x):
 p=m[name].predict_proba(x); out=x.copy(); out['prediction']=[LABELS[i] for i in m[name].predict(x)]; out['model_probability']=p.max(axis=1); out['review_required']=(p.max(axis=1)<.75)|x.isna().any(axis=1); return out
st.subheader(page)
if page=='Dashboard':
 a,b,c=st.columns(3); a.metric('Simulated readings',len(d)); b.metric('Simulated sites',d.site.nunique()); c.metric('Held-out accuracy',f'{r[name]["accuracy"]:.1%}'); colorful_counts(d.condition.value_counts()); st.caption('Dataset distribution, not live plant status.')
 st.markdown('### Electrical performance overview')
 st.altair_chart(alt.Chart(d.sample(1500,random_state=42)).mark_circle(size=35,opacity=.55).encode(x='irradiance:Q',y='power:Q',color='condition:N',tooltip=['condition','irradiance','power']).properties(height=320),use_container_width=True)
 st.markdown('### Classifier comparison')
 st.bar_chart(pd.DataFrame({'Accuracy':{k:v['accuracy']*100 for k,v in r.items()},'Macro F1':{k:v['f1']*100 for k,v in r.items()}}),color=['#38bdf8','#2dd4bf'])
elif page=='Diagnosis':
 with st.form('input'):
  vals=[st.number_input(f,min_value=0.,value=float(v)) for f,v in zip(FEATURES,[800,45,340,6,2040,8,10,8,5,5])]; go=st.form_submit_button('Diagnose')
 if go:
  x=pd.DataFrame([vals],columns=FEATURES); out=predict(x); label=out.prediction.iloc[0]; st.metric('Predicted condition',label); st.metric('Model probability',f'{out.model_probability.iloc[0]:.1%}'); st.dataframe(out); st.session_state.history.extend(out.to_dict('records')); st.info('Routine monitoring' if label=='Normal' else 'Arrange qualified technician inspection; follow site safety procedures.'); st.caption('Probability is not calibrated; review unfamiliar operating conditions.')
elif page=='Batch monitoring':
 st.markdown('Upload your own CSV or explore a simulated demonstration without uploading anything.')
 st.download_button('CSV template',d[FEATURES].head(10).to_csv(index=False),'template.csv')
 demo=st.checkbox('Use simulated demo data',value=True)
 f=st.file_uploader('Upload measurements (overrides demo)',type='csv')
 if f or demo:
  try:
   x=(pd.read_csv(f)[FEATURES] if f else d.groupby('condition',group_keys=False).sample(n=30,random_state=42)[FEATURES]).apply(pd.to_numeric,errors='raise')
   st.caption('Uploaded measurements' if f else 'Demo: 300 simulated readings across ten known conditions.')
   if not len(x) or np.isinf(x.to_numpy()).any() or (x<0).any().any(): raise ValueError('Invalid measurements')
   out=predict(x)
   a,b,c,e=st.columns(4)
   a.metric('Readings',len(out)); b.metric('Predicted normal',int((out.prediction=='Normal').sum())); c.metric('Predicted faults',int((out.prediction!='Normal').sum())); e.metric('Review required',int(out.review_required.sum()))
   st.markdown('### Predicted fault distribution')
   left,right=st.columns(2)
   with left:
    colorful_counts(out.prediction.value_counts())
   with right:
    counts=out.prediction.value_counts().rename_axis('Condition').reset_index(name='Readings')
    st.altair_chart(alt.Chart(counts).mark_arc(innerRadius=65).encode(theta='Readings:Q',color='Condition:N',tooltip=['Condition','Readings']).properties(height=340),use_container_width=True)
   st.markdown('### Power versus irradiance')
   st.altair_chart(alt.Chart(out.head(5000)).mark_circle(size=50,opacity=.65).encode(x='irradiance:Q',y='power:Q',color='prediction:N',tooltip=['prediction','power','irradiance','model_probability']).properties(height=320),use_container_width=True)
   st.markdown('### Prediction probability distribution')
   st.altair_chart(alt.Chart(out).mark_bar(color='#2dd4bf').encode(x=alt.X('model_probability:Q',bin=alt.Bin(maxbins=15)),y='count()').properties(height=220),use_container_width=True)
   st.caption('Model probabilities are not calibrated. Predictions are not confirmed physical faults.')
   st.markdown('### Detailed prediction report')
   st.dataframe(out); st.download_button('Export predictions',out.to_csv(index=False),'predictions.csv')
  except Exception as e: st.error(f'Invalid CSV: {e}')
elif page=='Evaluation':
 st.dataframe(pd.DataFrame([{'model':k,'accuracy':v['accuracy'],'macro F1':v['f1']} for k,v in r.items()])); fig,ax=plt.subplots(figsize=(11,8)); mat=np.array(r[name]['matrix']); ax.imshow(mat,cmap='viridis'); ax.set_xticks(range(len(LABELS)),LABELS,rotation=45,ha='right'); ax.set_yticks(range(len(LABELS)),LABELS); ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
 for i in range(len(LABELS)):
  for j in range(len(LABELS)): ax.text(j,i,str(mat[i,j]),ha='center',va='center',color='black' if mat[i,j]>mat.max()/2 else 'white')
 fig.tight_layout(); st.pyplot(fig); st.code(r[name]['report']); plt.close(fig)
elif page=='Dataset':
 st.dataframe(d); st.download_button('Download simulation dataset',d.to_csv(index=False),'dataset.csv'); st.write('Units: W/m², °C, V, A, W, mA respectively. Site and event IDs are excluded from predictors.')
else:
 h=pd.DataFrame(st.session_state.history); st.dataframe(h); st.download_button('Export session history',h.to_csv(index=False),'history.csv')
