"""Reproducible synthetic fan lifecycle and entropy-based forest training."""
from pathlib import Path
import json, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
ROOT=Path(__file__).resolve().parent
rng=np.random.default_rng(20261213)
features=['speed','rpm_loss_pct','power_deviation_pct','current_a','voltage_v','power_factor','vibration_rms','peak_vibration','frequency_hz','motor_temp_c','ambient_temp_c','noise_db','runtime_hours','starts','vibration_growth','temperature_growth']
labels=['Healthy','Warning','Critical','Failed']
rows=[]
for fan in range(180):
    capacity=15840*rng.uniform(.85,1.15); daily=rng.uniform(4,8); stress=rng.uniform(.9,1.1); quality=rng.uniform(.9,1.1)
    d=0; runtime=0; starts=0; prev_v=None; prev_t=None; history=[]; failure=None
    for month in range(187):
        season=month%12
        ambient=[24,26,29,32,32,28,26,26,27,27,25,24][season]+rng.normal(0,1.5)
        days=int(np.clip([20,21,22,21,18,10,5,20,22,18,21,12][season]+rng.integers(-3,4),0,23))
        occupancy=rng.uniform(.65,1); speed=int(np.clip(round(2+(ambient-24)/4+rng.normal(0,.8)),1,5)); h=0; cycles=0
        if month and failure is None:
            h=days*daily*occupancy*rng.uniform(.8,1.2); cycles=int(days*rng.uniform(2,5)); runtime+=h; starts+=cycles
            load=(.8+.4*(speed/5)**2)*np.exp(.025*(ambient-27))
            d=min(1,d+stress*(h*load*(1+1.5*d*d)+.15*cycles)/capacity)
        if d>=1 and failure is None: failure=month
        ref_rpm=[120,175,230,290,350][speed-1]; ref_w=[15,24,35,47,60][speed-1]
        voltage=float(np.clip(rng.normal(230,5),205,250)); pf=float(np.clip(.82-.12*d+rng.normal(0,.025),.5,.95))
        rpm=max(0,ref_rpm*(1-.38*d**1.7)*(voltage/230)**.5+rng.normal(0,3)); power=max(0,ref_w*(1+.20*d**1.5)*(voltage/230)**1.2+rng.normal(0,.8)); vib=max(.1,.55+.16*speed+5.5*d**2*quality+rng.normal(0,.25)); temp=ambient+4+2*speed+24*d**2+rng.normal(0,1.5); noise=30+3*speed+14*d**2+rng.normal(0,1.5)
        if failure is not None: rpm=power=vib=0; temp=ambient; noise=30
        # Growth uses only current and previous observations, normalized for speed/ambient.
        vn=vib-.16*speed; tn=temp-ambient-2*speed
        row=dict(fan_id=f'FAN{fan:03}',month=month,monthly_hours=h,monthly_starts=cycles,academic_days=days,occupancy=occupancy,degradation=round(d,5),rated_w=60,actual_rpm=round(rpm,3),power_w=round(power,3),speed=speed,rpm_loss_pct=100*(ref_rpm-rpm)/ref_rpm,power_deviation_pct=100*(power-ref_w)/ref_w,current_a=power/(voltage*pf),voltage_v=voltage,power_factor=pf,vibration_rms=vib,peak_vibration=vib*rng.uniform(1.4,2.1),frequency_hz=rpm/60,motor_temp_c=temp,ambient_temp_c=ambient,noise_db=noise,runtime_hours=runtime,starts=starts,vibration_growth=0 if prev_v is None else vn-prev_v,temperature_growth=0 if prev_t is None else tn-prev_t)
        history.append(row); prev_v=vn; prev_t=tn
    for row in history:
        m=row['month']; remaining=None if failure is None else failure-m
        if m>180: continue # unknown six-month outcome
        row['failure_month']=failure; row['label']='Failed' if remaining is not None and remaining<=0 else 'Critical' if remaining is not None and remaining<=3 else 'Warning' if remaining is not None and remaining<=6 else 'Healthy'; rows.append(row)
df=pd.DataFrame(rows); ids=rng.permutation(df.fan_id.unique()); splits=[ids[:126],ids[126:153],ids[153:]]
sets=[df[df.fan_id.isin(x)].copy() for x in splits]; (ROOT/'datasets').mkdir(exist_ok=True)
for name,data in zip(['train','validation','test'],sets): data.to_csv(ROOT/'datasets'/f'{name}.csv',index=False,float_format='%.5f')
train,val,test=sets
model=RandomForestClassifier(n_estimators=50,criterion='entropy',max_depth=12,min_samples_leaf=3,max_features='sqrt',class_weight='balanced_subsample',random_state=42,n_jobs=-1)
model.fit(train[features],train.label)
def evaluate(data):
    pred=model.predict(data[features]); return {'rows':len(data),'fans':data.fan_id.nunique(),'report':classification_report(data.label,pred,labels=labels,output_dict=True,zero_division=0),'confusion':confusion_matrix(data.label,pred,labels=labels).tolist()}
# Each tree votes for its highest-weight class; evaluate the same hard voting used in JS.
def votes_predict(data):
    x=data[features].to_numpy(); votes=np.array([t.predict(x).astype(int) for t in model.estimators_]); return np.array(model.classes_)[np.apply_along_axis(lambda v:np.bincount(v,minlength=4).argmax(),0,votes)]
def evaluate(data):
    pred=votes_predict(data); return {'rows':len(data),'fans':data.fan_id.nunique(),'report':classification_report(data.label,pred,labels=labels,output_dict=True,zero_division=0),'confusion':confusion_matrix(data.label,pred,labels=labels).tolist()}
metrics={'train_rows':len(train),'validation':evaluate(val),'test':evaluate(test),'labels':labels}
trees=[]
for est in model.estimators_:
    t=est.tree_; trees.append([[int(t.feature[i]),float(t.threshold[i]),int(t.children_left[i]),int(t.children_right[i]),int(np.argmax(t.value[i]))] for i in range(t.node_count)])
# Held-out trajectories used for the demo, never fitted.
scenarios=[]
for fid in splits[2][:12]:
    records=test[test.fan_id==fid].replace({np.nan:None}).to_dict('records'); scenarios.append(records)
out=ROOT.parent/'src'; out.mkdir(exist_ok=True)
(out/'fanModel.mjs').write_text('export const fanModel='+json.dumps({'features':features,'classes':model.classes_.tolist(),'trees':trees,'metrics':metrics},separators=(',',':'))+';\nexport const fanScenarios='+json.dumps(scenarios,separators=(',',':'))+';\n')
(ROOT/'metrics.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2))
