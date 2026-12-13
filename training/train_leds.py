from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
ROOT=Path(__file__).resolve().parent
rng=np.random.default_rng(42)
labels=['Healthy','Warning','Critical','Failed']
features=['lumens','flicker_pct','power_w','voltage_v','current_a','power_factor','case_temp_c','ambient_c','humidity_pct','runtime_hours','starts','monthly_hours','monthly_starts','light_change','flicker_change','voltage_variation']
rows=[]
for i in range(180):
    capacity=7800*rng.uniform(.8,1.2); quality=rng.uniform(.85,1.15); d=runtime=starts=0; failure=None; hist=[]; prev_l=450; prev_f=2
    for m in range(103):
        k=(m-1)%12; days=max(0,[21,20,22,21,18,8,5,20,22,18,21,12][k]+int(rng.integers(-3,4))) if m else 0
        ambient=27+3*np.sin((k-1)*np.pi/6)+rng.normal(0,1.4); humidity=np.clip(65+15*np.sin((k-4)*np.pi/6)+rng.normal(0,7),30,95)
        voltage=np.clip(rng.normal(230,5),205,250); variation=rng.uniform(1,9); h=days*rng.uniform(4,8)*rng.uniform(.55,1); n=int(days*rng.uniform(2,7)); case=ambient+19+8*d+rng.normal(0,2)
        if failure is None:
            runtime+=h; starts+=n; load=np.exp(.035*(case-46))*(1+.025*variation)*(1+.004*max(0,humidity-65)); d=min(1,d+quality*(h*load*(1+.6*d*d)+.12*n)/capacity)
            if d>=1: failure=m
        else: h=n=0
        lum=max(0,450*(1-.30*d**.85)+rng.normal(0,8)); flick=max(0,2+15*d**2+rng.normal(0,1.2)); power=max(0,5*(1+.06*d)+rng.normal(0,.12)); pf=np.clip(.9-.18*d+rng.normal(0,.025),.5,.99)
        if failure is not None: lum=power=flick=0; case=ambient
        hist.append(dict(led_id=f'LED{i:03}',month=m,degradation=d,academic_days=days,lumens=lum,flicker_pct=flick,power_w=power,voltage_v=voltage,current_a=power/(voltage*pf),power_factor=pf,case_temp_c=case,ambient_c=ambient,humidity_pct=humidity,runtime_hours=runtime,starts=starts,monthly_hours=h,monthly_starts=n,light_change=lum-prev_l,flicker_change=flick-prev_f,voltage_variation=variation)); prev_l=lum;prev_f=flick
    for r in hist[:97]:
        rem=999 if failure is None else failure-r['month'];r['label']='Failed' if rem<=0 else 'Critical' if rem<=3 else 'Warning' if rem<=6 else 'Healthy';r['failure_month']=failure;rows.append(r)
df=pd.DataFrame(rows); ids=rng.permutation(df.led_id.unique()); sets=[df[df.led_id.isin(s)].copy() for s in [ids[:126],ids[126:153],ids[153:]]]; train,val,test=sets
model=RandomForestClassifier(n_estimators=50,criterion='entropy',max_depth=12,min_samples_leaf=3,max_features='sqrt',class_weight='balanced_subsample',random_state=42,n_jobs=-1).fit(train[features],train.label)
def evaluate(data):
    x=data[features].to_numpy(dtype=np.float32); votes=np.array([t.predict(x).astype(int) for t in model.estimators_]); pred=model.classes_[np.apply_along_axis(lambda v:np.bincount(v,minlength=4).argmax(),0,votes)];return dict(rows=len(data),report=classification_report(data.label,pred,labels=labels,output_dict=True,zero_division=0),confusion=confusion_matrix(data.label,pred,labels=labels).tolist())
metrics=dict(train_rows=len(train),validation=evaluate(val),test=evaluate(test),labels=labels,median_threshold_month=float(df.groupby('led_id').failure_month.first().median()))
trees=[]
for est in model.estimators_:
    t=est.tree_;trees.append([[int(t.feature[j]),float(t.threshold[j]),int(t.children_left[j]),int(t.children_right[j]),int(np.argmax(t.value[j]))] for j in range(t.node_count)])
scenarios=[json.loads(test[test.led_id==fid].to_json(orient='records',double_precision=15)) for fid in ids[153:]]
(ROOT/'led_datasets').mkdir(exist_ok=True)
for name,data in zip(['train','validation','test'],sets):data.to_csv(ROOT/'led_datasets'/f'{name}.csv',index=False)
(ROOT/'led_metrics.json').write_text(json.dumps(metrics,indent=2));(ROOT.parent/'src'/'ledModel.mjs').write_text('export const ledModel='+json.dumps(dict(features=features,classes=model.classes_.tolist(),trees=trees,metrics=metrics),separators=(',',':'))+';\nexport const ledScenarios='+json.dumps(scenarios,separators=(',',':'))+';\n');print(json.dumps(metrics,indent=2))
