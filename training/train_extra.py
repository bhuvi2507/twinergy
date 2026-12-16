from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report,confusion_matrix
ROOT=Path(__file__).resolve().parent
labels=['Healthy','Warning','Critical','Failed']
def run(kind):
 rng=np.random.default_rng(73 if kind=='board' else 91); board=kind=='board'; target=84 if board else 120; horizon=120 if board else 180; rated=150 if board else 1500
 features=['monthly_hours','monthly_starts','runtime_hours','starts','ambient_c','humidity_pct','voltage_v','voltage_variation','load','power_w','internal_temp_c','performance','symptom','secondary','performance_change','symptom_change']
 def generate(cap):
  rng=np.random.default_rng(73 if board else 91); rows=[]
  for i in range(180):
   capacity=cap*rng.uniform(.8,1.2); quality=rng.uniform(.85,1.15); d=runtime=starts=0.; failure=None; hist=[]; prevp=100 if board else 12; prevs=1.; fouling=0.; leak=0.
   for m in range(horizon+7):
    k=(m-1)%12; days=max(0,[21,20,22,21,18,8,5,20,22,18,21,12][k]+int(rng.integers(-3,4))) if m else 0
    ambient=27+4*np.sin((k-1)*np.pi/6)+rng.normal(0,1.5); humidity=float(np.clip(65+15*np.sin((k-4)*np.pi/6)+rng.normal(0,7),30,95)); voltage=float(np.clip(rng.normal(230,5),205,250)); variation=rng.uniform(1,9); occupancy=rng.uniform(.3,1); setpoint=rng.uniform(22,26); brightness=rng.uniform(.4,1)
    load=brightness if board else float(np.clip(.25+.055*(ambient-setpoint)+.35*occupancy+.003*(humidity-50),.2,1))
    h=days*rng.uniform(3,7)*(occupancy if board else load); n=int(days*rng.uniform(1,4 if board else 9)); fouling=min(1,fouling+.012*rng.uniform(.5,1.5)) if m else 0
    if m and m%6==0: fouling*=.25
    if not board and m: leak=min(.65,leak+rng.uniform(0,.004)+(.035 if rng.random()<.025 else 0))
    if not board and m and m%24==0: leak*=.4
    temp=ambient+(18+14*load if board else 28+25*load)+10*fouling+8*d+rng.normal(0,2)
    stress=np.exp(.025*(temp-(53 if board else 76)))*(1+.02*variation)*(1+.003*max(0,humidity-65))*(1+.3*fouling+.5*leak)
    if failure is None:
     runtime+=h; starts+=n; d=min(1,d+quality*(h*(.65+.55*load)*stress*(1+.8*d*d)+(.15 if board else .3)*n)/capacity)
     if d>=1: failure=m
    else: h=n=0
    perf=max(0,(100*(1-.30*d)-4*fouling if board else 12*(1-.32*d-.35*leak-.18*fouling))+rng.normal(0,1.5 if board else .35))
    symptom=max(0,(1+12*d*d if board else .8+5*d*d+2*fouling)+rng.normal(0,.5)); secondary=max(0,(18+45*d*d+8*fouling if board else 100*(1-.3*fouling-.15*d))+rng.normal(0,2)); power=max(0,rated*(.35+.65*load)*(1+.12*d+.1*fouling)+rng.normal(0,rated*.02))
    if failure is not None: perf=symptom=secondary=power=0; temp=ambient
    hist.append(dict(asset_id=f'{kind}{i:03}',month=m,degradation=d,academic_days=days,monthly_hours=h,monthly_starts=n,runtime_hours=runtime,starts=starts,ambient_c=ambient,humidity_pct=humidity,voltage_v=voltage,voltage_variation=variation,load=load,power_w=power,internal_temp_c=temp,performance=perf,symptom=symptom,secondary=secondary,performance_change=perf-prevp,symptom_change=symptom-prevs));prevp=perf;prevs=symptom
   for r in hist[:horizon+1]:
    rem=999 if failure is None else failure-r['month'];r['label']='Failed' if rem<=0 else 'Critical' if rem<=3 else 'Warning' if rem<=6 else 'Healthy';r['failure_month']=failure;rows.append(r)
  return pd.DataFrame(rows)
 cap=7000 if board else 11000
 for _ in range(4):
  df=generate(cap); med=df.groupby('asset_id').failure_month.first().median(); cap*=target/med
 df=generate(cap); ids=rng.permutation(df.asset_id.unique()); sets=[df[df.asset_id.isin(s)].copy() for s in [ids[:126],ids[126:153],ids[153:]]];train,val,test=sets
 model=RandomForestClassifier(n_estimators=50,criterion='entropy',max_depth=12,min_samples_leaf=3,max_features='sqrt',class_weight='balanced_subsample',random_state=42,n_jobs=-1).fit(train[features],train.label)
 def evaluate(data):
  x=data[features].to_numpy(dtype=np.float32); votes=np.array([t.predict(x).astype(int) for t in model.estimators_]); pred=model.classes_[np.apply_along_axis(lambda v:np.bincount(v,minlength=4).argmax(),0,votes)];return dict(rows=len(data),report=classification_report(data.label,pred,labels=labels,output_dict=True,zero_division=0),confusion=confusion_matrix(data.label,pred,labels=labels).tolist())
 metrics=dict(train_rows=len(train),validation=evaluate(val),test=evaluate(test),labels=labels,capacity=cap,median_month=float(df.groupby('asset_id').failure_month.first().median()),censored=int(df.groupby('asset_id').failure_month.first().isna().sum()))
 trees=[]
 for est in model.estimators_:
  t=est.tree_;trees.append([[int(t.feature[j]),float(t.threshold[j]),int(t.children_left[j]),int(t.children_right[j]),int(np.argmax(t.value[j]))] for j in range(t.node_count)])
 scenarios=[json.loads(test[test.asset_id==fid].to_json(orient='records',double_precision=15)) for fid in ids[153:]]
 (ROOT/f'{kind}_datasets').mkdir(exist_ok=True)
 for name,data in zip(['train','validation','test'],sets):data.to_csv(ROOT/f'{kind}_datasets'/f'{name}.csv',index=False)
 (ROOT/f'{kind}_metrics.json').write_text(json.dumps(metrics,indent=2));(ROOT.parent/'src'/f'{kind}Model.mjs').write_text('export const model='+json.dumps(dict(features=features,classes=model.classes_.tolist(),trees=trees,metrics=metrics),separators=(',',':'))+';\nexport const scenarios='+json.dumps(scenarios,separators=(',',':'))+';\n');print(kind,json.dumps(metrics))
if __name__=='__main__':
 for kind in (sys.argv[1:] or ['board','ac']):run(kind)
