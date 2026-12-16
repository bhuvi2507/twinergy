import json,numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,confusion_matrix
from sklearn.model_selection import train_test_split
rows=json.load(open('control-data.json')); models={}; metrics={}
for k in 'FLBA':
 a=[r for r in rows if r['type']==k]; X=np.array([r['x'] for r in a]); y=np.array([r['y'] for r in a]); tr,rest=train_test_split(np.arange(len(a)),test_size=.3,random_state=16,stratify=y); va,te=train_test_split(rest,test_size=.5,random_state=17,stratify=y[rest]); m=RandomForestClassifier(n_estimators=50,criterion='entropy',max_depth=12,min_samples_leaf=2,random_state=16,n_jobs=2).fit(X[tr],y[tr]); trees=[]
 for e in m.estimators_:
  t=e.tree_; trees.append([[int(t.feature[i]),float(t.threshold[i]),int(t.children_left[i]),int(t.children_right[i]),int(np.argmax(t.value[i]))] for i in range(t.node_count)])
 models[k]=trees; metrics[k]={'train':len(tr),'validation':len(va),'test':len(te),'validationAccuracy':accuracy_score(y[va],m.predict(X[va])),'testAccuracy':accuracy_score(y[te],m.predict(X[te])),'confusion':confusion_matrix(y[te],m.predict(X[te])).tolist()}
open('controlModels.mjs','w').write('export const controlModels='+json.dumps(models,separators=(',',':'))+';\nexport const controlMetrics='+json.dumps(metrics)+';\n');print(metrics)
