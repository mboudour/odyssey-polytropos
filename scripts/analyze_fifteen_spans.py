"""Analyse the fifteen English spans in versions A, B, C: Wilson's mean proximity and
leave-one-out centroid rank, anchor contrast (with Chapman sensitivity), correlation of cosine
with word overlap and length difference, PCA variance, and average-linkage cosine clustering
with k chosen by silhouette.

Usage (from the repository root):
  python3 scripts/analyze_fifteen_spans.py fifteen_span_embeddings.npz
Writes manuscript/analysis/fifteen_span_results.json.
"""
import sys, re, itertools, json
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
z=np.load(sys.argv[1],allow_pickle=False)
names=list(z['names'])
anchors={'Lattimore','Fagles','Verity'}
W=names.index('Wilson')
res={}
for v in 'ABC':
    X=z[v].astype(float); X/=np.linalg.norm(X,axis=1,keepdims=True)
    spans=list(z[v+'_spans'])
    C=X@X.T; n=len(names)
    meanoth=[(C[i].sum()-1)/(n-1) for i in range(n)]
    order=sorted(range(n),key=lambda i:meanoth[i])
    rank_mean=order.index(W)+1
    loo=[]
    for i in range(n):
        cen=X[[j for j in range(n) if j!=i]].mean(0); loo.append(float(X[i]@cen/np.linalg.norm(cen)))
    rank_loo=sorted(range(n),key=lambda i:loo[i]).index(W)+1
    w={names[j]:C[W,j] for j in range(n) if j!=W}
    ws=sorted(w.items(),key=lambda t:-t[1])
    am=np.mean([w[a] for a in anchors]); om=np.mean([x for k,x in w.items() if k not in anchors])
    a4=anchors|{'Chapman'}; am4=np.mean([w[a] for a in a4]); om4=np.mean([x for k,x in w.items() if k not in a4])
    words=lambda t:set(re.findall(r"[a-z']+",t.lower()))
    sims=[];jac=[];dl=[]
    for i,j in itertools.combinations(range(n),2):
        a,b=words(spans[i]),words(spans[j]); sims.append(C[i,j]); jac.append(len(a&b)/len(a|b)); dl.append(abs(len(spans[i].split())-len(spans[j].split())))
    pca=PCA(2).fit(X); P=pca.transform(X)
    sil={k:round(float(silhouette_score(X,AgglomerativeClustering(n_clusters=k,metric='cosine',linkage='average').fit_predict(X),metric='cosine')),4) for k in range(2,7)}
    kbest=max(sil,key=sil.get); lab=AgglomerativeClustering(n_clusters=kbest,metric='cosine',linkage='average').fit_predict(X)
    anchor_int=np.mean([C[names.index(a),names.index(b)] for a,b in itertools.combinations(sorted(anchors),2)])
    res[v]=dict(wilson_mean=round(meanoth[W],4),rank_mean=rank_mean,wilson_loo=round(loo[W],4),rank_loo=rank_loo,
      wilson_profile=[(k,round(float(x),4)) for k,x in ws],anchor_mean=round(am,4),other_mean=round(om,4),contrast=round(am-om,4),
      chapman4=(round(am4,4),round(om4,4),round(am4-om4,4)),anchor_internal=round(anchor_int,4),
      r_jac=round(float(np.corrcoef(sims,jac)[0,1]),4),r_len=round(float(np.corrcoef(sims,dl)[0,1]),4),
      pca_var=[round(float(x),4) for x in pca.explained_variance_ratio_],silhouette=sil,k=kbest,
      clusters={names[i]:int(lab[i]) for i in range(n)},
      mean_others={names[i]:round(meanoth[i],4) for i in order})
    
json.dump(res,open('manuscript/analysis/fifteen_span_results.json','w'),indent=1,ensure_ascii=False,default=float)
for v in 'ABC':
    r=res[v]; print(v,{k:r[k] for k in r if k not in('wilson_profile','clusters','mean_others','silhouette')}); print('  profile',r['wilson_profile'][:5]); print('  clusters',r['clusters']); print('  sil',r['silhouette'])
