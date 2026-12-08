# Dịch làn theo frame, so cặp có bootstrap (docs/03_rang_buoc_do_sau_hinh_hoc_mat_duong_splatad.md mục 7.5, Bảng 24). Chạy ở thư mục dự án.
import pandas as pd,numpy as np
B='server_results/'
P={**{r:B+f'paper_084/diag/{r}' for r in('base','e2','e2nf','e3','r1','r2b')},'r5':B+'paper_084_r5/diag/r5'}
F={r:pd.read_csv(p+'/flat/per_frame.csv') for r,p in P.items()}
print(F['r1'].groupby('camera').k.unique())
for c in('front_camera','left_camera','right_camera'):
    print('\n##',c,'bad15 %(trung bình theo frame) theo dịch')
    print(pd.DataFrame({r:[100*f[(f.camera==c)&(f.shift_m==s)].bad15.mean() for s in range(4)] for r,f in F.items()}).round(2).to_string())
c='right_camera'
for s in (1,2,3):
    t=pd.DataFrame({r:100*f[(f.camera==c)&(f.shift_m==s)].set_index('k').bad15 for r,f in F.items()})
    px=F['r1'][(F['r1'].camera==c)&(F['r1'].shift_m==s)].set_index('k').n_px
    print('\n dịch',s); 
    if s==3: print(t.round(1).to_string()); print(px.to_list())
    k=sorted(t.index); rest=t.loc[k[4:]]
    print('trung vị frame',t.median().round(1).to_dict()); print('4 frame đầu',t.loc[k[:4]].mean().round(1).to_dict()); print('bỏ 4 frame đầu',rest.mean().round(1).to_dict())
# so cặp theo frame, block bootstrap khối 5
rng=np.random.default_rng(0)
def bs(d):
    n=len(d);b=5;nb=int(np.ceil(n/b));o=[]
    for _ in range(4000):
        i=np.concatenate([np.arange(s,s+b)%n for s in rng.integers(0,n,nb)])[:n]; o.append(d[i].mean())
    return d.mean(),*np.percentile(o,[2.5,97.5])
for c in('front_camera','left_camera','right_camera'):
  for a,b in(('r5','r1'),('r5','e3')):
    for m,sc in(('bad15',100),('nerr_p50',1),('dz_p90',1),('dz_p50',1)):
        f=lambda r:F[r][(F[r].camera==c)&(F[r].shift_m==3)].set_index('k')[m].sort_index()
        d=(f(a)-f(b)).values*sc; print(c,a,'-',b,m,'%.2f (%.2f..%.2f), r5 tốt hơn ở %d/%d frame'%(*bs(d),(d<0).sum(),len(d)))
G={r:{c:pd.read_csv(f'{p}/{c}/per_frame.csv') for c in('front_camera','left_camera','right_camera')} for r,p in P.items()}
print(list(G['r5']['front_camera'].columns))
pd.to_pickle((P,),'NUL') if 0 else None
