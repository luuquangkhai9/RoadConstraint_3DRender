# So cặp PSNR theo ảnh (Bảng 20 docs/03_rang_buoc_do_sau_hinh_hoc_mat_duong_splatad.md): block bootstrap khối 5 frame, lấy khối riêng từng camera. Chạy ở thư mục dự án.
import pandas as pd,numpy as np
cams=['front_camera','left_camera','right_camera'];B='server_results/'
root=lambda m:B+('paper_084_r5' if m=='r5' else 'paper_084')+f'/diag/{m}'
def load(m):
    d=pd.concat([pd.read_csv(f'{root(m)}/{c}/per_frame.csv').assign(cam=c) for c in cams]);d=d[d.split=='eval'];d['k']=d.k.astype(int);return d.set_index(['cam','k'])[['psnr_full','psnr_road']]
def boot(d,n_=4000):
    rng=np.random.default_rng(0);r=[]
    for _ in range(n_):
        v=[]
        for c in cams:
            x=d.loc[c].values;n=len(x);st=rng.integers(0,n-4,size=n//5);v.append(np.concatenate([x[i:i+5] for i in st]))
        r.append(np.concatenate(v).mean())
    return np.percentile(r,[2.5,97.5])
for a,b in(('r1','base'),('r1','e2nf'),('r5','base'),('r5','r1'),('r5','e3')):
    d=load(a)-load(b)
    print(a,'-',b,len(d),' | '.join(f"{c} {d[c].mean():+.3f} ({boot(d[c])[0]:+.3f}, {boot(d[c])[1]:+.3f}) {100*(d[c]>0).mean():.0f}%" for c in d))
