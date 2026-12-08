# Bảng 26 docs/03_rang_buoc_do_sau_hinh_hoc_mat_duong_splatad.md. Chạy trong server_results/paper_084 (cần ckpt_backup/<model>). Mật độ Gaussian theo dải ngang so với quỹ đạo.
import torch,numpy as np,sys
sys.stdout.reconfigure(encoding='utf-8')
z=np.load('logs/e3/road_prior.npz',allow_pickle=True)
Hm=z['Hm'];x0,y0,cell=float(z['x0']),float(z['y0']),float(z['cell']);road=z['road'].astype(np.float32);T=z['cam_traj'].reshape(6,40,3);F=T[0]
def look(G,x,y,fill=np.nan):
    i=np.floor((y-y0)/cell).astype(int);j=np.floor((x-x0)/cell).astype(int)
    ok=(i>=0)&(j>=0)&(i<G.shape[0])&(j<G.shape[1]);r=np.full(np.shape(x),fill,dtype=np.float32);r[ok]=G[i[ok],j[ok]];return r
A=np.interp
lidar=z['lidar_cnt']
yy,xx=np.nonzero(z['road']);cx=x0+(xx+.5)*cell;cy=y0+(yy+.5)*cell;cl=cx-np.interp(cy,F[:,1],F[:,0])
vr=z['votes_road'][yy,xx];lc=lidar[yy,xx]
strips=[('lan xe  -1..1',-1,1),('ben phai 0..3.4',0,3.4),('ben phai 3.4..7',3.4,7),('ben trai -7..-3.4',-7,-3.4)]
zones=[('giua canh',(-60,60)),('dau canh y<-64',(-75,-64))]
for zn,(a,b) in zones:
  for sn,l0,l1 in strips:
    q=(cy>a)&(cy<b)&(cl>=l0)&(cl<l1);print(f"{zn:15s} {sn:18s} o duong {q.sum()} phieu camera/o (trung vi) {np.median(vr[q]) if q.any() else 0:.0f}  diem lidar/o {np.median(lc[q]) if q.any() else 0:.0f}")
for m in('e2nf','e3','r1','r2b'):
    c=torch.load(f'ckpt_backup/{m}/step-000030000.ckpt',map_location='cpu',weights_only=False,mmap=True)['pipeline'];p=lambda k:c['_model.gauss_params.'+k].numpy()
    st=p('id')[:,0]>41.5;mu=p('means')[st];o=1/(1+np.exp(-p('opacities')[st,0]));s=np.sort(np.exp(p('scales')[st]),1);a=o>.02;mu,o,s=mu[a],o[a],s[a]
    dz=mu[:,2]-look(Hm,mu[:,0],mu[:,1]);lat=mu[:,0]-np.interp(mu[:,1],F[:,1],F[:,0])
    for zn,(y1,y2) in zones:
      for sn,l0,l1 in strips:
        q=(mu[:,1]>y1)&(mu[:,1]<y2)&(lat>=l0)&(lat<l1);ar=(y2-y1)*(l1-l0);L=q&(abs(dz)<=.3);U=q&(dz<-.3)&(dz>-6);B=q&(dz<.3)&(dz>-6)&(s[:,2]>.5)
        d=dz[L]*100;w=o[L]*s[L,1]*s[L,2]
        big=(w[s[L,2]>.2]).sum()/w.sum()
        print(f"{m:5s} {zn:15s} {sn:18s} {L.sum()/ar:6.0f} G/m2 s2/s3 tv {np.median(s[L,1])*1000:.0f}/{np.median(s[L,2])*1000:.0f} mm p90 s3 {np.percentile(s[L,2],90)*1000:.0f} mm | dien tich do G dai>20cm {100*big:4.1f}% | dz p5/50/95 {np.percentile(d,[5,50,95]).round(1)} cm | Gaussian to >50cm/100m2 {B.sum()/ar*100:.1f}, duoi dat >30cm {U.sum()/ar*100:.0f}/100m2")
