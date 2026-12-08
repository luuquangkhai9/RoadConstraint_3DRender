"""Số liệu cho docs/06: bản đồ độ cao, phiếu ô đường, mặt nạ (chạy từ thư mục gốc dự án)."""
import numpy as np, re
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
z=np.load("server_results/paper_084/logs/r1/road_prior.npz",allow_pickle=True); print({k:z[k].shape for k in z.files})
H,r=z["Hm"].astype(float),z["road"];vr,vo,lc=z["votes_road"],z["votes_other"],z["lidar_cnt"];c=.5;x0,y0=float(z["x0"]),float(z["y0"]);t=z["cam_traj"]
fin=np.isfinite(H);print("map cells",fin.sum(),"area m2",fin.sum()*.25,"extent m",H.shape[1]*.5,H.shape[0]*.5, "road % of map",r.sum()/fin.sum()*100)
P=lambda a,q=(5,10,25,50,75,90,95):dict(zip(q,np.round(np.percentile(a,q),2)))
print("lidar cnt road",P(lc[r]),"0:",(lc[r]==0).sum(),"mean",lc[r].mean(),"sum",lc[r].sum())
tot=vr+vo;print("cells any vote",((tot>0)&fin).sum(),"vr>=3",((vr>=3)&fin).sum(),"votes road P",P(vr[r]),"ratio P",P((vr/np.maximum(tot,1))[r]),"sumvr",vr.sum(),"sumvo",vo.sum())
print("frac cells ratio>=.95:",((vr/np.maximum(tot,1))[r]>=.95).mean(), "ratio<.8",((vr/np.maximum(tot,1))[r]<.8).mean())
f3=fin&(vr>=3); ra=vr/np.maximum(tot,1)
print("rejected by 60%:",(f3&(ra<.6)).sum(),"thresholds", {th:int((f3&(ra>=th)).sum()) for th in(.5,.6,.7,.8,.9)}, {m:int((fin&(vr>=m)&(ra>=.6)).sum()) for m in(1,3,5,10,20)})
gx,gy=np.meshgrid(x0+(np.arange(H.shape[1])+.5)*c,y0+(np.arange(H.shape[0])+.5)*c)
d=cKDTree(t[:,:2]).query(np.c_[gx.ravel(),gy.ravel()])[0].reshape(H.shape)
for a,b in((0,5),(5,10),(10,20),(20,30),(30,40)):
    m=r&(d>=a)&(d<b);print("dist",a,b,"road cells",m.sum(),"lidar>=1 %.1f"%(100*(lc[m]>0).mean()),"median cnt",np.median(lc[m]))
md=np.median(H[r]);print("H road range cm",P((H[r]-md)*100,(1,5,50,95,99)))
# step between adjacent road cells
dx=abs(np.diff(H,axis=1))[(r[:,1:]&r[:,:-1])]*100;dy=abs(np.diff(H,axis=0))[(r[1:]&r[:-1])]*100
print("adj step cm ngang",P(dx,(50,90,99)),"doc",P(dy,(50,90,99)))
# local plane residual windows 2,4,8,16m
from numpy.linalg import lstsq
jj,ii=np.nonzero(r)
for w in (2,5,10,20,40):
    n=int(w/c);res=[]
    for a in range(0,H.shape[0],n):
        for b in range(0,H.shape[1],n):
            s=r[a:a+n,b:b+n]
            if s.sum()<8:continue
            k=np.nonzero(s);X=np.c_[k[0],k[1],np.ones(len(k[0]))];v=H[a:a+n,b:b+n][s];co=lstsq(X,v,rcond=None)[0];res.append(abs(v-X@co))
    res=np.concatenate(res)*100;print("patch plane",w,"m",P(res,(50,90,99)))
# camera height
ci=((t[:,0]-x0)/c).astype(int);cj=((t[:,1]-y0)/c).astype(int);hc=t[:,2]-H[cj,ci];print("cam h",P(hc),"traj length approx",t[:,1].max()-t[:,1].min())
# masks
m=np.load("server_results/paper_084/road_masks_084.npz");ks=m.files;print(len(ks),m[ks[0]].shape)
by={}
for k in ks: by.setdefault(k.split("__")[0],[]).append(m[k].mean())
for k,v in by.items(): print(k,"%.1f (min %.1f max %.1f)"%(100*np.mean(v),100*min(v),100*max(v)))
print("total road samples",sum(int(m[k].sum()) for k in ks))
