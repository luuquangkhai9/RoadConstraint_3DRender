# Bảng 25 docs/03_rang_buoc_do_sau_hinh_hoc_mat_duong_splatad.md. Chạy trong server_results/paper_084 (đọc logs/e3/road_prior.npz). Góc camera xấp xỉ, bỏ qua vật che.
# vùng đường mỗi camera nhìn khi dịch trái s m, và camera TRAIN nào từng thấy các điểm đó (xấp xỉ: yaw camera cố định, không che khuất)
import numpy as np,sys
sys.stdout.reconfigure(encoding='utf-8')
z=np.load('logs/e3/road_prior.npz',allow_pickle=True)
Hm=z['Hm'];x0,y0,cell=float(z['x0']),float(z['y0']),float(z['cell']);road=z['road'].astype(np.float32);T=z['cam_traj'].reshape(6,40,3)
def look(G,x,y,fill=np.nan):
    i=np.floor((y-y0)/cell).astype(int);j=np.floor((x-x0)/cell).astype(int)
    ok=(i>=0)&(j>=0)&(i<G.shape[0])&(j<G.shape[1]);r=np.full(np.shape(x),fill,dtype=np.float32);r[ok]=G[i[ok],j[ok]];return r
names=['front','fleft','fright','back','left','right']
yaw=dict(front=0,fleft=55,fright=-55,back=180,left=90,right=-90);fx=dict(front=1970.,fleft=930.,fright=930.,back=933.,left=930.,right=930.)
def axes(k):
    f=T[0][min(k+2,39)]-T[0][max(k-2,0)];f[2]=0;f/=np.linalg.norm(f);return f,np.array([f[1],-f[0],0.])
def cam(n,k):
    f,r=axes(k);a=np.radians(yaw[n]);return T[names.index(n)][k],np.cos(a)*f-np.sin(a)*r   # +yaw = trái
def sees(n,k,P):
    C,L=cam(n,k);R=np.array([L[1],-L[0],0.]);d=P-C;zc=d@L;u=fx[n]*(d@R)/np.maximum(zc,1e-3);v=fx[n]*(-d[:,2])/np.maximum(zc,1e-3)
    return (zc>.5)&(abs(u)<955)&(abs(v)<530),np.degrees(np.arctan2(-d[:,2],np.linalg.norm(d[:,:2],axis=1))),np.linalg.norm(d,axis=1)
for n in('front','left','right'):
  for s in(0,1,2,3):
    out=[]
    for k in range(0,40,2):
        C0,L=cam(n,k);f,r=axes(k);C=C0-s*r;R=np.array([L[1],-L[0],0.]);D=np.array([0,0,-1.])
        rng=np.random.default_rng(k);uv=np.stack([rng.uniform(-955,955,500),rng.uniform(10,535,500)],1)
        d=uv[:,:1]/fx[n]*R+uv[:,1:]/fx[n]*D+L;h=np.full(500,C[2]-2.)
        for _ in range(15):
            t=(h-C[2])/d[:,2];P=C+t[:,None]*d;h2=look(Hm,P[:,0],P[:,1]);h=np.where(np.isfinite(h2),h2,h)
        P=C+t[:,None]*d;ok=np.isfinite(look(Hm,P[:,0],P[:,1]))&(look(road,P[:,0],P[:,1],0)>.5)&(t>1)&(t<30);P=P[ok];t=t[ok]
        if len(P)<5: continue
        el=np.degrees(np.arctan2(C[2]-P[:,2],np.linalg.norm((P-C)[:,:2],axis=1)));lat=(P-C0)@r
        same=np.zeros(len(P),bool);steep=np.zeros(len(P),int);tot=np.zeros(len(P),int);side=np.zeros(len(P),int);angmin=np.full(len(P),180.);vt=(P-C)/np.linalg.norm(P-C,axis=1)[:,None];emax=np.zeros(len(P))
        for m in names:
            for j in range(40):
                q,e,dist=sees(m,j,P);q=q&(dist<40);tot+=q
                if m==n: same|=q
                side+=q&(m in('left','right')) if m in('left','right') else 0
                steep+=q&(e>20);emax=np.where(q,np.maximum(emax,e),emax)
                vj=P-cam(m,j)[0];vj/=np.linalg.norm(vj,axis=1)[:,None];a=np.degrees(np.arccos(np.clip((vj*vt).sum(1),-1,1)));angmin=np.where(q,np.minimum(angmin,a),angmin)
        out.append(np.stack([np.full(len(P),k),t,el,lat,same,tot,steep,angmin,emax,side],1))
    o=np.concatenate(out)
    for nm,q in(('mọi frame',o[:,0]>=0),('k<=3',o[:,0]<=3)):
        v=o[q]
        if len(v): print(f"{n:5s} dịch {s} {nm:9s} n={len(v):5d} D tv {np.median(v[:,1]):4.1f} m, góc nhìn xuống tv {np.median(v[:,2]):4.1f}° | CHÍNH camera đó từng thấy {100*v[:,4].mean():5.1f}% | camera hông (trái/phải) từng thấy {100*(v[:,9]>0).mean():5.1f}% | số ảnh train thấy tv {np.median(v[:,5]):.0f} | lệch hướng nhìn so với ảnh train gần nhất: tv {np.median(v[:,7]):4.1f}° p90 {np.percentile(v[:,7],90):4.1f}° | có ảnh train nhìn dốc >20°: {100*(v[:,6]>0).mean():5.1f}%")
    if n=='right' and s==3:
        for a,b in((-99,0),(0,3.4),(3.4,7),(7,99)):
            q=(o[:,3]>=a)&(o[:,3]<b); v=o[q]
            if len(v)>10: print(f"    ngang {a}..{b} m: {100*q.mean():4.1f}% pixel; chính camera {100*v[:,4].mean():.0f}%, số ảnh tv {np.median(v[:,5]):.0f}, lệch hướng tv {np.median(v[:,7]):.0f}°, góc xuống tv {np.median(v[:,2]):.0f}°, train dốc nhất tv {np.median(v[:,8]):.0f}°")
