# GSHHG full resolution shoreline -> Northland polygons + bathymetry grid
import numpy as np, sys, json, io, urllib.request, concurrent.futures as cf
import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
from PIL import Image, ImageDraw
d=os.environ.get('GSHHG','/tmp/w/gs/mpl_toolkits/basemap_data/')          # unpacked from the basemap-data-hires package
raw=np.memmap(d+'gshhs_f.dat',dtype='<f4',mode='r'); polys=[]
print(open(d+'gshhsmeta_f.dat').readline())
for l in open(d+'gshhsmeta_f.dat'):
    p=l.split();typ=int(p[0]);n=int(p[2]);south,north=float(p[3]),float(p[4]);off=int(p[5]);
    if typ!=1 or north<S-.5 or south>N+.5: continue
    b=np.array(raw[off//4:off//4+2*n]).reshape(-1,2)
    if b[:,0].max()<W-.5 or b[:,0].min()>E+.5: continue
    polys.append(b.astype(float))
print(len(polys),[len(p) for p in polys][:8])
m=Image.new('L',(NX*4,NY*4));dr=ImageDraw.Draw(m)
for p in polys: dr.polygon([((x-W)/D*4,(N-y)/D*4) for x,y in p],fill=1)
frac=np.asarray(m).reshape(NY,4,NX,4).mean((1,3))
# clip polygons to box (Sutherland-Hodgman) and thin to ~120 m
def clip(p,ax,v,keep):
    o=[];q=np.r_[p[-1:],p]
    for a,b in zip(q[:-1],q[1:]):
        ia,ib=keep(a[ax],v),keep(b[ax],v)
        if ia!=ib: t=(v-a[ax])/(b[ax]-a[ax]);o.append(a+t*(b-a))
        if ib:o.append(b)
    return np.array(o)
out=[]
for p in polys:
    for ax,v,k in((0,W-.3,lambda a,b:a>=b),(0,E+.3,lambda a,b:a<=b),(1,S-.3,lambda a,b:a>=b),(1,N+.3,lambda a,b:a<=b)):
        if len(p):p=clip(p,ax,v,k)
    if len(p)<3:continue
    q=[p[0]]
    for r in p[1:]:
        if np.hypot((r[0]-q[-1][0])*.79,r[1]-q[-1][1])>.0011:q.append(r)
    if len(q)>=3: out.append([[round(float(x),4),round(float(y),4)] for x,y in q])
print('land',(frac>.5).mean(),'polys',len(out),'pts',sum(map(len,out)))
z=9;n=2**z
def tile(t):
    x,y=t;im=Image.open(io.BytesIO(get(f'https://elevation-tiles-prod.s3.amazonaws.com/terrarium/{z}/{x}/{y}.png'))).convert('RGB');a=np.asarray(im).astype(float);return t,a[...,0]*256+a[...,1]+a[...,2]/256-32768
fx=(LON+180)/360*n;fy=(1-np.arcsinh(np.tan(np.radians(LAT)))/np.pi)/2*n
xs=range(int(fx[0]-.01),min(int(fx[-1]+.01),n-1)+1);ys=range(int(fy[0]-.01),int(fy[-1]+.01)+1);big=np.zeros((len(ys)*256,len(xs)*256))
with cf.ThreadPoolExecutor(12) as x:
    for (a,b),v in x.map(tile,[(a,b) for a in xs for b in ys]): big[(b-ys[0])*256:(b-ys[0]+1)*256,(a-xs[0])*256:(a-xs[0]+1)*256]=v
from scipy.ndimage import map_coordinates
gy,gx=np.meshgrid((fy-ys[0])*256-.5,(fx-xs[0])*256-.5,indexing='ij');el=map_coordinates(big,[gy,gx],order=1,mode='nearest')
depth=np.where(frac>.5,np.nan,np.maximum(-el,1));print('depth pct',np.nanpercentile(depth,[1,25,50,75,99]),'sea with land height',(((-el)<1)&(frac<=.5)).mean())
np.savez_compressed(os.path.dirname(os.path.abspath(__file__))+'/static.npz',land=frac>.5,depth=depth.astype('f4'));json.dump(out,open(os.path.dirname(os.path.abspath(__file__))+'/coast.json','w'),separators=(',',':'))
