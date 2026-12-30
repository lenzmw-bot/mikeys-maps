"""1-2 m survey models averaged to about 5 m, so the picture packs do not read billions of cells."""
import rasterio,glob,sys,os,numpy as np,concurrent.futures as cf
from rasterio.windows import Window
from rasterio.transform import Affine
def one(a):
    f,o=a
    with rasterio.open(f) as d:
        k=max(1,int(np.ceil(4.9/d.res[0]))) if d.res[0]<4 else 1
        if k==1:return f[-50:],'copy',d.nodata,d.dtypes,(os.path.exists(o) or os.symlink(f,o))
        h,w=d.height//k,d.width//k;B=1024;nd=d.nodata;n=0
        with rasterio.open(o,'w',driver='GTiff',height=h,width=w,count=1,dtype='float32',crs=d.crs,transform=d.transform*Affine.scale(k),nodata=-9999.,tiled=True,compress='deflate',zlevel=1,predictor=3,BIGTIFF='IF_SAFER') as t:
            for i in range(0,h,B):
                for j in range(0,w,B):
                    hh,ww=min(B,h-i),min(B,w-j);z=d.read(1,window=Window(j*k,i*k,ww*k,hh*k)).astype('f4');ok=np.isfinite(z)&(z!=nd)&(abs(z)<9000)
                    if not ok.any():continue
                    c=ok.reshape(hh,k,ww,k).sum((1,3));s=np.where(ok,z,0).reshape(hh,k,ww,k).sum((1,3));t.write(np.where(c>0,s/np.maximum(c,1),-9999).astype('f4'),1,window=Window(j,i,ww,hh));n+=(c>0).sum()
    return f[-50:],k,int(n),os.path.getsize(o)>>20
if __name__=='__main__':
    J=[]
    for k in sys.argv[1:]:
        os.makedirs(f'work/s/{k}',exist_ok=True)
        for n,f in enumerate(sorted(glob.glob(f'work/lz/x/{k}/**/*.tif',recursive=True))):J.append((f,f'work/s/{k}/{n}.tif'))
    with cf.ProcessPoolExecutor(4) as x:
        for r in x.map(one,J):print(*r,flush=True)
