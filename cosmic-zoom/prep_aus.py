# lat/lon Sentinel-2 mosaic for Australasia, 0.02 deg
from get_earth import *
W0,E0,S0,N0=110,180,-50,0; R=.02
out=np.zeros((3,2500,3500),np.float32)
def one(t):
    la,lo=t; u=S2.format(a=f"{'S' if la<0 else 'N'}{abs(la):02d}",o=f"E{lo:03d}")
    try:
        with rasterio.open(u) as d: a=d.read([1,2,3],out_shape=(3,50,50),resampling=Resampling.average).astype(np.float32)
        return la,lo,a
    except rasterio.errors.RasterioIOError: return
import subprocess
with ThreadPoolExecutor(48) as ex:
    for r in ex.map(one,[(la,lo) for la in range(-48,0) for lo in range(110,180)]):
        if r: la,lo,a=r; y=int(round((-la-1)*50)); x=(lo-110)*50; out[:,y:y+50,x:x+50]=a
np.save(DATA+'/aus.npy',out); print((out.sum(0)>0).mean())
