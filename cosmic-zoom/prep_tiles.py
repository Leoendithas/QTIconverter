import json,urllib.request as u
from concurrent.futures import ThreadPoolExecutor as T
B="https://nz-imagery.s3.ap-southeast-2.amazonaws.com/"
import re
s=u.urlopen(B+"?list-type=2&prefix=otago/queenstown_2021_0.1m/&max-keys=1000").read().decode()
k=[x for x in re.findall('<Key>([^<]*tiff)',s)]
import rasterio
from rasterio.env import Env
def b(x):
    with rasterio.open(B+x) as d: return x.split('/')[-1],tuple(d.bounds),d.res,d.shape,d.overviews(1)
r=list(T(32).map(b,k))
json.dump(r,open(__import__('os').environ['CZ_WORK']+'/q21.json','w'))
print(r[0],min(x[1][0] for x in r),min(x[1][1] for x in r),max(x[1][2] for x in r),max(x[1][3] for x in r))
from pyproj import Transformer
print(Transformer.from_crs(4326,2193,always_xy=True).transform(168.6590,-45.0355))
