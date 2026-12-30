"""LINZ GeoPackage exports to the small GeoJSON lists chart.py reads."""
import sqlite3,glob,json,shapely,struct,subprocess,os
from shapely.geometry import box,mapping
os.makedirs('v',exist_ok=True)
for z in('vec1','vec2'): subprocess.run(['unzip','-qoj',f'lz/{z}.zip','-d','v'],stdin=subprocess.DEVNULL)
K={'depth-contour-polyline-hydro-190k-1350k':'con350','depth-contour-polyline-hydro-122k-190k':'con90','depth-contour-polyline-hydro-1350k-11500k':'con1500','sounding-points-hydro-1350k-11500k':'snd1500','sounding-points-hydro-190k-1350k':'snd350','underwaterawash-rock-points-hydro-190k-1350k':'rock350','wreck-points-hydro-190k-1350k':'wreck350','restricted-area-polygon-hydro-190k-1350k':'res350','restricted-area-polygon-hydro-122k-190k':'res90','12-mile-territorial-sea-outer-limit':'limit12','nz-place-names-nzgb':'names'}
B=box(170.7,-42.5,180,-32.9)
for f in sorted(glob.glob('v/*.gpkg')):
    c=sqlite3.connect(f);t,g=c.execute('select table_name,column_name from gpkg_geometry_columns').fetchone();cols=[r[1] for r in c.execute(f'pragma table_info("{t}")')];o=[]
    for r in c.execute(f'select * from "{t}"'):
        d=dict(zip(cols,r));b=d.pop(g)
        if not b:continue
        e=(b[3]>>1)&7;h=8+[0,32,48,48,64][e];G=shapely.from_wkb(b[h:])
        if not G.intersects(B):continue
        if G.geom_type!='Point' and not B.contains(G) and 'olygon' not in G.geom_type:G=G.intersection(B)
        o.append({'geometry':mapping(G),'properties':{k:v for k,v in d.items() if v is not None}})
    n=os.path.basename(f)[:-5];k=K.get(n,n);json.dump(o,open(f'linz/{k}.json','w'),separators=(',',':'),default=str);print(n,'->',k,len(o),list(o[0]['properties'])[:6] if o else '')
