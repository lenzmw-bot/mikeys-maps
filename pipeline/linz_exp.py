import json,os,sys,time,urllib.request as u
B='https://data.linz.govt.nz/services/api/v1/'
X={'type':'Polygon','coordinates':[[[171.0,-42.2],[179.99,-42.2],[179.99,-33.2],[171.0,-33.2],[171.0,-42.2]]]}
R='image/tiff;subtype=geotiff';V='application/x-ogc-gpkg'
J={'vec1':([50448,50849,50418,50506,51681],'vector',V,'EPSG:4326',X),'vec2':([50554,50513,50518,50490,50598,50846],'vector',V,'EPSG:4326',None),'lane1':([116628],'grid',R,'EPSG:32760',None),
'big':([51239,51240,51241,51242,51243,51245,51244,51246,51247,51248,51249,51250,51251,51252,51253,51254],'raster',R,'EPSG:4326',None),
'mid':([51273,51274,51275,51276,51277,51278,51279,51280,51281,51271,51272,51282],'raster',R,'EPSG:4326',None),
'fine1':([51294,51304,51306,51309,51310,51311,51394,51541,51542,52087,51543,51396,51314,52818,52088,52335,51315,51323,51402,51547,51324],'raster',R,'EPSG:4326',None),
'fine2':([51459,51477,51404,51449,51548,51405,51406,51302,51301,51296,51298,51299,51295,51316,51319,51321,51313,51312,51303,51305,51370,51526,51366],'raster',R,'EPSG:4326',None)}
for n,i in dict(eastcape=116630,bop12=116596,bop24=122679,coro2=116610,coro5=116724,motiti=116621,hb19=116615,hb22=116014,tai=119145,tara=116683,gmi=119565,lane2=116629,lane3=116672,lane4=116673,lane6=116674,lane6b=116675,wex=116685,wfal=116686,aex=116447,adis=116593,tamaki=116687,kawau=116619).items(): J[n]=([i],'grid',R,'EPSG:32760',X if n=='lane4' else None)
for n in('lane3','lane6','lane6b','tara'): J[n]=(J[n][0],'grid',R,'EPSG:32759',None)
def call(p,b=None):
    r=u.Request(p if p.startswith('http') else B+p,json.dumps(b).encode() if b else None,{'Content-Type':'application/json'})
    try:return json.load(u.urlopen(r,timeout=120))
    except Exception as e:return {'error':getattr(e,'code',repr(e)),'body':e.read()[:600].decode() if hasattr(e,'read') else ''}
F='work/exports.json';S=json.load(open(F)) if os.path.exists(F) else {}
if sys.argv[1]=='start':
    for k,(ids,fam,f,crs,x) in J.items():
        if S.get(k):continue
        b=dict(name='ni-'+k,crs=crs,formats={fam:f},items=[dict(item=B+f'layers/{i}/') for i in ids])
        if x:b['extent']=x
        for t in range(3):
            r=call('exports/',b)
            if r.get('error')==429:time.sleep(20);continue
            break
        S[k]=r.get('id');print(k,r.get('id'),r.get('state'),str(r)[:60] if 'error' in r else r.get('size_estimate'));json.dump(S,open(F,'w'))
else:
    for k,i in S.items():
        if not i or os.path.exists(f'work/lz/{k}.zip'):continue
        r=call(f'exports/{i}/');print(k,r.get('state'),r.get('progress'),r.get('size_estimate'),r.get('size'),str(r.get('error') or '')[:200])
