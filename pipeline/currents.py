"""Hourly current from Copernicus Marine: ocean flow, tide, and the total. Needs COPERNICUSMARINE_SERVICE_USERNAME and _PASSWORD.
Usage: currents.py [output.npz]. Prints no account details."""
import os, sys, logging, datetime as dt
import numpy as np
logging.getLogger('copernicusmarine').setLevel(logging.ERROR)
DATASET = 'cmems_mod_glo_phy_anfc_merged-uv_PT1H-i'

def main(out):
    import copernicusmarine as cm
    U, P = (os.environ.get('COPERNICUSMARINE_SERVICE_' + k) for k in ('USERNAME', 'PASSWORD'))
    if not (U and P): sys.exit('Copernicus sign-in is not set in this session.')
    if not cm.login(username=U, password=P, check_credentials_valid=True): sys.exit('Copernicus did not accept the sign-in.')
    now = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    d = cm.open_dataset(dataset_id=DATASET, username=U, password=P, variables=['uo', 'vo', 'utide', 'vtide', 'utotal', 'vtotal'],
        minimum_longitude=170.9, maximum_longitude=179.99, minimum_latitude=-42.3, maximum_latitude=-33.1,
        start_datetime=now - dt.timedelta(hours=12), end_datetime=now + dt.timedelta(hours=96)).load()
    d = d.squeeze(drop=True); r = {k: d[k].values.astype('f4') for k in ('uo', 'vo', 'utide', 'vtide', 'utotal', 'vtotal')}
    r.update(time=d.time.values.astype('datetime64[s]').astype('i8'), lat=d.latitude.values, lon=d.longitude.values)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); np.savez_compressed(out + '.tmp.npz', **r); os.replace(out + '.tmp.npz', out)
    f = lambda a, b: np.nanpercentile(np.hypot(r[a], r[b]), [50, 95, 100]).round(2)
    print('hours', len(r['time']), 'grid', r['uo'].shape[1:], d.time.values[0], d.time.values[-1], '| m/s 50/95/max ocean', f('uo', 'vo'), 'tide', f('utide', 'vtide'), 'total', f('utotal', 'vtotal'))

if __name__ == '__main__': main(sys.argv[1] if len(sys.argv) > 1 else 'currents/latest.npz')
