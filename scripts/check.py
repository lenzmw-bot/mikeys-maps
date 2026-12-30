"""Stop the refresh before it goes on the site if the new files are broken or too old. The site then keeps its last good version."""
import datetime as dt, glob, json, os, sys
m = json.load(open('web/data/meta.json')); sizes = {}
for f in glob.glob('web/data/*.json'): json.load(open(f)); sizes[os.path.basename(f)] = os.path.getsize(f)
age = (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(m['newest']['sst'].replace('Z', '+00:00'))).total_seconds() / 3600
missing = [n for n in ['breaks', 'hold', 'meta', 'now', 'sea', 'spots', 'tide'] + ['now_' + k for k in m['parts']] + ['tide_0_0'] if sizes.get(n + '.json', 0) < 300]
print(f"newest temperature {age:.1f} h old; seen in 24 h {m['newest']['sst24']:.0%}, in 48 h {m['newest']['sst48']:.0%}; {len(m['days'])} days; {sum(sizes.values()) >> 10} kB")
if missing or len(m['days']) < 6 or age > 60: sys.exit(f'Not good enough to put on the site. Missing or empty: {missing}')
