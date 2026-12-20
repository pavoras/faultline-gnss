"""Metadata only. No series, earthquake files, or full-record quality fields."""
from pathlib import Path
from datetime import date, timedelta
from collections import Counter, defaultdict
from hashlib import sha256
import csv, json, math, re, time
import numpy as np
from scipy.spatial import cKDTree

OUT = Path('D:/Faultline/derived/coloc')
ROOT = Path('D:/Faultline')
LOCK = date(2019, 1, 1)
RADII = (50, 300, 1000, 5000)
R = 6371000.
START = time.perf_counter()
def fits(start, last):
    try:
        end = start.replace(year=start.year+3)
    except ValueError:
        end = date(start.year+3,3,1)
    return last + timedelta(days=1) >= end

def region(lat, lon):
    if lat < -60: return 'Antarctic'
    if -170 <= lon < -30:
        return 'W north' if lat >= 15 else 'W south'
    if -30 <= lon < 60:
        return 'Central north' if lat >= 35 else 'Central south'
    return 'E north' if lat >= 0 else 'E south'

def digest(rows):
    return sha256(json.dumps(sorted(rows),default=str,separators=(',',':')).encode()).hexdigest()

stations = {}
with (ROOT / 'derived/station_quality.csv').open(newline='') as f:
    reader = csv.reader(f)
    header = next(reader)
    indices = [header.index(k) for k in ('station','lat','lon','pre_first','pre_last')]
    for row in reader:
        sta, lat, lon, first, last = (row[i] for i in indices)
        if not first and not last: continue
        start, stop = map(date.fromisoformat, (first, last))
        assert start <= stop < LOCK and sta not in stations
        stations[sta] = (float(lat),float(lon),start,stop)

# Only dated pre-lock code-1 metadata are admitted to the parser.
gate = re.compile(rb'^\s*(\S{4})\s+((?:[89]\d|0\d|1[0-8])([A-Z]{3})\d\d)\s+1\s+(.+?)\s*$')
months = 'JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC'.split()
events = defaultdict(list)
ant = {'antenna_type_changed','antenna_and_radome_type_changed','antenna_changed'}
rec = {'receiver_make_changed','receiver_model_changed','receiver_make_and_model_changed'}
logs = []
with (ROOT / 'raw/ngl/meta/steps.txt').open('rb') as f:
    for raw in f:
        m = gate.fullmatch(raw)
        if not m: continue
        sta, stamp, month, what = (s.decode('ascii') for s in m.groups())
        y = int(stamp[:2])
        day = date((1900 if y >= 80 else 2000)+y,months.index(month)+1,int(stamp[-2:]))
        assert day < LOCK
        logs.append((sta,day,what))
        if what.lower() in ant | rec:
            events[sta].append((day,'A' if what.lower() in ant else 'R'))
assert all(len(what.split())==1 for _,_,what in logs)
names = sorted(s for s,(_,_,a,b) in stations.items() if fits(a,b))
# Separate check only: configuration on 2013-04-04, not a station history.
# https://doi.org/10.3390/s130709435 sec. 4.1, fig. 1b, labels of figs. 5-8.
# Record shared physical feed. Different feed IDs do not settle antenna *type*.
epoch = date(2013,4,4)
curtin = {'CUT0': ('CUT00','NETR9'), 'CUT1': ('CUT00','POLARx4'),
          'CUT2': ('CUT00','NETR9'), 'CUT3': ('CUT00','TRE_G3T DELTA'),
          'CUTA': ('CUTA0','NETR9'), 'CUAA': ('CUTA0','TRE_G3T DELTA')}
assert epoch < LOCK
lat, lon = np.radians([stations[s][:2] for s in names]).T
xyz = np.column_stack((np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)))
assert np.all(np.isfinite(xyz))
tree = cKDTree(xyz)
pairs = []
for i,j in sorted(tree.query_pairs(2*math.sin(5000/(2*R))+1e-12)):
    a,b = names[i], names[j]
    start = max(stations[a][2],stations[b][2])
    stop = min(stations[a][3],stations[b][3])
    if not fits(start,stop): continue
    dist = 2*R*math.asin(np.linalg.norm(xyz[i]-xyz[j])/2)
    if dist > 5000: continue
    x,y,z = xyz[i]+xyz[j]
    reg = region(math.degrees(math.atan2(z, math.hypot(x,y))),math.degrees(math.atan2(y,x)))
    changes = [set((day,k) for day,k in events[s] if start<=day<=stop) for s in (a,b)]
    kinds = ''.join(sorted({k for side in changes for _,k in side})) or '-'
    am = rm = 'unknown'
    if a in curtin and b in curtin and start <= epoch <= stop:
        assert reg=='E south' and dist<10
        if curtin[a][0]==curtin[b][0]: am='same'
        rm = 'same' if curtin[a][1]==curtin[b][1] else 'different'
    pairs.append(dict(a=a,b=b,m=float(dist),start=start,stop=stop,span_days=(stop-start).days+1,
                      region=reg,antenna_match='unknown',receiver_match='unknown',changes=kinds,
                      antenna_20130404=am,receiver_20130404=rm,
                      **{k+'_'+s:sum(t==k for _,t in side) for k in 'AR' for s,side in zip('ab',changes)}))

def components(edges):
    adj = defaultdict(set)
    for p in edges:
        adj[p['a']].add(p['b'])
        adj[p['b']].add(p['a'])
    label = {}
    for s in sorted(adj):
        if s in label: continue
        stack = [s]
        while stack:
            x = stack.pop()
            if x in label: continue
            label[x] = s
            stack.extend(adj[x])
    return label

result = dict(stations_with_span=len(stations),eligible_stations=len(names),
              station_projection_sha256=digest(stations.items()),equipment_projection_sha256=digest(logs),
              code1=len(logs),extra_fields=sum(len(w.split())>1 for _,_,w in logs),radii={})
prev = 0
for r in RADII:
    edges = [p for p in pairs if p['m']<=r]
    comp = components(edges)
    for p in edges:
        assert comp[p['a']]==comp[p['b']]
        p['site_'+str(r)] = comp[p['a']]
    sizes = Counter(comp.values())
    stats = dict(pairs=len(edges),sites=len(sizes),stations=len(comp),site_sizes=dict(Counter(sizes.values())),
                 region=dict(Counter(p['region'] for p in edges)),change=dict(Counter(p['changes'] for p in edges)),
                 unknown_both=sum(p['antenna_match']==p['receiver_match']=='unknown' for p in edges),
                 snapshot=dict(Counter((p['antenna_20130404']+'/'+p['receiver_20130404']) for p in edges)),
                 snapshot_known=sum(p['receiver_20130404']!='unknown' for p in edges),
                 snapshot_shared=sum(p['antenna_20130404']=='same' for p in edges),
                 elapsed_1096=sum(p['span_days']-1>=1096 for p in edges),
                 span_days=sum(p['span_days'] for p in edges),under_1m=sum(p['m']<1 for p in edges),
                 at_least_1096=sum(p['span_days']>=1096 for p in edges),anniversary=sum(fits(p['start'],p['stop']-timedelta(days=1)) for p in edges),
                 pair_band=len(edges)-prev)
    prev = len(edges)
    assert sum(stats['region'].values())==sum(stats['change'].values())==stats['pairs']
    result['radii'][r]=stats
with (OUT/'pairs.csv').open('w',newline='') as f:
    w=csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for p in pairs for k in p)))
    w.writeheader()
    w.writerows(pairs)
(OUT/'inventory.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2),time.perf_counter()-START)
