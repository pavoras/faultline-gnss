from pathlib import Path
import re, json, hashlib, datetime
gate = re.compile(rb'^\s*(\S{4})\s+((?:[89]\d|0\d|1[0-8])([A-Z]{3})\d\d)\s+2(?:\s+.*)?\s*$')
months = 'JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC'.split()
rows = []
with Path('D:/Faultline/raw/ngl/meta/steps.txt').open('rb') as f:
    for raw in f:
        m = gate.fullmatch(raw)
        if not m:
            continue
        sta, stamp, month = (s.decode('ascii') for s in m.groups())
        y = int(stamp[:2])
        day = datetime.date((1900 if y >= 80 else 2000)+y,months.index(month)+1,int(stamp[-2:]))
        assert day < datetime.date(2019,1,1)
        rows.append((sta,day.isoformat()))
dates = sorted(set(rows))
payload = json.dumps(dates,separators=(',',':')).encode('utf-8')
sha256 = hashlib.sha256(payload).hexdigest()
