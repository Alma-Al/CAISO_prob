"""Cached public OASIS ACTUAL demand downloads; never substitutes synthetic data."""
from pathlib import Path
import io, json, time, zipfile, hashlib
from datetime import datetime, timezone
import pandas as pd
import requests

URL = "https://oasis.caiso.com/oasisapi/SingleZip"

def download_caiso_demand(config, root):
    start, end = pd.Timestamp(config['start'], tz=config['timezone']).tz_convert('UTC'), pd.Timestamp(config['end'], tz=config['timezone']).tz_convert('UTC')
    raw = root / 'data/raw'; raw.mkdir(parents=True, exist_ok=True)
    frames, manifest = [], []
    while start < end:
        stop = min(start + pd.Timedelta(days=28), end)
        params = dict(queryname='SLD_FCST', market_run_id='ACTUAL', resultformat=6, version=1,
                      startdatetime=start.strftime('%Y%m%dT%H:%M-0000'), enddatetime=stop.strftime('%Y%m%dT%H:%M-0000'))
        path = raw / (start.strftime('%Y%m%dT%H') + '_' + stop.strftime('%Y%m%dT%H') + '.zip')
        meta = path.with_suffix('.json')
        if not path.exists():
            for attempt in range(3):
                try:
                    response = requests.get(URL, params=params, timeout=120)
                    response.raise_for_status()
                    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                        if not any(n.endswith('.csv') for n in archive.namelist()):
                            raise ValueError('OASIS returned an error/no CSV: ' + str(archive.namelist()))
                    path.write_bytes(response.content)
                    meta.write_text(json.dumps(dict(url=response.url, retrieved_utc=datetime.now(timezone.utc).isoformat()), indent=2))
                    break
                except (requests.RequestException, ValueError, zipfile.BadZipFile):
                    if attempt == 2: raise
                    time.sleep(5 * (attempt + 1))
            time.sleep(1)
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if name.endswith('.csv'): frames.append(pd.read_csv(archive.open(name)))
        manifest.append(dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **json.loads(meta.read_text())))
        print('Loaded', path.name, flush=True)
        start = stop
    (raw / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return pd.concat(frames, ignore_index=True)
