"""Summarize verified samples from measure-cargo-jobs.py without mixing cohorts."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

MIB = 1024**2


def summarize(folder):
    config = json.loads((folder/'config.json').read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in (folder/'results.jsonl').read_text(encoding='utf-8').splitlines()]
    grouped = defaultdict(list)
    invalid = []
    seen = set()
    for row in rows:
        name = row['case']
        if name in seen:
            raise ValueError(f'duplicate sample: {name}')
        seen.add(name)
        valid = not row['exit'] and not row['abort_reason'] and row['cargo_units'] is not None
        if row['stage'] == 'noop':
            valid = valid and row['cargo_units'] == 0
        elif row['stage'] in ('clean','edit'):
            valid = valid and row['cargo_units'] > 0
        if not valid:
            invalid.append(dict(case=name, exit=row['exit'], abort=row['abort_reason'], units=row['cargo_units']))
            continue
        grouped[row['scope'],row['jobs'],row['stage']].append(row)
    table=[]
    for (scope,jobs,stage), batch in grouped.items():
        def ms(name):
            return [r[name]/1e9 for r in batch if r[name] is not None]
        wall=ms('wall_ns')
        link=ms('final_exe_clang_ns')
        table.append(dict(scope=scope,jobs=jobs,stage=stage,n=len(batch),
            samples_s=wall,median_s=median(wall),
            worst_peak_host_mib=max(r['peak_physical_used_bytes'] for r in batch)/MIB,
            lowest_commit_headroom_mib=min(r['min_commit_headroom_bytes'] for r in batch)/MIB,
            cpu_busy_pct=[r['cpu_busy_pct'] for r in batch],final_exe_clang_s=link))
    return dict(base=config['base'], path=str(folder.resolve()), expected=config['samples'], invalid=invalid, table=table)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',type=Path,nargs='+')
    for folder in p.parse_args().runs:
        print(json.dumps(summarize(folder),indent=2))
