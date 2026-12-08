"""Summarize raw compile audit output without re-running Cargo."""
import argparse
import json
from pathlib import Path
import re
import statistics


def analyze(path):
    rows = [json.loads(line) for line in (path/'timings.jsonl').read_text().splitlines()]
    for row in rows:
        tag = row['case']
        link = path / f'{tag}.link.tsv'
        events = [line.split('\t') for line in link.read_text().splitlines()] if link.exists() else []
        durations = [int(event[0])/1e9 for event in events if event[1]=='true']
        end = events[-1] if events else None
        html = path / f'{tag}.html'
        units = []
        if html.exists():
            s = html.read_text(encoding='utf-8')
            m = re.search(r'const UNIT_DATA\s*=\s*', s)
            if m:
                units, _ = json.JSONDecoder().raw_decode(s[m.end():])
        root_packages = {'genesis-core','genesis-engine','genesis-cli','genesis-desktop'}
        summary = dict(case=tag,wall_s=round(row['wall_ns']/1e9,3),exit=row['exit'],
                       rustc_units=len(units),link_calls=len(events),
                       link_sum_s=round(sum(durations),3),last_link_s=round(int(end[0])/1e9,3) if end else None,
                       last_link_crate=end[3] if end and len(end)>3 else None,
                       engine_script_runs=sum(u['name']=='genesis-engine' and u['mode']=='run-custom-build' for u in units),
                       project_units=[(u['name'],u['target'],u['duration'],u.get('sections')) for u in units if u['name'] in root_packages],
                       slowest_units=[(u['name'],u['target'],u['duration'],u.get('sections')) for u in sorted(units,key=lambda u:u['duration'],reverse=True)[:5]])
        print(json.dumps(summary))
    for variant in ('a-broad','b-narrow','tauri-dir-absent','tauri-dir-present','dev-full-debug','dev-line-tables'):
        suffix = '-noop-' if variant.startswith('tauri-dir-') else '-touch-'
        samples = [row['wall_ns']/1e9 for row in rows if row['case'].startswith(variant+suffix) and row['exit']==0]
        if samples:
            print(json.dumps(dict(variant=variant,samples_s=samples,median_s=statistics.median(samples))))
    nvrtc = path/'nvrtc.jsonl'
    if nvrtc.exists():
        cuda = [json.loads(line) for line in nvrtc.read_text().splitlines()]
        for src in sorted({row['source'] for row in cuda}):
            rows = [row for row in cuda if row['source']==src]
            warm = [row['compile_ns']/1e6 for row in rows if not row['warmup']]
            if warm:
                print(json.dumps(dict(source=src,first_ms=rows[0]['compile_ns']/1e6,samples_ms=warm,median_ms=statistics.median(warm))))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('runs',type=Path,nargs='+')
    for folder in p.parse_args().runs:
        analyze(folder)
