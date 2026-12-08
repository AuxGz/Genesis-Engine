"""Run after building the debug CLI; separate processes share one CUDA session."""
import json, os, pathlib, socket, subprocess, tempfile, time
exe = pathlib.Path("target/debug/genesis.exe").resolve()
with tempfile.TemporaryDirectory() as home:
    env = dict(os.environ, LOCALAPPDATA=home)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0)); addr = f"127.0.0.1:{sock.getsockname()[1]}"
    daemon = subprocess.Popen([exe, "serve", "--listen", addr], env=env, stdout=subprocess.DEVNULL)
    def call(*args, ok=True):
        r = subprocess.run([exe, *args, "--connect", addr, "--json"], env=env, capture_output=True, timeout=10)
        obj=json.loads(r.stdout); assert obj['ok']==ok and (r.returncode==0)==ok; return obj
    def invalid(*args):
        r=subprocess.run([exe, *args], env=env, capture_output=True, timeout=10)
        assert r.returncode != 0
        return r
    for args in [
        ('session','list','--json','--json'),
        ('session','list','--bogus','--json'),
        ('session','list','--id','--json'),
        ('session','list','--revision','x','--json'),
        ('session','step','--ticks','1','--json'),
        ('session','list','--run-root','somewhere','--json'),
    ]:
        r=invalid(*args)
        lines=r.stdout.splitlines()
        assert len(lines)==1, (args, r.stdout, r.stderr)
        assert json.loads(lines[0])['ok'] is False
    try:
        until=time.monotonic()+15
        while True:
            try: call('session','list'); break
            except AssertionError:
                if daemon.poll() is not None or time.monotonic()>until: raise
                time.sleep(.1)
        session=call('session','create','--config','experiments/phase1-aquatic.json')['session_id']; s=['--id',session]
        assert call('session','step',*s,'--revision','1','--ticks','10')['tick']=='10'
        assert call('session','step',*s,'--revision','1','--ticks','1',ok=False)['error']['code']=='CONFLICT'
        assert call('session','pause',*s,'--revision','2')['tick']=='10'
        assert call('validate',*s)['data']['gpu_tick']=='10'
        assert call('session','status',*s)['revision']==3
        metrics=call('session','metrics',*s)['data']
        assert metrics['clock_payload_bytes'] == 8
        assert metrics['device_scratch']['allocated_bytes'] == 64
        assert metrics['tracer_allocated_bytes']==2*32**3*4+40, metrics['tracer_allocated_bytes']
        provenance=metrics['measurement_scope']
        assert provenance['tracer_allocated_bytes']['includes_physical_residency'] is False
        assert provenance['engine_active_allocated_bytes']['value'] is None
        assert provenance['physical_residency_bytes']['value'] is None
        assert call('session','close',*s,'--revision','3')['data']['state']=='CLOSED'
        assert call('session','list')['data']['sessions']==[]
        print(f"PASS: shared CUDA session; tick=10, conflict, pause, GPU validation, tracer_bytes={metrics['tracer_allocated_bytes']}, close")
    finally:
        daemon.terminate(); daemon.wait(timeout=10)
