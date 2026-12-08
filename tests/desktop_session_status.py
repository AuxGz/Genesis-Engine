"""Windows UI smoke: the actual Tauri button reads an authenticated CUDA session."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time
import ctypes as C
from ctypes import wintypes as W


def capture_webview(port, destination):
    """Capture the isolated app's WebView, not whatever covers its window."""
    import base64
    import io
    from urllib.parse import urlsplit
    from urllib.request import ProxyHandler, build_opener

    from PIL import Image
    import websocket

    table = subprocess.check_output(['netstat.exe', '-an'], text=True, timeout=5)
    bindings = [row[1] for line in table.splitlines() if len(row := line.split()) >= 4
                and row[0] == 'TCP' and row[1].endswith(f':{port}')
                and row[2] in {'0.0.0.0:0', '[::]:0'}]
    assert bindings == [f'127.0.0.1:{port}'], 'test WebView debugger must be loopback only'
    opener = build_opener(ProxyHandler({}))
    with opener.open(f'http://127.0.0.1:{port}/json/list', timeout=4) as response:
        targets = json.load(response)
    pages = [entry for entry in targets if entry.get('type') == 'page']
    assert len(pages) == 1 and urlsplit(pages[0]['url']).hostname == 'tauri.localhost'
    url = pages[0]['webSocketDebuggerUrl']
    ws = urlsplit(url)
    assert ws.scheme == 'ws' and ws.hostname == '127.0.0.1' and ws.port == port
    client = websocket.create_connection(url, timeout=8, suppress_origin=True)
    try:
        client.send(json.dumps({'id':1,'method':'Page.captureScreenshot','params':{'format':'png','fromSurface':True}}))
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            reply = json.loads(client.recv())
            if reply.get('id') == 1:
                content = base64.b64decode(reply['result']['data'], validate=True)
                with Image.open(io.BytesIO(content)) as image:
                    assert image.width >= 400 and image.height >= 300 and image.format == 'PNG'
                    assert any(lo != hi for lo, hi in image.convert('RGB').getextrema())
                Path(destination).write_bytes(content)
                return
        raise RuntimeError('App WebView screenshot timed out')
    finally:
        client.close()


def verify_child_viewport(pid):
    user32 = C.WinDLL('user32', use_last_error=True)
    callback = C.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)
    roots, children = [], []

    def title(window):
        text = C.create_unicode_buffer(128)
        user32.GetWindowTextW(window, text, len(text))
        return text.value

    @callback
    def root(raw, _):
        window, owner = W.HWND(raw), W.DWORD()
        user32.GetWindowThreadProcessId(window, C.byref(owner))
        if owner.value == pid and title(window).startswith('GENESIS') and user32.IsWindowVisible(window):
            roots.append(window)
        return True

    @callback
    def child(raw, _):
        window = W.HWND(raw)
        if title(window) == 'GENESIS.NativeViewport':
            children.append(window)
        return True

    assert user32.EnumWindows(root, 0) and len(roots) == 1, roots
    parent, = roots
    user32.EnumChildWindows(parent, child, 0)
    assert len(children) == 1, children
    surface, = children
    user32.GetParent.restype = W.HWND
    assert user32.GetParent(surface) == parent.value and not user32.IsWindowVisible(surface)

    def size(window, client=True):
        rect = W.RECT()
        get_rect = user32.GetClientRect if client else user32.GetWindowRect
        assert get_rect(window, C.byref(rect))
        return rect.right - rect.left, rect.bottom - rect.top

    original = size(parent, client=False)
    before = size(parent)
    assert size(surface) == before
    flags = 0x0016  # NOACTIVATE | NOZORDER | NOMOVE
    try:
        assert user32.SetWindowPos(parent, None, 0, 0, original[0] - 120, original[1] - 90, flags)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            actual = size(parent)
            if actual != before and size(surface) == actual:
                print(f'PASS: hidden child HWND tracks primary client resize {before} -> {actual}')
                break
            time.sleep(.05)
        else:
            raise AssertionError((before, size(parent), size(surface)))
    finally:
        assert user32.SetWindowPos(parent, None, 0, 0, *original, flags)
    return surface

ROOT = Path(__file__).resolve().parents[1]
CLI = Path(os.environ.get('GENESIS_TEST_CLI_EXE', ROOT / 'target/debug/genesis.exe')).resolve(strict=True)
APP = Path(os.environ.get('GENESIS_TEST_DESKTOP_EXE', ROOT / 'desktop/app/src-tauri/target/debug/genesis-desktop.exe')).resolve(strict=True)
UI = r'''
$ErrorActionPreference='Stop'
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
$p = Get-Process -Id ([int]$env:GENESIS_TEST_PID)
$button = $null
for ($i=0; $i -lt 28 -and !$button; $i++) {
  $p.Refresh()
  if ($p.HasExited) { throw 'GENESIS exited before UI verification' }
  if ($p.MainWindowHandle -ne 0) {
    $win = [Windows.Automation.AutomationElement]::FromHandle($p.MainWindowHandle)
    $cond = [Windows.Automation.PropertyCondition]::new([Windows.Automation.AutomationElement]::NameProperty, 'Check status')
    $button = $win.FindFirst([Windows.Automation.TreeScope]::Descendants, $cond)
  }
  if (!$button) { Start-Sleep -Milliseconds 350 }
}
if (!$button) { throw 'Check status button not present in native window' }
$button.GetCurrentPattern([Windows.Automation.InvokePattern]::Pattern).Invoke()
for ($i=0; $i -lt 24; $i++) {
  $nodes=$win.FindAll([Windows.Automation.TreeScope]::Descendants,[Windows.Automation.Condition]::TrueCondition)
  foreach ($node in $nodes) { if ($node.Current.Name -eq 'Tick 2') { $ready=$true; break } }
  if ($ready) { break }
  Start-Sleep -Milliseconds 350
}
if (!$ready) { throw 'Expected live tick was not displayed' }
$cond = [Windows.Automation.PropertyCondition]::new([Windows.Automation.AutomationElement]::NameProperty, 'Select particle 0:1')
$particle = $null
for ($i=0; $i -lt 24 -and !$particle; $i++) {
  $particle = $win.FindFirst([Windows.Automation.TreeScope]::Descendants, $cond)
  if (!$particle) { Start-Sleep -Milliseconds 250 }
}
if (!$particle) { throw 'Committed particle identity was not displayed by the staged viewport' }
$particle.GetCurrentPattern([Windows.Automation.InvokePattern]::Pattern).Invoke()
$pos = $null
for ($i=0; $i -lt 20 -and !$pos; $i++) {
  $nodes=$win.FindAll([Windows.Automation.TreeScope]::Descendants,[Windows.Automation.Condition]::TrueCondition)
  foreach ($node in $nodes) {
    if ($node.Current.Name -like 'Position (SI): *') { $pos=$node.Current.Name.Substring(15); break }
  }
  if (!$pos) { Start-Sleep -Milliseconds 250 }
}
if (!$pos) { throw 'The staged particle did not expose its authoritative SI coordinates' }
"OBSERVATION=$pos"
$cond = [Windows.Automation.PropertyCondition]::new([Windows.Automation.AutomationElement]::NameProperty, 'Step one tick')
$step = $win.FindFirst([Windows.Automation.TreeScope]::Descendants, $cond)
if (!$step -or !$step.Current.IsEnabled) { throw 'Step one tick button is not enabled' }
$step.GetCurrentPattern([Windows.Automation.InvokePattern]::Pattern).Invoke()
$advanced=$false
for ($i=0; $i -lt 24; $i++) {
  $nodes=$win.FindAll([Windows.Automation.TreeScope]::Descendants,[Windows.Automation.Condition]::TrueCondition)
  foreach ($node in $nodes) { if ($node.Current.Name -eq 'Tick 3') { $advanced=$true; break } }
  if ($advanced) { break }
  Start-Sleep -Milliseconds 350
}
if (!$advanced) { throw 'Expected committed Tick 3 was not displayed' }
$cond = [Windows.Automation.PropertyCondition]::new([Windows.Automation.AutomationElement]::NameProperty, 'Start or resume simulation')
$play = $win.FindFirst([Windows.Automation.TreeScope]::Descendants, $cond)
if (!$play -or !$play.Current.IsEnabled) { throw 'Play button is not enabled' }
$play.GetCurrentPattern([Windows.Automation.InvokePattern]::Pattern).Invoke()
$played=$false
for ($i=0; $i -lt 24; $i++) {
  $nodes=$win.FindAll([Windows.Automation.TreeScope]::Descendants,[Windows.Automation.Condition]::TrueCondition)
  foreach ($node in $nodes) {
    if ($node.Current.Name -match '^Tick ([0-9]+)$' -and [int]$Matches[1] -ge 5) { $played=$true; break }
  }
  if ($played) { break }
  Start-Sleep -Milliseconds 350
}
if (!$played) { throw 'Play did not advance multiple committed ticks' }
$cond = [Windows.Automation.PropertyCondition]::new([Windows.Automation.AutomationElement]::NameProperty, 'Pause simulation')
$pause = $win.FindFirst([Windows.Automation.TreeScope]::Descendants, $cond)
if (!$pause -or !$pause.Current.IsEnabled) { throw 'Pause simulation button is not enabled' }
$pause.GetCurrentPattern([Windows.Automation.InvokePattern]::Pattern).Invoke()
for ($i=0; $i -lt 24; $i++) {
  $nodes=$win.FindAll([Windows.Automation.TreeScope]::Descendants,[Windows.Automation.Condition]::TrueCondition)
  foreach ($node in $nodes) { if ($node.Current.Name -eq 'PAUSED' -and $play.Current.IsEnabled) { 'PASS: native Step, Play, and Pause'; exit 0 } }
  Start-Sleep -Milliseconds 350
}
throw 'Expected authoritative PAUSED state was not displayed'
'''

CHECKPOINT_UI = r'''
$ErrorActionPreference='Stop'
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
$proc=Get-Process -Id ([int]$env:GENESIS_TEST_PID)
$win=[Windows.Automation.AutomationElement]::FromHandle($proc.MainWindowHandle)
$tick=[int]$env:GENESIS_TEST_TICK
function Find-Named($name) {
  $condition=[Windows.Automation.PropertyCondition]::new([Windows.Automation.AutomationElement]::NameProperty,$name)
  return $win.FindFirst([Windows.Automation.TreeScope]::Descendants,$condition)
}
function Wait-Named($name) {
  for ($i=0; $i -lt 24; $i++) {
    $e=Find-Named $name
    if ($e -and $e.Current.IsEnabled) { return $e }
    Start-Sleep -Milliseconds 250
  }
  throw "Missing enabled UI element: $name"
}
function Invoke-Named($name) {
  $e=Wait-Named $name
  $e.GetCurrentPattern([Windows.Automation.InvokePattern]::Pattern).Invoke()
}
Invoke-Named 'Save'
Invoke-Named 'Step one tick'
$null=Wait-Named "Tick $($tick+1)"
if (!(Find-Named '0:1')) { Invoke-Named 'Select particle 0:1' }
$null=Wait-Named '0:1'
Invoke-Named 'Zoom in'
Invoke-Named 'Reset camera'
Invoke-Named 'Step one tick'
$null=Wait-Named "Tick $($tick+2)"
Invoke-Named 'Restore'
$null=Wait-Named "Tick $tick"
Invoke-Named 'Step one tick'
$null=Wait-Named "Tick $($tick+1)"
if ($env:GENESIS_TEST_JOB -eq '1') {
  $edit=Wait-Named 'Job target ticks'
  $value=$edit.GetCurrentPattern([Windows.Automation.ValuePattern]::Pattern)
  $value.SetValue('1000000')
  Invoke-Named 'Start job'
  Invoke-Named 'Cancel job'
  $end=(Get-Date).AddSeconds(10)
  do {
    $nodes=$win.FindAll([Windows.Automation.TreeScope]::Descendants,[Windows.Automation.Condition]::TrueCondition)
    foreach ($node in $nodes) {
      if ($node.Current.Name -match '^CANCELLED.* ([0-9]+) / 1000000$') {
        "CANCELLED_TICKS=$($Matches[1])"
        exit 0
      }
    }
    Start-Sleep -Milliseconds 100
  } while ((Get-Date) -lt $end)
  throw 'Cancelled job progress not shown'
}
'''

with tempfile.TemporaryDirectory(dir=os.getenv('TMPDIR', str(ROOT / '.genesis-local/tmp'))) as home:
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        addr = f'127.0.0.1:{sock.getsockname()[1]}'
    env = dict(os.environ, LOCALAPPDATA=home, GENESIS_CLI_PATH=str(CLI), GENESIS_DAEMON_ADDR=addr, GENESIS_NATIVE_VIEWPORT_HOST='1', GENESIS_VULKAN_PRESENT_PROBE='1')
    screenshot = os.environ.get('GENESIS_TEST_SCREENSHOT')
    if screenshot:
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            screenshot_port = probe.getsockname()[1]
        env['WEBVIEW2_USER_DATA_FOLDER'] = str(Path(home) / 'isolated-webview')
        env['WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS'] = (
            f'--remote-debugging-address=127.0.0.1 --remote-debugging-port={screenshot_port}')
    daemon = subprocess.Popen([CLI, 'serve', '--listen', addr], cwd=ROOT, env=env, stdout=subprocess.DEVNULL)
    def call(*args):
        r = subprocess.run([CLI, *args, '--connect', addr, '--json'], cwd=ROOT, env=env, capture_output=True, timeout=10)
        assert r.returncode == 0, (args, r.returncode)
        value = json.loads(r.stdout)
        assert value['ok'] is True, args
        return value
    app = None
    try:
        for _ in range(60):
            try:
                call('session', 'list')
                break
            except AssertionError:
                if daemon.poll() is not None: raise
                time.sleep(.1)
        else:
            raise AssertionError('daemon was not ready')
        created = call('session', 'create', '--config', 'experiments/phase1-aquatic.json')
        sid = created['session_id']
        fixture = Path(home) / 'viewport-particle.json'
        fixture.write_text(json.dumps(dict(position_m=[0.0007, 0.0008, 0.0008], velocity_m_s=[0, 0, 0], radius_m=5e-6, mass_kg=1e-12)))
        spawn = call('particle', 'spawn', '--id', sid, '--revision', str(created['revision']), '--fixture', str(fixture))
        assert spawn['data']['entity_id'] == '0:1'
        start = call('session', 'step', '--id', sid, '--revision', str(spawn['revision']), '--ticks', '2')
        assert start['tick'] == '2'
        app = subprocess.Popen([APP], cwd=APP.parent, env=env)
        smoke = subprocess.run(['powershell.exe', '-NoProfile', '-Command', UI], check=True,
                               env=dict(env, GENESIS_TEST_PID=str(app.pid)), timeout=45,
                               stdout=subprocess.PIPE, text=True)
        expected = call('particle', 'inspect', '--id', sid, '--entity-id', '0:1')['data']['position_m']
        positions = [line.removeprefix('OBSERVATION=') for line in smoke.stdout.splitlines()
                     if line.startswith('OBSERVATION=')]
        assert len(positions) == 1, 'expected one staged viewport observation'
        from math import isclose
        observed = list(map(float, positions[0].split(',')))
        assert len(observed) == 3 and all(isclose(a, b, rel_tol=1e-12) for a, b in zip(observed, expected))
        print('PASS: staged viewport renders stable particle identity and exact CLI SI coordinates')
        assert 'PASS: native Step, Play, and Pause' in smoke.stdout
        viewport_hwnd = verify_child_viewport(app.pid)
        if screenshot:
            capture_webview(screenshot_port, screenshot)
        result = call('session', 'status', '--id', sid)
        ticks = int(result['tick']) - int(start['tick'])
        assert ticks >= 3 and result['revision'] == start['revision'] + ticks + 1 and result['data']['state'] == 'PAUSED', result
        time.sleep(1.1)
        unchanged = call('session', 'status', '--id', sid)
        assert (unchanged['tick'], unchanged['revision']) == (result['tick'], result['revision'])
        job_ui = subprocess.run(['powershell.exe', '-NoProfile', '-Command', CHECKPOINT_UI], check=True,
                       env=dict(env, GENESIS_TEST_PID=str(app.pid), GENESIS_TEST_TICK=result['tick'], GENESIS_TEST_JOB='1'), timeout=50,
                       stdout=subprocess.PIPE, text=True)
        stopped = int(next(line.split('=')[1] for line in job_ui.stdout.splitlines() if line.startswith('CANCELLED_TICKS=')))
        rows = {item['session_id']: item for item in call('session', 'list')['data']['sessions']}
        assert len(rows) == 2 and sid in rows, rows
        other = next(item for key, item in rows.items() if key != sid)
        assert int(rows[sid]['tick']) == int(result['tick']) + 2
        assert 0 < stopped < 1_000_000
        assert int(other['tick']) == int(result['tick']) + 1 + stopped
        job = call('session', 'job-status', '--job-id', '1')['data']
        assert job['state'] == 'CANCELLED' and job['session_id'] == other['session_id'] and job['confirmed_ticks'] == stopped
        time.sleep(.6)
        assert call('session', 'status', '--id', other['session_id'])['tick'] == other['tick']
        print(f'PASS: native job starts and cancels; {stopped} committed job ticks match CLI')
        user32 = C.WinDLL('user32')
        user32.GetParent.restype = W.HWND
        user32.PostMessageW.argtypes = (W.HWND, W.UINT, W.WPARAM, W.LPARAM)
        assert user32.PostMessageW(user32.GetParent(viewport_hwnd), 0x0010, 0, 0)  # WM_CLOSE
        app.wait(timeout=10)
        assert not user32.IsWindow(viewport_hwnd)
        assert call('session', 'status', '--id', sid)['tick'] == rows[sid]['tick']
        print(f"PASS: Pause held tick {result['tick']}; Save/Restore selected new session; source tick {rows[sid]['tick']} and restored tick {other['tick']}")
    finally:
        if app is not None and app.poll() is None:
            app.terminate()
            app.wait(timeout=10)
        daemon.terminate()
        daemon.wait(timeout=10)
        if screenshot:
            # WebView2 owns helper processes; allow its disposable profile files
            # to unlock after closing the app. Never touch another profile.
            webview = Path(home) / 'isolated-webview'
            deadline = time.monotonic() + 15
            while webview.exists():
                try:
                    shutil.rmtree(webview)
                except PermissionError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.25)
