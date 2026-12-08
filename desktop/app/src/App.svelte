<script lang="ts">
  import { onDestroy, untrack } from 'svelte';
  import { invoke } from '@tauri-apps/api/core';
  import WorldViewport, { type ViewportSnapshot } from './WorldViewport.svelte';
  import { initialConnection, pauseSession, readSessions, stepSession, saveCheckpoint, restoreCheckpoint, startSessionJob, readSessionJob, cancelSessionJob, type JobStatus, type SessionConnection } from './session';
  import { createPlayScheduler } from './playScheduler';

  const playScheduler = createPlayScheduler({
    cadenceMs: 250,
    step: stepSession,
    refresh: async () => {
      const sessions = await readSessions();
      const session = selectedId ? sessions.find(row => row.session_id === selectedId) : sessions[0];
      connection = session
        ? { state: 'connected', session }
        : { state: 'disconnected', reason: 'No active session.' };
      return sessions;
    }
  });
  let playing = $state(false);
  let playSpeed = $state(1);
  const speedCadence = (speed: number) => 250 / speed;

  let connection = $state<SessionConnection>(initialConnection);
  let loading = $state(false);
  let stepping = $state(false);
  let pausing = $state(false);
  let actionError = $state('');
  let checkpointName = $state('checkpoint');
  let checkpointBusy = $state(false);
  let selectedId = $state<string>();
  let jobTicks = $state('1000');
  let job = $state<JobStatus | null>(null);
  let jobBusy = $state(false);
  let jobError = $state('');
  let jobTimer: ReturnType<typeof setTimeout> | undefined;
  let jobGeneration = 0;
  const activeJob = (state: string) => state === 'RUNNING' || state === 'CANCEL_REQUESTED';
  const jobActive = $derived(job !== null && activeJob(job.state));
  onDestroy(() => { jobGeneration++; clearTimeout(jobTimer); });
  const connected = $derived(connection.state === 'connected');
  let renderSnapshot = $state<ViewportSnapshot | null>(null);
  let renderError = $state('');
  type SnapshotWire = { version: 1; session_id: string; tick: string; revision: string;
    bounds_m: { min: [number, number, number]; max: [number, number, number] }; truncated: boolean;
    particles: { entity_id: string; position_m: [number, number, number]; radius_m: number }[];
  };
  const viewportSession = $derived(connection.state === 'connected' ? connection.session.session_id : null);
  const viewportRevision = $derived(connection.state === 'connected' ? connection.session.revision : null);
  $effect(() => {
    const sessionId = viewportSession;
    const revision = viewportRevision;
    let current = true;
    if (sessionId === null || revision === null) { renderSnapshot = null; renderError = ''; return; }
    untrack(() => {
      if (renderSnapshot?.sessionId !== sessionId) renderSnapshot = null;
      renderError = '';
    });
    const xyz = ([x, y, z]: [number, number, number]) => ({ x, y, z });
    void invoke<SnapshotWire>('read_viewport_snapshot', { sessionId, minRevision: revision }).then(response => {
      if (!current) return;
      if (response.version !== 1 || response.session_id !== sessionId || BigInt(response.revision) < BigInt(revision)) throw new Error('Invalid staged viewport response');
      renderSnapshot = { sessionId, tick: response.tick, revision: response.revision,
        worldBounds: { min: xyz(response.bounds_m.min), max: xyz(response.bounds_m.max) }, truncated: response.truncated,
        particles: response.particles.map(p => ({ id: p.entity_id, position: xyz(p.position_m), radius: p.radius_m })) };
      renderError = '';
    }).catch(() => {
      if (current) { renderSnapshot = null; renderError = 'Particle view unavailable.'; }
    });
    return () => { current = false; };
  });
  function scheduleJobPoll(jobId: string) {
    if (jobTimer) clearTimeout(jobTimer);
    const generation = jobGeneration;
    jobTimer = setTimeout(async () => {
      try {
        const current = await readSessionJob(jobId);
        if (generation !== jobGeneration) return;
        job = current;
        jobError = '';
        await refreshStatus();
        if (generation === jobGeneration && activeJob(current.state)) scheduleJobPoll(jobId);
      } catch (error) {
        if (generation !== jobGeneration) return;
        jobError = String(error);
        scheduleJobPoll(jobId);
      }
    }, 500);
  }
  async function startJob() {
    if (connection.state !== 'connected' || jobBusy || jobActive || playing || stepping || pausing || checkpointBusy) return;
    const ticks = jobTicks.trim();
    if (!/^[1-9]\d{0,6}$/.test(ticks) || Number(ticks) > 1000000) { jobError = 'Enter 1 to 1,000,000 whole ticks.'; return; }
    jobBusy = true; jobError = ''; actionError = '';
    try {
      job = await startSessionJob(connection.session.session_id, connection.session.revision, ticks);
      scheduleJobPoll(job.job_id);
    } catch (error) { jobError = String(error); }
    finally { jobBusy = false; }
  }
  async function cancelJob() {
    if (!job || jobBusy || !jobActive) return;
    const id = job.job_id;
    jobGeneration++;
    clearTimeout(jobTimer);
    jobBusy = true; jobError = '';
    try { job = await cancelSessionJob(id); await refreshStatus(); }
    catch (error) { jobError = String(error); scheduleJobPoll(id); }
    finally { jobBusy = false; }
  }
  async function refreshStatus() {
    loading = true;
    try {
      const sessions = await readSessions();
      const session = selectedId ? sessions.find(row => row.session_id === selectedId) : sessions[0];
      connection = session
        ? { state: 'connected', session }
        : { state: 'disconnected', reason: 'No active session.' };
    } catch {
      connection = { state: 'disconnected', reason: 'Local daemon unavailable.' };
    } finally {
      loading = false;
    }
  };
  async function advanceOneTick() {
    if (connection.state !== 'connected' || stepping || playing || pausing) return;
    const { session_id, revision } = connection.session;
    stepping = true;
    actionError = '';
    try {
      await stepSession(session_id, revision);
    } catch (error) {
      actionError = String(error);
    } finally {
      await refreshStatus();
      stepping = false;
    }
  }
  function changePlaySpeed(event: Event) {
    const speed = Number((event.currentTarget as HTMLSelectElement).value);
    if (![0.5, 1, 2, 4].includes(speed)) return;
    playSpeed = speed;
    playScheduler.setCadence(speedCadence(speed));
  }
  async function startPlaying() {
    if (connection.state !== 'connected' || playing || pausing) return;
    playing = true;
    actionError = '';
    playScheduler.start(connection.session.session_id, error => {
      actionError = String(error);
      playing = false;
      void refreshStatus();
    });
  }
  async function pauseSimulation() {
    if (connection.state !== 'connected' || pausing || jobBusy || jobActive) return;
    const sessionId = connection.session.session_id;
    pausing = true;
    playing = false;
    actionError = '';
    await playScheduler.stop();
    try {
      const sessions = await readSessions();
      const current = sessions.find(session => session.session_id === sessionId);
      if (!current) throw new Error('Playing session no longer exists');
      await pauseSession(sessionId, current.revision);
    } catch (error) {
      actionError = String(error);
    } finally {
      await refreshStatus();
      pausing = false;
    }
  }
  async function saveCurrentCheckpoint() {
    if (connection.state !== 'connected' || checkpointBusy || playing || stepping || pausing || jobActive || jobBusy) return;
    checkpointBusy = true; actionError = '';
    try { await saveCheckpoint(connection.session.session_id, connection.session.revision, checkpointName); }
    catch (error) { actionError = String(error); }
    finally { checkpointBusy = false; await refreshStatus(); }
  }
  async function restoreSavedCheckpoint() {
    if (checkpointBusy || playing || stepping || pausing || jobActive || jobBusy) return;
    checkpointBusy = true; actionError = '';
    try {
      const session = await restoreCheckpoint(checkpointName);
      selectedId = session.session_id;
      connection = {state: 'connected', session};
    }
    catch (error) { actionError = String(error); }
    finally { checkpointBusy = false; }
  }
</script>

<svelte:head>
  <meta name="description" content="GENESIS world-first simulation desktop shell" />
</svelte:head>

<div class="shell">
  <header class="topbar">
    <a class="wordmark" href="/" aria-label="GENESIS home"><span class="mark">G</span> GENESIS</a>
    <div class="session-state" class:online={connected}>
      <span class="state-dot"></span>
      <span>{connection.state === 'connected' ? connection.session.state : 'DISCONNECTED'}</span>
    </div>
    <button class="quiet-button" onclick={refreshStatus} disabled={loading}>{loading ? 'Checking…' : 'Check status'}</button>
  </header>

  <main class="world" aria-label="World viewport">
    <div class="world-label"><span class="eyebrow">WORLD</span><span class="separator">/</span><span>Untitled</span></div>
    {#if viewportSession}
      {#key viewportSession}
        <WorldViewport snapshot={renderSnapshot?.sessionId === viewportSession ? renderSnapshot : null} error={renderError} maxParticles={100} />
      {/key}
    {:else}
      <div class="empty-state">
        <div class="world-glyph" aria-hidden="true"><span></span></div>
        <p class="eyebrow">NO ACTIVE WORLD</p>
        <p class="empty-copy">Connect to a GENESIS session to enter the world.</p>
      </div>
    {/if}
  </main>

  <footer class="controls">
    <div class="connection-copy"><span class="state-dot"></span><span>{actionError || (connection.state === 'disconnected' ? connection.reason : `Tick ${connection.session.tick.toLocaleString()}`)}</span></div>
    <div class="transport" aria-label="Simulation controls">
      <label class="speed-control">Speed
        <select aria-label="Simulation speed" value={playSpeed} onchange={changePlaySpeed} disabled={stepping || pausing || checkpointBusy}>
          <option value={0.5}>0.5×</option><option value={1}>1×</option><option value={2}>2×</option><option value={4}>4×</option>
        </select>
      </label>
      <button class="icon-button" onclick={advanceOneTick} disabled={!connected || playing || stepping || pausing || loading || checkpointBusy || jobActive || jobBusy} aria-label="Step one tick" title={connected ? 'Advance exactly one tick' : 'Unavailable while disconnected'}>{stepping ? '…' : '|›'}</button>
      <button class="play-button" onclick={startPlaying} disabled={!connected || playing || stepping || pausing || loading || checkpointBusy || jobActive || jobBusy} aria-label="Start or resume simulation" title={connected ? 'Advance one tick at a bounded cadence' : 'Unavailable while disconnected'}>{playing ? '…' : '▶'}</button>
      <button class="icon-button" onclick={pauseSimulation} disabled={!connected || stepping || pausing || loading || checkpointBusy} aria-label="Pause simulation" title={connected ? 'Pause this session' : 'Unavailable while disconnected'}>{pausing ? '…' : 'Ⅱ'}</button>
    </div>
    <div class="checkpoint-controls" aria-label="Checkpoint controls">
      <input aria-label="Checkpoint name" bind:value={checkpointName} maxlength="128" placeholder="Checkpoint name" disabled={checkpointBusy} />
      <button class="quiet-button" onclick={saveCurrentCheckpoint} disabled={!connected || checkpointBusy || playing || stepping || pausing}>Save</button>
      <button class="quiet-button" onclick={restoreSavedCheckpoint} disabled={checkpointBusy || playing || stepping || pausing}>Restore</button>
    </div>
    <div class="job-controls" aria-label="Batch simulation job" style="display:flex;align-items:center;gap:7px;font-size:10px;color:#78867e">
      <label>Ticks <input aria-label="Job target ticks" inputmode="numeric" bind:value={jobTicks} disabled={jobActive || jobBusy} /></label>
      {#if job && jobActive}
        <span class="job-progress" role="status">{job.state} · {job.confirmed_ticks} / {job.target_ticks}</span>
        <button class="quiet-button" onclick={cancelJob} disabled={jobBusy}>{jobBusy ? '…' : 'Cancel job'}</button>
      {:else}
        <button class="quiet-button" onclick={startJob} disabled={!connected || jobBusy || playing || stepping || pausing || checkpointBusy}>{jobBusy ? 'Starting…' : 'Start job'}</button>
        {#if job}<span class="job-progress" role="status">{job.state} · {job.confirmed_ticks} / {job.target_ticks}</span>{/if}
      {/if}
      {#if jobError}<span class="job-error" role="alert">{jobError}</span>{/if}
    </div>
    <button class="quiet-button create" disabled title="Native session creation is not connected yet">＋ New world</button>
  </footer>
</div>
