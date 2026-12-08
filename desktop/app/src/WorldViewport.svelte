<script lang="ts">
  /** Typed SI-space particle supplied by a bounded, staged snapshot adapter. */
  export type ViewportParticle = {
    id: string;
    position: { x: number; y: number; z: number };
    radius: number;
    color?: string;
  };

  export type ViewportSnapshot = {
    sessionId: string;
    tick: string;
    revision: string;
    worldBounds: { min: { x: number; y: number; z: number }; max: { x: number; y: number; z: number } };
    particles: ViewportParticle[];
    truncated: boolean;
  };

  let { snapshot = null, loading = false, error = '', maxParticles = 5000 }:
    { snapshot?: ViewportSnapshot | null; loading?: boolean; error?: string; maxParticles?: number } = $props();
  let selectedId = $state<string | null>(null);
  let zoom = $state(1);
  let panX = $state(0);
  let panY = $state(0);
  let drag: { x: number; y: number; panX: number; panY: number } | null = null;
  const LIMIT = 10000;

  const valid = (s: ViewportSnapshot | null) => !!s &&
    Number.isSafeInteger(s.particles.length) && s.particles.length <= LIMIT &&
    s.particles.every(p => typeof p.id === 'string' && p.id.length > 0 &&
      Number.isFinite(p.position.x) && Number.isFinite(p.position.y) && Number.isFinite(p.position.z) &&
      Number.isFinite(p.radius) && p.radius >= 0);
  const particles = $derived(valid(snapshot)
    ? snapshot!.particles.slice(0, Math.max(0, Math.min(LIMIT, Math.floor(maxParticles))))
    : []);
  const bounds = $derived(snapshot?.worldBounds);
  const selected = $derived(particles.find(p => p.id === selectedId) ?? null);
  function coordinate(value: number, min: number, max: number, extent: number) {
    const range = max - min;
    return Number.isFinite(range) && range > 0 ? ((value - min) / range) * extent : extent / 2;
  }
  function pointerDown(event: PointerEvent) {
    if (event.button !== 0 || (event.target instanceof Element && event.target.closest('button'))) return;
    drag = { x: event.clientX, y: event.clientY, panX, panY };
    (event.currentTarget as HTMLElement).setPointerCapture(event.pointerId);
  }
  function pointerMove(event: PointerEvent) {
    if (drag) { panX = drag.panX + event.clientX - drag.x; panY = drag.panY + event.clientY - drag.y; }
  }
  function pointerUp() { drag = null; }
  function wheel(event: WheelEvent) {
    event.preventDefault();
    zoom = Math.max(0.25, Math.min(8, zoom * (event.deltaY < 0 ? 1.1 : 1 / 1.1)));
  }
  function particleStyle(p: ViewportParticle) {
    const b = bounds!;
    const x = coordinate(p.position.x, b.min.x, b.max.x, 1000);
    const y = coordinate(p.position.y, b.min.y, b.max.y, 600);
    const span = Math.max(b.max.x - b.min.x, b.max.y - b.min.y, 1e-12);
    const diameter = Math.max(3, Math.min(28, p.radius / span * 1000));
    return `left:${x / 10}%;top:${y / 6}%;width:${diameter}px;height:${diameter}px;--particle-color:${safeColor(p.color)}`;
  }
  function safeColor(color?: string) {
    return color && /^#[\da-fA-F]{3}(?:[\da-fA-F]{3})?$/.test(color) ? color : '#8ce6b0';
  }
  function selectParticle(event: MouseEvent, id: string) {
    event.stopPropagation(); selectedId = selectedId === id ? null : id;
  }
  $effect(() => {
    if (snapshot && !snapshot.particles.some(p => p.id === selectedId)) selectedId = null;
  });
</script>

<section class="viewport" aria-label="Staged particle viewport">
  <div class="viewport-status">
    <span class="badge">STAGED · BOUNDED SNAPSHOT</span>
    {#if snapshot}<span>Tick {snapshot.tick} · Rev {snapshot.revision}</span>{/if}
    <div class="camera-controls" aria-label="Camera controls">
      <button aria-label="Zoom out" onclick={() => zoom = Math.max(0.25, zoom / 1.25)}>−</button>
      <span>{Math.round(zoom * 100)}%</span>
      <button aria-label="Zoom in" onclick={() => zoom = Math.min(8, zoom * 1.25)}>＋</button>
      <button aria-label="Reset camera" onclick={() => { zoom = 1; panX = 0; panY = 0; }}>Reset</button>
    </div>
  </div>
  {#if error}
    <div class="message" role="alert">Snapshot unavailable: {error}</div>
  {:else if loading && !snapshot}
    <div class="message" role="status">Loading bounded snapshot…</div>
  {:else if !snapshot}
    <div class="message">No particle snapshot attached.</div>
  {:else if !valid(snapshot)}
    <div class="message" role="alert">Invalid snapshot or particle count exceeds {LIMIT.toLocaleString()}.</div>
  {:else if !bounds || ![bounds.min.x,bounds.min.y,bounds.min.z,bounds.max.x,bounds.max.y,bounds.max.z].every(Number.isFinite)}
    <div class="message" role="alert">Snapshot has invalid world bounds.</div>
  {:else}
    <div class="world" role="group" aria-label="{particles.length} staged particles; drag to pan, scroll to zoom" onpointerdown={pointerDown} onpointermove={pointerMove} onpointerup={pointerUp} onpointercancel={pointerUp} onwheel={wheel}>
      <div class="grid"></div>
      <div class="camera" style="transform:translate({panX}px,{panY}px) scale({zoom})">
        {#each particles as particle (particle.id)}
          <button class="particle" class:selected={particle.id === selectedId} style={particleStyle(particle)} aria-label="Select particle {particle.id}" title="{particle.id} · ({particle.position.x}, {particle.position.y}, {particle.position.z})" onclick={(event) => selectParticle(event, particle.id)}></button>
        {/each}
      </div>
    </div>
    {#if snapshot.truncated || particles.length < snapshot.particles.length}
      <div class="notice">Snapshot is truncated or viewport limit applied; showing {particles.length} of {snapshot.particles.length} particles.</div>
    {/if}
    {#if selected}
      <aside class="selection" aria-live="polite"><strong>{selected.id}</strong><span>Position (SI): {selected.position.x}, {selected.position.y}, {selected.position.z}</span><span>Radius: {selected.radius}</span></aside>
    {/if}
  {/if}
  <p class="disclaimer">Staged snapshot rendering · copied into this window · not zero-copy</p>
</section>

<style>
  .viewport{position:relative;display:flex;flex-direction:column;min-height:280px;height:100%;overflow:hidden;background:#101713;color:#c6d3cb;font:12px/1.4 system-ui,sans-serif}.viewport-status{z-index:2;display:flex;align-items:center;gap:12px;min-height:36px;padding:0 12px;border-bottom:1px solid #27332c;background:#141c17;color:#9aaba0;font-variant-numeric:tabular-nums}.badge{color:#91ddb0;font-size:10px;letter-spacing:.08em}.camera-controls{display:flex;align-items:center;gap:8px;margin-left:auto}.camera-controls button{border:1px solid #35443a;border-radius:4px;background:#1a241e;color:#c6d3cb;padding:3px 8px;cursor:pointer}.world{position:relative;flex:1;min-height:220px;overflow:hidden;touch-action:none;cursor:grab}.world:active{cursor:grabbing}.grid{position:absolute;inset:-50%;opacity:.3;background-image:linear-gradient(#27352d 1px,transparent 1px),linear-gradient(90deg,#27352d 1px,transparent 1px);background-size:32px 32px;transform:perspective(500px) rotateX(55deg);transform-origin:center}.camera{position:absolute;inset:0;transform-origin:center center}.particle{position:absolute;transform:translate(-50%,-50%);padding:0;border:1px solid #d0f8dc;border-radius:50%;background:var(--particle-color);box-shadow:0 0 9px color-mix(in srgb,var(--particle-color),transparent 35%);cursor:pointer}.particle.selected{outline:2px solid #fff;outline-offset:3px;z-index:1}.message{display:grid;place-content:center;flex:1;color:#89998f;text-align:center;padding:24px}.notice{padding:5px 12px;color:#e4bd72;background:#242015}.selection{display:flex;flex-wrap:wrap;gap:8px 18px;padding:8px 12px;background:#17211a;border-top:1px solid #2c3b31;font-variant-numeric:tabular-nums}.selection strong{color:#a2e4ba}.disclaimer{margin:0;padding:4px 10px;text-align:right;color:#738278;font-size:10px;background:#101713}
</style>
