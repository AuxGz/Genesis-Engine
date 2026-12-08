import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { transform } from 'esbuild';

const source = await readFile(new URL('../src/playScheduler.ts', import.meta.url), 'utf8');
const { code } = await transform(source, { loader: 'ts', format: 'esm' });
const { createPlayScheduler } = await import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);

function fakeClock() {
  let now = 0;
  let nextId = 1;
  const timers = new Map();
  const originalSet = globalThis.setTimeout;
  const originalClear = globalThis.clearTimeout;
  globalThis.setTimeout = (callback, delay = 0) => {
    const id = nextId++;
    timers.set(id, { at: now + delay, callback });
    return id;
  };
  globalThis.clearTimeout = id => timers.delete(id);
  return {
    get now() { return now; },
    async tick(ms) {
      const target = now + ms;
      for (;;) {
        const due = [...timers.entries()].filter(([, timer]) => timer.at <= target).sort((a, b) => a[1].at - b[1].at)[0];
        if (!due) break;
        const [id, timer] = due;
        timers.delete(id);
        now = timer.at;
        timer.callback();
        await Promise.resolve();
        await Promise.resolve();
      }
      now = target;
      await Promise.resolve();
      await Promise.resolve();
    },
    restore() { globalThis.setTimeout = originalSet; globalThis.clearTimeout = originalClear; },
  };
}

function deferred() {
  let resolve;
  const promise = new Promise(r => { resolve = r; });
  return { promise, resolve };
}

test('cadence changes take effect on next timer; ticks stay single-flight', async () => {
  const clock = fakeClock();
  try {
    const calls = [];
    const gates = [];
    let active = 0;
    let maxActive = 0;
    const scheduler = createPlayScheduler({
      cadenceMs: 250,
      refresh: async () => [{ session_id: 's', revision: String(calls.length) }],
      step: async (_id, revision) => {
        active++;
        maxActive = Math.max(maxActive, active);
        calls.push({ at: clock.now, revision });
        const gate = deferred();
        gates.push(gate);
        await gate.promise;
        active--;
      },
    });
    scheduler.start('s', error => { throw error; });
    await clock.tick(249);
    assert.equal(calls.length, 0);
    await clock.tick(1);
    assert.equal(calls.length, 1);
    scheduler.setCadence(40);
    await clock.tick(500);
    assert.equal(calls.length, 1, 'must not overlap while step unresolved');
    gates[0].resolve();
    await clock.tick(0);
    await clock.tick(39);
    assert.equal(calls.length, 1);
    await clock.tick(1);
    assert.equal(calls.length, 2, 'new cadence applies after active tick drains');
    assert.equal(maxActive, 1);
    const stopping = scheduler.stop();
    gates[1].resolve();
    await stopping;
    assert.equal(scheduler.running, false);
    await clock.tick(1000);
    assert.equal(calls.length, 2, 'stop prevents later ticks');
  } finally { clock.restore(); }
});

test('pause waits for active tick before resolving', async () => {
  const clock = fakeClock();
  try {
    const gate = deferred();
    let completed = false;
    const scheduler = createPlayScheduler({ cadenceMs: 10, refresh: async () => [{ session_id: 's', revision: 'r' }], step: async () => { await gate.promise; completed = true; } });
    scheduler.start('s', error => { throw error; });
    await clock.tick(10);
    let drained = false;
    const pause = scheduler.stop().then(() => { drained = true; });
    await Promise.resolve();
    assert.equal(drained, false);
    gate.resolve();
    await pause;
    assert.equal(completed, true);
    assert.equal(drained, true);
  } finally { clock.restore(); }
});
