export type PlaySchedulerOptions = {
  cadenceMs: number;
  step: (sessionId: string, revision: string) => Promise<void>;
  refresh: () => Promise<{ session_id: string; revision: string }[]>;
};

/** Serial, one-tick scheduler. stop() prevents later scheduling; it cannot cancel active step. */
export function createPlayScheduler({ cadenceMs, step, refresh }: PlaySchedulerOptions) {
  if (!Number.isFinite(cadenceMs) || cadenceMs < 0) throw new RangeError('cadenceMs must be non-negative');
  let generation = 0;
  let lastRun = 0;
  let activeCadenceMs = cadenceMs;
  let pendingTimer: ReturnType<typeof setTimeout> | undefined;
  let inFlight: Promise<void> | undefined;

  return {
    get running() { return generation !== 0; },
    setCadence(cadence: number) {
      if (!Number.isFinite(cadence) || cadence < 0) throw new RangeError('cadenceMs must be non-negative');
      activeCadenceMs = cadence;
    },
    start(sessionId: string, onError: (error: unknown) => void) {
      if (generation !== 0 || inFlight !== undefined) return;
      const run = ++lastRun;
      generation = run;
      const schedule = () => {
        if (generation !== run) return;
        pendingTimer = setTimeout(() => {
          pendingTimer = undefined;
          inFlight = (async () => {
            try {
              const sessions = await refresh();
              if (generation !== run) return;
              const current = sessions.find(session => session.session_id === sessionId);
              if (!current) throw new Error('Playing session no longer exists');
              await step(sessionId, current.revision);
              if (generation !== run) return;
              schedule();
            } catch (error) {
              if (generation === run) {
                generation = 0;
                onError(error);
              }
            } finally {
              inFlight = undefined;
            }
          })();
        }, activeCadenceMs);
      };
      schedule();
    },
    async stop() {
      generation = 0;
      if (pendingTimer !== undefined) clearTimeout(pendingTimer);
      pendingTimer = undefined;
      await inFlight;
    }
  };
}
