import { invoke } from '@tauri-apps/api/core';

/** Typed, daemon-authoritative session status returned by native host. */
export async function readSessions(): Promise<SessionStatus[]> {
  return invoke<SessionStatus[]>('read_sessions');
}

/** Advance exactly one tick using status snapshot's session ID and revision. */
export async function stepSession(sessionId: string, expectedRevision: string): Promise<void> {
  return invoke<void>('step_session', { sessionId, expectedRevision });
}

/** Pause the authoritative session using its observed revision. */
export async function pauseSession(sessionId: string, expectedRevision: string): Promise<void> {
  return invoke<void>('pause_session', { sessionId, expectedRevision });
}
export type JobStatus = { job_id: string; session_id: string; state: string; target_ticks: number; confirmed_ticks: number };
export async function startSessionJob(sessionId: string, expectedRevision: string, ticks: string): Promise<JobStatus> { return invoke<JobStatus>('start_session_job', { sessionId, expectedRevision, ticks }); }
export async function readSessionJob(jobId: string): Promise<JobStatus> { return invoke<JobStatus>('read_session_job', { jobId }); }
export async function cancelSessionJob(jobId: string): Promise<JobStatus> { return invoke<JobStatus>('cancel_session_job', { jobId }); }

/** Save named checkpoint through the fixed local CLI command. */
export async function saveCheckpoint(sessionId: string, expectedRevision: string, name: string): Promise<void> {
  return invoke<void>('save_checkpoint', { sessionId, expectedRevision, name });
}

/** Restore named checkpoint as explicitly requested by user. */
export async function restoreCheckpoint(name: string): Promise<SessionStatus> {
  return invoke<SessionStatus>('restore_checkpoint', { name });
}

export type SessionStatus = {
  session_id: string;
  state: 'READY' | 'RUNNING' | 'PAUSED' | 'FAILED' | 'CLOSED';
  tick: string;
  revision: string;
};

export type SessionConnection =
  | { state: 'disconnected'; reason: string }
  | { state: 'connected'; session: SessionStatus };

/** Honest initial state; never implies that a simulation exists. */
export const initialConnection: SessionConnection = {
  state: 'disconnected',
  reason: 'Native session connection is not available yet.'
};
