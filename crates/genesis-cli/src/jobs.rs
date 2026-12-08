//! In-memory lifecycle state for bounded asynchronous daemon jobs.
//!
//! Intended daemon integration points: call `start` when accepting a bounded
//! `session_run`, `confirm_progress` only for committed engine ticks,
//! `request_cancel` to latch cancellation, and `finish` at terminal completion.
//! Current serialized dispatch lives in `daemon.rs`'s `serve` branch: the
//! `Owner::apply_interruptible` loop and `VecDeque`/`mpsc` queue (roughly lines
//! 389–460). It serializes one command at a time. This module does not create
//! worker threads or persist credentials/tokens.

use std::collections::{HashMap, VecDeque};

pub type JobId = u64;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JobState {
    Running,
    CancelRequested,
    Succeeded,
    Cancelled,
    Failed(String),
}
impl JobState {
    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Succeeded | Self::Cancelled | Self::Failed(_))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Job {
    pub id: JobId,
    pub gpu_id: String,
    pub session_id: String,
    pub start_revision: u64,
    pub target_ticks: u64,
    /// Only committed engine progress belongs here.
    pub confirmed_ticks: u64,
    pub cancel_requested: bool,
    pub state: JobState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartError {
    GpuBusy,
    InvalidTarget,
    IdExhausted,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpdateError {
    UnknownJob,
    Terminal,
    ProgressOutOfRange,
    InvalidTransition,
}

/// Tracks active GPU ownership and retains at most `retention` completed jobs.
pub struct JobRegistry {
    next_id: JobId,
    retention: usize,
    jobs: HashMap<JobId, Job>,
    active_gpu: HashMap<String, JobId>,
    completed: VecDeque<JobId>,
}
impl JobRegistry {
    pub fn new(retention: usize) -> Self {
        Self {
            next_id: 1,
            retention,
            jobs: HashMap::new(),
            active_gpu: HashMap::new(),
            completed: VecDeque::new(),
        }
    }
    pub fn start(
        &mut self,
        gpu_id: impl Into<String>,
        session_id: impl Into<String>,
        start_revision: u64,
        target_ticks: u64,
    ) -> Result<Job, StartError> {
        let gpu_id = gpu_id.into();
        if target_ticks == 0 {
            return Err(StartError::InvalidTarget);
        }
        if self.active_gpu.contains_key(&gpu_id) {
            return Err(StartError::GpuBusy);
        }
        let id = self.next_id;
        self.next_id = id.checked_add(1).ok_or(StartError::IdExhausted)?;
        let job = Job {
            id,
            gpu_id: gpu_id.clone(),
            session_id: session_id.into(),
            start_revision,
            target_ticks,
            confirmed_ticks: 0,
            cancel_requested: false,
            state: JobState::Running,
        };
        self.active_gpu.insert(gpu_id, id);
        self.jobs.insert(id, job.clone());
        Ok(job)
    }
    pub fn get(&self, id: JobId) -> Option<&Job> {
        self.jobs.get(&id)
    }
    pub fn active_on(&self, gpu_id: &str) -> Option<&Job> {
        self.active_gpu.get(gpu_id).and_then(|id| self.jobs.get(id))
    }

    pub fn confirm_progress(&mut self, id: JobId, confirmed_ticks: u64) -> Result<(), UpdateError> {
        let job = self.jobs.get_mut(&id).ok_or(UpdateError::UnknownJob)?;
        if job.state.is_terminal() {
            return Err(UpdateError::Terminal);
        }
        if confirmed_ticks < job.confirmed_ticks || confirmed_ticks > job.target_ticks {
            return Err(UpdateError::ProgressOutOfRange);
        }
        job.confirmed_ticks = confirmed_ticks;
        Ok(())
    }
    pub fn request_cancel(&mut self, id: JobId) -> Result<(), UpdateError> {
        let job = self.jobs.get_mut(&id).ok_or(UpdateError::UnknownJob)?;
        if job.state.is_terminal() {
            return Err(UpdateError::Terminal);
        }
        job.cancel_requested = true;
        job.state = JobState::CancelRequested;
        Ok(())
    }
    pub fn finish(&mut self, id: JobId, terminal: JobState) -> Result<(), UpdateError> {
        if !terminal.is_terminal() {
            return Err(UpdateError::InvalidTransition);
        }
        let job = self.jobs.get_mut(&id).ok_or(UpdateError::UnknownJob)?;
        if job.state.is_terminal() {
            return Err(UpdateError::Terminal);
        }
        if matches!(terminal, JobState::Succeeded) && job.confirmed_ticks != job.target_ticks {
            return Err(UpdateError::InvalidTransition);
        }
        let gpu_id = job.gpu_id.clone();
        job.state = terminal;
        self.active_gpu.remove(&gpu_id);
        self.completed.push_back(id);
        while self.completed.len() > self.retention {
            if let Some(expired) = self.completed.pop_front() {
                self.jobs.remove(&expired);
            }
        }
        Ok(())
    }
}

use genesis_core::command::{Command, Request, SCHEMA_VERSION};
use genesis_engine::session::Owner;
use serde_json::{Value, json};

pub enum DaemonRequest {
    Simulation(Box<Request<Command>>),
    Job(Request<JobCommand>),
}

impl DaemonRequest {
    pub fn parse(value: Value) -> Result<Self, serde_json::Error> {
        match value["command"]["type"].as_str() {
            Some("job_start" | "job_status" | "job_cancel") => {
                serde_json::from_value(value).map(Self::Job)
            }
            _ => serde_json::from_value(value).map(Self::Simulation),
        }
    }
}

#[derive(serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
#[allow(clippy::enum_variant_names)] // Wire names are explicitly scoped to daemon jobs.
pub enum JobCommand {
    JobStart { ticks: u64 },
    JobStatus { job_id: JobId },
    JobCancel { job_id: JobId },
}

pub fn reply_error(id: &str, code: &str, message: &str) -> Value {
    json!({"schema_version":SCHEMA_VERSION,"request_id":id,"ok":false,"warnings":[],
        "error":{"code":code,"message":message,"retryable":code=="BUSY","details":null}})
}

pub struct DaemonJobs {
    registry: JobRegistry,
    next_step: Option<Request<Command>>,
}

impl DaemonJobs {
    const DEVICE: &str = "cuda:0";

    pub fn new() -> Self {
        Self {
            registry: JobRegistry::new(64),
            next_step: None,
        }
    }

    pub fn active(&self) -> bool {
        self.next_step.is_some()
    }

    pub fn owns(&self, sid: Option<&str>) -> bool {
        self.next_step
            .as_ref()
            .is_some_and(|q| q.session_id.as_deref() == sid)
    }

    pub fn handle(&mut self, owner: &mut Owner, q: Request<JobCommand>) -> Value {
        let fail = |code, message| reply_error(&q.request_id, code, message);
        if q.schema_version != SCHEMA_VERSION
            || q.request_id.is_empty()
            || q.actor.as_deref() == Some("")
        {
            return fail("INVALID_ARGUMENT", "invalid job request envelope");
        }
        let id = match q.command {
            JobCommand::JobStart { ticks } => {
                let mut work = Request {
                    schema_version: q.schema_version,
                    request_id: q.request_id.clone(),
                    actor: q.actor.clone(),
                    session_id: q.session_id.clone(),
                    expected_revision: q.expected_revision,
                    command: Command::Step { ticks },
                };
                if work.validate().is_err() {
                    return fail("INVALID_ARGUMENT", "invalid job start arguments");
                }
                if self.active() {
                    return fail("BUSY", "another GPU job is active");
                }
                let state = owner.apply(Request {
                    command: Command::Status,
                    expected_revision: None,
                    ..work.clone()
                });
                if !state.ok {
                    return json!(state);
                }
                if state.revision != work.expected_revision {
                    return fail("CONFLICT", "session revision changed");
                }
                if !matches!(
                    state.data.as_ref().and_then(|d| d["state"].as_str()),
                    Some("READY" | "PAUSED")
                ) {
                    return fail("INVALID_ARGUMENT", "session is not ready or paused");
                }
                let Ok(job) = self.registry.start(
                    Self::DEVICE,
                    work.session_id.as_deref().unwrap(),
                    state.revision.unwrap(),
                    ticks,
                ) else {
                    return fail("INTERNAL", "could not register job");
                };
                work.command = Command::Step { ticks: 1 };
                self.next_step = Some(work);
                job.id
            }
            JobCommand::JobStatus { job_id } | JobCommand::JobCancel { job_id } => {
                let cancel = matches!(q.command, JobCommand::JobCancel { .. });
                if q.session_id.is_some()
                    || q.expected_revision.is_some()
                    || job_id == 0
                    || (cancel && q.actor.is_none())
                {
                    return fail(
                        "INVALID_ARGUMENT",
                        "invalid job lookup or cancellation arguments",
                    );
                }
                let Some(job) = self.registry.get(job_id) else {
                    return fail("UNKNOWN_JOB", "unknown job ID");
                };
                if cancel && !job.state.is_terminal() {
                    self.registry
                        .request_cancel(job_id)
                        .expect("registered running job");
                    self.registry
                        .finish(job_id, JobState::Cancelled)
                        .expect("accepted cancellation at tick boundary");
                    self.next_step = None;
                }
                job_id
            }
        };
        let job = self.registry.get(id).expect("registered job");
        let (state, error) = match &job.state {
            JobState::Running => ("RUNNING", None),
            JobState::CancelRequested => ("CANCEL_REQUESTED", None),
            JobState::Succeeded => ("SUCCEEDED", None),
            JobState::Cancelled => ("CANCELLED", None),
            JobState::Failed(error) => ("FAILED", Some(error)),
        };
        json!({"schema_version":SCHEMA_VERSION,"request_id":q.request_id,"ok":true,"warnings":[],"data":{
            "job_id": id.to_string(), "session_id":job.session_id,"state":state,"error":error,
            "target_ticks":job.target_ticks,"confirmed_ticks":job.confirmed_ticks,"start_revision":job.start_revision}})
    }

    pub fn advance(&mut self, owner: &mut Owner) {
        let Some(mut q) = self.next_step.take() else {
            return;
        };
        let job = self
            .registry
            .active_on(Self::DEVICE)
            .expect("active job for pending step");
        let (id, prior, target) = (job.id, job.confirmed_ticks, job.target_ticks);
        q.request_id = format!("job-{id}-{}", prior + 1);
        let result = owner.apply(q.clone());
        if !result.ok
            || result
                .data
                .as_ref()
                .and_then(|d| d["committed_ticks"].as_str())
                != Some("1")
        {
            let error = result.error.map_or_else(
                || "step did not confirm one committed tick".into(),
                |e| e.message,
            );
            self.registry
                .finish(id, JobState::Failed(error))
                .expect("active job can fail");
            return;
        }
        self.registry
            .confirm_progress(id, prior + 1)
            .expect("one bounded committed tick");
        if prior + 1 == target {
            self.registry
                .finish(id, JobState::Succeeded)
                .expect("target confirmed");
        } else {
            q.expected_revision = result.revision;
            self.next_step = Some(q);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn accepts_one_job_per_gpu_and_rejects_second_active_job() {
        let mut jobs = JobRegistry::new(2);
        let first = jobs.start("gpu0", "session-a", 7, 100).unwrap();
        assert_eq!(first.start_revision, 7);
        assert_eq!(
            jobs.start("gpu0", "session-b", 3, 5),
            Err(StartError::GpuBusy)
        );
        assert!(jobs.start("gpu1", "session-b", 3, 5).is_ok());
    }
    #[test]
    fn progress_is_confirmed_monotonic_bounded_and_success_needs_target() {
        let mut jobs = JobRegistry::new(2);
        let job = jobs.start("gpu0", "s", 12, 9).unwrap();
        assert_eq!(
            jobs.finish(job.id, JobState::Succeeded),
            Err(UpdateError::InvalidTransition)
        );
        jobs.confirm_progress(job.id, 4).unwrap();
        assert_eq!(
            jobs.confirm_progress(job.id, 3),
            Err(UpdateError::ProgressOutOfRange)
        );
        assert_eq!(
            jobs.confirm_progress(job.id, 10),
            Err(UpdateError::ProgressOutOfRange)
        );
        jobs.confirm_progress(job.id, 9).unwrap();
        jobs.finish(job.id, JobState::Succeeded).unwrap();
        assert_eq!(jobs.get(job.id).unwrap().state, JobState::Succeeded);
        assert!(jobs.active_on("gpu0").is_none());
    }
    #[test]
    fn cancellation_stays_active_until_terminal_and_retention_is_bounded() {
        let mut jobs = JobRegistry::new(1);
        let first = jobs.start("gpu", "s1", 1, 2).unwrap();
        jobs.request_cancel(first.id).unwrap();
        assert!(jobs.get(first.id).unwrap().cancel_requested);
        assert_eq!(jobs.start("gpu", "s2", 2, 1), Err(StartError::GpuBusy));
        jobs.finish(first.id, JobState::Cancelled).unwrap();
        let second = jobs.start("gpu", "s2", 2, 1).unwrap();
        jobs.confirm_progress(second.id, 1).unwrap();
        jobs.finish(second.id, JobState::Succeeded).unwrap();
        assert!(jobs.get(first.id).is_none());
        assert_eq!(jobs.get(second.id).unwrap().state, JobState::Succeeded);
    }
    #[test]
    fn rejects_zero_target_and_terminal_mutations() {
        let mut jobs = JobRegistry::new(1);
        assert_eq!(jobs.start("gpu", "s", 0, 0), Err(StartError::InvalidTarget));
        let job = jobs.start("gpu", "s", 0, 1).unwrap();
        jobs.finish(job.id, JobState::Failed("worker error".into()))
            .unwrap();
        assert_eq!(jobs.confirm_progress(job.id, 0), Err(UpdateError::Terminal));
        assert_eq!(jobs.request_cancel(job.id), Err(UpdateError::Terminal));
        assert_eq!(
            jobs.get(job.id).unwrap().state,
            JobState::Failed("worker error".into())
        );
    }

    #[test]
    fn zero_retention_evicts_terminal_job_and_reports_unknown() {
        let mut jobs = JobRegistry::new(0);
        let job = jobs.start("gpu", "s", 0, 1).unwrap();
        jobs.finish(job.id, JobState::Cancelled).unwrap();
        assert!(jobs.get(job.id).is_none());
        assert_eq!(
            jobs.confirm_progress(job.id, 0),
            Err(UpdateError::UnknownJob)
        );
        assert_eq!(jobs.request_cancel(job.id), Err(UpdateError::UnknownJob));
    }

    #[test]
    fn daemon_can_poll_state_and_cancel_until_worker_finishes() {
        let mut jobs = JobRegistry::new(2);
        let job = jobs.start("gpu", "session", 8, 3).unwrap();
        assert_eq!(jobs.active_on("gpu").unwrap().id, job.id);
        jobs.confirm_progress(job.id, 2).unwrap();
        jobs.request_cancel(job.id).unwrap();
        assert_eq!(jobs.get(job.id).unwrap().confirmed_ticks, 2);
        assert_eq!(jobs.get(job.id).unwrap().state, JobState::CancelRequested);
        assert_eq!(jobs.active_on("gpu").unwrap().id, job.id);
        jobs.finish(job.id, JobState::Cancelled).unwrap();
        assert!(jobs.active_on("gpu").is_none());
        assert_eq!(jobs.get(job.id).unwrap().state, JobState::Cancelled);
    }
}
