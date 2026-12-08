package controlplane

import (
	"context"
	"encoding/json"
	"errors"

	"strconv"
	"strings"
	"time"
)

// MaxJobTicks matches Rust's MAX_STEP_TICKS bound.
const MaxJobTicks uint64 = 1_000_000

// JobState is a named daemon-owned lifecycle status.
type JobState string

const (
	JobRunning         JobState = "RUNNING"
	JobCancelRequested JobState = "CANCEL_REQUESTED"
	JobSucceeded       JobState = "SUCCEEDED"
	JobCancelled       JobState = "CANCELLED"
	JobFailed          JobState = "FAILED"
)

type Job struct {
	ID             uint64   `json:"job_id,string"`
	SessionID      string   `json:"session_id"`
	State          JobState `json:"state"`
	Error          *string  `json:"error"`
	TargetTicks    uint64   `json:"target_ticks,string"`
	ConfirmedTicks uint64   `json:"confirmed_ticks,string"`
	StartRevision  uint64   `json:"start_revision"`
}

// JobStart submits exactly one request. Timeout only bounds this exchange; it does not cancel daemon work.
func (c *Client) JobStart(ctx context.Context, sessionID string, expectedRevision, ticks uint64) (Job, error) {
	q, err := jobStartRequestChecked(sessionID, expectedRevision, ticks, "")
	if err != nil {
		return Job{}, err
	}
	return c.jobCall(ctx, q)
}

// JobStatus reads daemon-owned job state by exact uint64 ID.
func (c *Client) JobStatus(ctx context.Context, id uint64) (Job, error) {
	q, err := jobIDRequestChecked("job_status", id, "")
	if err != nil {
		return Job{}, err
	}
	return c.jobCall(ctx, q)
}

// JobCancel requests cooperative cancellation; it is a distinct single request.
func (c *Client) JobCancel(ctx context.Context, id uint64) (Job, error) {
	q, err := jobIDRequestChecked("job_cancel", id, "")
	if err != nil {
		return Job{}, err
	}
	return c.jobCall(ctx, q)
}

func (c *Client) jobCall(ctx context.Context, q map[string]any) (Job, error) {
	b, err := c.call(ctx, q)
	if err != nil {
		return Job{}, err
	}
	var envelope struct {
		Data json.RawMessage `json:"data"`
	}
	if err := json.Unmarshal(b, &envelope); err != nil || len(envelope.Data) == 0 {
		return Job{}, errors.New("invalid daemon job response")
	}
	return parseJob(envelope.Data)
}

func parseJob(data json.RawMessage) (Job, error) {
	var raw struct {
		ID        json.RawMessage `json:"job_id"`
		SessionID string          `json:"session_id"`
		State     JobState        `json:"state"`
		Error     *string         `json:"error"`
		Target    json.RawMessage `json:"target_ticks"`
		Confirmed json.RawMessage `json:"confirmed_ticks"`
		Revision  uint64          `json:"start_revision"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return Job{}, errors.New("invalid daemon job data")
	}
	id, err := wireUint(raw.ID)
	if err != nil || id == 0 {
		return Job{}, errors.New("invalid daemon job ID")
	}
	target, err := wireUint(raw.Target)
	if err != nil {
		return Job{}, errors.New("invalid daemon job target ticks")
	}
	confirmed, err := wireUint(raw.Confirmed)
	if err != nil || confirmed > target {
		return Job{}, errors.New("invalid daemon job confirmed ticks")
	}
	switch raw.State {
	case JobRunning, JobCancelRequested, JobSucceeded, JobCancelled, JobFailed:
	default:
		return Job{}, errors.New("invalid daemon job state")
	}
	if raw.Error != nil {
		message := "daemon job failed; inspect daemon status"
		raw.Error = &message
	}
	return Job{ID: id, SessionID: raw.SessionID, State: raw.State, Error: raw.Error, TargetTicks: target, ConfirmedTicks: confirmed, StartRevision: raw.Revision}, nil
}
func wireUint(raw json.RawMessage) (uint64, error) {
	if len(raw) == 0 {
		return 0, errors.New("missing unsigned integer")
	}
	var s string
	if raw[0] == '"' {
		if err := json.Unmarshal(raw, &s); err != nil {
			return 0, err
		}
	} else {
		s = string(raw)
	}
	if strings.TrimSpace(s) != s || s == "" || strings.HasPrefix(s, "+") || strings.HasPrefix(s, "-") {
		return 0, errors.New("invalid unsigned integer")
	}
	return strconv.ParseUint(s, 10, 64)
}
func jobStartRequestChecked(sessionID string, revision, ticks uint64, requestID string) (map[string]any, error) {
	if len(sessionID) < 2 || len(sessionID) > 21 || sessionID[0] != 's' {
		return nil, errors.New("requires canonical positive session ID")
	}
	n, err := strconv.ParseUint(sessionID[1:], 10, 64)
	if err != nil || n == 0 || strconv.FormatUint(n, 10) != sessionID[1:] {
		return nil, errors.New("requires canonical positive session ID")
	}
	if revision == 0 || revision > MaxSafeRevision {
		return nil, errors.New("expected revision outside the supported range")
	}
	if ticks == 0 || ticks > MaxJobTicks {
		return nil, errors.New("ticks outside the supported job range")
	}
	q, err := makeRequest("status", sessionID, requestID, time.Time{})
	if err != nil {
		return nil, err
	}
	q["actor"] = "go-client"
	q["expected_revision"] = revision
	q["command"] = map[string]any{"type": "job_start", "ticks": ticks}
	return q, nil
}
func jobIDRequestChecked(command string, id uint64, requestID string) (map[string]any, error) {
	if command != "job_status" && command != "job_cancel" {
		return nil, errors.New("unsupported job command")
	}
	if id == 0 {
		return nil, errors.New("job ID must be positive")
	}
	q, err := makeRequest("list", "", requestID, time.Time{})
	if err != nil {
		return nil, err
	}
	q["actor"] = "go-client"
	q["command"] = map[string]any{"type": command, "job_id": id}
	return q, nil
}
