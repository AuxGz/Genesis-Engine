package controlplane

import (
	"context"
	"encoding/json"
	"errors"
	"time"
)

// MaxInteractiveTicks is a Go client policy, not the Rust engine's tick limit.
// It bounds synchronous work but cannot guarantee completion before the deadline.
const MaxInteractiveTicks uint64 = 100

// MaxSafeRevision matches the public Rust JSON integer contract.
const MaxSafeRevision uint64 = 9_007_199_254_740_991

// Step makes one authenticated attempt. After an ambiguous exchange failure,
// read the committed session before deciding whether to submit another mutation.
func (c *Client) Step(ctx context.Context, id string, revision, ticks uint64) (json.RawMessage, error) {
	return c.mutate(ctx, "step", id, revision, ticks)
}

// Pause makes one revision-checked attempt. It is not job cancellation.
func (c *Client) Pause(ctx context.Context, id string, revision uint64) (json.RawMessage, error) {
	return c.mutate(ctx, "pause", id, revision, 0)
}

func (c *Client) mutate(ctx context.Context, command, id string, revision, ticks uint64) (json.RawMessage, error) {
	q, err := mutationRequest(command, id, revision, ticks, "")
	if err != nil {
		return nil, err
	}
	return c.call(ctx, q)
}

func mutationRequest(command, id string, revision, ticks uint64, requestID string) (map[string]any, error) {
	if revision == 0 || revision > MaxSafeRevision {
		return nil, errors.New("expected revision outside the supported range")
	}
	var cmd map[string]any
	switch command {
	case "step":
		if ticks == 0 || ticks > MaxInteractiveTicks {
			return nil, errors.New("ticks outside the supported interactive range")
		}
		cmd = map[string]any{"type": "step", "ticks": ticks}
	case "pause":
		if ticks != 0 {
			return nil, errors.New("pause does not accept a tick count")
		}
		cmd = map[string]any{"type": "pause"}
	default:
		return nil, errors.New("unsupported mutation")
	}
	q, err := makeRequest("status", id, requestID, time.Time{})
	if err != nil {
		return nil, err
	}
	q["command"] = cmd
	q["actor"] = "go-client"
	q["expected_revision"] = revision
	return q, nil
}
