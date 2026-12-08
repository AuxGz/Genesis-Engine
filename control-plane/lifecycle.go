package controlplane

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"strings"
	"time"
)

const MaxCreateConfigBytes = 64 << 10

// Create submits one bounded JSON object; Rust remains responsible for domain validation.
func (c *Client) Create(ctx context.Context, config json.RawMessage) (json.RawMessage, error) {
	q, err := createRequest(config, "")
	if err != nil {
		return nil, err
	}
	return c.call(ctx, q)
}

// Close makes one revision-checked attempt. Do not retry ambiguous outcomes.
func (c *Client) CloseSession(ctx context.Context, id string, revision uint64) (json.RawMessage, error) {
	q, err := closeRequest(id, revision, "")
	if err != nil {
		return nil, err
	}
	return c.call(ctx, q)
}

// CheckpointSave performs one revision-checked save attempt. Do not retry ambiguous outcomes.
func (c *Client) CheckpointSave(ctx context.Context, id string, revision uint64, name string) (json.RawMessage, error) {
	q, err := checkpointRequest("save", id, revision, name, "")
	if err != nil {
		return nil, err
	}
	return c.call(ctx, q)
}

// CheckpointRestore performs one restore attempt using one trusted checkpoint basename.
func (c *Client) CheckpointRestore(ctx context.Context, name string) (json.RawMessage, error) {
	q, err := checkpointRequest("restore", "", 0, name, "")
	if err != nil {
		return nil, err
	}
	return c.call(ctx, q)
}

func createRequest(config json.RawMessage, requestID string) (map[string]any, error) {
	if len(config) == 0 || len(config) > MaxCreateConfigBytes {
		return nil, errors.New("create config outside allowed byte bounds")
	}
	obj := bytes.TrimSpace(config)
	if len(obj) == 0 || obj[0] != '{' || !json.Valid(obj) {
		return nil, errors.New("create config must be a JSON object")
	}
	q, err := makeRequest("list", "", requestID, time.Time{})
	if err != nil {
		return nil, err
	}
	q["command"] = map[string]any{"type": "create", "config": json.RawMessage(bytes.Clone(obj))}
	q["actor"] = "go-client"
	return q, nil
}

func closeRequest(id string, revision uint64, requestID string) (map[string]any, error) {
	if !validRevision(revision) {
		return nil, errors.New("expected revision outside the supported range")
	}
	q, err := makeRequest("status", id, requestID, time.Time{})
	if err != nil {
		return nil, err
	}
	q["command"] = map[string]any{"type": "close"}
	q["actor"] = "go-client"
	q["expected_revision"] = revision
	return q, nil
}

func checkpointRequest(action, id string, revision uint64, name, requestID string) (map[string]any, error) {
	if !validCheckpointName(name) {
		return nil, errors.New("invalid checkpoint name")
	}
	if action != "save" && action != "restore" {
		return nil, errors.New("unsupported checkpoint action")
	}
	var q map[string]any
	var err error
	if action == "save" {
		if !validRevision(revision) {
			return nil, errors.New("expected revision outside the supported range")
		}
		q, err = makeRequest("status", id, requestID, time.Time{})
		if err == nil {
			q["expected_revision"] = revision
		}
	} else {
		q, err = makeRequest("list", "", requestID, time.Time{})
	}
	if err != nil {
		return nil, err
	}
	q["command"] = map[string]any{"type": "checkpoint_" + action, "name": name}
	q["actor"] = "go-client"
	return q, nil
}

func validRevision(revision uint64) bool { return revision > 0 && revision <= MaxSafeRevision }

func validCheckpointName(name string) bool {
	b := []byte(name)
	if len(b) == 0 || len(b) > 128 || !asciiAlnum(b[len(b)-1]) ||
		!(asciiAlnum(b[0]) || b[0] == '_' || b[0] == '-') {
		return false
	}
	for _, c := range b {
		if !(asciiAlnum(c) || c == '_' || c == '-' || c == '.') {
			return false
		}
	}
	upper := strings.ToUpper(strings.Split(name, ".")[0])
	if upper == "CON" || upper == "PRN" || upper == "AUX" || upper == "NUL" {
		return false
	}
	for _, prefix := range []string{"COM", "LPT"} {
		if strings.HasPrefix(upper, prefix) && len(upper) == 4 && upper[3] >= '1' && upper[3] <= '9' {
			return false
		}
	}
	return true
}

func asciiAlnum(c byte) bool {
	return c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9'
}
