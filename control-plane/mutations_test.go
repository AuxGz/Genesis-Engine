package controlplane

import (
	"encoding/json"
	"testing"
)

func TestMutationEnvelope(t *testing.T) {
	for _, tc := range []struct {
		command string
		ticks   uint64
		want    string
	}{
		{"step", 3, `{"actor":"go-client","command":{"ticks":3,"type":"step"},"expected_revision":7,"request_id":"r1","schema_version":1,"session_id":"s1"}`},
		{"pause", 0, `{"actor":"go-client","command":{"type":"pause"},"expected_revision":7,"request_id":"r1","schema_version":1,"session_id":"s1"}`},
	} {
		q, err := mutationRequest(tc.command, "s1", 7, tc.ticks, "r1")
		if err != nil {
			t.Fatal(err)
		}
		body, err := json.Marshal(q)
		if err != nil || string(body) != tc.want {
			t.Fatalf("wrong %s request: %s", tc.command, body)
		}
	}
}

func TestMutationRequestRejectsInvalidInput(t *testing.T) {
	for _, tc := range []struct {
		command, id string
		rev, ticks  uint64
	}{
		{"step", "s01", 1, 1}, {"step", "s18446744073709551616", 1, 1},
		{"step", "s1", 0, 1}, {"step", "s1", 9_007_199_254_740_992, 1},
		{"step", "s1", 1, 0}, {"step", "s1", 1, 101},
		{"pause", "s1", 1, 1}, {"close", "s1", 1, 0},
	} {
		if _, err := mutationRequest(tc.command, tc.id, tc.rev, tc.ticks, "r1"); err == nil {
			t.Errorf("accepted invalid %s mutation", tc.command)
		}
	}
}
