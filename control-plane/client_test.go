package controlplane

import (
	"testing"
	"time"
)

func TestReadCommandsBuildExpectedEnvelope(t *testing.T) {
	for _, tc := range []struct {
		name string
		want map[string]any
	}{
		{"status", map[string]any{"type": "status"}},
		{"list", map[string]any{"type": "list"}},
	} {
		q, err := makeRequest(tc.name, "s1", "req", time.Now())
		if err != nil {
			t.Fatal(err)
		}
		cmd := q["command"].(map[string]any)
		if cmd["type"] != tc.want["type"] {
			t.Fatalf("%s: got %#v", tc.name, cmd)
		}
		if q["schema_version"] != 1 || (tc.name == "status" && q["session_id"] != "s1") || (tc.name == "list" && q["session_id"] != nil) {
			t.Fatalf("bad envelope: %#v", q)
		}
	}
}

func TestRejectsMalformedResponses(t *testing.T) {
	cases := []string{`{}`, `{"ok":true,"schema_version":1}`, `{"schema_version":1,"request_id":"x","ok":false,"error":{}}`}
	for _, raw := range cases {
		if _, err := parseResponse([]byte(raw), "x"); err == nil {
			t.Fatalf("accepted %s", raw)
		}
	}
}

func TestDisallowsMutationCommands(t *testing.T) {
	if _, err := makeRequest("step", "s1", "r1", time.Time{}); err == nil {
		t.Fatal("accepted mutation in read-only client")
	}
}
