package controlplane

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestCheckpointRequestContractAndBasenamePolicy(t *testing.T) {
	for _, tc := range []struct {
		name  string
		valid bool
	}{
		{"save_01.v1", true}, {"", false}, {"../escape", false}, {"CON.txt", false}, {strings.Repeat("a", 129), false},
	} {
		_, err := checkpointRequest("save", "s1", 7, tc.name, "request")
		if (err == nil) != tc.valid {
			t.Fatalf("name %q: err=%v", tc.name, err)
		}
	}
	q, err := checkpointRequest("save", "s1", 7, "save_01.v1", "request")
	if err != nil {
		t.Fatal(err)
	}
	b, _ := json.Marshal(q)
	want := `{"actor":"go-client","command":{"name":"save_01.v1","type":"checkpoint_save"},"expected_revision":7,"request_id":"request","schema_version":1,"session_id":"s1"}`
	if string(b) != want {
		t.Fatalf("request = %s", b)
	}
	q, err = checkpointRequest("restore", "", 0, "save_01.v1", "request")
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := q["expected_revision"]; ok {
		t.Fatal("restore must omit expected_revision")
	}
	if _, ok := q["session_id"]; ok {
		t.Fatal("restore must omit session_id")
	}
}

func TestCreateRequestRequiresBoundedJSONObject(t *testing.T) {
	for _, raw := range []string{`[]`, `null`, `"x"`, `{`, strings.Repeat(" ", maxFrame) + `{}`} {
		if _, err := createRequest(json.RawMessage(raw), "request"); err == nil {
			t.Fatalf("accepted %q", raw[:min(len(raw), 32)])
		}
	}
	q, err := createRequest(json.RawMessage(`{"dimension":2}`), "request")
	if err != nil {
		t.Fatal(err)
	}
	b, _ := json.Marshal(q)
	if !strings.Contains(string(b), `"type":"create"`) || !strings.Contains(string(b), `"actor":"go-client"`) {
		t.Fatalf("request = %s", b)
	}
}
