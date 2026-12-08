package controlplane

import (
	"encoding/json"
	"math"
	"reflect"
	"testing"
)

func jsonEqual(a, b any) bool { return reflect.DeepEqual(a, b) }

func jobStartRequest(sessionID string, revision, ticks uint64) map[string]any {
	q, _ := jobStartRequestChecked(sessionID, revision, ticks, "test")
	return q
}

func jobIDRequest(command string, id uint64) map[string]any {
	q, _ := jobIDRequestChecked(command, id, "test")
	return q
}

func TestJobRequestsWireEnvelopes(t *testing.T) {
	tests := []struct {
		name string
		got  map[string]any
		want string
	}{
		{"start", jobStartRequest("s12", 7, 3), `{"schema_version":1,"request_id":"test","actor":"go-client","session_id":"s12","expected_revision":7,"command":{"type":"job_start","ticks":3}}`},
		{"status", jobIDRequest("job_status", 42), `{"schema_version":1,"request_id":"test","actor":"go-client","command":{"type":"job_status","job_id":42}}`},
		{"cancel", jobIDRequest("job_cancel", 42), `{"schema_version":1,"request_id":"test","actor":"go-client","command":{"type":"job_cancel","job_id":42}}`},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			b, err := json.Marshal(tc.got)
			if err != nil {
				t.Fatal(err)
			}
			var got any
			_ = json.Unmarshal(b, &got)
			var want any
			_ = json.Unmarshal([]byte(tc.want), &want)
			if !jsonEqual(got, want) {
				t.Fatalf("envelope mismatch: %s", b)
			}
		})
	}
}

func TestJobStartRejectsIllegalInputs(t *testing.T) {
	for _, tc := range []struct {
		id         string
		rev, ticks uint64
	}{
		{"bad", 1, 1}, {"s0", 1, 1}, {"s01", 1, 1}, {"s1", 0, 1}, {"s1", MaxSafeRevision + 1, 1}, {"s1", 1, 0}, {"s1", 1, MaxJobTicks + 1},
	} {
		if _, err := jobStartRequestChecked(tc.id, tc.rev, tc.ticks, "test"); err == nil {
			t.Errorf("accepted id=%q rev=%d ticks=%d", tc.id, tc.rev, tc.ticks)
		}
	}
	if _, err := jobIDRequestChecked("job_status", 0, "test"); err == nil {
		t.Error("accepted zero job ID")
	}
}

func TestJobResultParsesNamedStatuses(t *testing.T) {
	for _, status := range []string{"RUNNING", "CANCEL_REQUESTED", "SUCCEEDED", "CANCELLED", "FAILED"} {
		data := json.RawMessage(`{"job_id":9,"state":"` + status + `","target_ticks":"5","confirmed_ticks":"2","start_revision":3}`)
		got, err := parseJob(data)
		if err != nil {
			t.Fatalf("%s: %v", status, err)
		}
		if string(got.State) != status {
			t.Fatalf("got %q want %q", got.State, status)
		}
	}
	for _, status := range []string{"CANCELLING", "BOGUS", ""} {
		if _, err := parseJob(json.RawMessage(`{"job_id":9,"state":"` + status + `"}`)); err == nil {
			t.Errorf("accepted status %q", status)
		}
	}
}

func TestJobIDUint64Boundary(t *testing.T) {
	if _, err := jobIDRequestChecked("job_status", math.MaxUint64, "test"); err != nil {
		t.Fatal(err)
	}
}
