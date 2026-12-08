package mcpserver

import (
	"context"
	"encoding/json"
	"testing"

	cp "genesis/control-plane"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

type fixture struct{ calls int }

func (f *fixture) JobStart(context.Context, string, uint64, uint64) (cp.Job, error) {
	f.calls++
	return cp.Job{ID: ^uint64(0), State: cp.JobRunning}, nil
}
func (f *fixture) JobStatus(_ context.Context, id uint64) (cp.Job, error) {
	f.calls++
	return cp.Job{ID: id, State: cp.JobRunning}, nil
}
func (f *fixture) JobCancel(_ context.Context, id uint64) (cp.Job, error) {
	f.calls++
	return cp.Job{ID: id, State: cp.JobCancelled}, nil
}

func TestJobToolsRequireExplicitOptIn(t *testing.T) {
	for _, tc := range []struct {
		name string
		want int
	}{{"default", 2}, {"mutations", 4}, {"jobs", 7}} {
		f := &fixture{}
		var srv *mcp.Server
		switch tc.name {
		case "mutations":
			srv = NewWithMutations(func(context.Context) (Reader, func(), error) { return f, func() {}, nil }).MCP()
		case "jobs":
			srv = NewWithJobs(func(context.Context) (Reader, func(), error) { return f, func() {}, nil }).MCP()
		default:
			srv = New(func(context.Context) (Reader, func(), error) { return f, func() {}, nil }).MCP()
		}
		client := mcp.NewClient(&mcp.Implementation{Name: "test"}, nil)
		a, b := mcp.NewInMemoryTransports()
		ss, err := srv.Connect(context.Background(), a, nil)
		if err != nil {
			t.Fatal(err)
		}
		cs, err := client.Connect(context.Background(), b, nil)
		if err != nil {
			t.Fatal(err)
		}
		tools, err := cs.ListTools(context.Background(), &mcp.ListToolsParams{})
		if err != nil {
			t.Fatal(err)
		}
		if len(tools.Tools) != tc.want {
			t.Fatalf("%s tools=%d want %d", tc.name, len(tools.Tools), tc.want)
		}
		cs.Close()
		ss.Close()
	}
}

func TestJobArgumentsAreCanonicalAndSafe(t *testing.T) {
	f := &fixture{}
	srv := NewWithJobs(func(context.Context) (Reader, func(), error) { return f, func() {}, nil }).MCP()
	client := mcp.NewClient(&mcp.Implementation{Name: "test"}, nil)
	a, b := mcp.NewInMemoryTransports()
	ss, _ := srv.Connect(context.Background(), a, nil)
	cs, _ := client.Connect(context.Background(), b, nil)
	defer ss.Close()
	defer cs.Close()
	for _, args := range []map[string]any{{"session_id": "s1", "expected_revision": 1, "ticks": 1.5}, {"session_id": "s1", "expected_revision": 1, "ticks": 1, "extra": true}, {"job_id": "01"}, {"job_id": 1}, {"job_id": "18446744073709551616"}} {
		name := "session_job_start"
		if _, ok := args["job_id"]; ok {
			name = "session_job_status"
		}
		res, err := cs.CallTool(context.Background(), &mcp.CallToolParams{Name: name, Arguments: args})
		if err != nil || res == nil || !res.IsError {
			t.Fatalf("accepted invalid %s args %#v", name, args)
		}
	}
	if f.calls != 0 {
		t.Fatalf("invalid args reached daemon %d times", f.calls)
	}
	res, err := cs.CallTool(context.Background(), &mcp.CallToolParams{Name: "session_job_status", Arguments: map[string]any{"job_id": "18446744073709551615"}})
	if err != nil || res == nil || res.IsError || f.calls != 1 {
		t.Fatal("valid uint64 job ID did not reach client")
	}
	var decoded struct {
		Result cp.Job `json:"result"`
	}
	encoded, err := json.Marshal(res.StructuredContent)
	if err != nil || json.Unmarshal(encoded, &decoded) != nil || decoded.Result.ID != ^uint64(0) {
		t.Fatal("job ID lost precision")
	}
}

func (f *fixture) List(context.Context) (json.RawMessage, error) {
	f.calls++
	return json.RawMessage(`{"ok":true,"items":[]}`), nil
}
func (f *fixture) Status(_ context.Context, id string) (json.RawMessage, error) {
	f.calls++
	return json.RawMessage(`{"ok":true,"session_id":"` + id + `"}`), nil
}
func TestMCPHandshakeToolsAndValidation(t *testing.T) {
	f := &fixture{}
	srv := New(func(context.Context) (Reader, func(), error) { return f, func() {}, nil }).MCP()
	client := mcp.NewClient(&mcp.Implementation{Name: "test"}, nil)
	a, b := mcp.NewInMemoryTransports()
	ctx := context.Background()
	ss, err := srv.Connect(ctx, a, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer ss.Close()
	cs, err := client.Connect(ctx, b, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer cs.Close()
	tools, err := cs.ListTools(ctx, &mcp.ListToolsParams{})
	if err != nil {
		t.Fatal(err)
	}
	if len(tools.Tools) != 2 {
		t.Fatalf("tools=%d", len(tools.Tools))
	}
	if _, err = cs.CallTool(ctx, &mcp.CallToolParams{Name: "session_list"}); err != nil {
		t.Fatal(err)
	}
	before := f.calls
	res, callErr := cs.CallTool(ctx, &mcp.CallToolParams{Name: "session_status", Arguments: map[string]any{"session_id": "../s1"}})
	if callErr != nil || res == nil || !res.IsError {
		t.Fatal("invalid session not marked as tool error")
	}
	if f.calls != before {
		t.Fatal("invalid input reached daemon")
	}
	res, err = cs.CallTool(ctx, &mcp.CallToolParams{Name: "session_status", Arguments: map[string]any{"session_id": "s1", "extra": true}})
	if err != nil || res == nil || !res.IsError {
		t.Fatal("unknown field accepted")
	}
	if f.calls != before {
		t.Fatal("unknown field reached daemon")
	}
}
