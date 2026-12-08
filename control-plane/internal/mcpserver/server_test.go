package mcpserver

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

type fixture struct{ calls int }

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
