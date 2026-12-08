package mcpserver

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"regexp"

	cp "genesis/control-plane"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

const MaxDaemonResponse = 64 << 10

// Reader is the narrow boundary for future typed read/write handlers.
type Reader interface {
	List(context.Context) (json.RawMessage, error)
	Status(context.Context, string) (json.RawMessage, error)
}
type OpenFunc func(context.Context) (Reader, func(), error)

type Writer interface {
	Step(context.Context, string, uint64, uint64) (json.RawMessage, error)
	Pause(context.Context, string, uint64) (json.RawMessage, error)
}

type Server struct {
	open           OpenFunc
	allowMutations bool
	allowJobs      bool
}

func New(open OpenFunc) *Server              { return &Server{open: open} }
func NewWithMutations(open OpenFunc) *Server { return &Server{open: open, allowMutations: true} }
func NewWithJobs(open OpenFunc) *Server {
	return &Server{open: open, allowMutations: true, allowJobs: true}
}
func (s *Server) MCP() *mcp.Server {
	server := mcp.NewServer(&mcp.Implementation{Name: "genesis-mcp", Version: "1.0.0"}, &mcp.ServerOptions{Capabilities: &mcp.ServerCapabilities{}})
	readOnly := &mcp.ToolAnnotations{ReadOnlyHint: true}
	mcp.AddTool(server, &mcp.Tool{Name: "session_list", Description: "List committed simulation sessions", Annotations: readOnly}, s.list)
	mcp.AddTool(server, &mcp.Tool{Name: "session_status", Description: "Read committed status for one session", Annotations: readOnly}, s.status)
	if s.allowMutations {
		mcp.AddTool(server, &mcp.Tool{Name: "session_step", Description: "Advance up to 100 ticks at an expected revision. On timeout read status before retrying.", Annotations: &mcp.ToolAnnotations{}}, s.step)
		mcp.AddTool(server, &mcp.Tool{Name: "session_pause", Description: "Pause at an expected revision; this does not cancel an asynchronous job.", Annotations: &mcp.ToolAnnotations{}}, s.pause)
	}
	if s.allowJobs {
		s.registerJobs(server)
	}
	return server
}

type emptyArgs struct{}
type statusArgs struct {
	SessionID string `json:"session_id"`
}
type stepArgs struct {
	SessionID        string `json:"session_id"`
	ExpectedRevision uint64 `json:"expected_revision"`
	Ticks            uint64 `json:"ticks"`
}
type pauseArgs struct {
	SessionID        string `json:"session_id"`
	ExpectedRevision uint64 `json:"expected_revision"`
}
type output struct {
	Result any `json:"result"`
}

var canonicalSession = regexp.MustCompile(`^s[1-9][0-9]{0,19}$`)

func validKeys(raw json.RawMessage, optional bool, keys ...string) bool {
	if optional && len(raw) == 0 {
		return true
	}
	d := json.NewDecoder(bytes.NewReader(raw))
	d.UseNumber()
	start, err := d.Token()
	if err != nil || start != json.Delim('{') {
		return false
	}
	seen := make(map[string]bool, len(keys))
	for d.More() {
		name, err := d.Token()
		key, ok := name.(string)
		if err != nil || !ok || seen[key] {
			return false
		}
		seen[key] = true
		value, err := d.Token()
		if err != nil {
			return false
		}
		// All allowlisted argument slots are scalar strings or integers.
		// Reject objects/arrays before typed unmarshalling can normalize them.
		switch value.(type) {
		case string, json.Number:
		default:
			return false
		}
	}
	end, err := d.Token()
	if err != nil || end != json.Delim('}') || len(seen) != len(keys) || !json.Valid(raw) {
		return false
	}
	for _, key := range keys {
		if !seen[key] {
			return false
		}
	}
	return true
}

func (s *Server) withWriter(ctx context.Context, call func(Writer) (json.RawMessage, error)) (*mcp.CallToolResult, output, error) {
	o, err := s.withReader(ctx, func(r Reader) (json.RawMessage, error) {
		w, ok := r.(Writer)
		if !ok {
			return nil, errors.New("mutations unavailable")
		}
		return call(w)
	})
	if err != nil {
		return toolError(err), output{}, nil
	}
	return nil, o, nil
}

func (s *Server) step(ctx context.Context, req *mcp.CallToolRequest, args stepArgs) (*mcp.CallToolResult, output, error) {
	if !validKeys(req.Params.Arguments, false, "session_id", "expected_revision", "ticks") ||
		!canonicalSession.MatchString(args.SessionID) || args.ExpectedRevision == 0 || args.ExpectedRevision > cp.MaxSafeRevision ||
		args.Ticks == 0 || args.Ticks > cp.MaxInteractiveTicks {
		return failure("invalid session_step arguments"), output{}, nil
	}
	return s.withWriter(ctx, func(w Writer) (json.RawMessage, error) {
		return w.Step(ctx, args.SessionID, args.ExpectedRevision, args.Ticks)
	})
}

func (s *Server) pause(ctx context.Context, req *mcp.CallToolRequest, args pauseArgs) (*mcp.CallToolResult, output, error) {
	if !validKeys(req.Params.Arguments, false, "session_id", "expected_revision") ||
		!canonicalSession.MatchString(args.SessionID) || args.ExpectedRevision == 0 || args.ExpectedRevision > cp.MaxSafeRevision {
		return failure("invalid session_pause arguments"), output{}, nil
	}
	return s.withWriter(ctx, func(w Writer) (json.RawMessage, error) {
		return w.Pause(ctx, args.SessionID, args.ExpectedRevision)
	})
}

func toolError(err error) *mcp.CallToolResult {
	var serverErr *cp.ServerError
	switch {
	case errors.As(err, &serverErr):
		return failure(serverErr.Error())
	case errors.Is(err, context.DeadlineExceeded):
		return failure("daemon exchange timed out; read committed status before retrying a mutation")
	case errors.Is(err, context.Canceled):
		return failure("daemon exchange canceled; read committed status before retrying a mutation")
	default:
		return failure("daemon exchange failed; read committed status before retrying a mutation")
	}
}

func (s *Server) withReader(ctx context.Context, call func(Reader) (json.RawMessage, error)) (output, error) {
	if s.open == nil {
		return output{}, errors.New("daemon access unavailable")
	}
	r, closeFn, err := s.open(ctx)
	if err != nil {
		return output{}, err
	}
	if closeFn != nil {
		defer closeFn()
	}
	b, err := call(r)
	if err != nil {
		return output{}, err
	}
	if len(b) == 0 || len(b) > MaxDaemonResponse || !json.Valid(b) {
		return output{}, errors.New("invalid or oversized daemon result")
	}
	var value any
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.UseNumber()
	if err := dec.Decode(&value); err != nil {
		return output{}, errors.New("invalid daemon JSON")
	}
	return output{Result: value}, nil
}
func (s *Server) list(ctx context.Context, req *mcp.CallToolRequest, _ emptyArgs) (*mcp.CallToolResult, output, error) {
	if !validKeys(req.Params.Arguments, true) {
		return failure("invalid session_list arguments"), output{}, nil
	}
	o, e := s.withReader(ctx, func(r Reader) (json.RawMessage, error) { return r.List(ctx) })
	if e != nil {
		return toolError(e), output{}, nil
	}
	return nil, o, nil
}
func failure(message string) *mcp.CallToolResult {
	return &mcp.CallToolResult{Content: []mcp.Content{&mcp.TextContent{Text: message}}, IsError: true}
}
func (s *Server) status(ctx context.Context, req *mcp.CallToolRequest, a statusArgs) (*mcp.CallToolResult, output, error) {
	if !validKeys(req.Params.Arguments, false, "session_id") || !canonicalSession.MatchString(a.SessionID) {
		return failure("invalid session_status arguments"), output{}, nil
	}
	o, e := s.withReader(ctx, func(r Reader) (json.RawMessage, error) { return r.Status(ctx, a.SessionID) })
	if e != nil {
		return toolError(e), output{}, nil
	}
	return nil, o, nil
}
