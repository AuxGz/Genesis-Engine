package mcpserver

import (
	"context"
	"errors"
	"strconv"

	cp "genesis/control-plane"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

type jobClient interface {
	JobStart(context.Context, string, uint64, uint64) (cp.Job, error)
	JobStatus(context.Context, uint64) (cp.Job, error)
	JobCancel(context.Context, uint64) (cp.Job, error)
}

type jobIDArgs struct {
	JobID string `json:"job_id" jsonschema:"Canonical positive uint64 decimal string"`
}

func (s *Server) registerJobs(server *mcp.Server) {
	mcp.AddTool(server, &mcp.Tool{Name: "session_job_start", Description: "Start one bounded daemon job on a session at an expected revision. Do not retry an ambiguous start.", Annotations: &mcp.ToolAnnotations{}}, s.jobStart)
	mcp.AddTool(server, &mcp.Tool{Name: "session_job_status", Description: "Read daemon job progress by exact decimal job ID.", Annotations: &mcp.ToolAnnotations{ReadOnlyHint: true}}, s.jobStatus)
	mcp.AddTool(server, &mcp.Tool{Name: "session_job_cancel", Description: "Ask the daemon to stop a job at a committed tick boundary; progress is not rolled back.", Annotations: &mcp.ToolAnnotations{}}, s.jobCancel)
}

func (s *Server) withJobs(ctx context.Context, call func(jobClient) (cp.Job, error)) (*mcp.CallToolResult, output, error) {
	if !s.allowJobs || s.open == nil {
		return failure("daemon jobs unavailable"), output{}, nil
	}
	r, closeFn, err := s.open(ctx)
	if err != nil {
		return toolError(err), output{}, nil
	}
	if closeFn != nil {
		defer closeFn()
	}
	jobs, ok := r.(jobClient)
	if !ok {
		return failure("daemon jobs unavailable"), output{}, nil
	}
	job, err := call(jobs)
	if err != nil {
		return toolError(err), output{}, nil
	}
	return nil, output{Result: job}, nil
}

func (s *Server) jobStart(ctx context.Context, req *mcp.CallToolRequest, a stepArgs) (*mcp.CallToolResult, output, error) {
	if !validKeys(req.Params.Arguments, false, "session_id", "expected_revision", "ticks") ||
		!canonicalSession.MatchString(a.SessionID) || a.ExpectedRevision == 0 || a.ExpectedRevision > cp.MaxSafeRevision ||
		a.Ticks == 0 || a.Ticks > cp.MaxJobTicks {
		return failure("invalid session_job_start arguments"), output{}, nil
	}
	return s.withJobs(ctx, func(j jobClient) (cp.Job, error) { return j.JobStart(ctx, a.SessionID, a.ExpectedRevision, a.Ticks) })
}

func parseJobID(req *mcp.CallToolRequest, a jobIDArgs) (uint64, error) {
	if len(a.JobID) < 1 || len(a.JobID) > 20 || !validKeys(req.Params.Arguments, false, "job_id") {
		return 0, errors.New("invalid job ID")
	}
	id, err := strconv.ParseUint(a.JobID, 10, 64)
	if err != nil || id == 0 || strconv.FormatUint(id, 10) != a.JobID {
		return 0, errors.New("invalid job ID")
	}
	return id, nil
}

func (s *Server) jobStatus(ctx context.Context, req *mcp.CallToolRequest, a jobIDArgs) (*mcp.CallToolResult, output, error) {
	id, err := parseJobID(req, a)
	if err != nil {
		return failure(err.Error()), output{}, nil
	}
	return s.withJobs(ctx, func(j jobClient) (cp.Job, error) { return j.JobStatus(ctx, id) })
}

func (s *Server) jobCancel(ctx context.Context, req *mcp.CallToolRequest, a jobIDArgs) (*mcp.CallToolResult, output, error) {
	id, err := parseJobID(req, a)
	if err != nil {
		return failure(err.Error()), output{}, nil
	}
	return s.withJobs(ctx, func(j jobClient) (cp.Job, error) { return j.JobCancel(ctx, id) })
}
