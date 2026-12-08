package main

import (
	"context"

	"flag"
	"fmt"
	"os"

	cp "genesis/control-plane"
	"genesis/control-plane/internal/mcpserver"
	"github.com/modelcontextprotocol/go-sdk/mcp"
)

func main() {
	fs := flag.NewFlagSet("genesis-mcp", flag.ExitOnError)
	addr := fs.String("connect", "127.0.0.1:8765", "Rust daemon loopback address")
	allowMutations := fs.Bool("allow-mutations", false, "Expose bounded Step/Pause tools")
	allowJobs := fs.Bool("allow-jobs", false, "Expose Rust-owned job tools (requires --allow-mutations)")
	_ = fs.Parse(os.Args[1:])
	if *allowJobs && !*allowMutations {
		fmt.Fprintln(os.Stderr, "--allow-jobs requires --allow-mutations")
		os.Exit(2)
	}
	if fs.NArg() != 0 {
		fmt.Fprintln(os.Stderr, "unexpected positional arguments")
		os.Exit(2)
	}
	if _, err := cp.ParseAddress(*addr); err != nil {
		fmt.Fprintln(os.Stderr, "invalid --connect address")
		os.Exit(2)
	}
	open := func(context.Context) (mcpserver.Reader, func(), error) {
		c, e := cp.OpenLocal(*addr)
		if e != nil {
			return nil, nil, e
		}
		c.ResponseLimit = mcpserver.MaxDaemonResponse
		return c, c.Close, nil
	}
	s := mcpserver.New(open)
	if *allowJobs {
		s = mcpserver.NewWithJobs(open)
	} else if *allowMutations {
		s = mcpserver.NewWithMutations(open)
	}
	if err := s.MCP().Run(context.Background(), &mcp.StdioTransport{MaxLineLength: 1 << 20}); err != nil {
		fmt.Fprintln(os.Stderr, "MCP server stopped")
		os.Exit(1)
	}
}
