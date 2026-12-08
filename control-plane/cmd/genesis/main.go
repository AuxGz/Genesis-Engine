// genesis is the P0 read-only Go client, not a replacement for the Rust CLI.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"

	controlplane "genesis/control-plane"
)

func run(ctx context.Context, args []string, out io.Writer) error {
	flags := flag.NewFlagSet("genesis", flag.ContinueOnError)
	flags.SetOutput(io.Discard)
	address := flags.String("connect", "127.0.0.1:8765", "Rust daemon loopback address")
	if err := flags.Parse(args); err != nil {
		return err
	}
	command := flags.Args()
	if !((len(command) == 1 && command[0] == "list") || (len(command) == 2 && command[0] == "status")) {
		return errors.New("usage: genesis [--connect 127.0.0.1:PORT] {list|status SESSION_ID}")
	}
	client, err := controlplane.OpenLocal(*address)
	if err != nil {
		return err
	}
	defer client.Close()
	var response json.RawMessage
	if command[0] == "list" {
		response, err = client.List(ctx)
	} else {
		response, err = client.Status(ctx, command[1])
	}
	if err != nil {
		return err
	}
	return json.NewEncoder(out).Encode(response)
}

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if err := run(ctx, os.Args[1:], os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
