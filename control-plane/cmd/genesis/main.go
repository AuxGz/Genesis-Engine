// genesis is the experimental Go client, not a replacement for the Rust CLI.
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
	"strconv"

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
	usage := errors.New("usage: genesis [--connect 127.0.0.1:PORT] {list|status ID|step ID REVISION TICKS|pause ID REVISION}")
	if len(command) == 0 {
		return usage
	}
	var revision, ticks uint64
	var err error
	switch command[0] {
	case "list":
		if len(command) != 1 {
			return usage
		}
	case "status":
		if len(command) != 2 {
			return usage
		}
	case "step", "pause":
		if command[0] == "step" && len(command) != 4 || command[0] == "pause" && len(command) != 3 {
			return usage
		}
		revision, err = positiveDecimal(command[2], controlplane.MaxSafeRevision)
		if err != nil {
			return errors.New("invalid expected revision")
		}
		if command[0] == "step" {
			ticks, err = positiveDecimal(command[3], controlplane.MaxInteractiveTicks)
			if err != nil {
				return errors.New("invalid interactive tick count")
			}
		}
	default:
		return usage
	}
	client, err := controlplane.OpenLocal(*address)
	if err != nil {
		return err
	}
	defer client.Close()
	var response json.RawMessage
	switch command[0] {
	case "list":
		response, err = client.List(ctx)
	case "status":
		response, err = client.Status(ctx, command[1])
	case "step":
		response, err = client.Step(ctx, command[1], revision, ticks)
	case "pause":
		response, err = client.Pause(ctx, command[1], revision)
	}
	if err != nil {
		return err
	}
	return json.NewEncoder(out).Encode(response)
}

func positiveDecimal(value string, limit uint64) (uint64, error) {
	n, err := strconv.ParseUint(value, 10, 64)
	if err != nil || n == 0 || n > limit || strconv.FormatUint(n, 10) != value {
		return 0, errors.New("expected bounded canonical positive decimal")
	}
	return n, nil
}

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if err := run(ctx, os.Args[1:], os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
