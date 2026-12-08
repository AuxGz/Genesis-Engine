"""Experimental stdlib MCP stdio bridge for Genesis authenticated CLI."""
import json
import os
import re
import subprocess
import sys

CLI = os.environ.get("GENESIS_CLI", os.path.abspath("target/debug/genesis.exe"))
CONNECT = os.environ.get("GENESIS_CONNECT", "127.0.0.1:8765")
ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$"
ID_RE = re.compile(ID_PATTERN)


def cli_read(args):
    # The only accepted subprocess argument forms are hard-coded at dispatch.
    result = subprocess.run([CLI, *args, "--connect", CONNECT, "--json"],
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, timeout=30, shell=False)
    try:
        payload = json.loads(result.stdout)
    except (ValueError, TypeError):
        raise RuntimeError("CLI returned invalid JSON") from None
    if result.returncode or payload.get("ok") is not True:
        error = payload.get("error", {})
        raise RuntimeError(error.get("message", "CLI read failed"))
    return payload


def dispatch(message):
    method = message.get("method")
    if method == "initialize":
        return {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
                "serverInfo": {"name": "genesis-read-bridge", "version": "0.1.0-experimental"}}
    if method == "notifications/initialized":
        return None
    if method == "tools/list":
        return {"tools": [
            {"name": "session_list", "description": "List live sessions via authenticated CLI.",
             "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
            {"name": "session_metrics", "description": "Read metrics for one validated session ID.",
             "inputSchema": {"type": "object", "properties": {"id": {"type": "string", "pattern": ID_PATTERN}}, "required": ["id"], "additionalProperties": False}},
            {"name": "session_step", "description": "Advance bounded ticks at expected revision.",
             "inputSchema": {"type": "object", "properties": {"id": {"type": "string", "pattern": ID_PATTERN}, "revision": {"type": "integer", "minimum": 1}, "ticks": {"type": "integer", "minimum": 1, "maximum": 1000}}, "required": ["id", "revision", "ticks"], "additionalProperties": False}},
            {"name": "session_pause", "description": "Pause session at expected revision.",
             "inputSchema": {"type": "object", "properties": {"id": {"type": "string", "pattern": ID_PATTERN}, "revision": {"type": "integer", "minimum": 1}}, "required": ["id", "revision"], "additionalProperties": False}},
        ]}
    if method == "tools/call":
        params = message.get("params", {})
        if not isinstance(params, dict):
            raise ValueError("params must be an object")
        name, args = params.get("name"), params.get("arguments", {})
        if not isinstance(args, dict):
            raise ValueError("arguments must be an object")
        if name == "session_list" and not args:
            data = cli_read(["session", "list"])
        elif name == "session_metrics" and set(args) == {"id"} and isinstance(args["id"], str) and ID_RE.fullmatch(args["id"]):
            data = cli_read(["session", "metrics", "--id", args["id"]])
        elif name in ("session_step", "session_pause"):
            required = {"id", "revision", "ticks"} if name == "session_step" else {"id", "revision"}
            if (set(args) != required or not isinstance(args.get("id"), str)
                    or not ID_RE.fullmatch(args["id"]) or type(args.get("revision")) is not int
                    or not 1 <= args["revision"] <= 2**64 - 1):
                raise ValueError("unsupported tool or invalid arguments")
            if name == "session_step":
                if type(args.get("ticks")) is not int or not 1 <= args["ticks"] <= 1000:
                    raise ValueError("unsupported tool or invalid arguments")
                cli_args = ["session", "step", "--id", args["id"], "--revision", str(args["revision"]), "--ticks", str(args["ticks"])]
            else:
                cli_args = ["session", "pause", "--id", args["id"], "--revision", str(args["revision"])]
            data = cli_read(cli_args)
        else:
            raise ValueError("unsupported tool or invalid arguments")
        return {"content": [{"type": "text", "text": json.dumps(data, separators=(",", ":"))}], "isError": False}
    raise LookupError("method not found")


def main():
    for line in sys.stdin:
        request = None
        try:
            request = json.loads(line)
            if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
                raise ValueError("invalid JSON-RPC request")
            response = dispatch(request)
            if "id" in request and response is not None:
                out = {"jsonrpc": "2.0", "id": request["id"], "result": response}
                sys.stdout.write(json.dumps(out, separators=(",", ":")) + "\n")
                sys.stdout.flush()
        except Exception as exc:
            if isinstance(request, dict) and "id" in request:
                out = {"jsonrpc": "2.0", "id": request["id"], "error": {"code": -32603 if not isinstance(exc, (ValueError, LookupError)) else -32602, "message": str(exc)}}
                sys.stdout.write(json.dumps(out, separators=(",", ":")) + "\n")
                sys.stdout.flush()


if __name__ == "__main__":
    main()
