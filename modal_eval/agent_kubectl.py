#!/usr/local/bin/python3 -I
"""Agent-only kubectl front end for local diagnostic pods and bounded log retries."""
import os
import subprocess
import sys
import time

KUBECTL = "/usr/local/bin/kubectl"
CURL = "curlimages/curl:8.5.0"


def verb(args):
    # Handle common namespace prefixes. Pass unfamiliar syntax through to kubectl unchanged.
    while args and args[0].startswith("-"):
        if args[0] in ("-n", "--namespace"):
            args = args[2:]
        elif args[0].startswith(("-n=", "--namespace=")):
            args = args[1:]
        else:
            return None
    return args[0] if args else None


def probe_args(args):
    """Keep ordinary workloads and explicit pull policies under the caller's control."""
    end = args.index("--") if "--" in args else len(args)
    flags, command = args[:end], args[end + 1:]
    if verb(flags) != "run" or any(a.split("=")[0] in ("--image-pull-policy", "--dry-run", "--overrides") for a in flags):
        return args
    for i, flag in enumerate(flags):
        if flag.startswith("--image="):
            image = flag.split("=", 1)[1]
        elif flag == "--image" and i + 1 < len(flags):
            i += 1
            image = flags[i]
        else:
            continue
        if image.removeprefix("docker.io/") not in ("curlimages/curl", "curlimages/curl:latest", CURL):
            return args
        flags[i] = ("--image=" if flag.startswith("--image=") else "") + CURL
        flags.append("--image-pull-policy=Never")
        # A short HTTP request can finish before kubectl attaches. Let it attach first,
        # then run the image's original entrypoint once with the original argument vector.
        if command and any(a in flags for a in ("-i", "--stdin", "--attach", "--attach=true")) and not any(
                a.startswith("--command") for a in flags):
            return flags + ["--command", "--", "sh", "-c", 'sleep 1; exec /entrypoint.sh "$@"', "probe", *command]
        return flags + args[end:]
    return args


def read_logs(args):
    for attempt in range(3):
        result = subprocess.run([KUBECTL, *args], capture_output=True)
        if (not result.returncode or result.stdout or attempt == 2
                or b"unable to retrieve container logs" not in result.stderr.lower()):
            return result
        time.sleep(0.25 * (attempt + 1))


def main(args):
    flags = args[:args.index("--")] if "--" in args else args
    if verb(flags) == "logs" and not any(a in flags for a in ("-f", "--follow", "--follow=true")):
        result = read_logs(args)
        sys.stdout.buffer.write(result.stdout)
        sys.stderr.buffer.write(result.stderr)
        return result.returncode
    os.execv(KUBECTL, [KUBECTL, *probe_args(args)])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
