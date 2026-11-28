#!/usr/bin/env bash
# Works with a rented vast.ai machine from this computer, the credentials come from .env at the root of the repo
#
# benchmark/vast/remote.sh list                   running instances
# benchmark/vast/remote.sh ssh      [instance id] shell on the machine
# benchmark/vast/remote.sh push     [instance id] copy this repo to the machine (also the uncommitted changes)
# benchmark/vast/remote.sh examples [instance id] push, run the example notebooks there, pull them back
# benchmark/vast/remote.sh pull     [instance id] copy the executed example notebooks back
# benchmark/vast/remote.sh stop     [instance id] destroy the instance (it asks for confirmation)
#
# without an instance id the only running instance is used

set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
REMOTE_REPO=/workspace/ostrich

if [ ! -f "$REPO/.env" ]; then
    echo "no .env: copy .env.example to .env and fill it in" >&2
    exit 1
fi
set -a
source "$REPO/.env"
set +a
if [ -z "${VAST_API_KEY:-}" ]; then
    echo "VAST_API_KEY is empty in .env" >&2
    exit 1
fi
# ~ in .env is not expanded by source
VAST_SSH_KEY="${VAST_SSH_KEY/#\~/$HOME}"

vastai() {
    uvx vastai "$@" --api-key "$VAST_API_KEY"
}

instance_id() {
    if [ -n "${1:-}" ]; then
        echo "$1"
        return
    fi
    ids=$(vastai show instances --raw | python3 -c 'import json, sys; print(" ".join(str(i["id"]) for i in json.load(sys.stdin)))')
    count=$(echo "$ids" | wc -w | tr -d ' ')
    if [ "$count" -ne 1 ]; then
        echo "$count instances, give the id of one of them:" >&2
        vastai show instances >&2
        exit 1
    fi
    echo "$ids"
}

# sets SSH (the ssh command) and TARGET (user@host) for the instance
connect() {
    url=$(vastai ssh-url "$(instance_id "${1:-}")")  # ssh://root@host:port
    address="${url#ssh://}"
    TARGET="${address%:*}"
    SSH="ssh -i $VAST_SSH_KEY -p ${address##*:} -o StrictHostKeyChecking=accept-new"
}

push() {
    connect "${1:-}"
    $SSH "$TARGET" "mkdir -p $REMOTE_REPO"
    rsync -az --delete -e "$SSH" \
        --exclude .venv --exclude .git --exclude .env --exclude __pycache__ --exclude .ruff_cache \
        --exclude out/ --exclude models/ --exclude figures/ \
        "$REPO/" "$TARGET:$REMOTE_REPO/"
}

pull() {
    connect "${1:-}"
    rsync -az -e "$SSH" "$TARGET:$REMOTE_REPO/benchmark/examples/*.ipynb" "$REPO/benchmark/examples/"
}

case "${1:-}" in
    list)
        vastai show instances
        ;;
    ssh)
        connect "${2:-}"
        $SSH -t "$TARGET" "cd $REMOTE_REPO 2>/dev/null; exec bash -l"
        ;;
    push)
        push "${2:-}"
        ;;
    examples)
        push "${2:-}"
        $SSH "$TARGET" "bash $REMOTE_REPO/benchmark/vast/run_examples.sh"
        pull "${2:-}"
        ;;
    pull)
        pull "${2:-}"
        ;;
    stop)
        vastai destroy instance "$(instance_id "${2:-}")"
        ;;
    *)
        sed -n '2,12p' "$0"
        exit 1
        ;;
esac
