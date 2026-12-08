#!/usr/bin/env bash
# Create or remove the local cluster that SkyPilot launches jobs on.
#
# `sky local up` does the same thing: it creates a one-node Kubernetes cluster
# with kind, inside Docker. This script creates that cluster itself for one
# reason: it mounts the artifact store into the node, so that this machine and
# every pod see the same folder. On a cloud that folder is a bucket or a
# shared volume and no such step is needed.
#
#   scripts/cluster.sh up      create the cluster and enable it in SkyPilot
#   scripts/cluster.sh down    remove this project's SkyPilot clusters and the cluster
#
# `up` makes the new cluster the current kubectl context, as `sky local up` does.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH"   # python, tslm-eval and sky from the project's environment

NAME=skypilot   # the name `sky local up` uses, so `sky local down` also works
NODE="$NAME-control-plane"

case "${1:-}" in
up)
  docker info >/dev/null 2>&1 || { echo "Docker is not running. Start it first, for example: colima start --cpu 8 --memory 16"; exit 1; }
  STORE="$(python -c 'from tslm_eval.core.storage import Store; print(Store().root)')"
  mkdir -p "$STORE"
  if kind get clusters 2>/dev/null | grep -qx "$NAME"; then
    # A cluster of this name exists, perhaps from `sky local up`. It is only usable if it has the mount.
    mounts="$(docker inspect "$NODE" --format '{{range .Mounts}}{{.Destination}} {{end}}')"
    case " $mounts" in
      *" /store "*) echo "Using the existing cluster '$NAME'." ;;
      *) echo "A kind cluster named '$NAME' exists, but the store is not mounted into it."
         echo "Remove it with 'kind delete cluster --name $NAME' and run this again."; exit 1 ;;
    esac
  else
    kind create cluster --name "$NAME" --config - <<YAML
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
nodes:
  - role: control-plane
    extraMounts:
      - hostPath: $STORE
        containerPath: /store
YAML
  fi
  kubectl config use-context "kind-$NAME" >/dev/null
  check="$(sky check kubernetes 2>&1 || true)"
  echo "$check"
  case "$check" in
    *"Kubernetes: enabled"*) ;;
    *) echo "SkyPilot could not enable Kubernetes. On macOS it also needs: brew install socat netcat"; exit 1 ;;
  esac
  echo "Cluster ready. The store $STORE is visible as /store in every pod."
  ;;
down)
  # Only the two SkyPilot clusters this project creates, never `sky down --all`.
  sky down eval-pool train --yes 2>/dev/null || true
  kind delete cluster --name "$NAME"
  ;;
*)
  echo "usage: $0 up|down"; exit 2 ;;
esac
