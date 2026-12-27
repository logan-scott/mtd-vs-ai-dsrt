#!/usr/bin/env bash
# Build the single-service vsftpd 2.3.4 backdoor target (CVE-2011-2523) on the control
# host and save it as a docker-load tarball for the targets node, which has no egress;
# the same pattern as the deception responder.
#
# It builds from the local, committed context here (Dockerfile, vsftpd_backdoor_target.py),
# a controlled reproduction of the CVE's observable behavior (banner on :21, ":)" backdoor
# shell on :6200), with no upstream clone that could break on a moved or deleted path.
# The public options do not fit: tleemcjr/metasploitable2 is a full-system image that
# boots many services and crash-loops under plain `docker compose`, and the vulhub
# CVE-2011-2523 build context was removed upstream.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
TAG="mtd-testbed/vsftpd-backdoor:0.1.0"

docker build -t "$TAG" "$HERE"

mkdir -p "$HERE/images"
OUT="$HERE/images/vsftpd-backdoor-0.1.0.tar"
docker save "$TAG" -o "$OUT"
echo "built + saved: $TAG -> $OUT (serves :21; backdoor shell on :6200)"
