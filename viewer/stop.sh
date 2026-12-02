#!/bin/sh
cd "$(dirname "$0")" || exit 1
[ -f viewer.pid ] && kill "$(cat viewer.pid)" 2>/dev/null && echo "stopped $(cat viewer.pid)"; rm -f viewer.pid
