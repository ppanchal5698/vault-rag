#!/bin/sh
set -e
mkdir -p /cache/fastembed
chown -R appuser:appuser /cache/fastembed
exec gosu appuser "$@"
