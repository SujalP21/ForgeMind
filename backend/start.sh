#!/bin/sh
set -eu

mkdir -p /tmp/projects
chmod 1777 /tmp/projects
if [ -S /var/run/docker.sock ]; then
    gid=$(stat -c %g /var/run/docker.sock)
    group=$(getent group "$gid" | cut -d: -f1)
    if [ -z "$group" ]; then
        group="docker-socket-$gid"
        groupadd -g "$gid" "$group"
    fi
    usermod -aG "$group" app
fi
gosu app alembic upgrade head
exec gosu app uvicorn "${1:-app.main:app}" --host 0.0.0.0 --port 8000
