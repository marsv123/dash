#!/bin/sh
# Fix data directory permissions for bind mounts (only if ownership is wrong)
if [ "$(stat -c '%U' /data 2>/dev/null)" != "dash" ]; then
    chown -R dash:dash /data 2>/dev/null || true
fi

# Initialize git repo if not already present (required for aider self-coding)
if [ ! -d /app/.git ]; then
    cd /app && gosu dash git init
    gosu dash git config user.email "dash@localhost"
    gosu dash git config user.name "DASH"
    gosu dash git add -A && gosu dash git commit -m "initial commit" --allow-empty
fi

RELOAD_ARGS=""
if [ "${DASH_DEV_MODE:-false}" = "true" ]; then
    RELOAD_ARGS="--reload --reload-dir /app/app"
    echo "Development mode: hot reload enabled"
fi

exec gosu dash uvicorn app.main:app --host 0.0.0.0 --port 8080 $RELOAD_ARGS
