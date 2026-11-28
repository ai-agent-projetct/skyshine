#!/bin/sh
# Vercel build: the static UI from web/, plus a config.js that points the
# live-telemetry WebSocket straight at the backend (Vercel cannot proxy
# WebSockets; /api is proxied by the rewrites in vercel.json).
set -e
BACKEND_WS="${SKYSHINE_BACKEND_WS:-wss://skyshine2-0.onrender.com}"
rm -rf public && mkdir public
cp web/*.html public/
printf 'window.SKYSHINE_WS = "%s";\n' "$BACKEND_WS" > public/config.js
