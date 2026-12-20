#!/bin/sh
# Export figure pages to a 2x PNG and a vector PDF next to each page.
# Usage (from anywhere): figures/render.sh angular-control/angular-sweep.html [...]
# Paths are relative to this directory. Network access is blocked, so a page
# that still depends on a remote resource fails visibly instead of silently.
# Pages must load ../export.js and call figureReady(); see NOTES.md.
set -e
cd "$(dirname "$0")"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
WIDTH="${WIDTH:-1056}"
COMMON="--headless=new --disable-gpu --hide-scrollbars --virtual-time-budget=15000 --proxy-server=127.0.0.1:9 --proxy-bypass-list=<-loopback>"
[ $# -gt 0 ] || { echo "usage: $0 <page.html> [...]" >&2; exit 2; }
for page in "$@"; do
  [ -f "$page" ] || { echo "missing: $page" >&2; exit 1; }
  url="file://$PWD/$page"
  out="${page%.html}"
  ready=$("$CHROME" $COMMON --window-size="$WIDTH",2000 --dump-dom "$url" 2>/dev/null | sed -n 's/.*data-ready="\([^"]*\)".*/\1/p' | head -1)
  [ -n "$ready" ] || { echo "$page: figureReady() never ran" >&2; exit 1; }
  echo "$page fonts: ${ready#*|}"
  case "$ready" in *:false*) echo "$page: a requested font did not load" >&2; exit 1;; esac
  height=${ready%%|*}
  "$CHROME" $COMMON --force-device-scale-factor=2 --window-size="$WIDTH,$height" --screenshot="$PWD/$out.png" "$url" 2>/dev/null
  "$CHROME" $COMMON --no-pdf-header-footer --print-to-pdf="$PWD/$out.pdf" "$url" 2>/dev/null
  echo "$out.png ($((WIDTH * 2))x$((height * 2))), $out.pdf"
done
