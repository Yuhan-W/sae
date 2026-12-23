#!/bin/bash
set -eu
cd "$(dirname "$0")"
chrome="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
mkdir -p plots
for item in 0:qwen-synthetic 14:llava-synthetic 4:qwen-330500 18:llava-330500 8:qwen-383209 22:llava-383209 12:qwen-cross 26:llava-cross; do
  name=${item#*:}
  url="file://$PWD/index.html?i=${item%:*}"
  flags=(--headless=new --disable-gpu --hide-scrollbars --virtual-time-budget=1500)
  height=$("$chrome" "${flags[@]}" --window-size=1800,2000 --dump-dom "$url" 2>/dev/null | sed -n 's/.*data-ready="\([0-9]*\)|.*/\1/p' | head -1)
  echo "$name $height"
  test -n "$height"
  "$chrome" "${flags[@]}" --force-device-scale-factor=2 --window-size="1800,$height" --screenshot="$PWD/plots/$name.png" "$url" 2>/dev/null
done
