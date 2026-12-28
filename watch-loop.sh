#!/bin/bash
# Writes the notes again and again for about five and a half hours. A fault in one round never ends the others.
round() {
  git fetch -q --depth 1 origin results || return 1
  git show FETCH_HEAD:state.json > /tmp/state.json || return 1
  git show FETCH_HEAD:README.md > /tmp/report.md || return 1
  .venv/bin/watch --state /tmp/state.json --readme /tmp/report.md --out out || return 1
  cd out || return 1
  git checkout -q --orphan "new$1" && git add -A && git commit -qm "Notes $(TZ=Asia/Kolkata date '+%d %b %H:%M')" && git push -q -f origin "new$1:watch"
}
n=0 good=0
while [ $SECONDS -lt "${1:-19800}" ]; do
  n=$((n + 1)); began=$SECONDS
  if (round $n); then good=$((good + 1)); else echo "Round $n did not work."; (cd out && git reset -q --hard && git clean -qfd) || true; fi
  [ "$(date +%Y%m%d)" -le 20270105 ] || break
  rest=$((1200 - SECONDS + began)); [ $((SECONDS + rest)) -lt "${1:-19800}" ] || break
  sleep $((rest > 60 ? rest : 60))
done
echo "$good of $n rounds worked."
cat out/README.md >> "${GITHUB_STEP_SUMMARY:-/dev/null}"
[ $good -gt 0 ]
