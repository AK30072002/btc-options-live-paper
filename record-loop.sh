#!/bin/bash
# Records for about five and a half hours and sends what is there to the branch "book" every 20 minutes. A fault while sending never stops the recording.
send() {
  .venv/bin/record page --out out || echo "The page could not be written."
  cd out || return 1
  git checkout -q --orphan "new$1" && git add -A && git commit -qm "Order books $(TZ=Asia/Kolkata date '+%d %b %H:%M')" && git push -q -f origin "new$1:book"
}
all="${1:-19500}"
.venv/bin/record run --out out --seconds "$all" &
job=$!
n=0 good=0 next=360
while kill -0 $job 2> /dev/null; do
  sleep 5
  if [ $SECONDS -ge $next ]; then
    next=$((SECONDS + 1200)); n=$((n + 1))
    (send $n) && good=$((good + 1)) || echo "Sending $n did not work."
  fi
done
wait $job; end=$?
(send last) && good=$((good + 1))
echo "Sent $good times. The recorder ended with $end."
head -c 60000 out/README.md >> "${GITHUB_STEP_SUMMARY:-/dev/null}"
[ $end -eq 0 ] && [ $good -gt 0 ]
