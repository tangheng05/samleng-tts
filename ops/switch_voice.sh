#!/bin/zsh
# Switch the AI tutor's live voice and record the blind-test result for the site's lab log.
#   zsh ops/switch_voice.sh <run> <step> <won> <lost> <same> [STYLE_TAG] [STYLES file]
# Checkpoint: outputs/train/keep/<run>/checkpoint_<step>.pth. Keeps the old env as tutor_voice.env.bak<date>.
set -u
[[ $# -ge 5 ]] || { print -r -- "usage: switch_voice.sh RUN STEP WON LOST SAME [STYLE_TAG] [STYLES]"; exit 2 }
RUN=$1 STEP=$2 WON=$3 LOST=$4 SAME=$5 TAG=${6:-} STYLES=${7:-}
cd ~/code/samleng-tts
CK=outputs/train/keep/$RUN/checkpoint_$STEP.pth
[[ -f $CK ]] || { print -r -- "missing $CK"; exit 1 }
OPS=~/samleng-ops ENV=~/samleng-ops/tutor_voice.env
cp $ENV $ENV.bak$(date +%m%d%H%M)
grep -vE '^(CHECKPOINT|STYLE_TAG|STYLES)=' $ENV > $ENV.new
print -r -- "CHECKPOINT=$CK" >> $ENV.new
[[ -n $TAG ]] && print -r -- "STYLE_TAG=$TAG" >> $ENV.new
[[ -n $STYLES ]] && print -r -- "STYLES=$STYLES" >> $ENV.new
mv $ENV.new $ENV
launchctl kickstart -k gui/$(id -u)/com.samleng.tutorvoice
source $ENV
for i in {1..30}; do curl -s -m3 http://$HOST:$PORT/health >/dev/null && break; sleep 2; done
code=$(curl -s -m30 -o /dev/null -w '%{http_code}' -H 'Content-Type: application/json' \
  -d '{"text":"សួស្ដីកូន! ថ្ងៃនេះយើងរៀនអ្វី?","language":"km"}' http://$HOST:$PORT/synthesize)
[[ $code == 200 ]] || { print -r -- "synth failed ($code): restore with the newest $ENV.bak*"; exit 1 }
print -r -- "{\"date\": \"$(date +%F)\", \"voice\": \"$RUN $STEP\", \"won\": $WON, \"lost\": $LOST, \"same\": $SAME}" >> $OPS/voice_history.jsonl
print -r -- "live: $CK ${TAG:+(tag $TAG)}; logged in $OPS/voice_history.jsonl"
