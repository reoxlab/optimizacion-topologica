#!/bin/bash
set -eo pipefail
slug=optimizacion-topologica
tema=$(python3 -c 'import hashlib,sys; print(["epica","ambiente","pulso"][int(hashlib.md5(sys.argv[1].encode()).hexdigest(),16)%3])' "$slug")
python3 scripts/video.py muestra
python3 scripts/video.py | ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s 1080x1920 -r 30 -i - -i "$HOME/musica-reoxlab/reoxlab-tema-$tema-45s-norm.wav" -t 45 -c:v libx264 -threads 6 -preset veryfast -crf 16 -pix_fmt yuv420p -c:a aac -b:a 192k -movflags +faststart "$slug-9x16-v100.mp4"
