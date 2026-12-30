# One self-contained Kaggle script = model.py + train_body.py
# Optional: bash build.sh "[(320, .3, 3)]" trains other (width, dropout, seed) runs.
cd "$(dirname "$0")" && { cat ../../src/signvoice/model.py; echo; cat train_body.py; } > train.py
if [ -n "$1" ]; then sed -i "s/^RUNS = .*/RUNS = $1/" train.py; fi
