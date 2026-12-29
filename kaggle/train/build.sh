# One self-contained Kaggle script = model.py + train_body.py
cd "$(dirname "$0")" && { cat ../../src/signvoice/model.py; echo; cat train_body.py; } > train.py
