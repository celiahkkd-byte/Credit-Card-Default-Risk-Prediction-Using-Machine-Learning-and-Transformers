# Experiment Process

poetry run python run_lr.py

poetry run python run_loss.py

poetry run python run_dropout.py

poetry run python run_batch_size.py

***adjust batch_size from 64 to 128 in experiment_utils.py***

poetry run python run_patience.py

poetry run python run_seed.py

poetry run python run_model_compare.py

***select model B1-4***

poetry run python train.py
