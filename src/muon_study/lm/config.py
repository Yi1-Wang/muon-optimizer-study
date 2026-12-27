"""Shared model dimensions, training schedules and experiment identifiers."""

D, HEADS, BLOCKS, LENGTH, BATCH = 96, 4, 2, 64, 16
UPDATES, WARM, EVERY = 1200, 60, 50
BETA, AUX_LR, SHRINK = 0.90, 0.003, 0.0001
ADAM_BETAS = (0.9, 0.95)
TUNING = [811, 823]
PAIRED = [101, 103, 107, 109, 113, 127, 131, 137]
# Five initial candidates; two additional points per method were chosen
# using validation results only. Replays can evaluate the union in one pass.
INITIAL = {
    "muon": [0.0025, 0.005, 0.01, 0.02, 0.04],
    "adamw": [0.0005, 0.001, 0.002, 0.004, 0.008],
    "nag": [0.005, 0.015, 0.045, 0.135, 0.405],
    "fro": [0.000625, 0.00125, 0.0025, 0.005, 0.01],
}
EXTRA = {
    "muon": [0.03, 0.08],
    "adamw": [0.003, 0.006],
    "nag": [0.03, 0.075],
    "fro": [0.0035, 0.0075],
}
GRID = {key: sorted(vals + EXTRA[key]) for key, vals in INITIAL.items()}
