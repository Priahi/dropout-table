"""Local predictor factory used by the CLI tests. No network."""

from dropout_table import make_synthetic_model


def build():
    return make_synthetic_model("landcover")
