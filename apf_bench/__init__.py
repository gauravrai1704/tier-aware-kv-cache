"""APF-Bench: measure KV-block attention predictors on attention from real models.

Pipeline
--------
1. ``python -m apf_bench.trace``    run a real HF model, record per-block attention.
2. ``python -m apf_bench.evaluate`` replay the traces through each predictor.

Nothing in this package synthesises attention scores: every number comes from a
real forward pass of a real model on a real prompt.
"""
