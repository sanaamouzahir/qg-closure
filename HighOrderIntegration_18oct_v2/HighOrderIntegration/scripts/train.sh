#!/bin/bash
# train both nets of the order-5 member on the 'train' split with the 'val' split for early stopping
cd "$(dirname "$0")/.." && python3 -m HighOrderIntegration.ml.validation.leak_audit && \
python3 -m HighOrderIntegration.ml.training.train_estimator estimator3_v2 --train train --val val && \
python3 -m HighOrderIntegration.ml.training.train_predictor predictor3_v2 --size small --train train --val val
