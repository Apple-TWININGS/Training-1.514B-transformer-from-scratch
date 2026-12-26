#!/bin/bash
# 002 上装 scikit-learn（分类器要用 HashingVectorizer + SGDClassifier）
set -e
PY=${HOME}/miniconda3/bin/python
$PY -m pip install --no-input --disable-pip-version-check -q scikit-learn 2>&1 | tail -5
$PY -c "import sklearn;print('sklearn',sklearn.__version__)"
$PY -c "import scipy;print('scipy',scipy.__version__)"
