# House Prices - Advanced Regression Techniques

## Overview
Predict house prices using the Kaggle House Prices dataset.

## Approach
- Baseline: Ridge Regression
- Improvement: log-transform of target variable + cross-validation
- Model: LightGBM

## Result
- Best public score: **0.12921**

## Environment
- Python
- pandas, numpy
- scikit-learn
- lightgbm



## Cross Validation と Public Leaderboard の関係

本コンペでは、5-fold Cross Validation（RMSE, log変換後）を用いて
モデルの性能評価を行った。

LightGBM のハイパーパラメータ調整において、
以下のような現象を確認した。

- num_leaves を増やし、learning_rate を下げたモデルでは
  CV の平均スコアは改善したが、
  Public Leaderboard のスコアは悪化した
- 一方で、やや単純なモデル構成の方が
  Public Leaderboard では安定して良い結果を示した

この結果から、CV スコアの改善が必ずしも
未知データ（test データ）に対する汎化性能の向上を
意味しないことが分かった。

特に LightGBM のような表現力の高いモデルでは、
モデルを複雑にしすぎると
train データの分布に過度に適合し、
Public Leaderboard において性能が低下する可能性がある。

そのため本プロジェクトでは、
CV スコアだけでなく Public Leaderboard の結果も参考にしつつ、
過学習を避けたバランスの良いモデル構成を採用する方針とした。
