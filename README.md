# STEW / N-BACK 认知负荷二分类实验代码

本目录包含最终版 XGBoost 训练脚本及其依赖的特征数据，可直接运行复现论文结果。

## 代码来源与致谢

- `feature_reprocess.py` 复用自原 DHPL（DHPL-net）工程（组员 Jing Zhang 的工作），本仓库未对其做任何修改，内容与原工程中的版本完全一致。
- 两个 XGBoost 训练脚本仅通过 `from feature_reprocess import Datasets` 调用其中已有的特征读取函数，未新增预处理逻辑：
  - STEW：`get_3Dfeatures_forSTEW_class2_afterICA_Liuyi_improve2_for_slipWindow_independent`
  - N-BACK：`get_3Dfeatures_forNBack_class2_afterICA_Liuyi_improve2_forCopy3_2_Attention_slipWindow`

## 目录结构

```
xgboost/
├── HAN_my_test_1_copy3_2_improve_Neweast_NewOrder_STEW_XGBoost.py
├── HAN_my_test_1_copy3_2_improve_Neweast_NewOrder_NBACK_XGBoost.py
├── feature_reprocess.py   # 复用自原 DHPL 工程，未修改
├── requirements.txt
├── README.md
├── feature_STEW/ICA_byHand1/
│   ├── psd/      # 48 subjects × {sN_lo_epoch.mat, sN_hi_epoch.mat}
│   └── time/
├── feature_n_back/after_ICA15_6/
│   ├── psd/      # 20 subjects × {sN_sit-first_epoch.mat, sN_hi_epoch.mat}
│   └── time/
├── feature stew1/
│   ├── psd/      # STEW Hu moments, (75, 7) per subject/condition
│   └── time/
└── feature n_back1/
    ├── psd/      # N-BACK Hu moments, (75, 7) per subject/condition
    └── time/
```

## 环境

- Python 3.13.9
- numpy 2.5.2
- scipy 1.16.3
- scikit-learn 1.7.2
- xgboost 3.4.1
- matplotlib 3.10.7
- pandas 2.3.3

安装：

```bash
pip install -r requirements.txt
```

## 运行

在本目录下执行：

```bash
python HAN_my_test_1_copy3_2_improve_Neweast_NewOrder_STEW_XGBoost.py
python HAN_my_test_1_copy3_2_improve_Neweast_NewOrder_NBACK_XGBoost.py
```

脚本内部以自身目录为工作目录，数据路径均为相对路径，无需额外配置。

## 数据处理

- 原始特征：每个条件 75 个 epoch，按 5 个连续时间步滑窗，得到 71 个窗口。
- 每个窗口：14 通道 × 9 个特征（4 个 PSD 频带 + 5 个时域特征）。
- `stats_tf` 特征（644 维）：
  - 频域块 350 维：PSD mean/std、`psd_rel` mean/std、频域 Hu mean/std、跨通道 PSD 相对特征 mean/std
  - 时域块 294 维：时域 mean/std、时域 Hu mean/std、跨通道时域相对特征 mean/std
- Hu 矩：每个样本 5 个时间步 × 7 阶，分别来自时域与频域，共 28 维统计量。
- 所有相对特征（`psd_rel`、`ch_rel`）均为逐样本计算，不使用任何跨被试统计量。

## 训练与评估

- 严格按被试留一（LOSO）：每个测试折完整留出一个被试，测试被试不参与训练、验证或标准化。
- 外层 `LeaveOneGroupOut`：STEW 48 折，N-BACK 20 折。
- 模型：XGBoost 浅树（`max_depth=1`）+ 强正则 + 行/列采样。
- STEW：`learning_rate=0.03`, `n_estimators=1200`, `min_child_weight=20`, `subsample=0.8`, `colsample_bytree=0.3`, `reg_lambda=10`
- N-BACK：`learning_rate=0.02`, `n_estimators=2400`, `min_child_weight=10`, `subsample=1.0`, `colsample_bytree=0.5`, `reg_lambda=5`
- 快照平均：预测时对 60% / 80% / 100% 树数的正类概率取平均。
- 决策阈值固定为 0.5，不使用测试集调阈值、早停或概率平滑。

## 预期结果

| 数据集 | 折数 | 准确率 | F1 | AUC |
|---|---|---|---|---|
| STEW | 48 | 78.46% ± 17.17 | 75.65% | 0.8515 |
| N-BACK | 20 | 77.82% ± 24.80 | 75.57% | 0.8336 |

## 结果说明

仓库仅包含代码与运行所需数据，不包含训练结果。运行脚本后会生成本目录下的 `SCI_STEW_result_data_XGBOOST_final/` 与 `SCI_N-BACK_result_data_XGBOOST_final/`。

## 输出

每个脚本会在本目录生成对应结果目录：

- `SCI_STEW_result_data_XGBOOST_final/`
- `SCI_N-BACK_result_data_XGBOOST_final/`

包含：

- `acc_allSub.mat`：每折准确率
- `f1_allSub.mat`：每折 F1
- `label_pred_allSub.mat` / `label_real_allSub.mat`：逐样本预测与真实标签
- `prob_allSub.mat`：逐样本正类概率
- `xgb_feature_importance.mat`：跨折平均 gain 重要性
- `feature_importance.png`、`roc_auc_curve.png`
- `results_summary.json`：汇总指标与每折明细
