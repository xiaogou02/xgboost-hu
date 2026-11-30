"""N-BACK cognitive-load classification with XGBoost (strict LOSO, final model)."""
import os
import json
import time
import numpy as np
import scipy.io as io
import xgboost as xgb
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix

from feature_reprocess import Datasets

os.chdir(os.path.dirname(os.path.abspath(__file__)))

SEED = 42
MAX_FOLDS = 20
OUT_DIR = './SCI_N-BACK_result_data_XGBOOST_final'
HU_DIR = 'feature n_back1'
HU_FIRST = 'sit-first'

PARAMS = dict(
    objective='binary:logistic',
    eval_metric='logloss',
    tree_method='hist',
    device='cpu',
    n_estimators=2400,
    learning_rate=0.02,
    max_depth=1,
    min_child_weight=10.0,
    subsample=1.0,
    colsample_bytree=0.5,
    reg_lambda=5.0,
    reg_alpha=0.0,
    gamma=0.0,
    n_jobs=-1,
    random_state=SEED,
)
SNAPSHOTS = [1440, 1920, 2400]


def build_feature_names():
    names = []
    for c in range(14):
        for f in range(4):
            names.append(f'freq_ch{c}_psd{f}_mean')
    for c in range(14):
        for f in range(4):
            names.append(f'freq_ch{c}_psd{f}_std')
    for c in range(14):
        for f in range(4):
            names.append(f'freq_ch{c}_psdrel{f}_mean')
    for c in range(14):
        for f in range(4):
            names.append(f'freq_ch{c}_psdrel{f}_std')
    for h in range(7):
        names.append(f'freq_hu_psd_h{h + 1}_mean')
    for h in range(7):
        names.append(f'freq_hu_psd_h{h + 1}_std')
    for c in range(14):
        for f in range(4):
            names.append(f'freq_ch{c}_psd{f}_chrel_mean')
    for c in range(14):
        for f in range(4):
            names.append(f'freq_ch{c}_psd{f}_chrel_std')
    for c in range(14):
        for f in range(5):
            names.append(f'time_ch{c}_time{f}_mean')
    for c in range(14):
        for f in range(5):
            names.append(f'time_ch{c}_time{f}_std')
    for h in range(7):
        names.append(f'time_hu_time_h{h + 1}_mean')
    for h in range(7):
        names.append(f'time_hu_time_h{h + 1}_std')
    for c in range(14):
        for f in range(5):
            names.append(f'time_ch{c}_time{f}_chrel_mean')
    for c in range(14):
        for f in range(5):
            names.append(f'time_ch{c}_time{f}_chrel_std')
    return names


def build_features(data, hu_time, hu_psd):
    data = np.asarray(data, np.float32)
    n = data.shape[0]
    hu_time = np.asarray(hu_time, np.float32).reshape(n, 5, 7)
    hu_psd = np.asarray(hu_psd, np.float32).reshape(n, 5, 7)

    psd = data[..., :4]
    tim = data[..., 4:]
    psd_rel = psd / (np.abs(psd.sum(axis=3, keepdims=True)) + 1e-6)
    mu = data.mean(axis=2, keepdims=True)
    ch_rel = data / (np.abs(mu) + 1e-6)
    ch_rel_psd = ch_rel[..., :4]
    ch_rel_tim = ch_rel[..., 4:]

    x = np.concatenate([
        psd.mean(axis=1).reshape(n, -1),
        psd.std(axis=1).reshape(n, -1),
        psd_rel.mean(axis=1).reshape(n, -1),
        psd_rel.std(axis=1).reshape(n, -1),
        hu_psd.mean(axis=1), hu_psd.std(axis=1),
        ch_rel_psd.mean(axis=1).reshape(n, -1),
        ch_rel_psd.std(axis=1).reshape(n, -1),
        tim.mean(axis=1).reshape(n, -1),
        tim.std(axis=1).reshape(n, -1),
        hu_time.mean(axis=1), hu_time.std(axis=1),
        ch_rel_tim.mean(axis=1).reshape(n, -1),
        ch_rel_tim.std(axis=1).reshape(n, -1),
    ], axis=1)
    return np.ascontiguousarray(x, dtype=np.float32)


def load_hu_moments(hu_dir, window_size=5):
    def load_dir(dir_path):
        files = sorted(
            [f for f in os.listdir(dir_path) if f.endswith('.mat')],
            key=lambda x: (int(x.split('s')[1].split('_')[0]),
                           0 if HU_FIRST in x else 1),
        )
        windows = []
        for f in files:
            raw = io.loadmat(os.path.join(dir_path, f))['eegraw']
            for i in range(raw.shape[0] - window_size + 1):
                windows.append(raw[i:i + window_size])
        return np.asarray(windows, dtype=np.float32)

    return (load_dir(os.path.join(hu_dir, 'time')),
            load_dir(os.path.join(hu_dir, 'psd')))


def predict_prob(model, X):
    probs = [model.predict_proba(X, iteration_range=(0, r))[:, 1]
             for r in SNAPSHOTS]
    return np.mean(probs, axis=0)


def plot_importance(importance, names, path, top_k=30):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    order = np.argsort(importance)[::-1][:top_k][::-1]
    plt.figure(figsize=(9, max(6, top_k * 0.28)))
    plt.barh(np.arange(len(order)), importance[order], color='#2a6f97')
    plt.yticks(np.arange(len(order)), [names[i] for i in order], fontsize=8)
    plt.xlabel('Mean gain importance')
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_roc(y_true, y_prob, path, auc_value):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, color='#257de0', lw=2, label=f'AUC = {auc_value:.4f}')
    plt.plot([0, 1], [0, 1], color='#999999', lw=1, ls='--')
    plt.xlim(0, 1)
    plt.ylim(0, 1.02)
    plt.xlabel('False positive rate')
    plt.ylabel('True positive rate')
    plt.legend(loc='lower right', frameon=False)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    data, label, groups = Datasets().get_3Dfeatures_forNBack_class2_afterICA_Liuyi_improve2_forCopy3_2_Attention_slipWindow()
    data = np.asarray(data, np.float32)
    groups = np.asarray(groups)
    y = np.asarray(label).astype(int) - 1
    hu_time, hu_psd = load_hu_moments(HU_DIR)
    X = build_features(data, hu_time, hu_psd)
    names = build_feature_names()
    if X.shape[1] != len(names):
        raise RuntimeError('feature/name mismatch')

    print(f'X={X.shape}  subjects={len(np.unique(groups))}')
    print(f'params={PARAMS}')
    print(f'snapshots={SNAPSHOTS}')

    logo = LeaveOneGroupOut()
    splits = list(logo.split(X, y, groups=groups))
    accs, f1s = [], []
    labels_all, preds_all, probs_all = [], [], []
    importance_sum = np.zeros(X.shape[1])
    rows = []
    t0 = time.time()

    for fold, (tr, te) in enumerate(splits, start=1):
        if fold > MAX_FOLDS:
            break
        model = xgb.XGBClassifier(**PARAMS)
        model.fit(X[tr], y[tr], verbose=False)
        prob = predict_prob(model, X[te])
        pred = (prob >= 0.5).astype(int)
        acc = accuracy_score(y[te], pred)
        f1 = f1_score(y[te], pred, zero_division=0)
        accs.append(acc)
        f1s.append(f1)
        labels_all.extend(y[te].tolist())
        preds_all.extend(pred.tolist())
        probs_all.extend(prob.tolist())
        importance_sum += model.feature_importances_
        subject = int(np.unique(groups[te])[0])
        cm = confusion_matrix(y[te], pred, labels=[0, 1])
        rows.append({'fold': fold, 'subject': subject,
                     'acc': float(acc), 'f1': float(f1),
                     'tn': int(cm[0, 0]), 'fp': int(cm[0, 1]),
                     'fn': int(cm[1, 0]), 'tp': int(cm[1, 1])})
        print(f'fold {fold:02d}/{len(splits)}  subject={subject:2d}  '
              f'acc={acc:.4f}  f1={f1:.4f}')

    y_true = np.asarray(labels_all)
    y_prob = np.asarray(probs_all)
    mean_acc = float(np.mean(accs))
    mean_f1 = float(np.mean(f1s))
    auc_value = float(roc_auc_score(y_true, y_prob))
    importance = importance_sum / len(accs)

    print(f'\nacc={mean_acc:.4f} ± {np.std(accs):.4f}  '
          f'f1={mean_f1:.4f}  auc={auc_value:.4f}  '
          f'time={(time.time() - t0) / 60:.2f} min')

    io.savemat(os.path.join(OUT_DIR, 'acc_allSub.mat'), {'acc': np.asarray(accs)})
    io.savemat(os.path.join(OUT_DIR, 'f1_allSub.mat'), {'f1': np.asarray(f1s)})
    io.savemat(os.path.join(OUT_DIR, 'label_pred_allSub.mat'), {'label': np.asarray(preds_all)})
    io.savemat(os.path.join(OUT_DIR, 'label_real_allSub.mat'), {'label': y_true})
    io.savemat(os.path.join(OUT_DIR, 'prob_allSub.mat'), {'prob': y_prob})
    io.savemat(os.path.join(OUT_DIR, 'xgb_feature_importance.mat'),
               {'importance': importance, 'feature_names': np.asarray(names, dtype=object)})

    summary = {
        'feature_mode': 'stats_tf',
        'n_folds': len(accs),
        'mean_acc': mean_acc,
        'std_acc': float(np.std(accs)),
        'mean_f1': mean_f1,
        'auc': auc_value,
        'params': {k: v for k, v in PARAMS.items()},
        'snapshots': SNAPSHOTS,
        'per_subject': rows,
    }
    with open(os.path.join(OUT_DIR, 'results_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    plot_importance(importance, names, os.path.join(OUT_DIR, 'feature_importance.png'))
    plot_roc(y_true, y_prob, os.path.join(OUT_DIR, 'roc_auc_curve.png'), auc_value)
    print(f'saved: {OUT_DIR}')


if __name__ == '__main__':
    main()
