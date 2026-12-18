#!/usr/bin/env python3
"""
每个家族目录 → 一个 pkl：训练集(X,y) + 训练好的模型 + 交叉验证指标 + 元数据。

模型按正样本量自适应：
  n_pos >= 8 : RandomForest(one-vs-rest)
  4..7       : GradientBoosting / LogisticRegression
  2..3       : 最近质心（原型）
  1          : 单样本指纹（以该样本为中心的距离模型）
"""
import os, json, pickle, time, warnings, datetime
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestCentroid
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

warnings.filterwarnings("ignore")

BASE = "/home/user/thezoo-work"
PKL_DIR = f"{BASE}/pkl"
os.makedirs(PKL_DIR, exist_ok=True)
RNG = np.random.default_rng(20261214)


def safe_name(fam):
    return fam.replace("/", "_").replace("\\", "_").replace(" ", "_").strip()


def make_empty_pkl(family, feature_names, reason):
    """样本在仓库里为空壳（0 字节）或解压不出来时，也产一个可加载的占位 pkl。"""
    payload = {
        "schema": "windgird.family-pkl/1",
        "family": family,
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "ytisf/theZoo (malware/Binaries)",
        "feature_names": feature_names,
        "n_features": len(feature_names),
        "X": np.zeros((0, len(feature_names)), dtype=np.float32),
        "y": np.zeros((0,), dtype=np.int8),
        "files_pos": [],
        "files_neg_sample": [],
        "scaler": None,
        "model": None,
        "model_kind": "NoSample",
        "metrics": {"n_pos": 0, "n_neg": 0, "model": "NoSample", "cv_auc": None, "note": reason},
    }
    out = os.path.join(PKL_DIR, f"{safe_name(family)}.pkl")
    with open(out, "wb") as fh:
        pickle.dump(payload, fh, protocol=5)
    return out


def build_dataset(pos_X, all_X, all_y, fam_idx, n_neg):
    """正样本 + 其他家族等量负样本"""
    others = np.where(all_y != fam_idx)[0]
    if len(others) == 0:
        neg_idx = np.array([], dtype=int)
    else:
        take = min(n_neg, len(others))
        neg_idx = RNG.choice(others, size=take, replace=False)
    X = np.vstack([pos_X, all_X[neg_idx]])
    y = np.concatenate([np.ones(len(pos_X), dtype=np.int8), np.zeros(len(neg_idx), dtype=np.int8)])
    return X, y, neg_idx


def train_one(family, X, y, feature_names, files_pos, files_neg):
    n_pos = int(y.sum())
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    metrics = {"n_pos": n_pos, "n_neg": int(len(y) - n_pos)}

    if n_pos >= 8:
        model = RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=1,
            class_weight="balanced_subsample", n_jobs=1, random_state=42)
        kind = "RandomForest"
    elif n_pos >= 4:
        model = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
        kind = "LogisticRegression"
    elif n_pos >= 2:
        model = NearestCentroid()
        kind = "NearestCentroid"
    else:
        model = NearestCentroid()
        kind = "SingleSamplePrototype"

    model.fit(Xs, y)
    metrics["model"] = kind

    # 交叉验证（样本够才做；单样本家族只给"自检"值）
    if n_pos >= 2 and len(y) >= 10 and n_pos < len(y):
        n_splits = int(min(5, n_pos, len(y) - n_pos))
        if n_splits >= 2:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            try:
                proba = cross_val_predict(model, Xs, y, cv=cv, method="predict_proba")[:, 1]
                pred = (proba >= 0.5).astype(int)
                metrics["cv_auc"] = float(roc_auc_score(y, proba))
                metrics["cv_acc"] = float(accuracy_score(y, pred))
                metrics["cv_f1"] = float(f1_score(y, pred, zero_division=0))
                metrics["cv_folds"] = n_splits
            except Exception as e:
                metrics["cv_error"] = str(e)[:200]
    else:
        metrics["cv_auc"] = None
        metrics["cv_note"] = "样本不足，未做交叉验证"

    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
        top = np.argsort(imp)[-15:][::-1]
        metrics["top_features"] = [[feature_names[i], round(float(imp[i]), 5)] for i in top]

    payload = {
        "schema": "windgird.family-pkl/1",
        "family": family,
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "ytisf/theZoo (malware/Binaries)",
        "feature_names": feature_names,
        "n_features": len(feature_names),
        "X": X.astype(np.float32),
        "y": y,
        "files_pos": files_pos,
        "files_neg_sample": files_neg,
        "scaler": scaler,
        "model": model,
        "model_kind": kind,
        "metrics": metrics,
    }

    out = os.path.join(PKL_DIR, f"{safe_name(family)}.pkl")
    with open(out, "wb") as fh:
        pickle.dump(payload, fh, protocol=5)
    return out, metrics


def main():
    with open(f"{BASE}/features.pkl", "rb") as fh:
        d = pickle.load(fh)
    feats = d["families"]
    feature_names = d["feature_names"]

    fams = sorted(d["families"].keys())
    all_fams = sorted(d for d in os.listdir(f"{BASE}/extracted") if os.path.isdir(f"{BASE}/extracted/{d}"))
    # 全局池：所有家族全部样本，供抽样负样本
    all_X = np.vstack([feats[f][0] for f in fams])
    fam_of = np.concatenate([np.full(len(feats[f][0]), i) for i, f in enumerate(fams)])
    print(f"全局样本池 {all_X.shape[0]} × {all_X.shape[1]}，家族 {len(fams)}", flush=True)

    index = []
    t0 = time.time()
    for i, fam in enumerate(all_fams, 1):
        if fam not in feats or len(feats[fam][0]) == 0:
            out = make_empty_pkl(fam, feature_names, "该目录在仓库里是空壳（0 字节）或压缩包密码不符，无可用样本")
            index.append({"family": fam, "pkl": os.path.basename(out), "files_pos": 0,
                          "n_neg": 0, "model": "NoSample", "cv_auc": None, "cv_acc": None})
            continue
        Xp, files = feats[fam]
        n_pos = len(Xp)
        # 负样本量：正样本的 3 倍，钳制在 20..400
        n_neg = int(min(max(3 * n_pos, 20), 400))
        X, y, neg_idx = build_dataset(Xp, all_X, fam_of, i - 1, n_neg)
        out, metrics = train_one(fam, X, y, feature_names, files,
                                 [f"{fams[j]}" for j in fam_of[neg_idx][:50]])
        index.append({
            "family": fam, "pkl": os.path.basename(out),
            "files_pos": n_pos, "n_neg": metrics["n_neg"], "model": metrics["model"],
            "cv_auc": metrics.get("cv_auc"), "cv_acc": metrics.get("cv_acc"),
        })
        if i % 10 == 0 or i == len(all_fams):
            print(f"[{i}/{len(all_fams)}] 已出 {len(index)} 个 pkl ({time.time()-t0:.0f}s)", flush=True)

    json.dump(index, open(f"{BASE}/pkl/index.json", "w"), indent=1, ensure_ascii=False)
    with_auc = [r for r in index if r["cv_auc"] is not None]
    print(f"\n完成：{len(index)} 个 pkl，{len(with_auc)} 个有 CV AUC，"
          f"平均 AUC {np.mean([r['cv_auc'] for r in with_auc]):.4f}" if with_auc else "完成")
    print("总大小 %.1f MB" % (sum(os.path.getsize(os.path.join(PKL_DIR, r['pkl'])) for r in index) / 1e6))


if __name__ == "__main__":
    main()