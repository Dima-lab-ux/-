"""Расширенный эксперимент MLP/Transformer с EDA и freeze-анализом.
Архитектуры и исходные гиперпараметры сохранены.
"""
from __future__ import annotations
import copy, json, random, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_score, recall_score
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
OUT = BASE_DIR / "experiment_output"
OUT.mkdir(exist_ok=True)
URL = "https://archive.ics.uci.edu/static/public/373/data.csv"
DATA_FILE = OUT / "drug_consumption_uci.csv"
SEEDS = (11, 23, 42)
FEATURES = ["age", "gender", "education", "country", "ethnicity", "nscore",
            "escore", "oscore", "ascore", "cscore", "impuslive", "ss"]
DEMOGRAPHIC = FEATURES[:5]
FREEZE_FEATURES = ("nscore", "impuslive", "ss")
MAX_EPOCHS, PATIENCE, BATCH_SIZE = 100, 12, 64


def load_data():
    if not DATA_FILE.exists():
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as response:
            DATA_FILE.write_bytes(response.read())
    raw = pd.read_csv(DATA_FILE)
    required = FEATURES + ["semer", "cannabis"]
    absent = sorted(set(required) - set(raw.columns))
    if absent:
        raise ValueError(f"В CSV отсутствуют столбцы: {absent}")
    selected = raw.loc[raw.semer == "CL0", required].copy()
    before = len(selected)
    selected = selected.dropna(subset=FEATURES + ["cannabis"]).reset_index(drop=True)
    y = selected.cannabis.isin(["CL2", "CL3", "CL4", "CL5", "CL6"]).astype(int).to_numpy()
    X = selected[FEATURES].copy()
    audit = {
        "raw_rows": int(len(raw)),
        "rows_after_semer_CL0": int(before),
        "rows_removed_for_missing_values": int(before - len(selected)),
        "final_rows": int(len(selected)),
        "positive_count": int(y.sum()),
        "negative_count": int(len(y) - y.sum()),
        "positive_share": float(y.mean()),
        "missing_by_feature_after_cleaning": {c: int(X[c].isna().sum()) for c in FEATURES},
        "duplicate_feature_rows": int(X.duplicated().sum()),
    }
    (OUT / "data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Аудит данных:", json.dumps(audit, ensure_ascii=False))
    return X, y


def run_eda(X, y):
    X.describe().T.to_csv(OUT / "eda_descriptive_statistics.csv", encoding="utf-8-sig")
    counts = pd.Series(y).value_counts().sort_index()
    pd.DataFrame({"class": counts.index, "count": counts.values,
                  "share": counts.values / len(y)}).to_csv(OUT / "target_distribution.csv", index=False)
    fig, axes = plt.subplots(3, 4, figsize=(15, 9))
    for ax, col in zip(axes.flat, FEATURES):
        X[col].value_counts().sort_index().plot(kind="bar", ax=ax)
        ax.set_title(col)
        ax.set_xlabel("Код / значение")
        ax.set_ylabel("Количество")
        ax.tick_params(axis="x", labelrotation=45)
    fig.tight_layout()
    fig.savefig(OUT / "feature_distributions.png", dpi=160)
    plt.close(fig)
    plt.figure(figsize=(6, 4))
    plt.bar(["0: CL0-CL1", "1: CL2-CL6"], [(y == 0).sum(), (y == 1).sum()])
    plt.ylabel("Количество наблюдений")
    plt.title("Распределение целевого класса")
    plt.tight_layout()
    plt.savefig(OUT / "target_distribution.png", dpi=160)
    plt.close()


# Архитектуры оставлены такими же, как в первоначальном проекте.
class MLP(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, 16), nn.ReLU(), nn.Linear(16, 1))
    def forward(self, x):
        return self.net(x).squeeze(-1)


class TabTransformer(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n, 16) * 0.1)
        self.bias = nn.Parameter(torch.zeros(n, 16))
        self.cls = nn.Parameter(torch.zeros(1, 1, 16))
        layer = nn.TransformerEncoderLayer(
            d_model=16, nhead=4, dim_feedforward=32, dropout=0.1,
            batch_first=True, activation="gelu", norm_first=False)
        self.enc = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.head = nn.Linear(16, 1)
    def forward(self, x):
        tokens = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
        tokens = torch.cat([self.cls.expand(x.shape[0], -1, -1), tokens], dim=1)
        return self.head(self.enc(tokens)[:, 0, :]).squeeze(-1)


def run_experiment(X, y, cols, seed, kind):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    ids = np.arange(len(y))
    train_ids, test_ids = train_test_split(ids, test_size=.20, stratify=y, random_state=seed)
    train_ids, val_ids = train_test_split(train_ids, test_size=.25,
                                          stratify=y[train_ids], random_state=seed)
    scaler = StandardScaler().fit(X.iloc[train_ids][cols].to_numpy(dtype=float))
    scaled = scaler.transform(X[cols].to_numpy(dtype=float)).astype("float32")
    tx = torch.from_numpy(scaled)
    ty = torch.tensor(y, dtype=torch.float32)
    model = MLP(len(cols)) if kind == "MLP" else TabTransformer(len(cols))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    criterion = nn.BCEWithLogitsLoss()
    best_loss, best_state, best_epoch, wait = float("inf"), None, 0, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = np.random.permutation(train_ids)
        for batch in np.array_split(order, max(1, int(np.ceil(len(order) / BATCH_SIZE)))):
            optimizer.zero_grad()
            loss = criterion(model(tx[batch]), ty[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(tx[val_ids]), ty[val_ids]))
        if val_loss < best_loss - .0001:
            best_loss, best_state, best_epoch, wait = val_loss, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            wait += 1
        if wait >= PATIENCE:
            break
    if best_state is None:
        raise RuntimeError("Не удалось сохранить лучшую модель")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(tx[test_ids])).numpy()
    pred, yt = (prob >= .5).astype(int), y[test_ids]
    metrics = {
        "seed": seed, "model": kind, "features": len(cols),
        "auc": roc_auc_score(yt, prob), "accuracy": accuracy_score(yt, pred),
        "f1": f1_score(yt, pred, zero_division=0),
        "precision": precision_score(yt, pred, zero_division=0),
        "recall": recall_score(yt, pred, zero_division=0),
        "epoch": best_epoch, "parameters": sum(p.numel() for p in model.parameters()),
        "train": len(train_ids), "validation": len(val_ids), "test": len(test_ids),
        "positives": int(y.sum()), "total": len(y), "test_positive_share": float(yt.mean()),
    }
    return metrics, model, scaler, test_ids


def freeze_analysis(X, model, scaler, test_ids, cols, seed, kind):
    """Изменяет один признак, фиксируя остальные признаки на значениях реальных тестовых анкет."""
    records = []
    baseline = X.iloc[test_ids][cols].copy()
    for feature in FREEZE_FEATURES:
        if feature not in cols:
            continue
        grid = np.quantile(X[feature].to_numpy(dtype=float), np.linspace(.05, .95, 19))
        for value in grid:
            frozen = baseline.copy()
            frozen.loc[:, feature] = value
            values = scaler.transform(frozen[cols].to_numpy(dtype=float)).astype("float32")
            model.eval()
            with torch.no_grad():
                mean_prob = torch.sigmoid(model(torch.from_numpy(values))).mean().item()
            records.append({"seed": seed, "model": kind, "feature": feature,
                            "feature_value": float(value),
                            "mean_predicted_probability": float(mean_prob)})
    return records


def save_freeze_results(rows):
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "freeze_analysis_all_seeds.csv", index=False, encoding="utf-8-sig")
    if df.empty:
        return
    summary = df.groupby(["model", "feature", "feature_value"], as_index=False)[
        "mean_predicted_probability"].mean()
    summary.to_csv(OUT / "freeze_analysis_summary.csv", index=False, encoding="utf-8-sig")
    for feature in FREEZE_FEATURES:
        part = summary[summary.feature == feature]
        if part.empty:
            continue
        plt.figure(figsize=(7, 4.5))
        for model_name in ("MLP", "Transformer"):
            line = part[part.model == model_name].sort_values("feature_value")
            if not line.empty:
                plt.plot(line.feature_value, line.mean_predicted_probability,
                         marker="o", label=model_name)
        plt.xlabel(feature)
        plt.ylabel("Средняя вероятность класса 1")
        plt.title(f"Freeze-анализ: {feature}")
        plt.ylim(0, 1)
        plt.grid(alpha=.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT / f"freeze_{feature}.png", dpi=160)
        plt.close()


def main():
    torch.set_num_threads(1)
    X, y = load_data()
    run_eda(X, y)
    result_rows, freeze_rows = [], []
    for cols in (DEMOGRAPHIC, FEATURES):
        for seed in SEEDS:
            for kind in ("MLP", "Transformer"):
                metrics, model, scaler, test_ids = run_experiment(X, y, cols, seed, kind)
                result_rows.append(metrics)
                print(json.dumps(metrics, ensure_ascii=False), flush=True)
                if len(cols) == len(FEATURES):
                    freeze_rows.extend(freeze_analysis(X, model, scaler, test_ids, cols, seed, kind))
    results = pd.DataFrame(result_rows)
    results.to_csv(OUT / "results_detailed.csv", index=False, encoding="utf-8-sig")
    summary = results.groupby(["features", "model"])[
        ["auc", "accuracy", "f1", "precision", "recall"]].agg(["mean", "std"])
    summary.to_csv(OUT / "results_summary.csv", encoding="utf-8-sig")
    print(summary.to_string())
    save_freeze_results(freeze_rows)
    print(f"Готово. Результаты: {OUT.resolve()}")


if __name__ == "__main__":
    main()
