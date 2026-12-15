import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve

from train_baseline import load_split, add_features, make_preprocessor, make_models, best_f1_threshold, score
from train_baseline import NUMERIC_FEATURES, CATEGORICAL_FEATURES, LABEL

features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
train = add_features(load_split("data/processed", "train"))
val = add_features(load_split("data/processed", "validation"))
test = add_features(load_split("data/processed", "test"))

# gradient boosting, try a few settings
bestAP = 0
for lr in [0.03, 0.1]:
    for depth in [2, 3, 4]:
        gb = Pipeline([("prep", make_preprocessor()),
                       ("clf", HistGradientBoostingClassifier(learning_rate=lr, max_depth=depth, max_iter=200,
                                                              min_samples_leaf=20, class_weight="balanced",
                                                              random_state=42))])
        gb.fit(train[features], train[LABEL])
        ap = average_precision_score(val[LABEL], gb.predict_proba(val[features])[:, 1])
        print("lr", lr, "depth", depth, "val PR-AUC", round(ap, 3))
        if ap > bestAP:
            bestAP = ap
            bestModel = gb
            bestSettings = {"learning_rate": lr, "max_depth": depth}
print("best:", bestSettings)

# compare with logistic regression and random forest
models = make_models()
del models["majority_baseline"]
models["gradient_boosting"] = bestModel

results = {"gradient_boosting_settings": bestSettings}
plt.figure(figsize=(6, 5))
for name, model in models.items():
    model.fit(train[features], train[LABEL])
    valProb = model.predict_proba(val[features])[:, 1]
    testProb = model.predict_proba(test[features])[:, 1]
    t = best_f1_threshold(val[LABEL], valProb)
    results[name] = {"validation": score(val[LABEL], valProb, t), "test": score(test[LABEL], testProb, t)}
    print(name, results[name])

    p, r, _ = precision_recall_curve(val[LABEL], valProb)
    plt.plot(r, p, label=name.replace("_", " "))

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision recall on validation")
plt.legend()
plt.savefig("figures/precisionRecall.png", dpi=150)

with open("results/metrics_gradient_boosting.json", "w") as f:
    json.dump(results, f, indent=2)
