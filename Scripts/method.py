import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    cross_val_score,
    train_test_split,
)

df = pd.read_csv("Datasets/brain-cancer-gene-expression-cumida.zip")
df = df[df["type"].isin(["glioblastoma", "normal"])]
#should be 34 samples of glioblastoma and 13 samples of normal tissue, total 47 samples


#Remove Affymetrix quality-control probes so only real genes remain, probabl not in cumida
gene_cols = [c for c in df.columns if c not in ["samples", "type"] and not c.startswith("AFFX-")]
x = df[gene_cols].reset_index(drop=True)
y = df["type"].reset_index(drop=True)

print(x.shape, y.shape)  # should be (47, 54676) and (47,)
print(y.value_counts())  # should be 34 glioblastoma and 13 normal tissue

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, stratify=y, random_state=42 #stratify ensures the same ratio of cancerous to non cancerous in both testing and training
)
#because the dataset is small, without stratify y it often results in a training set with no normal tissue samples or a testing set with no normal samples, which is not good for accurate metrics

clf = RandomForestClassifier(n_estimators=250, random_state=42)
clf.fit(x_train, y_train)
y_pred = clf.predict(x_test)

print(f"Single Split Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))


#cross validation because the dataset is small and we want to get a better estimate of the model's performance
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42) #splits dataset into 5 folds, trains on one fold, tests on the others, repeats the process 10 times, and ensures that each fold has the same ratio of cancerous to non-cancerous samples
cv_scores = cross_val_score(clf, x, y, cv=cv, scoring="accuracy", n_jobs=-1)
print(f"5x10 Repeated CV Accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
