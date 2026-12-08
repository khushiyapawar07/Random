# Random
# Exp 1: Linear Regression & Logistic Regression
1(a) Linear Regression
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("dataset.csv").dropna(subset=["target"])
X = pd.get_dummies(df.drop("target", axis=1), drop_first=True)
X = X.fillna(X.median(numeric_only=True))
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression().fit(X_train, y_train)
y_pred = model.predict(X_test)
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# 1(b) Logistic Regression

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv("dataset.csv").dropna(subset=["target"])
X = pd.get_dummies(df.drop("target", axis=1), drop_first=True)
X = X.fillna(X.median(numeric_only=True))
y = df["target"]
X = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d")
plt.show()
 Exp 2: PCA, SVD & LDA

# 2(a) PCA
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

df = pd.read_csv("dataset.csv")
X = pd.get_dummies(df.drop("target", axis=1), drop_first=True)
X = StandardScaler().fit_transform(X.fillna(X.median(numeric_only=True)))
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)
print("PCA Shape:", X_pca.shape)
print("Explained Variance:", pca.explained_variance_ratio_)

plt.scatter(X_pca[:, 0], X_pca[:, 1])
plt.title("PCA")
plt.show()

# 2(b) SVD

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD

df = pd.read_csv("dataset.csv")
X = pd.get_dummies(df.drop("target", axis=1), drop_first=True)
X = StandardScaler().fit_transform(X.fillna(X.median(numeric_only=True)))
svd = TruncatedSVD(n_components=2)
X_svd = svd.fit_transform(X)
print("SVD Shape:", X_svd.shape)
print("Singular Values:", svd.singular_values_)

plt.scatter(X_svd[:, 0], X_svd[:, 1])
plt.title("SVD")
plt.show()


# 2(c) LDA

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

df = pd.read_csv("dataset.csv").dropna(subset=["target"])
X = pd.get_dummies(df.drop("target", axis=1), drop_first=True)
X = StandardScaler().fit_transform(X.fillna(X.median(numeric_only=True)))
y = LabelEncoder().fit_transform(df["target"])
lda = LinearDiscriminantAnalysis(n_components=1)
X_lda = lda.fit_transform(X, y)
print("LDA Shape:", X_lda.shape)

plt.scatter(X_lda[:, 0], np.zeros_like(X_lda[:, 0]), c=y, cmap="viridis")
plt.title("LDA")
plt.show()



#  Exp 3: Compare SVM & Random Forest

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

df = pd.read_csv("dataset.csv").dropna(subset=["target"])
X = pd.get_dummies(df.drop("target", axis=1), drop_first=True)
X = X.fillna(X.median(numeric_only=True))
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
rf_pred = rf.predict(X_test)
# SVM (requires scaling)
scaler = StandardScaler()
svm = SVC(kernel="rbf").fit(scaler.fit_transform(X_train), y_train)
svm_pred = svm.predict(scaler.transform(X_test))
# Compare
scores = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1"],
    "Random Forest": [
        accuracy_score(y_test, rf_pred),
        precision_score(y_test, rf_pred, average="weighted"),
        recall_score(y_test, rf_pred, average="weighted"),
        f1_score(y_test, rf_pred, average="weighted"),
    ],
    "SVM": [
        accuracy_score(y_test, svm_pred),
        precision_score(y_test, svm_pred, average="weighted"),
        recall_score(y_test, svm_pred, average="weighted"),
        f1_score(y_test, svm_pred, average="weighted"),
    ]
})
print(scores)
scores.set_index("Metric").plot(kind="bar")
plt.show()


#  Exp 4: Self-Organizing Maps (SOM)

import pandas as pd
import matplotlib.pyplot as plt
from minisom import MiniSom
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv("dataset.csv")
X = df.select_dtypes(include="number").fillna(0)
X = MinMaxScaler().fit_transform(X)
som = MiniSom(x=5, y=5, input_len=X.shape[1], sigma=1.0, learning_rate=0.5)
som.random_weights_init(X)
som.train_random(X, 100)
print("Quantization Error:", som.quantization_error(X))
print("Winning Neuron for Sample 0:", som.winner(X[0]))
plt.pcolor(som.distance_map().T, cmap="coolwarm")
plt.colorbar()
plt.show()


# Exp 5: Fuzzy Set & Operations

import numpy as np

A = np.array([0.2, 0.5, 0.7, 0.9, 1.0])
B = np.array([0.8, 0.6, 0.4, 0.3, 0.1])
print("Union (A U B):", np.maximum(A, B))
print("Intersection (A ∩ B):", np.minimum(A, B))
print("Complement of A:", np.round(1 - A, 2))
print("Complement of B:", np.round(1 - B, 2))
print("Difference (A - B):", np.round(np.minimum(A, 1 - B), 2))


# Exp 6: Fuzzy Controller System 

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

temp = ctrl.Antecedent(np.arange(0, 41, 1), "temp")
hum = ctrl.Antecedent(np.arange(0, 101, 1), "hum")
fan = ctrl.Consequent(np.arange(0, 101, 1), "fan")

temp.automf(3, names=["low", "med", "high"])
hum.automf(3, names=["low", "med", "high"])
fan.automf(3, names=["slow", "med", "fast"])

r1 = ctrl.Rule(temp["low"] & hum["low"], fan["slow"])
r2 = ctrl.Rule(temp["med"] | hum["med"], fan["med"])
r3 = ctrl.Rule(temp["high"] | hum["high"], fan["fast"])

sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem([r1, r2, r3]))
sim.input["temp"] = 30
sim.input["hum"] = 70
sim.compute()
print("Fan Speed:", round(sim.output["fan"], 2))


# Exp 7: Newton's Method Optimization 

def f(x): return x**2 - 4*x + 4
def df(x): return 2*x - 4
def ddf(x): return 2
x = 10.0
for i in range(10):
    x = x - df(x) / ddf(x)
print("Optimal x:", x)
print("Minimum f(x):", f(x))

# Exp 8: Genetic Algorithm Optimization

import random
def fitness(x): return x**2
pop = [random.randint(0, 31) for _ in range(10)]
for _ in range(50):
    pop.sort(key=fitness, reverse=True)
    parents = pop[:5]
    children = []
    for p in parents:
        child = (p + random.randint(0, 31)) // 2
        if random.random() < 0.1:
            child = random.randint(0, 31)
        children.append(child)
    pop = parents + children

best = max(pop, key=fitness)
print("Best Solution:", best, "| Max Fitness:", fitness(best))

