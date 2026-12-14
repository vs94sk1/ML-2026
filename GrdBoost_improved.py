"""
Ручная реализация Decision Tree, Random Forest и Gradient Boosting.
Зависимость для алгоритмов: NumPy. sklearn используется только
для генерации демонстрационных данных и разделения выборок.

Поддерживаются:
- DecisionTreeClassifier / DecisionTreeRegressor
- RandomForestClassifier / RandomForestRegressor
- GradientBoostingClassifier / GradientBoostingRegressor

Признаки X должны быть числовыми. NaN и бесконечности не поддерживаются.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np


# ---------------------------------------------------------------------
# Метрики
# ---------------------------------------------------------------------

def accuracy_score_manual(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError("Размеры y_true и y_pred должны совпадать")
    return float(np.mean(y_true == y_pred))


def r2_score_manual(y_true, y_pred) -> float:
    """
    Коэффициент детерминации R^2.
    1.0 — идеальные предсказания.
    0.0 — качество как у предсказания среднего y_true.
    Отрицательное значение — хуже предсказания среднего.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if y_true.shape != y_pred.shape:
        raise ValueError("Размеры y_true и y_pred должны совпадать")
    if y_true.ndim != 1:
        raise ValueError("Ожидаются одномерные массивы")
    if len(y_true) == 0:
        raise ValueError("Нельзя вычислить R^2 на пустой выборке")

    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))

    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0

    return 1.0 - ss_res / ss_tot


# ---------------------------------------------------------------------
# Дерево решений
# ---------------------------------------------------------------------

@dataclass
class TreeNode:
    feature: Optional[int] = None
    threshold: Optional[float] = None
    left: Optional["TreeNode"] = None
    right: Optional["TreeNode"] = None
    value: Any = None

    @property
    def is_leaf(self) -> bool:
        return self.feature is None


class DecisionTree:
    """Универсальное дерево решений для классификации и регрессии."""

    def __init__(
        self,
        task: str = "classification",
        criterion: Optional[str] = None,
        max_depth: Optional[int] = 5,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: Optional[int | float | str] = None,
        random_state: Optional[int] = None,
    ):
        if task not in ("classification", "regression"):
            raise ValueError("task должен быть classification или regression")
        if max_depth is not None and max_depth < 0:
            raise ValueError("max_depth должен быть неотрицательным или None")
        if min_samples_split < 2 or min_samples_leaf < 1:
            raise ValueError("Некорректные ограничения на число объектов")

        self.task = task
        self.criterion = criterion or (
            "gini" if task == "classification" else "mse"
        )
        allowed = ("gini", "entropy") if task == "classification" else ("mse",)
        if self.criterion not in allowed:
            raise ValueError(f"Для {task} доступны критерии: {allowed}")

        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

        self.root: Optional[TreeNode] = None
        self.n_features_in_: Optional[int] = None
        self.classes_: Optional[np.ndarray] = None
        self._rng = np.random.default_rng(random_state)

    def _impurity(self, y: np.ndarray) -> float:
        if len(y) == 0:
            return 0.0

        if self.task == "regression":
            values = y.astype(float)
            return float(np.mean((values - np.mean(values)) ** 2))

        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / counts.sum()

        if self.criterion == "gini":
            return float(1.0 - np.sum(probabilities ** 2))

        positive = probabilities > 0
        return float(
            -np.sum(probabilities[positive] * np.log2(probabilities[positive]))
        )

    def _leaf_value(self, y: np.ndarray):
        if self.task == "regression":
            return float(np.mean(y.astype(float)))

        labels, counts = np.unique(y, return_counts=True)
        return labels[np.argmax(counts)]

    def _feature_count(self, n_features: int) -> int:
        value = self.max_features

        if value is None:
            return n_features
        if value == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if value == "log2":
            return max(1, int(np.log2(n_features)))
        if isinstance(value, float):
            if not 0 < value <= 1:
                raise ValueError("Дробный max_features должен быть в диапазоне (0, 1]")
            return max(1, int(np.ceil(value * n_features)))
        if isinstance(value, int):
            if not 1 <= value <= n_features:
                raise ValueError("Некорректное целое значение max_features")
            return value

        raise ValueError("max_features: None, int, float, 'sqrt' или 'log2'")

    def _best_split(self, X: np.ndarray, y: np.ndarray):
        n_samples, n_features = X.shape
        parent_impurity = self._impurity(y)

        if parent_impurity <= 0:
            return None

        feature_ids = self._rng.choice(
            n_features,
            size=self._feature_count(n_features),
            replace=False,
        )

        best_gain = 0.0
        best_split = None

        for feature in feature_ids:
            values = np.unique(X[:, feature])
            if len(values) < 2:
                continue

            thresholds = values[:-1] + (values[1:] - values[:-1]) / 2.0

            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                n_left = int(np.sum(left_mask))
                n_right = n_samples - n_left

                if (
                    n_left < self.min_samples_leaf
                    or n_right < self.min_samples_leaf
                ):
                    continue

                y_left = y[left_mask]
                y_right = y[~left_mask]

                weighted_impurity = (
                    (n_left / n_samples) * self._impurity(y_left)
                    + (n_right / n_samples) * self._impurity(y_right)
                )
                gain = parent_impurity - weighted_impurity

                if gain > best_gain:
                    best_gain = gain
                    best_split = (int(feature), float(threshold), left_mask)

        return best_split

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> TreeNode:
        node = TreeNode(value=self._leaf_value(y))

        stop = (
            (self.max_depth is not None and depth >= self.max_depth)
            or len(y) < self.min_samples_split
            or self._impurity(y) <= 0
        )
        if stop:
            return node

        split = self._best_split(X, y)
        if split is None:
            return node

        feature, threshold, left_mask = split

        node.feature = feature
        node.threshold = threshold
        node.left = self._build(X[left_mask], y[left_mask], depth + 1)
        node.right = self._build(X[~left_mask], y[~left_mask], depth + 1)
        node.value = None

        return node

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
            raise ValueError("Ожидаются X формы (n_samples, n_features) и y формы (n_samples,)")
        if len(X) == 0 or X.shape[1] == 0:
            raise ValueError("Обучающая выборка не должна быть пустой")
        if not np.all(np.isfinite(X)):
            raise ValueError("X содержит NaN или бесконечные значения")

        if self.task == "regression":
            y = y.astype(float)
            if not np.all(np.isfinite(y)):
                raise ValueError("y содержит NaN или бесконечные значения")
        else:
            self.classes_ = np.unique(y)

        self.n_features_in_ = X.shape[1]
        self._rng = np.random.default_rng(self.random_state)
        self.root = self._build(X, y, 0)
        return self

    def _predict_one(self, row: np.ndarray):
        node = self.root
        while not node.is_leaf:
            if row[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.value

    def predict(self, X):
        if self.root is None:
            raise RuntimeError("Сначала вызовите fit()")

        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Число признаков не совпадает с обучающей выборкой")
        if not np.all(np.isfinite(X)):
            raise ValueError("X содержит NaN или бесконечные значения")

        return np.asarray([self._predict_one(row) for row in X])


class DecisionTreeClassifier(DecisionTree):
    def __init__(self, criterion="gini", **kwargs):
        super().__init__(task="classification", criterion=criterion, **kwargs)


class DecisionTreeRegressor(DecisionTree):
    def __init__(self, **kwargs):
        super().__init__(task="regression", criterion="mse", **kwargs)


# ---------------------------------------------------------------------
# Случайный лес
# ---------------------------------------------------------------------

class RandomForest:
    """Случайный лес: bootstrap-выборки и случайные подмножества признаков."""

    def __init__(
        self,
        task="classification",
        n_estimators=100,
        max_depth=8,
        min_samples_split=2,
        min_samples_leaf=2,
        max_features="sqrt",
        criterion=None,
        random_state=None,
    ):
        if task not in ("classification", "regression"):
            raise ValueError("Некорректная задача")
        if n_estimators < 1:
            raise ValueError("n_estimators должен быть положительным")

        self.task = task
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.criterion = criterion
        self.random_state = random_state

        self.trees_: list[DecisionTree] = []
        self.classes_: Optional[np.ndarray] = None
        self.n_features_in_: Optional[int] = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(X) == 0:
            raise ValueError("Некорректные размеры X и y")
        if not np.all(np.isfinite(X)):
            raise ValueError("X содержит NaN или бесконечные значения")

        rng = np.random.default_rng(self.random_state)
        self.n_features_in_ = X.shape[1]
        self.classes_ = np.unique(y) if self.task == "classification" else None
        self.trees_ = []

        for i in range(self.n_estimators):
            sample_ids = rng.integers(0, len(X), size=len(X))

            tree = DecisionTree(
                task=self.task,
                criterion=self.criterion,
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=None if self.random_state is None else self.random_state + i,
            )
            tree.fit(X[sample_ids], y[sample_ids])
            self.trees_.append(tree)

        return self

    def predict(self, X):
        if not self.trees_:
            raise RuntimeError("Сначала вызовите fit()")

        predictions = np.asarray([tree.predict(X) for tree in self.trees_])

        if self.task == "regression":
            return np.mean(predictions.astype(float), axis=0)

        result = []
        for column in predictions.T:
            labels, counts = np.unique(column, return_counts=True)
            result.append(labels[np.argmax(counts)])

        return np.asarray(result)


class RandomForestClassifier(RandomForest):
    def __init__(self, **kwargs):
        super().__init__(task="classification", **kwargs)


class RandomForestRegressor(RandomForest):
    def __init__(self, **kwargs):
        super().__init__(task="regression", **kwargs)


# ---------------------------------------------------------------------
# Градиентный бустинг
# ---------------------------------------------------------------------

class GradientBoosting:
    """
    Простой градиентный бустинг на собственных деревьях решений.

    Регрессия: квадратичная функция потерь, обучение на остатках.
    Бинарная классификация: логистическая функция потерь.
    Для классификации метки должны быть 0 и 1.

    Early stopping контролирует качество на отдельной валидационной
    части обучающей выборки и сохраняет лучшую последовательность деревьев.
    """

    def __init__(
        self,
        task="regression",
        n_estimators=300,
        learning_rate=0.03,
        max_depth=2,
        min_samples_split=2,
        min_samples_leaf=3,
        validation_fraction=0.1,
        n_iter_no_change=15,
        tol=1e-5,
        random_state=None,
    ):
        if task not in ("classification", "regression"):
            raise ValueError("task должен быть classification или regression")
        if n_estimators < 1 or learning_rate <= 0:
            raise ValueError("n_estimators и learning_rate должны быть положительными")
        if not 0 < validation_fraction < 0.5:
            raise ValueError("validation_fraction должен быть в диапазоне (0, 0.5)")
        if n_iter_no_change is not None and n_iter_no_change < 1:
            raise ValueError("n_iter_no_change должен быть положительным или None")

        self.task = task
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol
        self.random_state = random_state

        self.trees_: list[DecisionTreeRegressor] = []
        self.init_: Optional[float] = None
        self.classes_: Optional[np.ndarray] = None
        self.n_features_in_: Optional[int] = None
        self.best_iteration_: int = 0
        self.validation_loss_: list[float] = []

    @staticmethod
    def _sigmoid(z):
        z = np.clip(z, -40, 40)
        return 1.0 / (1.0 + np.exp(-z))

    def _loss(self, y, raw_prediction):
        if self.task == "regression":
            return float(np.mean((y - raw_prediction) ** 2))

        p = np.clip(self._sigmoid(raw_prediction), 1e-12, 1 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(X) < 5:
            raise ValueError("Ожидаются корректные X и y минимум для 5 объектов")
        if not np.all(np.isfinite(X)):
            raise ValueError("X содержит NaN или бесконечные значения")

        rng = np.random.default_rng(self.random_state)
        indices = rng.permutation(len(X))
        n_validation = max(1, int(len(X) * self.validation_fraction))

        validation_ids = indices[:n_validation]
        train_ids = indices[n_validation:]

        X_train, y_train = X[train_ids], y[train_ids]
        X_val, y_val = X[validation_ids], y[validation_ids]

        self.n_features_in_ = X.shape[1]
        self.trees_ = []
        self.validation_loss_ = []

        if self.task == "regression":
            y_train = y_train.astype(float)
            y_val = y_val.astype(float)

            if not np.all(np.isfinite(y_train)) or not np.all(np.isfinite(y_val)):
                raise ValueError("y содержит NaN или бесконечные значения")

            self.init_ = float(np.mean(y_train))
            current_train = np.full(len(y_train), self.init_, dtype=float)
            current_val = np.full(len(y_val), self.init_, dtype=float)

        else:
            labels = np.unique(y)
            if len(labels) != 2 or set(labels.tolist()) != {0, 1}:
                raise ValueError("GradientBoostingClassifier поддерживает метки 0 и 1")

            self.classes_ = labels
            y_train = y_train.astype(float)
            y_val = y_val.astype(float)

            p = np.clip(np.mean(y_train), 1e-7, 1 - 1e-7)
            self.init_ = float(np.log(p / (1 - p)))
            current_train = np.full(len(y_train), self.init_, dtype=float)
            current_val = np.full(len(y_val), self.init_, dtype=float)

        best_loss = self._loss(y_val, current_val)
        best_trees = []
        best_iteration = 0
        rounds_without_improvement = 0

        for i in range(self.n_estimators):
            if self.task == "regression":
                # Антиградиент квадратичной ошибки — остатки.
                pseudo_residual = y_train - current_train
            else:
                # Антиградиент логистической функции потерь.
                pseudo_residual = y_train - self._sigmoid(current_train)

            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                random_state=None if self.random_state is None else self.random_state + i,
            )
            tree.fit(X_train, pseudo_residual)

            train_update = tree.predict(X_train).astype(float)
            val_update = tree.predict(X_val).astype(float)

            current_train += self.learning_rate * train_update
            current_val += self.learning_rate * val_update

            self.trees_.append(tree)
            current_loss = self._loss(y_val, current_val)
            self.validation_loss_.append(current_loss)

            if current_loss < best_loss - self.tol:
                best_loss = current_loss
                best_trees = self.trees_.copy()
                best_iteration = i + 1
                rounds_without_improvement = 0
            else:
                rounds_without_improvement += 1

            if (
                self.n_iter_no_change is not None
                and rounds_without_improvement >= self.n_iter_no_change
            ):
                break

        # Возвращаем модель к лучшей итерации, а не к последней.
        if best_trees:
            self.trees_ = best_trees
            self.best_iteration_ = best_iteration
        else:
            self.best_iteration_ = len(self.trees_)

        return self

    def _raw_predict(self, X):
        if self.init_ is None:
            raise RuntimeError("Сначала вызовите fit()")

        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Число признаков не совпадает с обучающей выборкой")
        if not np.all(np.isfinite(X)):
            raise ValueError("X содержит NaN или бесконечные значения")

        result = np.full(len(X), self.init_, dtype=float)
        for tree in self.trees_:
            result += self.learning_rate * tree.predict(X).astype(float)

        return result

    def predict(self, X):
        raw = self._raw_predict(X)

        if self.task == "regression":
            return raw

        return (self._sigmoid(raw) >= 0.5).astype(int)

    def predict_proba(self, X):
        if self.task != "classification":
            raise AttributeError("predict_proba доступен только для классификации")

        probability_1 = self._sigmoid(self._raw_predict(X))
        return np.column_stack((1 - probability_1, probability_1))


class GradientBoostingRegressor(GradientBoosting):
    def __init__(self, **kwargs):
        super().__init__(task="regression", **kwargs)


class GradientBoostingClassifier(GradientBoosting):
    def __init__(self, **kwargs):
        super().__init__(task="classification", **kwargs)


# ---------------------------------------------------------------------
# Демонстрация и сравнение
# ---------------------------------------------------------------------

if __name__ == "__main__":
    from sklearn.datasets import make_classification, make_regression
    from sklearn.model_selection import train_test_split

    RANDOM_STATE = 42

    print("=" * 60)
    print("КЛАССИФИКАЦИЯ")
    print("=" * 60)

    Xc, yc = make_classification(
        n_samples=500,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        random_state=RANDOM_STATE,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        Xc,
        yc,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=yc,
    )

    classification_models = [
        (
            "Decision Tree",
            DecisionTreeClassifier(
                max_depth=5,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=100,
                max_depth=8,
                min_samples_leaf=2,
                max_features="sqrt",
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "Gradient Boosting",
            GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=2,
                min_samples_leaf=3,
                random_state=RANDOM_STATE,
            ),
        ),
    ]

    for name, model in classification_models:
        model.fit(X_train, y_train)
        prediction = model.predict(X_test)
        print(f"{name} accuracy: {accuracy_score_manual(y_test, prediction):.3f}")

    print("\n" + "=" * 60)
    print("РЕГРЕССИЯ")
    print("=" * 60)

    Xr, yr = make_regression(
        n_samples=500,
        n_features=8,
        n_informative=6,
        noise=15,
        random_state=RANDOM_STATE,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        Xr,
        yr,
        test_size=0.25,
        random_state=RANDOM_STATE,
    )

    # Базовая модель: всегда предсказывает среднее y_train.
    baseline_prediction = np.full(len(y_test), np.mean(y_train))
    baseline_r2 = r2_score_manual(y_test, baseline_prediction)
    print(f"Baseline (mean) R2: {baseline_r2:.3f}")

    regression_models = [
        (
            "Decision Tree",
            DecisionTreeRegressor(
                max_depth=8,
                min_samples_leaf=3,
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "Random Forest",
            RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                min_samples_leaf=2,
                max_features="sqrt",
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "Gradient Boosting",
            GradientBoostingRegressor(
                n_estimators=300,
                learning_rate=0.03,
                max_depth=2,
                min_samples_leaf=3,
                validation_fraction=0.1,
                n_iter_no_change=20,
                tol=1e-5,
                random_state=RANDOM_STATE,
            ),
        ),
    ]

    for name, model in regression_models:
        model.fit(X_train, y_train)
        prediction = model.predict(X_test)
        score = r2_score_manual(y_test, prediction)

        if isinstance(model, GradientBoostingRegressor):
            print(
                f"{name} R2: {score:.3f} "
                f"(best_iteration={model.best_iteration_})"
            )
        else:
            print(f"{name} R2: {score:.3f}")

    print("\nПримечание: R2 может быть отрицательным.")
    print("Чем ближе R2 к 1, тем лучше качество регрессии.")
