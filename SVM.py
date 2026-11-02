import numpy as np


class Kernel:
    @staticmethod
    def linear(X, Y):
        return X @ Y.T

    @staticmethod
    def rbf(X, Y, gamma=None):
        if gamma is None: gamma = 1.0 / X.shape[1]
        X2 = np.sum(X ** 2, axis=1)[:, None]
        Y2 = np.sum(Y ** 2, axis=1)[None, :]
        D2 = np.maximum(X2 + Y2 - 2 * (X @ Y.T), 0.0)
        return np.exp(-gamma * D2)

    @staticmethod
    def poly(X, Y, degree=3, coef0=1.0, gamma=None):
        if gamma is None: gamma = 1.0 / X.shape[1]
        return (gamma * (X @ Y.T) + coef0) ** degree

    @staticmethod
    def sigmoid(X, Y, gamma=None, coef0=0.0):
        if gamma is None: gamma = 1.0 / X.shape[1]
        return np.tanh(gamma * (X @ Y.T) + coef0)


def _make_kernel(name, **kw):
    if name == "linear": return lambda X, Y: Kernel.linear(X, Y)
    if name == "rbf": return lambda X, Y: Kernel.rbf(X, Y, gamma=kw.get("gamma"))
    if name == "poly": return lambda X, Y: Kernel.poly(X, Y, degree=kw.get("degree", 3), coef0=kw.get("coef0", 1.0),
                                                       gamma=kw.get("gamma"))
    if name == "sigmoid": return lambda X, Y: Kernel.sigmoid(X, Y, gamma=kw.get("gamma"), coef0=kw.get("coef0", 0.0))
    raise ValueError(f"Unknown kernel: {name}")


class _BinarySMO:
    def __init__(self, C=1.0, tol=1e-3, max_iter=2000, eps=1e-3):
        self.C = C
        self.tol = tol
        self.max_iter = max_iter
        self.eps = eps

    def fit_classification(self, K, y):
        n = len(y)
        alpha = np.zeros(n)
        b = 0.0

        def decision(i):
            return np.dot(alpha * y, K[:, i]) + b

        E = np.array([decision(i) - y[i] for i in range(n)])
        num_changed = 0
        examine_all = True
        it = 0

        while (num_changed > 0 or examine_all) and it < self.max_iter:
            it += 1
            num_changed = 0
            idxs = range(n) if examine_all else [i for i in range(n) if 1e-8 < alpha[i] < self.C - 1e-8]

            for i in idxs:
                Ei = E[i]
                r = y[i] * Ei
                if (r < -self.tol and alpha[i] < self.C) or (r > self.tol and alpha[i] > 0):
                    Ej_all = E - Ei
                    Ej_all[i] = 0.0
                    j = int(np.argmax(np.abs(Ej_all)))
                    Ej = E[j]

                    ai_o, aj_o = alpha[i], alpha[j]
                    yi, yj = y[i], y[j]

                    if yi != yj:
                        L = max(0.0, aj_o - ai_o)
                        H = min(self.C, self.C + aj_o - ai_o)
                    else:
                        L = max(0.0, ai_o + aj_o - self.C)
                        H = min(self.C, ai_o + aj_o)
                    if L >= H: continue

                    eta = 2 * K[i, j] - K[i, i] - K[j, j]
                    if eta >= 0: continue

                    aj_n = aj_o - yj * (Ei - Ej) / eta
                    aj_n = float(np.clip(aj_n, L, H))
                    if abs(aj_n - aj_o) < 1e-5: continue

                    ai_n = ai_o + yi * yj * (aj_o - aj_n)
                    alpha[i], alpha[j] = ai_n, aj_n

                    b1 = b - Ei - yi * (ai_n - ai_o) * K[i, i] - yj * (aj_n - aj_o) * K[i, j]
                    b2 = b - Ej - yi * (ai_n - ai_o) * K[i, j] - yj * (aj_n - aj_o) * K[j, j]

                    if 0 < ai_n < self.C:
                        b = b1
                    elif 0 < aj_n < self.C:
                        b = b2
                    else:
                        b = 0.5 * (b1 + b2)

                    E = np.array([np.dot(alpha * y, K[:, k]) + b - y[k] for k in range(n)])
                    num_changed += 1

            if examine_all:
                examine_all = False
            elif num_changed == 0:
                examine_all = True
        return alpha, b

    def fit_regression(self, K, y):
        n = len(y)
        alpha = np.zeros(n)
        alpha_s = np.zeros(n)
        b = float(np.mean(y))
        C, eps0 = self.C, self.eps
        tol = self.tol

        def beta():
            return alpha - alpha_s

        E = np.array([np.dot(beta(), K[:, i]) + b - y[i] for i in range(n)])
        num_changed = 0
        examine_all = True
        it = 0

        while (num_changed > 0 or examine_all) and it < self.max_iter:
            it += 1
            num_changed = 0
            idxs = range(n) if examine_all else [i for i in range(n) if
                                                 1e-8 < alpha[i] < C - 1e-8 or 1e-8 < alpha_s[i] < C - 1e-8]

            for i in idxs:
                Ei = E[i]
                yi = y[i]

                viol_up = (alpha[i] < C) and (yi - Ei > eps0 + tol)
                viol_dn = (alpha_s[i] < C) and (Ei - yi > eps0 + tol)
                if not (viol_up or viol_dn): continue

                Ej_all = E - Ei
                Ej_all[i] = 0.0
                j = int(np.argmax(np.abs(Ej_all)))
                Ej = E[j]

                eta = K[i, i] + K[j, j] - 2 * K[i, j]
                if eta <= 1e-8: continue

                bi_o = alpha[i] - alpha_s[i]
                bj_o = alpha[j] - alpha_s[j]

                # ИСПРАВЛЕН ЗНАК ДЛЯ МИНИМИЗАЦИИ
                delta = (Ej - Ei) / eta

                max_step = min(C - bi_o, C + bj_o)
                min_step = max(-C - bi_o, -C + bj_o)
                delta = np.clip(delta, min_step, max_step)

                bi_n = bi_o + delta
                bj_n = bj_o - delta

                alpha[i] = max(bi_n, 0.0)
                alpha_s[i] = max(-bi_n, 0.0)
                alpha[j] = max(bj_n, 0.0)
                alpha_s[j] = max(-bj_n, 0.0)

                E += (bi_n - bi_o) * K[i] + (bj_n - bj_o) * K[j]
                num_changed += 1

            b_cands = []
            mask_dn = (alpha > 1e-8) & (alpha < C - 1e-8)
            if np.any(mask_dn):
                for k in np.where(mask_dn)[0]:
                    b_cands.append(y[k] - np.dot(beta(), K[:, k]) - eps0)

            mask_up = (alpha_s > 1e-8) & (alpha_s < C - 1e-8)
            if np.any(mask_up):
                for k in np.where(mask_up)[0]:
                    b_cands.append(y[k] - np.dot(beta(), K[:, k]) + eps0)

            if b_cands:
                b = float(np.mean(b_cands))
            else:
                b = float(np.mean(y - K @ beta()))

            E = np.array([np.dot(beta(), K[:, k]) + b - y[k] for k in range(n)])

            if examine_all:
                examine_all = False
            elif num_changed == 0:
                examine_all = True

        return alpha - alpha_s, b


class SVM:
    def __init__(self, mode="classification", C=1.0, kernel="rbf", gamma=None, degree=3, coef0=1.0, epsilon=0.1,
                 tol=1e-3, max_iter=2000):
        assert mode in ("classification", "regression")
        self.mode = mode
        self.C = C
        self.kernel_name = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.epsilon = epsilon
        self.tol = tol
        self.max_iter = max_iter

    def _kernel_fn(self):
        return _make_kernel(self.kernel_name, gamma=self.gamma, degree=self.degree, coef0=self.coef0)

    def _solver(self):
        return _BinarySMO(C=self.C, tol=self.tol, max_iter=self.max_iter, eps=self.epsilon)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self._kernel = self._kernel_fn()
        if self.mode == "regression": return self._fit_regression(X, y.astype(float))
        return self._fit_classification(X, y)

    def _fit_classification(self, X, y):
        self.classes_ = np.unique(y)
        k = len(self.classes_)
        self.models_ = {}
        for i in range(k):
            for j in range(i + 1, k):
                ci, cj = self.classes_[i], self.classes_[j]
                mask = (y == ci) | (y == cj)
                Xi = X[mask]
                yi = np.where(y[mask] == ci, 1.0, -1.0)
                Ki = self._kernel(Xi, Xi)
                solver = self._solver()
                alpha, b = solver.fit_classification(Ki, yi)
                self.models_[(ci, cj)] = {"X": Xi, "alpha_y": alpha * yi, "b": b}
        return self

    def _fit_regression(self, X, y):
        K = self._kernel(X, X)
        solver = self._solver()
        beta, b = solver.fit_regression(K, y)
        self.X_train_ = X
        self.beta_ = beta
        self.b_ = b
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if self.mode == "regression":
            K = self._kernel(X, self.X_train_)
            return K @ self.beta_ + self.b_
        return self._predict_classification(X)

    def _predict_classification(self, X):
        n = X.shape[0]
        k = len(self.classes_)
        cls_to_idx = {c: i for i, c in enumerate(self.classes_)}
        votes = np.zeros((n, k))
        for (ci, cj), m in self.models_.items():
            K = self._kernel(X, m["X"])
            f = K @ m["alpha_y"] + m["b"]
            for r in range(n):
                if f[r] > 0:
                    votes[r, cls_to_idx[ci]] += 1
                else:
                    votes[r, cls_to_idx[cj]] += 1
        return self.classes_[np.argmax(votes, axis=1)]

    def score(self, X, y):
        y = np.asarray(y)
        pred = self.predict(X)
        if self.mode == "classification":
            return float(np.mean(pred == y))
        ss_res = np.sum((y - pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        return float(1 - ss_res / ss_tot)


# ============================================================
# ПРИМЕРЫ ИСПОЛЬЗОВАНИЯ
# ============================================================
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from sklearn.datasets import make_blobs, make_moons
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score, accuracy_score

    X, y = make_blobs(n_samples=400, n_features=2, centers=4,
                      cluster_std=1.0, random_state=42)

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

    clf = SVM(mode="classification", C=10.0, kernel="rbf", gamma=0.5, max_iter=1000)
    clf.fit(Xtr_s, ytr)

    print(f"  Accuracy train : {clf.score(Xtr_s, ytr):.3f}")
    print(f"  Accuracy test  : {clf.score(Xte_s, yte):.3f}")
    print(f"  Кол-во бинарных моделей: {len(clf.models_)}")

    # График
    x_min, x_max = Xtr_s[:, 0].min() - 0.5, Xtr_s[:, 0].max() + 0.5
    y_min, y_max = Xtr_s[:, 1].min() - 0.5, Xtr_s[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))
    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = clf.predict(grid).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.contourf(xx, yy, Z, alpha=0.4, cmap="viridis")
    ax.scatter(Xtr_s[:, 0], Xtr_s[:, 1], c=ytr, cmap="viridis", edgecolors="k", s=30, label="train")
    ax.scatter(Xte_s[:, 0], Xte_s[:, 1], c=yte, cmap="viridis", edgecolors="r", s=60, marker="^", label="test")
    ax.set_title(f"SVM RBF (4 classes) Accuracy = {clf.score(Xte_s, yte):.2f}")
    ax.legend()
    plt.tight_layout()
    plt.show()

    print()
    print("=" * 60)
    print("ПРИМЕР : Регрессия (y = x^3, RBF)")
    print("=" * 60)

    rng = np.random.default_rng(42)
    X_reg = rng.uniform(-2, 2, size=120).reshape(-1, 1)
    y_reg = (X_reg.ravel() ** 3) + 0.5 * rng.standard_normal(120)

    Xtr, Xte, ytr, yte = train_test_split(X_reg, y_reg, test_size=0.3, random_state=0)
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

    reg = SVM(mode="regression", C=10.0, kernel="rbf", gamma=0.5, epsilon=0.1, max_iter=5000)
    reg.fit(Xtr_s, ytr)

    y_pred = reg.predict(Xte_s)
    print(f"  R² : {r2_score(yte, y_pred):.3f}")
    print(f"  b  : {reg.b_:.4f}")

    x_line = np.linspace(-2.2, 2.2, 400).reshape(-1, 1)
    y_line = reg.predict(sc.transform(x_line))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(Xtr.ravel(), ytr, s=25, alpha=0.7, label="train")
    ax.scatter(Xte.ravel(), yte, s=70, c="orange", marker="^", label="test")
    ax.plot(x_line.ravel(), y_line, "r-", lw=2.5, label="SVR prediction")
    ax.fill_between(x_line.ravel(), y_line - 0.1, y_line + 0.1, color="red", alpha=0.3, label="ε-tube")

    ax.set_title(f"ε-SVR, RBF (y = x³ + noise)  R² = {r2_score(yte, y_pred):.2f}")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()