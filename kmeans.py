import numpy as np


class KMeans:
    def __init__(self, n_clusters=3, max_iter=300, tol=1e-4,
                 n_init=10, random_state=None, init='k-means++'):

        self.n_clusters = n_clusters #кол во кластеров
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init #число запусков с разными инициализациями
        self.random_state = random_state
        self.init = init #cпособ инициализации

        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None

    # ---------- Вспомогательные методы ----------

    def _init_centroids(self, X, rng):
        n_samples, n_features = X.shape

        if self.init == 'random':
            idx = rng.choice(n_samples, self.n_clusters, replace=False)
            return X[idx].copy()


        centroids = np.empty((self.n_clusters, n_features), dtype=X.dtype)

        centroids[0] = X[rng.integers(n_samples)]
        #квадраты расстояний до ближайшего центроида
        closest_dist_sq = np.sum((X - centroids[0]) ** 2, axis=1)

        for k in range(1, self.n_clusters):
            # вероятности пропорциональны квадрату расстояния
            probs = closest_dist_sq / closest_dist_sq.sum()
            cumprobs = np.cumsum(probs)
            r = rng.random()
            idx = np.searchsorted(cumprobs, r)
            centroids[k] = X[idx]
            # обновляем ближайшие расстояния
            new_dist_sq = np.sum((X - centroids[k]) ** 2, axis=1)
            closest_dist_sq = np.minimum(closest_dist_sq, new_dist_sq)

        return centroids

    @staticmethod
    def _assign_labels(X, centroids): #индекс ближайшего центройда


        x_sq = np.sum(X ** 2, axis=1, keepdims=True)
        c_sq = np.sum(centroids ** 2, axis=1, keepdims=True).T
        dist_sq = x_sq - 2 * X @ centroids.T + c_sq
        return np.argmin(dist_sq, axis=1)

    @staticmethod
    def _update_centroids(X, labels, n_clusters):

        n_features = X.shape[1]
        centroids = np.empty((n_clusters, n_features), dtype=X.dtype)
        for k in range(n_clusters):
            mask = labels == k
            if mask.any():
                centroids[k] = X[mask].mean(axis=0)
            else:

                centroids[k] = np.nan
        return centroids



    def _fit_single(self, X, rng):
        centroids = self._init_centroids(X, rng)

        for it in range(self.max_iter):
            labels = self._assign_labels(X, centroids)
            new_centroids = self._update_centroids(X, labels, self.n_clusters)

            # обработка пустых кластеров: берём случайную точку
            empty = np.isnan(new_centroids).any(axis=1)
            if empty.any():
                # случайные точки, ещё не ставшие центроидами (упрощённо)
                idx = rng.choice(X.shape[0], empty.sum(), replace=False)
                new_centroids[empty] = X[idx]

            # сдвиг центроидов
            shift = np.sum((new_centroids - centroids) ** 2)
            centroids = new_centroids

            # инерция = сумма квадратов расстояний до своего центроида
            inertia = np.sum((X - centroids[labels]) ** 2)

            if shift <= self.tol:
                break

        labels = self._assign_labels(X, centroids)
        inertia = np.sum((X - centroids[labels]) ** 2)
        return centroids, labels, inertia

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)

        best = None
        for _ in range(self.n_init):
            centroids, labels, inertia = self._fit_single(X, rng)
            if best is None or inertia < best[2]:
                best = (centroids, labels, inertia)

        self.cluster_centers_, self.labels_, self.inertia_ = best
        return self

    def predict(self, X):
        """Кластеры для новых точек."""
        X = np.asarray(X, dtype=float)
        return self._assign_labels(X, self.cluster_centers_)

    def fit_predict(self, X):
        self.fit(X)
        return self.labels_

from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt

X, y_true = make_blobs(n_samples=500, centers=4, cluster_std=0.8,
                       random_state=42)

km = KMeans(n_clusters=4, n_init=10, random_state=42)
labels = km.fit_predict(X)

print("Инерция:", km.inertia_)
print("Центроиды:\n", km.cluster_centers_)

plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', s=20)
plt.scatter(km.cluster_centers_[:, 0], km.cluster_centers_[:, 1],
            c='red', marker='X', s=200)
plt.title("K-Means (реализация вручную)")
plt.show()