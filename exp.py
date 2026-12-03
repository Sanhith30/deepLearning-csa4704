"""
PRACTICAL SKELETONS - Deep Learning Lab (Sets A to T)
=====================================================
Each function = one experiment topic. Copy the function body into your exam
program, replace the synthetic data with the data the question gives, and add
your own labels/titles. Every function follows the same 5 steps:
    1 BUILD  2 VERIFY  3 PLOT  4 COMPARE  5 JUSTIFY (write 1-2 lines of inference)

Set A (vector/matrix, covariance+eigen, distributions+Bayes, entropy+KL) is not
repeated here: use the full programs from our earlier chat.

INDEX
  B1 bias_variance          B2 optimisers            B3 linalg_nn_prep      B4 norms_distances
  C1 rank_det_inverse       C2 svd_compression       C3 feature_scaling     C4 gaussian_mle
  D1 joint_conditional      D2 clt                   D3 gradient_check      D4 lr_schedules
  E1 perceptron             E2 two_layer_backprop    E3 mlp_churn           E4 regularisation
  F1 cnn_classifier         F2 cnn_hyperparams       F3 activations         F4 softmax_ce
  G1 weight_init            G2 batch_norm            G3 conv_pool_scratch   G4 transfer_learning
  H1 augmentation           H2 class_imbalance       H3 feature_maps        H4 error_analysis
  I1 rnn_forecast           I2 unrolled_rnn          I3 bptt_gradients      I4 rnn_vs_lstm
  J1 grad_clipping          J2 keras_tuner           J3 tokenise_pad        J4 embeddings
  K1 many_to_one            K2 many_to_many          K3 lstm_gates          K4 gru_gates
  L1 bidirectional          L2 seq2seq               L3 attention           L4 forecast_compare
  M1 pca_scratch            M2 ppca                  M3 factor_analysis     M4 ica
  N1 bayes_net              N2 bn_inference_sampling N3 pca_vs_truncsvd     O1 pca_recon_error
  P1 mrf                    Q1 rbm_class (RBM/CD/PCD/Gibbs/free energy)
  Q2 dbn                    Q3 dbm_meanfield         Q4 conv_rbm
  R1 vae                    R2 gan                   R3 cgan                R4 gen_eval
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
sig = lambda x: 1.0 / (1.0 + np.exp(-x))


# ======================= COMMON HELPERS =======================
def heatmap(M, xl=None, yl=None, title="", cmap="viridis", annot=True):
    plt.figure(figsize=(6, 5))
    plt.imshow(M, cmap=cmap)
    plt.colorbar()
    if xl is not None:
        plt.xticks(range(len(xl)), xl, rotation=45)
    if yl is not None:
        plt.yticks(range(len(yl)), yl)
    if annot:
        for r in range(M.shape[0]):
            for c in range(M.shape[1]):
                plt.text(c, r, f"{M[r, c]:.2f}", ha="center", va="center", fontsize=7)
    plt.title(title)
    plt.show()


def curves(hist, title=""):
    """Plot loss/accuracy curves from a Keras History object."""
    h = hist.history
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(h["loss"], label="train")
    if "val_loss" in h:
        plt.plot(h["val_loss"], label="val")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.title("Loss"); plt.legend()
    acc = [k for k in h if "acc" in k and not k.startswith("val")]
    if acc:
        plt.subplot(1, 2, 2)
        plt.plot(h[acc[0]], label="train")
        if "val_" + acc[0] in h:
            plt.plot(h["val_" + acc[0]], label="val")
        plt.xlabel("epoch"); plt.ylabel("accuracy"); plt.title("Accuracy"); plt.legend()
    plt.suptitle(title)
    plt.show()


def windows(series, w):
    """Sliding windows: X[i] = series[i:i+w], y[i] = series[i+w]."""
    X = np.array([series[i:i + w] for i in range(len(series) - w)])
    y = series[w:]
    return X[..., None], y


# ======================= SET B =======================
def bias_variance():  # B1
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_squared_error
    f = lambda x: np.sin(2 * np.pi * x)                        # hidden true function
    X = np.sort(rng.uniform(0, 1, 150))[:, None]
    y = f(X).ravel() + rng.normal(0, 0.2, 150)
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.3, random_state=0)
    xs = np.linspace(0, 1, 200)[:, None]
    mk = lambda d: make_pipeline(PolynomialFeatures(d), StandardScaler(), LinearRegression())
    degrees = [1, 3, 9, 15]
    # fitted curves
    plt.figure(figsize=(12, 3))
    for i, d in enumerate(degrees):
        m = mk(d).fit(Xtr, ytr)
        plt.subplot(1, 4, i + 1)
        plt.scatter(Xtr, ytr, s=6)
        plt.plot(xs, m.predict(xs), "r")
        plt.title(f"degree {d}")
    plt.show()
    # train vs validation error vs complexity
    tr, va = [], []
    for d in range(1, 16):
        m = mk(d).fit(Xtr, ytr)
        tr.append(mean_squared_error(ytr, m.predict(Xtr)))
        va.append(mean_squared_error(yva, m.predict(Xva)))
    plt.plot(range(1, 16), tr, label="train"); plt.plot(range(1, 16), va, label="validation")
    plt.xlabel("degree"); plt.ylabel("MSE"); plt.legend(); plt.show()
    best = int(np.argmin(va)) + 1
    print("Best degree (lowest validation MSE):", best)
    # bias^2 and variance by repeated resampling
    for d in degrees:
        preds = []
        for _ in range(100):
            idx = rng.choice(len(Xtr), len(Xtr), replace=True)       # bootstrap
            preds.append(mk(d).fit(Xtr[idx], ytr[idx]).predict(xs))
        preds = np.array(preds)
        bias2 = np.mean((preds.mean(0) - f(xs).ravel()) ** 2)
        var = np.mean(preds.var(0))
        print(f"degree {d:2d}: bias^2={bias2:.4f}  variance={var:.4f}")


def optimisers():  # B2
    # --- from scratch on loss f(w) = w1^2 + 10*w2^2 ---
    grad = lambda w: np.array([2 * w[0], 20 * w[1]])
    def run(kind, lr=0.04, steps=60, beta=0.9):
        w = np.array([4.0, 1.5]); v = np.zeros(2); path = [w.copy()]
        for _ in range(steps):
            g = grad(w)
            if kind == "sgd":
                g = g + rng.normal(0, 1.0, 2)                    # noisy gradient
            if kind == "momentum":
                v = beta * v + g; w = w - lr * v
            else:
                w = w - lr * g
            path.append(w.copy())
        return np.array(path)
    paths = {k: run(k) for k in ["gd", "sgd", "momentum"]}
    gx, gy = np.meshgrid(np.linspace(-5, 5, 200), np.linspace(-2, 2, 200))
    plt.contour(gx, gy, gx ** 2 + 10 * gy ** 2, levels=25, cmap="gray")
    for k, p in paths.items():
        plt.plot(p[:, 0], p[:, 1], "o-", ms=2, label=k)
    plt.legend(); plt.title("Optimiser paths"); plt.show()
    # --- Keras: same model, different optimisers ---
    from tensorflow import keras
    X = rng.normal(size=(1000, 4)); y = X @ np.array([3., -2., 1., .5]) + rng.normal(0, .1, 1000)
    opts = {"SGD": lambda: keras.optimizers.SGD(0.01),
            "SGD+Momentum": lambda: keras.optimizers.SGD(0.01, momentum=0.9),
            "Adam": lambda: keras.optimizers.Adam(0.01)}
    for name, mk_opt in opts.items():
        m = keras.Sequential([keras.layers.Input((4,)), keras.layers.Dense(16, activation="relu"),
                              keras.layers.Dense(1)])
        m.compile(mk_opt(), "mse")
        h = m.fit(X, y, epochs=30, batch_size=32, verbose=0)
        plt.plot(h.history["loss"], label=name)
    plt.yscale("log"); plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.show()
    # --- vary learning rate: repeat the loop above with lr in [0.0001, 0.01, 0.5, 2.0] ---


def linalg_nn_prep():  # B3
    df = pd.DataFrame({"age": [25, 40, 31, 52], "spend": [200, 540, 330, 610],
                       "visits": [5, 12, 8, 15], "purchases": [2, 9, 4, 11]})
    A = df.values.astype(float)                                   # 4 x 4 customer-feature matrix
    B = rng.normal(size=A.shape)
    print("A+B\n", A + B); print("A-B\n", A - B)
    print("A@B.T shape", (A @ B.T).shape, "| elementwise A*B shape", (A * B).shape)
    try:
        np.dot(A, rng.normal(size=(3, 2)))                       # (4x4)@(3x2) invalid
    except ValueError as e:
        print("Dimension mismatch ->", e)
    T = rng.normal(size=(4, 2))                                  # transformation: 4 features -> 2
    Y = (A - A.mean(0)) / A.std(0) @ T
    fig, ax = plt.subplots(1, 2)
    ax[0].imshow(A, aspect="auto"); ax[0].set_title("Original")
    ax[1].imshow(Y, aspect="auto"); ax[1].set_title("Transformed")
    plt.show()


def norms_distances():  # B4
    from scipy.spatial.distance import cdist
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    X = np.array([[120, 10, 3, 80], [100, 9, 4, 75], [30, 2, 1, 40], [35, 3, 2, 45], [110, 12, 5, 90]], float)
    names = ["L1", "L2", "L_inf"]
    for i, x in enumerate(X):
        print(f"learner {i}: L1={np.linalg.norm(x, 1):.1f} L2={np.linalg.norm(x, 2):.1f} Linf={np.linalg.norm(x, np.inf):.1f}")
    def closest(D):
        D = D.copy(); np.fill_diagonal(D, np.inf)
        return np.unravel_index(np.argmin(D), D.shape)
    Xs = StandardScaler().fit_transform(X)
    for label, data in [("raw", X), ("standardised", Xs)]:
        for metric in ["euclidean", "cityblock", "cosine"]:
            D = cdist(data, data, metric)
            print(label, metric, "closest pair:", closest(D))
    P = PCA(2).fit_transform(Xs)
    plt.scatter(P[:, 0], P[:, 1])
    for i, p in enumerate(P):
        plt.annotate(f"L{i}", p)
    plt.title("2-D projection"); plt.show()


# ======================= SET C =======================
def rank_det_inverse():  # C1
    A = np.array([[2., 1, 0], [1, 3, 1], [0, 1, 4]])             # full rank
    R = rng.normal(size=(4, 3))                                  # rectangular
    S = A.copy(); S[:, 2] = S[:, 0] + S[:, 1]                    # dependent column
    for name, M in [("A", A), ("R", R), ("S", S)]:
        print(name, "shape", M.shape, "rank", np.linalg.matrix_rank(M),
              "det", round(np.linalg.det(M), 4) if M.shape[0] == M.shape[1] else "n/a")
    print("A inverse check:", np.allclose(A @ np.linalg.inv(A), np.eye(3)))
    try:
        np.linalg.inv(S)
    except np.linalg.LinAlgError as e:
        print("S is singular ->", e)


def svd_compression():  # C2
    from sklearn.datasets import load_sample_image
    img = load_sample_image("china.jpg").mean(axis=2)           # grayscale matrix
    U, s, Vt = np.linalg.svd(img, full_matrices=False)
    m, n = img.shape
    ks = [5, 20, 50, 100]
    fig, ax = plt.subplots(1, len(ks) + 1, figsize=(16, 3))
    ax[0].imshow(img, cmap="gray"); ax[0].set_title("original")
    for a, k in zip(ax[1:], ks):
        rec = (U[:, :k] * s[:k]) @ Vt[:k]
        err = np.linalg.norm(img - rec) / np.linalg.norm(img)
        cr = m * n / (k * (m + n + 1))
        a.imshow(rec, cmap="gray"); a.set_title(f"k={k}\nerr={err:.3f} CR={cr:.1f}")
        print(f"k={k}: relative error {err:.4f}, compression ratio {cr:.2f}")
    plt.show()


def feature_scaling():  # C3
    from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
    from sklearn.linear_model import SGDRegressor
    n = 300
    df = pd.DataFrame({"mileage": rng.normal(60000, 20000, n), "engine": rng.normal(1600, 300, n),
                       "age": rng.integers(1, 15, n).astype(float)})
    y = 0.0001 * df.mileage + 0.01 * df.engine - 500 * df.age + rng.normal(0, 200, n) + 20000
    reps = {"raw": df.values, "minmax": MinMaxScaler().fit_transform(df),
            "standard": StandardScaler().fit_transform(df), "robust": RobustScaler().fit_transform(df)}
    for name, X in reps.items():
        m = SGDRegressor(max_iter=5000, tol=1e-4, random_state=0).fit(X, (y - y.mean()) / y.std())
        print(f"{name:9s} iterations to converge: {m.n_iter_:5d}  cond(X)={np.linalg.cond(X):.1f}")
    # also plot histograms of each feature before/after, then recommend one with a reason


def gaussian_mle():  # C4
    from scipy.stats import norm
    mu, sd = 5.0, 2.0
    for n in [10, 100, 1000, 10000]:
        x = rng.normal(mu, sd, n)
        mu_hat = x.mean(); var_hat = np.mean((x - mu_hat) ** 2)  # MLE: divide by n
        print(f"n={n:6d}: mu_hat={mu_hat:.3f}  sigma2_hat={var_hat:.3f}  (true {mu}, {sd ** 2})")
    x = rng.normal(mu, sd, 200)
    M, S = np.meshgrid(np.linspace(3, 7, 100), np.linspace(1, 4, 100))
    LL = np.array([[norm.logpdf(x, m, s).sum() for m in M[0]] for s in S[:, 0]])
    plt.contourf(M, S, LL, 30); plt.colorbar(label="log-likelihood")
    plt.scatter(x.mean(), x.std(), c="r"); plt.xlabel("mu"); plt.ylabel("sigma"); plt.show()


# ======================= SET D =======================
def joint_conditional():  # D1
    n = 500
    fever = rng.random(n) < 0.3
    cough = rng.random(n) < np.where(fever, 0.7, 0.2)
    flu = rng.random(n) < np.where(fever & cough, 0.6, 0.05)
    df = pd.DataFrame({"fever": fever, "cough": cough, "flu": flu})
    joint = pd.crosstab([df.fever, df.cough], df.flu, normalize="all")
    print("Joint:\n", joint); print("Marginal flu:\n", df.flu.value_counts(normalize=True))
    pf = df.groupby(["fever", "cough"]).flu.mean()                # P(flu | fever, cough)
    print("P(flu | fever,cough):\n", pf)
    # verify P(A,B) = P(A|B)P(B) and total probability P(A) = sum P(A|B)P(B)
    pB = df.fever.mean(); pA_B = df[df.fever].flu.mean()
    print("P(flu,fever) direct", (df.flu & df.fever).mean(), "vs P(flu|fever)P(fever)", pA_B * pB)
    pf.unstack().plot.bar(); plt.ylabel("P(flu | ...)"); plt.show()


def clt():  # D2
    from scipy.stats import norm
    pop = rng.exponential(2.0, 100000)                           # skewed population
    mu, sd = pop.mean(), pop.std()
    fig, ax = plt.subplots(1, 4, figsize=(15, 3))
    for a, n in zip(ax, [1, 5, 30, 100]):
        means = rng.choice(pop, (2000, n)).mean(axis=1)
        a.hist(means, bins=40, density=True)
        xs = np.linspace(means.min(), means.max(), 200)
        a.plot(xs, norm.pdf(xs, mu, sd / np.sqrt(n)), "r")      # N(mu, sigma^2/n)
        a.set_title(f"n={n}, std={means.std():.2f}")
    plt.show()


def gradient_check():  # D3
    f = lambda w: np.sum(w ** 2) + np.sin(w[0]) * w[1] ** 2
    g = lambda w: np.array([2 * w[0] + np.cos(w[0]) * w[1] ** 2, 2 * w[1] + 2 * np.sin(w[0]) * w[1]])
    w = np.array([0.7, -1.3]); ga = g(w)
    def num(w, h, kind):
        out = np.zeros_like(w)
        for i in range(len(w)):
            e = np.zeros_like(w); e[i] = h
            out[i] = (f(w + e) - f(w)) / h if kind == "fwd" else (f(w + e) - f(w - e)) / (2 * h)
        return out
    hs = np.logspace(-12, 0, 25)
    ef = [np.linalg.norm(num(w, h, "fwd") - ga) for h in hs]
    ec = [np.linalg.norm(num(w, h, "ctr") - ga) for h in hs]
    plt.loglog(hs, ef, label="forward"); plt.loglog(hs, ec, label="central")
    plt.xlabel("step h"); plt.ylabel("gradient error"); plt.legend(); plt.show()
    print("best h (central):", hs[int(np.argmin(ec))])


def lr_schedules():  # D4
    from tensorflow import keras
    X = rng.normal(size=(2000, 8)); y = (X[:, :3].sum(1) > 0).astype(int)
    E = 40; lr0 = 0.05
    sched = {"fixed": lambda e, lr: lr0,
             "step": lambda e, lr: lr0 * 0.5 ** (e // 10),
             "exp": lambda e, lr: lr0 * np.exp(-0.08 * e),
             "cosine": lambda e, lr: 0.5 * lr0 * (1 + np.cos(np.pi * e / E))}
    for name, fn in sched.items():
        m = keras.Sequential([keras.layers.Input((8,)), keras.layers.Dense(16, activation="relu"),
                              keras.layers.Dense(1, activation="sigmoid")])
        m.compile(keras.optimizers.SGD(lr0), "binary_crossentropy", metrics=["accuracy"])
        h = m.fit(X, y, epochs=E, validation_split=0.2, verbose=0,
                  callbacks=[keras.callbacks.LearningRateScheduler(fn)])
        plt.plot(h.history["val_loss"], label=name)
    plt.xlabel("epoch"); plt.ylabel("validation loss"); plt.legend(); plt.show()


# ======================= SET E =======================
def perceptron():  # E1
    X = np.vstack([rng.normal([2, 2], .6, (50, 2)), rng.normal([-2, -2], .6, (50, 2))])
    y = np.array([1] * 50 + [0] * 50)
    w = np.zeros(2); b = 0.0; lr = 0.1
    for ep in range(20):
        errs = 0
        for xi, yi in zip(X, y):
            yhat = 1 if xi @ w + b >= 0 else 0                   # weighted sum + step
            d = lr * (yi - yhat)
            w += d * xi; b += d; errs += int(d != 0)
        print(f"epoch {ep}: w={w.round(2)} b={b:.2f} errors={errs}")
        if errs == 0:
            break
    xs = np.linspace(-4, 4, 50)
    plt.scatter(X[:, 0], X[:, 1], c=y); plt.plot(xs, -(w[0] * xs + b) / w[1], "k")
    plt.title("Learned decision boundary"); plt.show()
    # XOR: X=[[0,0],[0,1],[1,0],[1,1]], y=[0,1,1,0] -> errors never reach 0 (not linearly separable)
    z = np.linspace(-6, 6, 100)
    plt.plot(z, (z >= 0).astype(float), label="step"); plt.plot(z, sig(z), label="sigmoid")
    plt.plot(z, np.maximum(0, z), label="ReLU"); plt.legend(); plt.show()


def two_layer_backprop():  # E2
    from sklearn.datasets import make_moons
    X, y = make_moons(300, noise=0.15, random_state=0); y = y[:, None]
    nh = 8
    P = {"W1": rng.normal(0, .5, (2, nh)), "b1": np.zeros(nh), "W2": rng.normal(0, .5, (nh, 1)), "b2": np.zeros(1)}
    def fwd(X, P):
        a1 = sig(X @ P["W1"] + P["b1"]); a2 = sig(a1 @ P["W2"] + P["b2"]); return a1, a2
    def loss(X, y, P):
        a2 = fwd(X, P)[1]; return -np.mean(y * np.log(a2 + 1e-9) + (1 - y) * np.log(1 - a2 + 1e-9))
    def grads(X, y, P):
        a1, a2 = fwd(X, P); n = len(X)
        d2 = (a2 - y) / n                                        # BCE + sigmoid
        d1 = (d2 @ P["W2"].T) * a1 * (1 - a1)                    # chain rule
        return {"W2": a1.T @ d2, "b2": d2.sum(0), "W1": X.T @ d1, "b1": d1.sum(0)}
    # numerical check on one weight
    G = grads(X, y, P); eps = 1e-5
    P["W1"][0, 0] += eps; lp = loss(X, y, P); P["W1"][0, 0] -= 2 * eps; lm = loss(X, y, P); P["W1"][0, 0] += eps
    print("analytic", G["W1"][0, 0], "numeric", (lp - lm) / (2 * eps))
    L = []
    for ep in range(3000):
        G = grads(X, y, P)
        for k in P:
            P[k] -= 1.0 * G[k]
        L.append(loss(X, y, P))
    plt.plot(L); plt.xlabel("epoch"); plt.ylabel("BCE"); plt.show()
    gx, gy = np.meshgrid(np.linspace(-2, 3, 200), np.linspace(-1.5, 2, 200))
    Z = fwd(np.c_[gx.ravel(), gy.ravel()], P)[1].reshape(gx.shape)
    plt.contourf(gx, gy, Z, 20, cmap="RdBu", alpha=.6); plt.scatter(X[:, 0], X[:, 1], c=y.ravel()); plt.show()


def mlp_churn():  # E3
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, confusion_matrix
    from tensorflow import keras
    n = 2000
    df = pd.DataFrame({"tenure": rng.integers(1, 72, n), "charges": rng.normal(70, 25, n),
                       "contract": rng.choice(["monthly", "yearly", "two-year"], n),
                       "complaints": rng.poisson(1, n), "usage": rng.normal(20, 8, n)})
    p = sig(0.03 * df.charges - 0.05 * df.tenure + 0.5 * df.complaints + (df.contract == "monthly") - 1)
    y = (rng.random(n) < p).astype(int)
    ct = ColumnTransformer([("num", StandardScaler(), ["tenure", "charges", "complaints", "usage"]),
                            ("cat", OneHotEncoder(), ["contract"])])
    Xtr, Xte, ytr, yte = train_test_split(df, y, test_size=.2, random_state=0, stratify=y)
    Xtr = ct.fit_transform(Xtr); Xte = ct.transform(Xte)
    for width in [8, 32, 128]:                                   # vary hidden width
        m = keras.Sequential([keras.layers.Input((Xtr.shape[1],)),
                              keras.layers.Dense(width, activation="relu"),
                              keras.layers.Dense(width // 2, activation="relu"),
                              keras.layers.Dense(1, activation="sigmoid")])
        m.compile("adam", "binary_crossentropy", metrics=["accuracy"])
        h = m.fit(Xtr, ytr, epochs=30, validation_split=.2, verbose=0)
        pred = (m.predict(Xte, verbose=0).ravel() > .5).astype(int)
        print("width", width); print(classification_report(yte, pred)); print(confusion_matrix(yte, pred))
    curves(h, "MLP churn")


def regularisation():  # E4
    from tensorflow import keras
    from sklearn.model_selection import train_test_split
    X = rng.normal(size=(500, 8)); y = (X[:, 0] * X[:, 1] + X[:, 2] + rng.normal(0, .5, 500) > 0).astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.3, random_state=0)
    def build(l2=0.0, drop=0.0):
        return keras.Sequential([keras.layers.Input((8,)),
            keras.layers.Dense(256, activation="relu", kernel_regularizer=keras.regularizers.l2(l2)),
            keras.layers.Dropout(drop),
            keras.layers.Dense(256, activation="relu", kernel_regularizer=keras.regularizers.l2(l2)),
            keras.layers.Dropout(drop), keras.layers.Dense(1, activation="sigmoid")])
    configs = {"baseline": dict(), **{f"L2={l}": dict(l2=l) for l in [1e-4, 1e-3, 1e-2]},
               **{f"drop={d}": dict(drop=d) for d in [.2, .3, .5]}}
    rows = []
    for name, cfg in configs.items():
        m = build(**cfg); m.compile("adam", "binary_crossentropy", metrics=["accuracy"])
        m.fit(Xtr, ytr, epochs=100, validation_split=.2, verbose=0)
        tr = m.evaluate(Xtr, ytr, verbose=0)[1]; te = m.evaluate(Xte, yte, verbose=0)[1]
        rows.append((name, tr, te, tr - te))
    m = build(); m.compile("adam", "binary_crossentropy", metrics=["accuracy"])
    m.fit(Xtr, ytr, epochs=200, validation_split=.2, verbose=0,
          callbacks=[keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)])
    tr = m.evaluate(Xtr, ytr, verbose=0)[1]; te = m.evaluate(Xte, yte, verbose=0)[1]
    rows.append(("early stop", tr, te, tr - te))
    print(pd.DataFrame(rows, columns=["model", "train_acc", "test_acc", "gap"]).round(3))


# ======================= SET F =======================
def cnn_classifier():  # F1
    from tensorflow import keras
    from sklearn.metrics import confusion_matrix
    (xtr, ytr), (xte, yte) = keras.datasets.cifar10.load_data()   # substitute for waste dataset
    xtr, xte = xtr / 255., xte / 255.; ytr, yte = ytr.ravel(), yte.ravel()
    xtr, ytr = xtr[:10000], ytr[:10000]                           # small subset for speed
    m = keras.Sequential([keras.layers.Input((32, 32, 3)),
        keras.layers.Conv2D(32, 3, activation="relu"), keras.layers.MaxPooling2D(),
        keras.layers.Conv2D(64, 3, activation="relu"), keras.layers.MaxPooling2D(),
        keras.layers.Flatten(), keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(10, activation="softmax")])
    m.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    h = m.fit(xtr, ytr, epochs=10, validation_split=.1, verbose=0)
    curves(h, "CNN")
    pred = m.predict(xte, verbose=0).argmax(1)
    heatmap(confusion_matrix(yte, pred), title="Confusion matrix", annot=True)
    bad = np.where(pred != yte)[0][:8]                            # sample misclassifications
    for i, k in enumerate(bad):
        plt.subplot(2, 4, i + 1); plt.imshow(xte[k]); plt.title(f"T{yte[k]} P{pred[k]}"); plt.axis("off")
    plt.show()
    fm = keras.Model(m.inputs, m.layers[0].output).predict(xte[:1], verbose=0)[0]   # first conv maps
    for i in range(8):
        plt.subplot(2, 4, i + 1); plt.imshow(fm[..., i], cmap="viridis"); plt.axis("off")
    plt.show()


def cnn_hyperparams():  # F2
    import time
    from tensorflow import keras
    (xtr, ytr), (xte, yte) = keras.datasets.cifar10.load_data()
    xtr, xte = xtr[:8000] / 255., xte[:2000] / 255.; ytr, yte = ytr[:8000].ravel(), yte[:2000].ravel()
    def build(n_conv=2, k=3, filters=32, pool="max", bn=False):
        L = [keras.layers.Input((32, 32, 3))]
        for i in range(n_conv):
            L.append(keras.layers.Conv2D(filters * 2 ** i, k, padding="same", activation="relu"))
            if bn: L.append(keras.layers.BatchNormalization())
            L.append(keras.layers.MaxPooling2D() if pool == "max" else keras.layers.AveragePooling2D())
        L += [keras.layers.Flatten(), keras.layers.Dense(10, activation="softmax")]
        return keras.Sequential(L)
    rows = []
    for cfg in [dict(n_conv=2), dict(n_conv=3), dict(n_conv=4), dict(k=5), dict(filters=16),
                dict(pool="avg"), dict(bn=True)]:
        m = build(**cfg); m.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
        t = time.time(); m.fit(xtr, ytr, epochs=5, batch_size=64, verbose=0); t = time.time() - t
        rows.append({**cfg, "acc": m.evaluate(xte, yte, verbose=0)[1], "params": m.count_params(), "time_s": round(t, 1)})
    print(pd.DataFrame(rows))        # vary lr / batch_size the same way


def activations():  # F3
    z = np.linspace(-6, 6, 400)
    f = {"sigmoid": (sig(z), sig(z) * (1 - sig(z))), "tanh": (np.tanh(z), 1 - np.tanh(z) ** 2),
         "ReLU": (np.maximum(0, z), (z > 0).astype(float)),
         "LeakyReLU": (np.where(z > 0, z, .01 * z), np.where(z > 0, 1, .01))}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k, (a, d) in f.items():
        ax[0].plot(z, a, label=k); ax[1].plot(z, d, label=k)
    ax[0].set_title("activation"); ax[1].set_title("derivative"); ax[0].legend(); plt.show()
    for zz in [-10, 10]:
        print(f"z={zz}: sigmoid' = {sig(zz) * (1 - sig(zz)):.2e}, tanh' = {1 - np.tanh(zz) ** 2:.2e}")
    softmax = lambda v: np.exp(v - v.max()) / np.exp(v - v.max()).sum()
    print("softmax:", softmax(np.array([2., 1., .1])), "sum =", softmax(np.array([2., 1., .1])).sum())


def softmax_ce():  # F4
    from tensorflow import keras
    from sklearn.datasets import make_blobs
    X, y = make_blobs(600, centers=3, random_state=0)
    softmax = lambda z: np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)
    p = softmax(rng.normal(size=(5, 3))); print("row sums:", p.sum(1))
    Y = np.eye(3)[y[:5]]
    cce = -np.sum(Y * np.log(p), axis=1)                          # categorical
    scce = -np.log(p[np.arange(5), y[:5]])                        # sparse
    print("categorical == sparse:", np.allclose(cce, scce))
    m = keras.Sequential([keras.layers.Input((2,)), keras.layers.Dense(16, activation="relu"),
                          keras.layers.Dense(3, activation="softmax")])
    m.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    h = m.fit(X, y, epochs=40, verbose=0); plt.plot(h.history["loss"]); plt.show()
    print(np.c_[m.predict(X[:5], verbose=0).round(3), y[:5]])


# ======================= SET G =======================
def weight_init():  # G1
    n, layers = 200, 8
    X = rng.normal(size=(500, n))
    inits = {"zeros": lambda i, o: np.zeros((i, o)), "normal(0,1)": lambda i, o: rng.normal(0, 1, (i, o)),
             "Xavier": lambda i, o: rng.normal(0, np.sqrt(2 / (i + o)), (i, o)),
             "He": lambda i, o: rng.normal(0, np.sqrt(2 / i), (i, o))}
    for act_name, act in [("tanh", np.tanh), ("relu", lambda z: np.maximum(0, z))]:
        for name, init in inits.items():
            a = X; stds = []
            for _ in range(layers):
                a = act(a @ init(n, n)); stds.append(a.std())
            print(f"{act_name:5s} {name:12s} activation std per layer:", np.round(stds, 4))
    # then plot histograms of activations at each layer and train one Keras net per initialiser
    # (kernel_initializer="zeros" | "random_normal" | "glorot_uniform" | "he_normal")


def batch_norm():  # G2
    from tensorflow import keras
    from sklearn.datasets import make_moons
    X, y = make_moons(2000, noise=.25, random_state=0)
    def build(bn):
        L = [keras.layers.Input((2,))]
        for _ in range(4):
            L.append(keras.layers.Dense(32)); 
            if bn: L.append(keras.layers.BatchNormalization())
            L.append(keras.layers.Activation("relu"))
        L.append(keras.layers.Dense(1, activation="sigmoid")); return keras.Sequential(L)
    for bn in [False, True]:
        m = build(bn); m.compile(keras.optimizers.Adam(0.01), "binary_crossentropy", metrics=["accuracy"])
        h = m.fit(X, y, epochs=40, validation_split=.2, verbose=0)
        plt.plot(h.history["val_loss"], label=f"BN={bn}")
    plt.legend(); plt.show()


def conv_pool_scratch():  # G3
    img = rng.random((8, 8))                                      # replace with a real grayscale image
    def conv2d(I, K, stride=1, pad=0):
        I = np.pad(I, pad); f = K.shape[0]
        out = (I.shape[0] - f) // stride + 1
        R = np.zeros((out, out))
        for i in range(out):
            for j in range(out):
                R[i, j] = np.sum(I[i * stride:i * stride + f, j * stride:j * stride + f] * K)
        return R
    def pool(I, f=2, mode="max"):
        out = I.shape[0] // f; fn = np.max if mode == "max" else np.mean
        return np.array([[fn(I[i * f:(i + 1) * f, j * f:(j + 1) * f]) for j in range(out)] for i in range(out)])
    edge = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]); blur = np.ones((3, 3)) / 9
    c = conv2d(img, edge, stride=1, pad=1); print(img.shape, "->", c.shape, "->", pool(c).shape)
    # verify output size: (n + 2p - f)/s + 1 ; plot original, kernels, conv outputs, pooled maps


def transfer_learning():  # G4
    from tensorflow import keras
    # data: keras.utils.image_dataset_from_directory("products/", image_size=(96, 96), validation_split=.2, ...)
    base = keras.applications.MobileNetV2(input_shape=(96, 96, 3), include_top=False, weights="imagenet")
    base.trainable = False                                        # stage 1: frozen base
    inp = keras.Input((96, 96, 3))
    x = keras.applications.mobilenet_v2.preprocess_input(inp)
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    out = keras.layers.Dense(1, activation="sigmoid")(x)
    m = keras.Model(inp, out)
    m.compile(keras.optimizers.Adam(1e-3), "binary_crossentropy", metrics=["accuracy"])
    # m.fit(train_ds, validation_data=val_ds, epochs=5)
    base.trainable = True                                         # stage 2: fine-tune last layers
    for layer in base.layers[:-20]:
        layer.trainable = False
    m.compile(keras.optimizers.Adam(1e-5), "binary_crossentropy", metrics=["accuracy"])
    # m.fit(train_ds, validation_data=val_ds, epochs=5); m.evaluate(test_ds)   (imagenet weights need internet)


# ======================= SET H =======================
def augmentation():  # H1
    from tensorflow import keras
    aug = keras.Sequential([keras.layers.RandomFlip("horizontal"), keras.layers.RandomRotation(.1),
                            keras.layers.RandomTranslation(.1, .1), keras.layers.RandomZoom(.1),
                            keras.layers.RandomBrightness(.2)])
    (xtr, ytr), (xte, yte) = keras.datasets.cifar10.load_data()
    xtr, ytr = xtr[:2000] / 255., ytr[:2000].ravel(); xte, yte = xte[:2000] / 255., yte[:2000].ravel()
    def build(use_aug):
        L = [keras.layers.Input((32, 32, 3))] + ([aug] if use_aug else [])
        L += [keras.layers.Conv2D(32, 3, activation="relu"), keras.layers.MaxPooling2D(),
              keras.layers.Conv2D(64, 3, activation="relu"), keras.layers.MaxPooling2D(),
              keras.layers.Flatten(), keras.layers.Dense(10, activation="softmax")]
        return keras.Sequential(L)                                # augmentation layers are inactive at test time
    for use in [False, True]:
        m = build(use); m.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
        h = m.fit(xtr, ytr, epochs=20, validation_split=.2, verbose=0); curves(h, f"augmentation={use}")
        print("test acc:", m.evaluate(xte, yte, verbose=0)[1])


def class_imbalance():  # H2
    from tensorflow import keras
    from sklearn.metrics import classification_report
    from sklearn.utils.class_weight import compute_class_weight
    X = rng.normal(size=(3000, 10)); y = (rng.random(3000) < .05).astype(int)   # 5% defects
    X[y == 1] += 1.0
    print(np.bincount(y)); plt.bar(["normal", "defect"], np.bincount(y)); plt.show()
    cw = compute_class_weight("balanced", classes=np.unique(y), y=y); cw = dict(enumerate(cw)); print(cw)
    for name, kw in [("baseline", {}), ("class_weight", {"class_weight": cw})]:
        m = keras.Sequential([keras.layers.Input((10,)), keras.layers.Dense(32, activation="relu"),
                              keras.layers.Dense(1, activation="sigmoid")])
        m.compile("adam", "binary_crossentropy"); m.fit(X, y, epochs=30, verbose=0, **kw)
        print(name); print(classification_report(y, (m.predict(X, verbose=0).ravel() > .5).astype(int)))


def feature_maps():  # H3
    from tensorflow import keras
    # m = a trained CNN built with keras.Sequential([...Input(...)...])  (see cnn_classifier)
    # convs = [l for l in m.layers if isinstance(l, keras.layers.Conv2D)]
    # fm_model = keras.Model(m.inputs, [l.output for l in convs])
    # maps = fm_model.predict(img[None])
    # for each layer: plot first 8 channels -> early = edges, middle = textures, deep = parts/abstract
    pass


def error_analysis():  # H4
    from sklearn.metrics import confusion_matrix, classification_report
    # y_true, y_pred from model.predict(test).argmax(1)
    y_true = rng.integers(0, 4, 400); y_pred = np.where(rng.random(400) < .8, y_true, rng.integers(0, 4, 400))
    cm = confusion_matrix(y_true, y_pred); print(classification_report(y_true, y_pred))
    off = cm.copy(); np.fill_diagonal(off, 0)
    pairs = sorted([(off[i, j], i, j) for i in range(4) for j in range(4) if i != j], reverse=True)[:3]
    print("Most confused (count, true, pred):", pairs)
    # show misclassified images with plt.imshow; write corrective actions (more data, augmentation, ...)


# ======================= SET I =======================
def rnn_forecast():  # I1
    from tensorflow import keras
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    t = np.arange(24 * 120)
    s = pd.Series(50 + 10 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 1, len(t)))
    s.iloc[rng.choice(len(s), 20, replace=False)] = np.nan
    s = s.interpolate()                                           # handle missing values
    sc = MinMaxScaler(); v = sc.fit_transform(s.values[:, None]).ravel()
    X, y = windows(v, 24); cut = int(.8 * len(X))                 # chronological split
    Xtr, Xte, ytr, yte = X[:cut], X[cut:], y[:cut], y[cut:]
    m = keras.Sequential([keras.layers.Input((24, 1)), keras.layers.SimpleRNN(32), keras.layers.Dense(1)])
    m.compile("adam", "mse"); m.fit(Xtr, ytr, epochs=15, validation_split=.1, verbose=0)
    p = m.predict(Xte, verbose=0).ravel()
    a, b = sc.inverse_transform(yte[:, None]).ravel(), sc.inverse_transform(p[:, None]).ravel()
    print("MAE", mean_absolute_error(a, b), "RMSE", np.sqrt(mean_squared_error(a, b)))
    plt.plot(a[:200], label="actual"); plt.plot(b[:200], label="predicted"); plt.legend(); plt.show()


def unrolled_rnn():  # I2
    from tensorflow import keras
    import networkx as nx
    units, T = 3, 5
    x = rng.normal(size=(1, T, 2)).astype("float32")
    layer = keras.layers.SimpleRNN(units, return_sequences=True)
    keras_h = layer(x).numpy()[0]
    Wxh, Whh, b = [w.numpy() for w in layer.weights]
    h = np.zeros(units); hs = []
    for t in range(T):
        h = np.tanh(x[0, t] @ Wxh + h @ Whh + b); hs.append(h)   # h_t = tanh(x W_xh + h_{t-1} W_hh + b)
    print("manual == keras:", np.allclose(np.array(hs), keras_h, atol=1e-5))
    G = nx.DiGraph(); pos = {}
    for t in range(T):
        for n_, yy in [("x", 0), ("h", 1), ("y", 2)]:
            G.add_node(f"{n_}{t + 1}"); pos[f"{n_}{t + 1}"] = (t, yy)
        G.add_edge(f"x{t + 1}", f"h{t + 1}", label="W_xh"); G.add_edge(f"h{t + 1}", f"y{t + 1}", label="W_hy")
        if t: G.add_edge(f"h{t}", f"h{t + 1}", label="W_hh")
    nx.draw(G, pos, with_labels=True, node_size=900, node_color="lightblue")
    nx.draw_networkx_edge_labels(G, pos, nx.get_edge_attributes(G, "label")); plt.show()
    plt.plot(np.array(hs)); plt.xlabel("time step"); plt.ylabel("h"); plt.show()


def bptt_gradients():  # I3
    import tensorflow as tf
    from tensorflow import keras
    for act in ["tanh", "relu"]:
        for T in [10, 50, 100]:
            cell = keras.layers.SimpleRNNCell(16, activation=act)
            x = tf.random.normal((1, T, 1)); state = [tf.zeros((1, 16))]; hs = []
            with tf.GradientTape() as tape:
                for t in range(T):
                    _, state = cell(x[:, t, :], state); hs.append(state[0])
                loss = tf.reduce_sum(hs[-1] ** 2)
            g = tape.gradient(loss, hs)
            norms = [float(tf.norm(gi)) if gi is not None else 0. for gi in g]
            plt.semilogy(norms, label=f"{act} T={T}")
    plt.xlabel("time step"); plt.ylabel("||dL/dh_t||"); plt.legend(); plt.show()
    # gradient shrinks going backwards (vanishing) or grows (exploding) -> explain from plot


def rnn_vs_lstm():  # I4 (also L4 with GRU added)
    import time
    from tensorflow import keras
    t = np.arange(730)
    s = 100 + 20 * np.sin(2 * np.pi * t / 7) + 15 * np.sin(2 * np.pi * t / 365) + rng.normal(0, 3, 730)
    v = (s - s.min()) / (s.max() - s.min()); X, y = windows(v, 30); cut = int(.8 * len(X))
    res = {}
    for name, L in [("SimpleRNN", keras.layers.SimpleRNN), ("LSTM", keras.layers.LSTM), ("GRU", keras.layers.GRU)]:
        m = keras.Sequential([keras.layers.Input((30, 1)), L(32), keras.layers.Dense(1)]); m.compile("adam", "mse")
        t0 = time.time(); m.fit(X[:cut], y[:cut], epochs=20, validation_split=.1, verbose=0); dt = time.time() - t0
        p = m.predict(X[cut:], verbose=0).ravel(); e = y[cut:] - p
        res[name] = {"MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()),
                     "MAPE%": 100 * np.mean(np.abs(e / (y[cut:] + 1e-8))), "time_s": dt}
        plt.plot(p[:100], label=name)
    plt.plot(y[cut:][:100], "k", label="actual"); plt.legend(); plt.show(); print(pd.DataFrame(res).T.round(4))


# ======================= SET J =======================
def grad_clipping():  # J1
    import tensorflow as tf
    from tensorflow import keras
    X = rng.normal(size=(256, 30, 4)).astype("float32"); y = rng.normal(size=(256, 1)).astype("float32")
    def train(**clip):
        m = keras.Sequential([keras.layers.Input((30, 4)), keras.layers.SimpleRNN(32, activation="relu"), keras.layers.Dense(1)])
        opt = keras.optimizers.SGD(0.5, **clip); gn, ls = [], []
        for step in range(100):
            with tf.GradientTape() as tape:
                loss = tf.reduce_mean((m(X) - y) ** 2)
            g = tape.gradient(loss, m.trainable_variables)
            gn.append(float(tf.linalg.global_norm(g))); ls.append(float(loss))       # log BEFORE clipping
            opt.apply_gradients(zip(g, m.trainable_variables))
        return gn, ls
    for name, kw in [("none", {}), ("clipnorm=1", {"clipnorm": 1.0}), ("clipvalue=0.5", {"clipvalue": 0.5})]:
        gn, ls = train(**kw); plt.semilogy(gn, label=name)
        print(name, "NaN loss?", any(np.isnan(ls)))
    plt.xlabel("step"); plt.ylabel("global grad norm"); plt.legend(); plt.show()


def keras_tuner():  # J2
    import keras_tuner as kt
    from tensorflow import keras
    (xtr, ytr), _ = keras.datasets.imdb.load_data(num_words=5000)
    xtr = keras.utils.pad_sequences(xtr[:5000], maxlen=100); ytr = ytr[:5000]
    def make_builder(cell):
        def build(hp):
            Cell = {"rnn": keras.layers.SimpleRNN, "lstm": keras.layers.LSTM, "gru": keras.layers.GRU}[cell]
            m = keras.Sequential([keras.layers.Input((100,)),
                keras.layers.Embedding(5000, hp.Choice("emb", [16, 32, 64])),
                Cell(hp.Int("units", 16, 64, step=16)), keras.layers.Dropout(hp.Float("drop", 0., .5, step=.1)),
                keras.layers.Dense(1, activation="sigmoid")])
            m.compile(keras.optimizers.Adam(hp.Choice("lr", [1e-2, 1e-3])), "binary_crossentropy", metrics=["accuracy"])
            return m
        return build
    for cell in ["rnn", "lstm", "gru"]:
        tuner = kt.RandomSearch(make_builder(cell), objective="val_accuracy", max_trials=5,
                                directory="kt", project_name=cell, overwrite=True)
        tuner.search(xtr, ytr, epochs=3, validation_split=.2, verbose=0)
        print(cell, tuner.get_best_hyperparameters(1)[0].values)


def tokenise_pad():  # J3
    from tensorflow import keras
    texts = ["My order has not arrived!!", "Refund please, refund", "App crashes on login", "How do I reset my password?"]
    clean = [t.lower() for t in texts]
    before = [len(t.split()) for t in clean]
    vec = keras.layers.TextVectorization(max_tokens=50, output_sequence_length=6)   # pad/truncate to 6
    vec.adapt(clean); seq = vec(clean).numpy()
    print(vec.get_vocabulary()[:10]); print(seq)
    plt.hist(before, alpha=.5, label="before"); plt.hist([(r > 0).sum() for r in seq], alpha=.5, label="after truncation")
    plt.legend(); plt.show()          # try max_tokens and sequence length variations


def embeddings():  # J4
    from tensorflow import keras
    from sklearn.decomposition import PCA
    texts = ["great movie loved it", "terrible movie hated it", "wonderful acting great plot",
             "awful plot bad acting", "loved the great story", "hated the bad story"] * 20
    y = np.array([1, 0, 1, 0, 1, 0] * 20)
    vec = keras.layers.TextVectorization(max_tokens=50, output_sequence_length=6); vec.adapt(texts)
    m = keras.Sequential([keras.layers.Input((1,), dtype="string"), vec,
        keras.layers.Embedding(50, 8), keras.layers.GlobalAveragePooling1D(), keras.layers.Dense(1, activation="sigmoid")])
    m.compile("adam", "binary_crossentropy"); m.fit(np.array(texts), y, epochs=30, verbose=0)
    E = m.layers[1].get_weights()[0]; vocab = vec.get_vocabulary()      # embedding matrix (vocab x dim)
    P = PCA(2).fit_transform(E); plt.scatter(P[:, 0], P[:, 1])
    for i, w in enumerate(vocab):
        plt.annotate(w, P[i])
    plt.show()


# ======================= SET K =======================
def many_to_one():  # K1
    from tensorflow import keras
    texts = ["team wins the final match", "stock market rises today", "new phone chip launched", "doctor advises daily exercise"] * 50
    y = np.array([0, 1, 2, 3] * 50)                               # sports, business, tech, health
    vec = keras.layers.TextVectorization(max_tokens=100, output_sequence_length=8); vec.adapt(texts)
    X = vec(np.array(texts)).numpy()
    m = keras.Sequential([keras.layers.Input((8,)), keras.layers.Embedding(100, 16), keras.layers.SimpleRNN(32),
                          keras.layers.Dense(4, activation="softmax")])
    m.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    h = m.fit(X, y, epochs=20, validation_split=.2, verbose=0); curves(h)
    # sklearn confusion_matrix + f1_score(average="macro") on a held-out split


def many_to_many():  # K2
    from tensorflow import keras
    # sentences as token id lists, tags as label id lists, both padded to the same length with 0
    X = rng.integers(1, 20, (200, 6)); Y = (X % 3)                # toy tagging rule
    m = keras.Sequential([keras.layers.Input((6,)), keras.layers.Embedding(20, 16, mask_zero=True),
        keras.layers.SimpleRNN(32, return_sequences=True),        # output at EVERY time step
        keras.layers.Dense(3, activation="softmax")])
    m.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    m.fit(X, Y, epochs=20, verbose=0)
    print(m.predict(X[:2], verbose=0).argmax(-1), "\n", Y[:2])


def lstm_gates():  # K3
    from tensorflow import keras
    units, T, d = 3, 6, 2
    x = rng.normal(size=(1, T, d)).astype("float32")
    layer = keras.layers.LSTM(units, return_sequences=True); ref = layer(x).numpy()[0]
    K, R, b = [w.numpy() for w in layer.weights]                  # gate order in Keras: i, f, c, o
    h = np.zeros(units); c = np.zeros(units); H, F, I, O, C = [], [], [], [], []
    for xt in x[0]:
        z = xt @ K + h @ R + b
        i, f, g, o = np.split(z, 4)
        i, f, o, g = sig(i), sig(f), sig(o), np.tanh(g)
        c = f * c + i * g; h = o * np.tanh(c)                     # cell-state update, hidden state
        H.append(h); F.append(f); I.append(i); O.append(o); C.append(c)
    print("manual == keras:", np.allclose(np.array(H), ref, atol=1e-5))
    for name, arr in [("forget", F), ("input", I), ("output", O), ("cell state", C)]:
        plt.plot(np.array(arr)[:, 0], label=name)
    plt.xlabel("time step"); plt.legend(); plt.show()


def gru_gates():  # K4
    from tensorflow import keras
    units, T, d = 3, 6, 2
    x = rng.normal(size=(1, T, d)).astype("float32")
    layer = keras.layers.GRU(units, return_sequences=True, reset_after=False)   # simple textbook form
    ref = layer(x).numpy()[0]
    K, R, b = [w.numpy() for w in layer.weights]                  # order: z (update), r (reset), h (candidate)
    Kz, Kr, Kh = np.split(K, 3, 1); Rz, Rr, Rh = np.split(R, 3, 1); bz, br, bh = np.split(b, 3)
    h = np.zeros(units); H, Z, Rg = [], [], []
    for xt in x[0]:
        z = sig(xt @ Kz + h @ Rz + bz); r = sig(xt @ Kr + h @ Rr + br)
        hh = np.tanh(xt @ Kh + (r * h) @ Rh + bh)
        h = z * h + (1 - z) * hh                                  # Keras convention
        H.append(h); Z.append(z); Rg.append(r)
    print("manual == keras:", np.allclose(np.array(H), ref, atol=1e-5))
    plt.plot(np.array(Z)[:, 0], label="update z"); plt.plot(np.array(Rg)[:, 0], label="reset r")
    plt.plot(np.array(H)[:, 0], label="h"); plt.legend(); plt.show()


# ======================= SET L =======================
def bidirectional():  # L1
    from tensorflow import keras
    # same as many_to_one but build two models and compare accuracy, params, time:
    uni = lambda: keras.layers.LSTM(32)
    bi = lambda: keras.layers.Bidirectional(keras.layers.LSTM(32))   # same cell; params roughly double
    for name, L in [("uni", uni), ("bi", bi)]:
        m = keras.Sequential([keras.layers.Input((20,)), keras.layers.Embedding(1000, 16), L(),
                              keras.layers.Dense(1, activation="sigmoid")])
        print(name, "params:", m.count_params())


def seq2seq():  # L2
    from tensorflow import keras
    pairs = [("abc", "cba"), ("abd", "dba"), ("bca", "acb"), ("cab", "bac")] * 50    # toy: reverse the string
    chars = sorted(set("".join(a + b for a, b in pairs)) | {"\t", "\n"}); ix = {c: i for i, c in enumerate(chars)}; V = len(chars)
    enc_in = np.array([[ix[c] for c in a] for a, _ in pairs])
    dec_full = [[ix["\t"]] + [ix[c] for c in b] + [ix["\n"]] for _, b in pairs]
    dec_in = np.array([d[:-1] for d in dec_full]); dec_out = np.array([d[1:] for d in dec_full])   # teacher forcing
    ei = keras.Input((3,)); e = keras.layers.Embedding(V, 16)(ei)
    _, h, c = keras.layers.LSTM(32, return_state=True)(e)                 # context = final states
    di = keras.Input((4,)); d = keras.layers.Embedding(V, 16)(di)
    d = keras.layers.LSTM(32, return_sequences=True)(d, initial_state=[h, c])
    out = keras.layers.Dense(V, activation="softmax")(d)
    m = keras.Model([ei, di], out); m.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    m.fit([enc_in, dec_in], dec_out, epochs=30, verbose=0)
    # inference: encode input, feed "\t", then feed back each predicted char until "\n" (greedy decoding)


def attention():  # L3
    T_in, T_out, d = 5, 4, 8
    enc_h = rng.normal(size=(T_in, d))                            # encoder hidden states h_j
    dec_s = rng.normal(size=(T_out, d))                           # decoder states s_i
    scores = dec_s @ enc_h.T / np.sqrt(d)                         # e_ij  (scaled dot-product)
    w = np.exp(scores - scores.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)   # softmax over j
    context = w @ enc_h                                           # c_i = sum_j alpha_ij h_j
    print("rows sum to 1:", np.allclose(w.sum(1), 1), "| context shape", context.shape)
    plt.imshow(w, cmap="viridis"); plt.colorbar(); plt.xlabel("input position"); plt.ylabel("output position"); plt.show()
    # Keras: keras.layers.Attention()([query_seq, value_seq]) ; concatenate context with decoder output before Dense


def forecast_compare():  # L4
    rnn_vs_lstm()          # same code; it already compares SimpleRNN, LSTM and GRU


# ======================= SET M, N, O =======================
def pca_scratch():  # M1 / N3
    from sklearn.datasets import load_digits
    from sklearn.decomposition import PCA
    X = load_digits().data
    Xc = (X - X.mean(0)) / (X.std(0) + 1e-8)                      # centre / standardise
    C = np.cov(Xc, rowvar=False); vals, vecs = np.linalg.eigh(C)
    idx = np.argsort(vals)[::-1]; vals, vecs = vals[idx], vecs[:, idx]
    ratio = vals / vals.sum(); cum = np.cumsum(ratio)
    k = int(np.searchsorted(cum, .95) + 1); print("components for 95% variance:", k)
    Z = Xc @ vecs[:, :k]; Xrec = Z @ vecs[:, :k].T                # project then reconstruct
    sk = PCA(k).fit(Xc)
    print("matches sklearn:", np.allclose(np.sort(np.abs(sk.explained_variance_)), np.sort(vals[:k]), atol=1e-6))
    plt.subplot(1, 2, 1); plt.plot(ratio[:30], "o-"); plt.title("scree")
    plt.subplot(1, 2, 2); plt.plot(cum); plt.axhline(.95, c="r"); plt.title("cumulative"); plt.show()
    for i, kk in enumerate([10, 30, 50]):                         # reconstruction with kk components
        r = Xc @ vecs[:, :kk] @ vecs[:, :kk].T; plt.subplot(1, 3, i + 1); plt.imshow(r[0].reshape(8, 8), cmap="gray")
    plt.show()                                                    # eigenfaces = vecs[:, i].reshape(h, w)


def ppca():  # M2 / O2
    from sklearn.decomposition import PCA
    q, d, n = 2, 6, 500
    W = rng.normal(size=(d, q)); Z = rng.normal(size=(n, q)); mu = rng.normal(size=d)
    X = Z @ W.T + mu + rng.normal(0, .3, (n, d))                  # x = Wz + mu + eps
    p = PCA(q).fit(X); s2 = p.noise_variance_                     # sigma^2 = mean of discarded eigenvalues
    print("estimated noise variance:", s2, "(true 0.09)")
    Wml = p.components_.T * np.sqrt(np.maximum(p.explained_variance_ - s2, 0))
    new = rng.normal(size=(300, q)) @ Wml.T + p.mean_ + rng.normal(0, np.sqrt(s2), (300, d))   # new samples
    errs = [np.mean((X - PCA(k).fit(X).inverse_transform(PCA(k).fit(X).transform(X))) ** 2) for k in range(1, d + 1)]
    plt.plot(range(1, d + 1), errs, "o-"); plt.xlabel("components"); plt.ylabel("recon MSE"); plt.show()


def factor_analysis():  # M3 / O3
    from sklearn.decomposition import FactorAnalysis, PCA
    n = 300; f = rng.normal(size=(n, 2))
    L = np.zeros((10, 2)); L[:5, 0] = rng.uniform(.6, .9, 5); L[5:, 1] = rng.uniform(.6, .9, 5)
    X = f @ L.T + rng.normal(0, .5, (n, 10))
    df = pd.DataFrame(X, columns=[f"Q{i + 1}" for i in range(10)]); heatmap(df.corr().values, annot=False, title="correlation")
    for k in [2, 3, 4]:
        fa = FactorAnalysis(k, rotation="varimax").fit(X)         # use rotation=None for unrotated
        print(k, "factors, avg log-lik", fa.score(X))
    fa = FactorAnalysis(2, rotation="varimax").fit(X)
    heatmap(fa.components_.T, yl=df.columns, xl=["F1", "F2"], title="varimax loadings", cmap="coolwarm")
    # name each factor from its highest-loading questions; compare with PCA(2).components_.T


def ica():  # M4
    from sklearn.decomposition import FastICA, PCA
    t = np.linspace(0, 8, 2000)
    S = np.c_[np.sin(2 * t), np.sign(np.sin(3 * t)), 2 * (t % 1) - 1]
    A = rng.uniform(.5, 2, (3, 3)); Xm = S @ A.T                  # mixed signals
    Si = FastICA(3, random_state=0).fit_transform(Xm); Sp = PCA(3).fit_transform(Xm)
    def best_corr(R):
        return [max(abs(np.corrcoef(S[:, i], R[:, j])[0, 1]) for j in range(3)) for i in range(3)]
    print("ICA recovery corr:", np.round(best_corr(Si), 3)); print("PCA recovery corr:", np.round(best_corr(Sp), 3))
    for i, (name, D) in enumerate([("source", S), ("mixed", Xm), ("ICA", Si), ("PCA", Sp)]):
        plt.subplot(4, 1, i + 1); plt.plot(D); plt.ylabel(name)
    plt.show()


def bayes_net():  # N1 / P1  (pgmpy >= 1.0 renamed BayesianNetwork -> DiscreteBayesianNetwork)
    import networkx as nx
    from pgmpy.models import BayesianNetwork
    from pgmpy.factors.discrete import TabularCPD
    m = BayesianNetwork([("Smoking", "Lung"), ("Pollution", "Lung"), ("Lung", "Cough"), ("Lung", "Xray"), ("Lung", "Fatigue")])
    cpds = [TabularCPD("Smoking", 2, [[.7], [.3]]), TabularCPD("Pollution", 2, [[.9], [.1]]),
            TabularCPD("Lung", 2, [[.99, .8, .85, .5], [.01, .2, .15, .5]], ["Smoking", "Pollution"], [2, 2]),
            TabularCPD("Cough", 2, [[.9, .3], [.1, .7]], ["Lung"], [2]),
            TabularCPD("Xray", 2, [[.95, .2], [.05, .8]], ["Lung"], [2]),
            TabularCPD("Fatigue", 2, [[.8, .4], [.2, .6]], ["Lung"], [2])]
    m.add_cpds(*cpds); print("valid model:", m.check_model())
    nx.draw(nx.DiGraph(m.edges()), with_labels=True, node_size=2000, node_color="lightyellow"); plt.show()
    print(m.get_independencies()); print(m.active_trail_nodes("Smoking"))


def bn_inference_sampling():  # N2 / P4
    from pgmpy.inference import VariableElimination
    from pgmpy.sampling import BayesianModelSampling
    # m = model from bayes_net()
    # ve = VariableElimination(m); exact = ve.query(["Lung"], evidence={"Xray": 1, "Cough": 1}).values[1]
    # bms = BayesianModelSampling(m)
    # for N in [100, 1000, 10000]:
    #     fwd = bms.forward_sample(size=N)                                    # then filter rows matching evidence
    #     est_f = fwd[(fwd.Xray == 1) & (fwd.Cough == 1)].Lung.mean()
    #     rej = bms.rejection_sample(evidence=[State("Xray", 1), State("Cough", 1)], size=N); est_r = rej.Lung.mean()
    # plot |estimate - exact| vs N on log axis; tabulate exact vs approximate with pandas
    pass


def pca_vs_truncsvd():  # N3 / M-sparse
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD, PCA
    docs = ["cats purr and sleep", "dogs bark and run", "stocks rise on news", "markets fall on fear", "cats and dogs play"] * 40
    X = TfidfVectorizer().fit_transform(docs)                     # sparse matrix
    for k in [2, 3, 4]:
        sv = TruncatedSVD(k).fit(X); print(k, "SVD explained variance", sv.explained_variance_ratio_.sum().round(3))
    P = PCA(2).fit_transform(X.toarray())                         # PCA needs dense (centering destroys sparsity)
    S = TruncatedSVD(2).fit_transform(X); plt.scatter(S[:, 0], S[:, 1]); plt.show()


def pca_recon_error():  # O1
    from sklearn.datasets import load_digits
    from sklearn.decomposition import PCA
    X = load_digits().data / 16.; ks = [2, 5, 10, 20, 40]; mse, ev = [], []
    for k in ks:
        p = PCA(k).fit(X); mse.append(np.mean((X - p.inverse_transform(p.transform(X))) ** 2)); ev.append(p.explained_variance_ratio_.sum())
    fig, a = plt.subplots(); a.plot(ks, mse, "o-"); a.set_ylabel("MSE"); b = a.twinx(); b.plot(ks, ev, "r^-"); b.set_ylabel("explained variance"); plt.show()


def mrf():  # P1 (Markov Random Field)
    import networkx as nx
    H = 4; obs = rng.random((H, H)) > .5                          # observed noisy binary pixels
    G = nx.grid_2d_graph(H, H)                                    # 4-neighbourhood graph
    lam = 1.0
    def energy(labels):
        unary = sum((labels[n] - obs[n]) ** 2 for n in G.nodes)   # data term
        pair = sum(lam * (labels[u] != labels[v]) for u, v in G.edges)   # smoothness (Potts)
        return unary + pair
    lab1 = {n: int(obs[n]) for n in G.nodes}; lab2 = {n: 0 for n in G.nodes}
    print("energy(observed labels) =", energy(lab1), "| energy(all zeros) =", energy(lab2))
    nx.draw(G, {n: n for n in G.nodes}, node_color=[lab1[n] for n in G.nodes], with_labels=False); plt.show()


# ======================= SET Q, R, S: RBM FAMILY =======================
class RBM:  # Q1 - energy, p(h|v), p(v|h), CD-k, PCD, Gibbs, free energy
    def __init__(s, nv, nh, lr=.1, k=1, persistent=False):
        s.W = rng.normal(0, .01, (nv, nh)); s.a = np.zeros(nv); s.b = np.zeros(nh)
        s.lr, s.k, s.pcd, s.chain = lr, k, persistent, None
    def ph(s, v): return sig(v @ s.W + s.b)                      # p(h=1|v)
    def pv(s, h): return sig(h @ s.W.T + s.a)                    # p(v=1|h)
    def samp(s, p): return (rng.random(p.shape) < p).astype(float)
    def energy(s, v, h): return -v @ s.a - h @ s.b - np.sum((v @ s.W) * h, axis=1)
    def free_energy(s, v): return -v @ s.a - np.sum(np.log1p(np.exp(v @ s.W + s.b)), axis=1)
    def gibbs(s, v, k):
        for _ in range(k):
            v = s.samp(s.pv(s.samp(s.ph(v))))                    # block Gibbs: v -> h -> v
        return v
    def step(s, v0):                                             # use constant batch size when persistent=True
        ph0 = s.ph(v0)
        if s.pcd:
            if s.chain is None: s.chain = v0.copy()
            s.chain = s.gibbs(s.chain, s.k); vk = s.chain        # persistent negative chain
        else:
            vk = s.gibbs(v0, s.k)                                # CD-k: restart chain at the data
        phk = s.ph(vk); n = len(v0)
        s.W += s.lr * (v0.T @ ph0 - vk.T @ phk) / n
        s.a += s.lr * (v0 - vk).mean(0); s.b += s.lr * (ph0 - phk).mean(0)
        return np.mean((v0 - s.pv(ph0)) ** 2)                    # reconstruction error
    def fit(s, X, epochs=20, bs=100):
        errs, fe = [], []
        for _ in range(epochs):
            idx = rng.permutation(len(X))
            e = [s.step(X[idx[i:i + bs]]) for i in range(0, len(X) - bs + 1, bs)]
            errs.append(np.mean(e)); fe.append(s.free_energy(X).mean())
        return errs, fe


def rbm_demo():  # Q1 usage
    from sklearn.datasets import load_digits
    X = (load_digits().data / 16. > .5).astype(float)            # binarised digits (64 visible units)
    r = RBM(64, 32, lr=.1, k=1); errs, fe = r.fit(X, epochs=30)
    plt.subplot(1, 2, 1); plt.plot(errs); plt.title("recon error"); plt.subplot(1, 2, 2); plt.plot(fe); plt.title("avg free energy"); plt.show()
    rec = r.pv(r.ph(X[:5]))
    for i in range(5):
        plt.subplot(2, 5, i + 1); plt.imshow(X[i].reshape(8, 8), cmap="gray")
        plt.subplot(2, 5, i + 6); plt.imshow(rec[i].reshape(8, 8), cmap="gray")
    plt.show()
    # Gibbs chain from noise: v = rng.random((1, 64)); for steps in [1, 10, 100, 1000]: show r.gibbs(v, steps)
    # compare RBM(k=1), RBM(k=5), RBM(k=10), RBM(persistent=True): error + wall-clock time


def dbn():  # Q2 / S2
    from tensorflow import keras
    from sklearn.datasets import load_digits
    X = (load_digits().data / 16.); y = load_digits().target; Xb = (X > .5).astype(float)
    r1 = RBM(64, 40); r1.fit(Xb, 20); H1 = r1.ph(Xb)              # layer 1 trained on data
    r2 = RBM(40, 20); r2.fit((H1 > .5).astype(float), 20)         # layer 2 trained on layer-1 features
    def net(): return keras.Sequential([keras.layers.Input((64,)), keras.layers.Dense(40, activation="sigmoid"),
                                        keras.layers.Dense(20, activation="sigmoid"), keras.layers.Dense(10, activation="softmax")])
    pre, rnd = net(), net()
    pre.layers[0].set_weights([r1.W, r1.b]); pre.layers[1].set_weights([r2.W, r2.b])   # transfer pretrained weights
    for name, m in [("pretrained", pre), ("random", rnd)]:
        m.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
        h = m.fit(X[:300], y[:300], epochs=30, validation_data=(X[300:], y[300:]), verbose=0)   # few labels
        print(name, "val acc:", h.history["val_accuracy"][-1])


def dbm_meanfield():  # Q3 / S3
    nv, n1, n2 = 6, 4, 3
    W1 = rng.normal(0, .5, (nv, n1)); W2 = rng.normal(0, .5, (n1, n2)); b1 = np.zeros(n1); b2 = np.zeros(n2)
    v = rng.integers(0, 2, nv).astype(float)
    m1 = np.full(n1, .5); m2 = np.full(n2, .5); hist = []
    for it in range(30):                                          # iterate until the fixed point
        m1 = sig(v @ W1 + W2 @ m2 + b1)                           # layer 1 gets input from v AND layer 2
        m2 = sig(m1 @ W2 + b2); hist.append(np.r_[m1, m2])
    plt.plot(np.array(hist)); plt.xlabel("iteration"); plt.ylabel("mean-field activation"); plt.show()


def conv_rbm():  # Q4 / S4
    from scipy.signal import correlate2d, convolve2d
    P = (rng.random((20, 12, 12)) > .5).astype(float)             # 20 binary texture patches
    K, f, lr = 4, 3, .05
    W = rng.normal(0, .1, (K, f, f)); bh = np.zeros(K); c = 0.0
    for ep in range(30):
        err = 0
        for v0 in P:
            h0 = [sig(correlate2d(v0, W[k], "valid") + bh[k]) for k in range(K)]          # hidden maps (shared filters)
            hs = [(rng.random(h.shape) < h).astype(float) for h in h0]
            vk = sig(sum(convolve2d(hs[k], W[k], "full") for k in range(K)) + c)          # reconstruction
            hk = [sig(correlate2d(vk, W[k], "valid") + bh[k]) for k in range(K)]
            for k in range(K):
                W[k] += lr * (correlate2d(v0, h0[k], "valid") - correlate2d(vk, hk[k], "valid")) / h0[k].size
                bh[k] += lr * (h0[k] - hk[k]).mean()
            c += lr * (v0 - vk).mean(); err += np.mean((v0 - vk) ** 2)
    print("recon error:", err / len(P))
    for k in range(K):
        plt.subplot(1, K, k + 1); plt.imshow(W[k], cmap="gray")                           # learned filters
    plt.show()


# ======================= SET R, T: VAE / GAN =======================
def vae():  # R1 / T1
    import tensorflow as tf
    from tensorflow import keras
    (x, _), _ = keras.datasets.fashion_mnist.load_data(); x = (x[:10000] / 255.).astype("float32")[..., None]
    L = 2
    ei = keras.Input((28, 28, 1)); h = keras.layers.Dense(128, activation="relu")(keras.layers.Flatten()(ei))
    mu = keras.layers.Dense(L)(h); lv = keras.layers.Dense(L)(h)
    z = keras.layers.Lambda(lambda a: a[0] + tf.exp(.5 * a[1]) * tf.random.normal(tf.shape(a[0])))([mu, lv])   # reparameterisation
    enc = keras.Model(ei, [mu, lv, z])
    di = keras.Input((L,)); d = keras.layers.Dense(128, activation="relu")(di)
    dec = keras.Model(di, keras.layers.Reshape((28, 28, 1))(keras.layers.Dense(784, activation="sigmoid")(d)))
    opt = keras.optimizers.Adam(1e-3)
    @tf.function
    def step(b):
        with tf.GradientTape() as tape:
            m_, l_, z_ = enc(b); r = dec(z_)
            rec = tf.reduce_mean(tf.reduce_sum(keras.losses.binary_crossentropy(b, r), axis=(1, 2)))
            kl = -.5 * tf.reduce_mean(tf.reduce_sum(1 + l_ - tf.square(m_) - tf.exp(l_), axis=1))
            loss = rec + kl                                       # reconstruction + KL
        w = enc.trainable_weights + dec.trainable_weights
        opt.apply_gradients(zip(tape.gradient(loss, w), w)); return loss
    for ep in range(10):
        for i in range(0, len(x), 128): loss = step(x[i:i + 128])
    g = np.linspace(-2, 2, 10)                                    # 2-D latent grid
    grid = np.array([[dec(np.array([[a, b]], "float32")).numpy().reshape(28, 28) for a in g] for b in g])
    plt.imshow(np.concatenate([np.concatenate(r, 1) for r in grid], 0), cmap="gray"); plt.show()
    # interpolation: z = (1 - a) * z1 + a * z2 for a in linspace(0, 1, 10) -> dec(z)


def gan():  # R2 / T2
    import tensorflow as tf
    from tensorflow import keras
    (x, _), _ = keras.datasets.fashion_mnist.load_data(); x = ((x[:10000] / 127.5) - 1).astype("float32")[..., None]
    Z = 64
    G = keras.Sequential([keras.layers.Input((Z,)), keras.layers.Dense(128, activation="relu"),
                          keras.layers.Dense(784, activation="tanh"), keras.layers.Reshape((28, 28, 1))])
    D = keras.Sequential([keras.layers.Input((28, 28, 1)), keras.layers.Flatten(),
                          keras.layers.Dense(128, activation="leaky_relu"), keras.layers.Dense(1)])
    bce = keras.losses.BinaryCrossentropy(from_logits=True)
    og, od = keras.optimizers.Adam(2e-4, .5), keras.optimizers.Adam(2e-4, .5)
    @tf.function
    def step(real):
        n = tf.shape(real)[0]; z = tf.random.normal((n, Z))
        with tf.GradientTape() as tg, tf.GradientTape() as td:
            fake = G(z); dr, df = D(real), D(fake)
            ld = bce(tf.ones_like(dr), dr) + bce(tf.zeros_like(df), df)      # discriminator loss
            lg = bce(tf.ones_like(df), df)                                   # generator loss (non-saturating)
        og.apply_gradients(zip(tg.gradient(lg, G.trainable_weights), G.trainable_weights))
        od.apply_gradients(zip(td.gradient(ld, D.trainable_weights), D.trainable_weights)); return ld, lg
    LD, LG = [], []
    for ep in range(15):
        for i in range(0, len(x), 128):
            ld, lg = step(x[i:i + 128])
        LD.append(float(ld)); LG.append(float(lg))
        # every few epochs: save G(random z) images to inspect quality / mode collapse
    plt.plot(LD, label="D"); plt.plot(LG, label="G"); plt.legend(); plt.show()


def cgan():  # R3 / T3
    from tensorflow import keras
    # Generator input = concat(z, embedding(label)); Discriminator input = concat(image, embedding(label) reshaped).
    z = keras.Input((64,)); lab = keras.Input((1,), dtype="int32")
    e = keras.layers.Flatten()(keras.layers.Embedding(10, 16)(lab))
    h = keras.layers.Dense(128, activation="relu")(keras.layers.Concatenate()([z, e]))
    G = keras.Model([z, lab], keras.layers.Reshape((28, 28, 1))(keras.layers.Dense(784, activation="tanh")(h)))
    img = keras.Input((28, 28, 1)); lab2 = keras.Input((1,), dtype="int32")
    e2 = keras.layers.Flatten()(keras.layers.Embedding(10, 16)(lab2))
    d = keras.layers.Dense(128, activation="leaky_relu")(keras.layers.Concatenate()([keras.layers.Flatten()(img), e2]))
    D = keras.Model([img, lab2], keras.layers.Dense(1)(d))
    # train with the same step() as gan(), passing labels to both G and D; then G([z, [[label]]]) per class


def gen_eval():  # R4 / T4
    from scipy.linalg import sqrtm
    def inception_score(p):                                       # p: (N, K) classifier probabilities
        py = p.mean(0, keepdims=True)
        return float(np.exp(np.mean(np.sum(p * np.log((p + 1e-12) / (py + 1e-12)), axis=1))))
    def fid(f1, f2):                                              # features from a classifier's penultimate layer
        m1, m2 = f1.mean(0), f2.mean(0); s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
        cs = sqrtm(s1 @ s2).real
        return float(((m1 - m2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs))
    # 1) train a Fashion-MNIST classifier; feature_model = Model(clf.input, clf.layers[-2].output)
    # 2) generate 1000 samples from each model; p = clf.predict(samples); f = feature_model.predict(samples)
    # 3) IS (higher better), FID vs real features (lower better), class histogram np.bincount(p.argmax(1)) -> mode collapse
    # 4) PCA/t-SNE of real vs generated features; table with pd.DataFrame; recommend one model with reasons
    pass


if __name__ == "__main__":
    print("Pick one function above, copy it into your program, and run it.")
