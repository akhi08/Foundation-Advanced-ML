"""Recommender system template: the build order used in practice, not tied to one brief.

Steps (one `# %%` block = one notebook cell):
  0 config -> 1 load + validate -> 2 EDA -> 3 time split (train / valid / test)
  -> 4 interaction matrix -> 5 candidate models (one interface: fit(M), scores(u))
  -> 6 ranking -> 7 metrics -> 8 compare on validation -> 9 tune on validation
  -> 10 refit + test once -> 11 serve with a cold-start fallback

Only cell 0 changes per project. Tested on:
  - Grocery (implicit, EXCLUDE_SEEN=False): winner user history, NDCG@10 0.60 (valid), 0.58 (test)
  - MovieLens 100K (VALUE="rating", TIME="timestamp", ITEM_TEXT=[], EXCLUDE_SEEN=True):
    winner SVD(20), NDCG@10 0.080 (valid), 0.085 (test)
Libraries: pandas, numpy, scikit-learn (+ openpyxl for .xlsx).
Next steps: relevance threshold for explicit ratings (e.g. rating >= 4), sparse matrices for large catalogs.
"""
# %% [0] Config: the only cell you change per project
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD

DATA_PATH   = Path("../data/raw/Online Grocery Retail Customer Data.xlsx")   # relative to the notebook/ folder
USER, ITEM  = "uid", "pid"          # who, what
TIME        = "oid"                 # ordering column (timestamp, or order id as a proxy)
VALUE       = None                  # explicit rating column, or None for implicit (bought / clicked)
ITEM_TEXT   = ["aisle", "department"]   # item attributes for content-based (or [] if none)
EXCLUDE_SEEN = False                # True for movies/books (do not re-recommend), False for groceries (re-buy)
K           = 10                    # list length for evaluation
RANDOM_STATE = 42

# %% [1] Load + validate
def load_interactions(path):
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_excel(path) if path.suffix in {".xlsx", ".xls"} else pd.read_csv(path)
    need = [USER, ITEM, TIME] + ([VALUE] if VALUE else [])
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if df[need].isna().any().any():
        raise ValueError("nulls in key columns")
    return df.drop_duplicates([USER, ITEM, TIME]).reset_index(drop=True)

df = load_interactions(DATA_PATH)

# %% [2] EDA: size, sparsity, long tail
def profile(df):
    n_u, n_i = df[USER].nunique(), df[ITEM].nunique()
    pairs = df[[USER, ITEM]].drop_duplicates().shape[0]
    per_item = df.groupby(ITEM).size().sort_values(ascending=False)
    top20 = per_item.head(int(0.2 * n_i)).sum() / per_item.sum()
    return pd.Series({"interactions": len(df), "users": n_u, "items": n_i,
                      "density": round(pairs / (n_u * n_i), 4),
                      "interactions per user (median)": df.groupby(USER).size().median(),
                      "share of interactions on top 20% items": round(top20, 3)})
print(profile(df))

# %% [3] Split: leave-last-out in time (per user, hold out the latest TIME)
def leave_last_out(df):
    last = df.groupby(USER)[TIME].transform("max")
    return df[df[TIME] < last], df[df[TIME] == last]

def eval_users(train, test, min_history=1):
    """Users we can evaluate: seen in train with enough history."""
    hist = train.groupby(USER)[TIME].nunique()
    return sorted(set(test[USER]) & set(hist[hist >= min_history].index))

full_train, test = leave_last_out(df)           # test = untouched until the end
train, valid = leave_last_out(full_train)        # tune on valid

# %% [4] Interaction matrix (users x items)
def build_matrix(train):
    if VALUE:                                    # explicit: mean rating, NaN = unknown
        return train.pivot_table(index=USER, columns=ITEM, values=VALUE, aggfunc="mean")
    return train.groupby([USER, ITEM])[TIME].nunique().unstack(fill_value=0)   # implicit: count

def truth(test):
    return test.groupby(USER)[ITEM].apply(set).to_dict()

# %% [5] Models: one interface -> fit(matrix), scores(user) -> Series over all items
class Popularity:
    def fit(self, M):
        self.items = M.columns
        self.pop = (M.fillna(0) > 0).sum().astype(float)
        return self
    def scores(self, u):
        return self.pop

class UserHistory:                                # reference for repeat-purchase domains
    def fit(self, M):
        self.M = M.fillna(0); return self
    def scores(self, u):
        return self.M.loc[u].astype(float)

class ItemKNN:
    def __init__(self, k=20): self.k = k
    def fit(self, M):
        self.M = M.fillna(0)
        X = (self.M > 0).astype(float).values
        S = cosine_similarity(X.T)               # items x items
        np.fill_diagonal(S, 0)
        if self.k:                                # keep each item's k nearest neighbors
            kth = -np.sort(-S, axis=1)[:, [self.k - 1]]
            S = np.where(S >= kth, S, 0)
        self.S = S; return self
    def scores(self, u):
        return pd.Series(self.M.loc[u].values @ self.S, index=self.M.columns)

class UserKNN:
    def __init__(self, k=10): self.k = k
    def fit(self, M):
        self.M = M.fillna(0)
        B = (self.M > 0).astype(float)
        self.S = pd.DataFrame(cosine_similarity(B), index=M.index, columns=M.index)
        self.share = B.div(B.sum(axis=1).clip(lower=1), axis=0); return self
    def scores(self, u):
        nb = self.S.loc[u].drop(u).nlargest(self.k)
        return pd.Series(nb.values @ self.share.loc[nb.index].values, index=self.M.columns)

class SVD:
    def __init__(self, n_components=20): self.c = n_components
    def fit(self, M):
        X = (M.fillna(0) > 0).astype(float)
        svd = TruncatedSVD(n_components=min(self.c, min(X.shape) - 1), random_state=RANDOM_STATE)
        self.R = pd.DataFrame(svd.fit_transform(X) @ svd.components_, index=M.index, columns=M.columns)
        return self
    def scores(self, u):
        return self.R.loc[u]

class ContentBased:
    def __init__(self, item_features): self.F = item_features      # items x features (one-hot)
    def fit(self, M):
        self.M = M.fillna(0)
        self.Fm = self.F.reindex(M.columns, fill_value=0).values; return self
    def scores(self, u):
        profile = (self.Fm.T @ self.M.loc[u].values).reshape(1, -1)
        return pd.Series(cosine_similarity(profile, self.Fm).ravel(), index=self.M.columns)

class Hybrid:                                     # weighted blend of normalized scores
    def __init__(self, models, weights): self.models, self.w = models, weights
    def fit(self, M):
        for m in self.models: m.fit(M)
        return self
    def scores(self, u):
        out = 0
        for m, w in zip(self.models, self.w):
            s = m.scores(u); rng = s.max() - s.min()
            out = out + w * ((s - s.min()) / rng if rng else s * 0)
        return out

# %% [6] Ranking: scores -> top-N list
def recommend(model, M, u, n=K, exclude_seen=EXCLUDE_SEEN):
    s = model.scores(u).copy()
    if exclude_seen:
        s[M.loc[u].fillna(0) > 0] = -np.inf
    return list(s.sort_index().sort_values(ascending=False, kind="stable").index[:n])

# %% [7] Metrics
def precision_at_k(rec, actual): return len(set(rec) & actual) / len(rec)
def recall_at_k(rec, actual):    return len(set(rec) & actual) / len(actual)
def hit_at_k(rec, actual):       return float(bool(set(rec) & actual))
def ndcg_at_k(rec, actual):
    dcg = sum(1 / np.log2(i + 2) for i, p in enumerate(rec) if p in actual)
    idcg = sum(1 / np.log2(i + 2) for i in range(min(len(actual), len(rec))))
    return dcg / idcg

def evaluate(model, M, gt, users, n=K):
    rows, shown = [], set()
    for u in users:
        rec = recommend(model, M, u, n); shown |= set(rec)
        rows.append({"precision": precision_at_k(rec, gt[u]), "recall": recall_at_k(rec, gt[u]),
                     "hit": hit_at_k(rec, gt[u]), "ndcg": ndcg_at_k(rec, gt[u])})
    out = pd.DataFrame(rows).mean()
    out["coverage"] = len(shown) / M.shape[1]          # share of catalog ever recommended
    return out.round(4)

# %% [8] Compare models on VALIDATION
M_train = build_matrix(train)
gt_valid = truth(valid)
users_valid = eval_users(train, valid)
item_features = (pd.get_dummies(df.drop_duplicates(ITEM).set_index(ITEM)[ITEM_TEXT]).astype(int)
                 if ITEM_TEXT else None)

def make_models():
    m = {"popularity": Popularity(), "user history (ref)": UserHistory(),
         "item-kNN": ItemKNN(20), "user-kNN": UserKNN(10), "SVD": SVD(20)}
    if item_features is not None:
        m["content-based"] = ContentBased(item_features)
    m["hybrid (history + SVD)"] = Hybrid([UserHistory(), SVD(20)], [0.7, 0.3])
    return m

valid_table = pd.DataFrame({name: evaluate(model.fit(M_train), M_train, gt_valid, users_valid)
                            for name, model in make_models().items()}).T.sort_values("ndcg", ascending=False)
print(valid_table)

# %% [9] Tune ONE parameter at a time on validation
def sweep(make, values, M, gt, users):
    return pd.DataFrame({v: evaluate(make(v).fit(M), M, gt, users) for v in values}).T.rename_axis("value")
print(sweep(lambda c: SVD(c), [5, 10, 20, 50], M_train, gt_valid, users_valid))

# %% [10] Pick on validation, refit on full train, test ONCE
best_name = valid_table.index[0]
M_full = build_matrix(full_train)
final = make_models()[best_name].fit(M_full)
print("chosen:", best_name)
print(evaluate(final, M_full, truth(test), eval_users(full_train, test)))

# %% [11] Serve: top-N for one user, with cold-start fallback
names = df.drop_duplicates(ITEM).set_index(ITEM).get("pname")
fallback = Popularity().fit(M_full)
def serve(u, n=K):
    known = u in M_full.index
    rec = recommend(final if known else fallback, M_full, u if known else M_full.index[0], n,
                    exclude_seen=EXCLUDE_SEEN and known)
    return pd.DataFrame({"item": rec, "name": names.reindex(rec).values if names is not None else rec,
                         "source": best_name if known else "popularity (cold start)"})
print(serve(6710).head()); print(serve(-1).head(3))
