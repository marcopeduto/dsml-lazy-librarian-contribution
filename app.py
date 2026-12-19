import base64
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

st.set_page_config(page_title="The Lazy Librarian", layout="wide")

# Hyperparamètres V10 (meilleure configuration avec bge-m3)
DEFAULT_ALPHA = 0.29         # Poids User-to-User dans le score hybride (1 - ALPHA pour Item-to-Item)
DEFAULT_BETA = 0.55          # Poids de la similarité texte entre livres (1 - BETA pour la similarité d'emprunts)
DEFAULT_GAMMA = 0.63         # Exposant appliqué au nombre d'emprunts n_u(i)
DEFAULT_DELTA = 0.38         # Poids des embeddings dans la similarité texte (1 - DELTA pour TF-IDF)
DEFAULT_TAU = 90.0           # Décroissance temporelle en jours (poids ~0.37 après TAU jours)
DEFAULT_K_NEIGHBOURS = 48    # Nombre de voisins gardés par livre dans la similarité d'embeddings
EMBEDDING_MODEL = "bge-m3"

# Chemin résolu par rapport à app.py (évite les erreurs selon le dossier courant du terminal)
COVERS_DIR = Path(__file__).resolve().parent / "covers"
PLACEHOLDER = COVERS_DIR / "placeholder.png"
EDITION = {"en": "anglaise", "de": "allemande", "it": "italienne", "es": "espagnole"}


def normalize_rows(matrix: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    # Normalisation ligne par ligne par le max (ramène chaque signal entre 0 et 1)
    return matrix / (np.max(matrix, axis=1, keepdims=True) + eps)


def keep_top_k_neighbours(similarity: np.ndarray, k: Optional[int]) -> np.ndarray:
    # Garde uniquement les k plus fortes similarités de chaque livre (met le reste à 0)
    if k is None or k <= 0 or k >= similarity.shape[1]:
        return similarity
    similarity_top_k = np.zeros_like(similarity, dtype=np.float32)
    for row in range(similarity.shape[0]):
        top_k = np.argpartition(similarity[row], -k)[-k:]
        similarity_top_k[row, top_k] = similarity[row, top_k]
    return similarity_top_k


def build_recency_matrix(
    df: pd.DataFrame,
    n_users: int,
    n_items: int,
    gamma: float,
    tau: Optional[float] = None,
) -> np.ndarray:
    # Calcule R_u(i) = n_u(i)^gamma * exp(-age_days / tau) (age calculé par rapport au dernier emprunt de l'user)
    matrix = np.zeros((n_users, n_items), dtype=np.float32)
    if df.empty:
        return matrix

    if "t" in df.columns:
        grouped = (
            df.groupby(["u", "i"], as_index=False)
            .agg(n_borrows=("t", "size"), last_borrow=("t", "max"))
        )
        values = grouped["n_borrows"].values ** gamma  # calcul en float64 comme dans experiment_v10.ipynb
        if tau is not None and tau > 0:
            user_last_borrow = grouped.groupby("u")["last_borrow"].transform("max")
            age_days = (user_last_borrow - grouped["last_borrow"]).values / 86400.0
            values = values * np.exp(-age_days / float(tau))
    else:
        grouped = df.groupby(["u", "i"], as_index=False).size().rename(columns={"size": "n_borrows"})
        values = (grouped["n_borrows"].values.astype(np.float32)) ** gamma

    u_idx = grouped["u"].values.astype(int)
    i_idx = grouped["i"].values.astype(int)
    valid = (u_idx >= 0) & (u_idx < n_users) & (i_idx >= 0) & (i_idx < n_items)
    matrix[u_idx[valid], i_idx[valid]] = values[valid]
    return matrix


def resolve_embeddings_path(data_dir: Path, app_dir: Path, model_name: str) -> Optional[Path]:
    # Cherche le fichier d'embeddings local (aucun appel réseau à l'exécution)
    candidates = [
        data_dir / f"item_embeddings_{model_name}.npy",
        app_dir / f"item_embeddings_{model_name}.npy",
        app_dir / "data" / f"item_embeddings_{model_name}.npy",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


@st.cache_data
def load_data(data_dir: Path):
    # @st.cache_data met en cache les DataFrames pour ne pas relire les CSV à chaque interaction
    inter_path = data_dir / "interactions.csv"
    if not inter_path.exists():
        inter_path = data_dir / "interactions_train.csv"
    interactions = pd.read_csv(inter_path)
    items = pd.read_csv(data_dir / "items.csv")

    # Texte TF-IDF de chaque livre, construit avant le nettoyage d'affichage (comme dans experiment_v10.ipynb)
    items["tfidf_text"] = items[["Title", "Author", "Subjects", "Publisher"]].fillna("").agg(" ".join, axis=1)

    # On nettoie les chaînes et on garde tous les livres pour préserver les IDs
    items["Title"] = items["Title"].fillna("Untitled").astype(str).str.rstrip(" /")
    items["Author"] = items["Author"].fillna("Unknown author").astype(str).str.rstrip(" ,/")
    for col in ("Subjects", "Publisher"):
        if col in items.columns:
            items[col] = items[col].fillna("").astype(str)
        else:
            items[col] = ""

    return interactions, items.set_index("i")


@st.cache_data
def load_covers() -> pd.DataFrame:
    # Charge index.csv indexé par l'ID entier du livre 'i'
    index_path = COVERS_DIR / "index.csv"
    if not index_path.exists():
        return pd.DataFrame(columns=["file", "match", "cover_language"]).set_index(
            pd.Index([], dtype="int64", name="i")
        )
    # keep_default_na=False garde les chaînes vides '' au lieu de NaN pour les livres sans couverture
    return pd.read_csv(index_path, dtype={"i": int}, keep_default_na=False).set_index("i")


def cover_of(book_id: int) -> tuple[Path, str]:
    # Retourne le chemin de l'image et une légende éventuelle si issue d'une autre édition
    book_id = int(book_id)
    covers = load_covers()
    if book_id not in covers.index or not covers.at[book_id, "file"]:
        return PLACEHOLDER, ""
    row = covers.loc[book_id]
    caption = ""
    if row["match"] == "title":
        language = row["cover_language"]
        caption = (
            f"Couverture de l'édition {EDITION[language]}"
            if language in EDITION
            else "Couverture d'une autre édition"
        )
    return COVERS_DIR / row["file"], caption


@st.cache_data
def as_data_uri(path: str) -> str:
    # Convertit une image locale en data URI pour st.column_config.ImageColumn
    p = Path(path)
    if not p.exists():
        return ""
    mime = "image/png" if str(p).endswith(".png") else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()


@st.cache_resource
def build_v10_model(
    interactions: pd.DataFrame,
    items_by_id: pd.DataFrame,
    n_users: int,
    n_items: int,
    beta: float,
    gamma: float,
    delta: float,
    tau: float,
    k_neighbours: int,
    embeddings_path_str: Optional[str],
):
    # @st.cache_resource garde les matrices lourdes en mémoire partagée entre sessions
    # Matrice de base (fréquence gamma, sans récence) pour calculer les similarités
    base_data_matrix = build_recency_matrix(
        interactions, n_users=n_users, n_items=n_items, gamma=gamma, tau=None
    )
    # Matrice R avec fréquence gamma + décroissance temporelle tau pour les prédictions
    recency_matrix = build_recency_matrix(
        interactions, n_users=n_users, n_items=n_items, gamma=gamma, tau=tau
    )

    # Similarité texte : mélange TF-IDF + embeddings locaux (si le fichier .npy est présent)
    aligned_items = items_by_id.reindex(range(n_items))
    book_texts = aligned_items["tfidf_text"].fillna("").str.replace(r"\d", " ", regex=True)
    tfidf = TfidfVectorizer(min_df=2, dtype=np.float32)
    tfidf_vectors = tfidf.fit_transform(book_texts)
    text_sim = cosine_similarity(tfidf_vectors).astype(np.float32)
    del tfidf_vectors

    embeddings_loaded = False
    if embeddings_path_str:
        emb_path = Path(embeddings_path_str)
        if emb_path.exists():
            item_embeddings = np.load(emb_path).astype(np.float32)
            if item_embeddings.shape[0] == n_items:
                emb_sim = cosine_similarity(item_embeddings).astype(np.float32)
                emb_sim = keep_top_k_neighbours(emb_sim, k_neighbours)
                text_sim = ((1.0 - delta) * text_sim + delta * emb_sim).astype(np.float32)
                embeddings_loaded = True
            del item_embeddings

    # Similarité hybride entre livres : (1 - beta) * CF + beta * texte
    cf_item_sim = cosine_similarity(base_data_matrix.T).astype(np.float32)
    item_similarity = ((1.0 - beta) * cf_item_sim + beta * text_sim).astype(np.float32)
    del cf_item_sim, text_sim

    # Prédiction Item-to-Item précalculée pour tous les utilisateurs (item_based_predict de experiment_v10.ipynb),
    # s_u(i) = somme sur i' de sim(i, i') * R_u(i'), puis normalisée par utilisateur
    item_scores_base = normalize_rows(item_similarity.dot(recency_matrix.T).T)

    # Similarité entre utilisateurs (sur la matrice de base sans récence)
    user_similarity = cosine_similarity(base_data_matrix).astype(np.float32)
    user_denom = (np.abs(user_similarity).sum(axis=1, keepdims=True) + 1e-9).astype(np.float32)

    # Prédiction User-to-User précalculée pour la base existante, puis normalisée par utilisateur
    user_pred_base = user_similarity.dot(recency_matrix) / user_denom
    user_scores_base = normalize_rows(user_pred_base)

    return (
        recency_matrix,
        item_similarity,
        user_scores_base,
        item_scores_base,
        embeddings_loaded,
    )


base_dir = Path(__file__).resolve().parent
kaggle_dir = base_dir.parent / "kaggle_data"
data_dir = kaggle_dir if kaggle_dir.exists() else base_dir / "data"

try:
    interactions, items_by_id = load_data(data_dir)
except Exception as exc:
    st.error(f"Error loading data from `{data_dir}`: {exc}")
    st.stop()

# +1 car les IDs utilisateur et livre commencent à 0
n_users = int(interactions["u"].max()) + 1
n_items = max(int(items_by_id.index.max()), int(interactions["i"].max())) + 1
embeddings_file = resolve_embeddings_path(data_dir, base_dir, EMBEDDING_MODEL)

(
    recency_matrix,
    item_similarity,
    user_scores_base,
    item_scores_base,
    embeddings_loaded,
) = build_v10_model(
    interactions=interactions,
    items_by_id=items_by_id,
    n_users=n_users,
    n_items=n_items,
    beta=DEFAULT_BETA,
    gamma=DEFAULT_GAMMA,
    delta=DEFAULT_DELTA,
    tau=DEFAULT_TAU,
    k_neighbours=DEFAULT_K_NEIGHBOURS,
    embeddings_path_str=str(embeddings_file) if embeddings_file else None,
)

# Corpus texte pré-calculé en minuscules pour accélérer le filtre mot-clé / sujet
search_corpus = {
    int(idx): f"{row['Title']} {row['Author']} {row['Subjects']} {row['Publisher']}".lower()
    for idx, row in items_by_id.iterrows()
}

# session_state conserve l'état (utilisateur, emprunts simulés, filtre) lors des reruns Streamlit
st.session_state.setdefault("user_id", 0)
st.session_state.setdefault("simulated_borrows", {})
st.session_state.setdefault("keyword_filter", "")


def book_info(book_id: int):
    if book_id in items_by_id.index:
        row = items_by_id.loc[book_id]
        return str(row["Title"]), str(row["Author"])
    return f"Book #{book_id}", "Unknown author"


def compute_top_books(
    user_id: int,
    method: str,
    user_weight: float = DEFAULT_ALPHA,
    simulated_borrows: Optional[list[int]] = None,
    keyword: str = "",
    k: int = 10,
):
    # Scores V10 précalculés : un emprunt simulé ne recalcule pas le modèle
    user_recency_vec = recency_matrix[user_id]
    user_scores = user_scores_base[user_id]
    item_scores = item_scores_base[user_id]

    if method == "Item-to-Item (V10)":
        scores = item_scores
    elif method == "User-to-User (V10)":
        scores = user_scores
    else:
        # Combinaison linéaire pondérée des deux signaux normalisés (α par défaut = 0.29)
        scores = user_weight * user_scores + (1.0 - user_weight) * item_scores

    # Top-10 de V10 (livres déjà empruntés compris) : on exclut seulement les emprunts simulés (bouton Borrow)
    filtered_scores = scores.copy()  # copie pour ne pas modifier les scores précalculés
    if simulated_borrows:
        filtered_scores[list(simulated_borrows)] = -np.inf
    ranked_ids = np.argsort(filtered_scores)[::-1]

    clean_kw = keyword.strip().lower()
    if clean_kw:
        top_ids = [
            int(i)
            for i in ranked_ids
            if filtered_scores[i] > 0 and clean_kw in search_corpus.get(int(i), "")
        ][:k]
    else:
        top_ids = [int(i) for i in ranked_ids[:k]]

    return top_ids, filtered_scores, user_recency_vec, item_scores, user_scores


def explain_recommendation(
    book_id: int,
    user_recency_vec: np.ndarray,
    method: str,
    user_weight: float,
    item_score: float,
    user_score: float,
) -> str:
    borrowed_indices = np.where(user_recency_vec > 0)[0]
    if len(borrowed_indices) == 0:
        return "Popular among similar readers (V10)"

    # Livre déjà emprunté par ce lecteur (sinon le livre le plus similaire serait lui-même)
    if user_recency_vec[book_id] > 0:
        return "Already borrowed by this reader (V10)"

    use_user_signal = method == "User-to-User (V10)" or (
        method == "Hybrid V10 (User + Item)"
        and user_weight * user_score >= (1.0 - user_weight) * item_score
    )
    if use_user_signal:
        return "Liked by similar readers weighted by recency & frequency (V10)"

    # Retrouve le livre emprunté le plus similaire à book_id pour expliquer la reco
    sims = item_similarity[book_id, borrowed_indices]  # sim(i, i') du score Item-to-Item de V10
    best_idx = int(borrowed_indices[int(np.argmax(sims))])
    if float(np.max(sims)) > 0:
        best_title, _ = book_info(best_idx)
        return f"Similar to recent/frequent borrow: {best_title} (V10)"
    return "Liked by similar readers weighted by recency & frequency (V10)"


def render_model_status():
    if embeddings_loaded:
        st.sidebar.caption(
            f"Model: **V10** (`{EMBEDDING_MODEL}`, α={DEFAULT_ALPHA}, β={DEFAULT_BETA}, γ={DEFAULT_GAMMA}, δ={DEFAULT_DELTA}, τ={int(DEFAULT_TAU)}j, k={DEFAULT_K_NEIGHBOURS})"
        )
    else:
        st.sidebar.warning(
            f"`item_embeddings_{EMBEDDING_MODEL}.npy` introuvable : repli TF-IDF seul (δ=0) en mode hors ligne."
        )


def recommendations_view():
    st.title("The Lazy Librarian")
    st.caption("Book recommendations powered by V10 (frequency, recency, CF, TF-IDF & embeddings)")

    col_id, col_rand = st.sidebar.columns([2.0, 1.4])
    user_id = int(col_id.number_input("User ID", 0, n_users - 1, step=1, key="user_id"))
    col_rand.button(
        "Rand.",
        use_container_width=True,
        on_click=lambda: st.session_state.update(user_id=int(np.random.randint(0, n_users))),
    )
    model_choice = st.sidebar.selectbox(
        "Recommendation method",
        ["Hybrid V10 (User + Item)", "Item-to-Item (V10)", "User-to-User (V10)"],
    )
    user_weight = st.sidebar.slider(
        "User-to-User weight (α)",
        0.0,
        1.0,
        DEFAULT_ALPHA,
        0.01,
        disabled=(model_choice != "Hybrid V10 (User + Item)"),
    )
    keyword = st.sidebar.text_input("Filter by keyword / subject", key="keyword_filter")
    render_model_status()

    simulated_borrows = st.session_state["simulated_borrows"].get(user_id, [])
    top_book_ids, filtered_scores, user_recency_vec, item_scores, user_scores = compute_top_books(
        user_id=user_id,
        method=model_choice,
        user_weight=user_weight,
        simulated_borrows=simulated_borrows,
        keyword=keyword,
        k=10,
    )

    left, right = st.columns([1.05, 1.95], gap="large")
    with left:
        st.subheader(f"Reader #{user_id}")
        history_df = interactions[interactions["u"] == user_id]
        if "t" in history_df.columns:
            history_df = history_df.sort_values("t", ascending=False)
        # Les emprunts simulés apparaissent en tête sans modifier les CSV d'origine
        borrowed_ids = list(reversed(simulated_borrows)) + history_df["i"].tolist()
        st.metric(
            "Total borrows",
            len(borrowed_ids),
            delta=f"+{len(simulated_borrows)}" if simulated_borrows else None,
        )
        if simulated_borrows and st.button("Reset borrows", use_container_width=True):
            st.session_state["simulated_borrows"][user_id] = []
            st.rerun()

        history_rows = []
        for position, book_id in enumerate(borrowed_ids[:50]):
            book_id = int(book_id)
            title, author = book_info(book_id)
            # Seules les premières lignes sont des emprunts simulés (un livre ré-emprunté apparaît aussi plus bas)
            prefix = "New " if position < len(simulated_borrows) else ""
            cover_path, _ = cover_of(book_id)
            history_rows.append(
                {
                    "Cover": as_data_uri(str(cover_path)),
                    "ID": book_id,
                    "Title": prefix + title,
                    "Author": author,
                }
            )
        if history_rows:
            st.dataframe(
                pd.DataFrame(history_rows),
                column_config={"Cover": st.column_config.ImageColumn("Cover", width="small")},
                use_container_width=True,
                hide_index=True,
                height=420,
            )

    with right:
        col_header, col_download = st.columns([2.6, 1.4])
        col_header.subheader(f"Top 10 recommendations ({model_choice})")
        rec_rows = []
        for rank, book_id in enumerate(top_book_ids, 1):
            raw_score = float(filtered_scores[book_id])
            score_val = raw_score if np.isfinite(raw_score) else 0.0
            title, author = book_info(book_id)
            reason = explain_recommendation(
                book_id=book_id,
                user_recency_vec=user_recency_vec,
                method=model_choice,
                user_weight=user_weight,
                item_score=float(item_scores[book_id]),
                user_score=float(user_scores[book_id]),
            )
            cover_path, cover_caption = cover_of(book_id)
            rec_rows.append(
                {
                    "rank": rank,
                    "user_id": user_id,
                    "method": model_choice,
                    "item_id": book_id,
                    "title": title,
                    "author": author,
                    "reason": reason,
                    "score": round(score_val, 4),
                    "cover_path": str(cover_path),
                    "cover_caption": cover_caption,
                }
            )
        # Retire les champs internes d'affichage avant l'export CSV
        export_df = pd.DataFrame(
            [{k: v for k, v in r.items() if k not in {"cover_path", "cover_caption"}} for r in rec_rows]
        )
        col_download.download_button(
            "Download CSV",
            export_df.to_csv(index=False).encode("utf-8"),
            f"top10_user_{user_id}_v10.csv",
            "text/csv",
            use_container_width=True,
        )
        if not rec_rows:
            st.info("No books match this keyword filter.")
        for row in rec_rows:
            with st.container(border=True):
                col_cover, col_info, col_score, col_borrow = st.columns([0.85, 2.75, 1.15, 1.15])
                with col_cover:
                    st.image(row["cover_path"], width=110)
                    if row["cover_caption"]:
                        st.caption(row["cover_caption"])
                col_info.markdown(f"**#{row['rank']} — {row['title']}** *(ID {row['item_id']})*")
                col_info.caption(f"{row['author']} — {row['reason']}")
                col_score.metric("Score", f"{row['score']:.2f}")
                # Clé unique par utilisateur et livre pour éviter les collisions de widgets Streamlit
                if col_borrow.button("Borrow", key=f"b_{user_id}_{row['item_id']}", use_container_width=True):
                    st.session_state["simulated_borrows"].setdefault(user_id, []).append(row["item_id"])
                    st.rerun()


def comparison_view():
    st.title("Model comparison (V10)")
    st.caption("Compare User-to-User, Item-to-Item, and Hybrid V10 Top-10 rankings")

    col_id, col_rand = st.sidebar.columns([2.0, 1.4])
    user_id = int(col_id.number_input("User ID", 0, n_users - 1, step=1, key="user_id"))
    col_rand.button(
        "Rand.",
        use_container_width=True,
        on_click=lambda: st.session_state.update(user_id=int(np.random.randint(0, n_users))),
    )
    user_weight = st.sidebar.slider("Hybrid User-to-User weight (α)", 0.0, 1.0, DEFAULT_ALPHA, 0.01)
    keyword = st.sidebar.text_input("Filter by keyword / subject", key="keyword_filter")
    render_model_status()

    simulated_borrows = st.session_state["simulated_borrows"].get(user_id, [])

    u_ids, u_scores, _, _, _ = compute_top_books(
        user_id, "User-to-User (V10)", user_weight, simulated_borrows, keyword, 10
    )
    i_ids, i_scores, _, _, _ = compute_top_books(
        user_id, "Item-to-Item (V10)", user_weight, simulated_borrows, keyword, 10
    )
    h_ids, h_scores, _, _, _ = compute_top_books(
        user_id, "Hybrid V10 (User + Item)", user_weight, simulated_borrows, keyword, 10
    )

    # Chevauchement (overlap) sur le Top-10 : mesure à quel point les modèles proposent les mêmes livres
    overlap_ui = len(set(u_ids) & set(i_ids))
    overlap_uh = len(set(u_ids) & set(h_ids))
    overlap_ih = len(set(i_ids) & set(h_ids))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reader ID", f"#{user_id}")
    c2.metric("User vs Item overlap", f"{overlap_ui} / 10")
    c3.metric("User vs Hybrid overlap", f"{overlap_uh} / 10")
    c4.metric("Item vs Hybrid overlap", f"{overlap_ih} / 10")

    st.divider()

    def build_table(book_ids, scores_arr):
        rows = []
        for rank, book_id in enumerate(book_ids, 1):
            title, author = book_info(book_id)
            score_val = float(scores_arr[book_id]) if np.isfinite(scores_arr[book_id]) else 0.0
            cover_path, _ = cover_of(book_id)
            rows.append(
                {
                    "#": rank,
                    "Cover": as_data_uri(str(cover_path)),
                    "Title": title,
                    "Author": author,
                    "Score": round(score_val, 3),
                }
            )
        return pd.DataFrame(rows)

    col_cfg = {"Cover": st.column_config.ImageColumn("Cover", width="small")}
    col_u, col_i, col_h = st.columns(3, gap="medium")
    with col_u:
        st.subheader("User-to-User CF (V10)")
        st.dataframe(build_table(u_ids, u_scores), column_config=col_cfg, use_container_width=True, hide_index=True)
    with col_i:
        st.subheader("Item-to-Item CF (V10)")
        st.dataframe(build_table(i_ids, i_scores), column_config=col_cfg, use_container_width=True, hide_index=True)
    with col_h:
        st.subheader(f"Hybrid V10 ({int(round(user_weight * 100))}% / {int(round((1.0 - user_weight) * 100))}%)")
        st.dataframe(build_table(h_ids, h_scores), column_config=col_cfg, use_container_width=True, hide_index=True)


def dashboard_view():
    st.title("Library analytics dashboard")
    st.caption("Overview of borrowing activity and data sparsity")
    render_model_status()
    total_users = interactions["u"].nunique()
    total_books = len(items_by_id)
    total_borrows = len(interactions)
    # Sparsité = proportion de cases vides dans la matrice utilisateurs × livres
    sparsity = (1.0 - (total_borrows / max(total_users * total_books, 1))) * 100
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total users", f"{total_users:,}")
    c2.metric("Total books", f"{total_books:,}")
    c3.metric("Total borrows", f"{total_borrows:,}")
    c4.metric("Sparsity", f"{sparsity:.4f}%")

    st.divider()
    col_hist, col_pop = st.columns(2, gap="large")
    with col_hist:
        st.subheader("Distribution of books per user")
        books_per_user = interactions.groupby("u")["i"].count()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(books_per_user, bins=20, range=(0, 100), color="#4C78A8")
        ax.set(xlabel="Number of books borrowed (0–100)", ylabel="Number of users")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with col_pop:
        st.subheader("Book popularity distribution")
        popularity = interactions.groupby("i")["u"].count().sort_values(ascending=False).values
        fig, ax = plt.subplots(figsize=(6, 4))
        # Échelle log-log pour visualiser l'effet longue traîne
        ax.scatter(np.arange(1, len(popularity) + 1), popularity, s=8, color="#E45756")
        ax.set(xscale="log", yscale="log", xlabel="Book rank (log)", ylabel="Times borrowed (log)")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


st.navigation(
    [
        st.Page(recommendations_view, title="Recommendations", default=True),
        st.Page(comparison_view, title="Model comparison"),
        st.Page(dashboard_view, title="Dashboard"),
    ]
).run()