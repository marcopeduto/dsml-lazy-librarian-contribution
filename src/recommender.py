from typing import Callable, Optional
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def normalize_rows(matrix: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    # Normalisation ligne par ligne par le max pour ramener les scores sur une échelle comparable avant fusion
    return matrix / (np.max(matrix, axis=1, keepdims=True) + eps)


class CollaborativeRecommender:
    METHODS = ["Hybrid (User + Item)", "Item-to-Item", "User-to-User"]

    def __init__(
        self,
        interactions: pd.DataFrame,
        n_users: int,
        n_items: int,
        search_corpus: Optional[dict[int, str]] = None,
    ):
        self.n_users = n_users
        self.n_items = n_items
        self.search_corpus = search_corpus or {}

        # Matrice binaire implicite (1 = emprunt observé, 0 = sinon) en float32 pour limiter l'empreinte mémoire
        self.interaction_matrix = np.zeros((n_users, n_items), dtype=np.float32)
        self.interaction_matrix[interactions["u"].values, interactions["i"].values] = 1.0

        # Similarité cosinus entre colonnes (livres) pour Item-to-Item et entre lignes (lecteurs) pour User-to-User
        self.item_similarity = cosine_similarity(self.interaction_matrix.T).astype(np.float32)
        user_similarity = cosine_similarity(self.interaction_matrix).astype(np.float32)

        # Somme des similarités au dénominateur (+ eps pour éviter la division par zéro) puis normalisation par ligne
        denom = np.abs(user_similarity).sum(axis=1, keepdims=True) + 1e-9
        self.user_scores_matrix = normalize_rows(user_similarity.dot(self.interaction_matrix) / denom)

    def get_user_profile(
        self,
        user_id: int,
        simulated_borrows: Optional[list[int]] = None,
    ) -> np.ndarray:
        # On copie le profil d'origine afin que la simulation d'emprunts reste temporaire et n'altère pas la base
        profile = self.interaction_matrix[user_id].copy()
        if simulated_borrows:
            profile[simulated_borrows] = 1.0
        return profile

    def score_items(
        self,
        user_id: int,
        method: str = "Hybrid (User + Item)",
        user_weight: float = 0.55,
        simulated_borrows: Optional[list[int]] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        user_profile = self.get_user_profile(user_id, simulated_borrows)

        # Projection du profil courant de l'utilisateur sur la similarité item-item, normalisée par ligne
        item_scores = normalize_rows(user_profile[np.newaxis, :].dot(self.item_similarity))[0]
        user_scores = self.user_scores_matrix[user_id]

        if method == "Item-to-Item":
            scores = item_scores
        elif method == "User-to-User":
            scores = user_scores
        elif method == "Hybrid (User + Item)":
            # Combinaison linéaire pondérée (user_weight = part User-to-User, 1 - user_weight = part Item-to-Item)
            scores = user_weight * user_scores + (1.0 - user_weight) * item_scores
        else:
            raise ValueError(f"Méthode inconnue : {method}")

        # Masque les livres déjà empruntés (-inf) pour privilégier la découverte dans l'interface
        filtered_scores = np.where(user_profile > 0, -np.inf, scores)
        return filtered_scores, user_profile, item_scores, user_scores

    def recommend_top_k(
        self,
        user_id: int,
        k: int = 10,
        method: str = "Hybrid (User + Item)",
        user_weight: float = 0.55,
        simulated_borrows: Optional[list[int]] = None,
        keyword: str = "",
    ) -> list[tuple[int, float]]:
        filtered_scores, _, _, _ = self.score_items(
            user_id=user_id,
            method=method,
            user_weight=user_weight,
            simulated_borrows=simulated_borrows,
        )
        # Tri décroissant des scores pour extraire le Top-K
        ranked_ids = np.argsort(filtered_scores)[::-1]
        clean_kw = keyword.strip().lower()

        if clean_kw:
            # Exige un score strictement positif (> 0) en plus de la correspondance mot-clé pour éviter le bruit
            top_ids = [
                int(i)
                for i in ranked_ids
                if filtered_scores[i] > 0 and clean_kw in self.search_corpus.get(int(i), "")
            ][:k]
        else:
            top_ids = [int(i) for i in ranked_ids[:k]]

        return [
            (book_id, float(filtered_scores[book_id]) if np.isfinite(filtered_scores[book_id]) else 0.0)
            for book_id in top_ids
        ]

    def explain_recommendation(
        self,
        book_id: int,
        user_profile: np.ndarray,
        method: str,
        user_weight: float,
        item_score: float,
        user_score: float,
        title_getter: Callable[[int], str],
    ) -> str:
        # Sans historique ni emprunt simulé, on se rabat sur une explication liée aux lecteurs similaires / popularité
        borrowed_indices = np.where(user_profile > 0)[0]
        if len(borrowed_indices) == 0:
            return "Popular among similar readers"

        use_user_signal = method == "User-to-User" or (
            method == "Hybrid (User + Item)" and user_weight * user_score >= (1.0 - user_weight) * item_score
        )
        if use_user_signal:
            return "Liked by readers with a similar borrowing profile"

        # Quand le signal item domine, on identifie le livre déjà emprunté le plus proche de book_id
        sims = self.item_similarity[borrowed_indices, book_id]
        best_idx = int(borrowed_indices[int(np.argmax(sims))])
        if float(np.max(sims)) > 0:
            return f"Because you borrowed: {title_getter(best_idx)}"
        return "Liked by readers with a similar borrowing profile"