from pathlib import Path
import pandas as pd


def resolve_data_dir(base_dir: Path) -> Path:
    # Permet de fonctionner aussi bien en local avec un dossier kaggle_data/ qu'avec data/ dans le dépôt
    kaggle_dir = base_dir.parent / "kaggle_data"
    return kaggle_dir if kaggle_dir.exists() else base_dir / "data"


def load_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Supporte interactions.csv (nom standard du projet) ou interactions_train.csv si présent
    inter_path = data_dir / "interactions.csv"
    if not inter_path.exists():
        inter_path = data_dir / "interactions_train.csv"

    interactions = pd.read_csv(inter_path)
    items = pd.read_csv(data_dir / "items.csv")

    # On remplace les valeurs manquantes par des valeurs par défaut (au lieu de dropna) pour garder tous les IDs de livres
    items["Title"] = items["Title"].fillna("Untitled").astype(str).str.rstrip(" /")
    items["Author"] = items["Author"].fillna("Unknown author").astype(str).str.rstrip(" ,/")
    if "Subjects" in items.columns:
        items["Subjects"] = items["Subjects"].fillna("").astype(str)
    else:
        items["Subjects"] = ""

    # Indexation par 'i' (ID livre) pour un accès direct et cohérent avec interactions['i']
    return interactions, items.set_index("i")


def get_book_info(items_by_id: pd.DataFrame, book_id: int) -> tuple[str, str]:
    # Repli sûr si un ID d'interaction n'est pas présent dans le catalogue items.csv
    if book_id in items_by_id.index:
        row = items_by_id.loc[book_id]
        return str(row["Title"]), str(row["Author"])
    return f"Book #{book_id}", "Unknown author"


def compute_library_stats(interactions: pd.DataFrame, items_by_id: pd.DataFrame) -> dict:
    total_users = int(interactions["u"].nunique())
    total_books = int(len(items_by_id))
    total_borrows = int(len(interactions))
    # Part d'interactions manquantes dans la matrice utilisateurs × livres (max(..., 1) évite la division par zéro)
    sparsity = (1.0 - (total_borrows / max(total_users * total_books, 1))) * 100
    return {
        "total_users": total_users,
        "total_books": total_books,
        "total_borrows": total_borrows,
        "sparsity": sparsity,
    }