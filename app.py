from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Configuration: keep changeable values in one place (Module 3).

APP_TITLE = "BookVerse"
DEFAULT_RECOMMENDATION_COUNT = 5
MINIMUM_RATING_COUNT = 1
DATA_FILE = Path(__file__).resolve().parent / "books.csv"

# Module A: Catalogue / data access
# Interface: load_books(path) -> DataFrame
# Implementation details (CSV reading and cleaning) stay inside this function.

@st.cache_data(show_spinner="Loading and cleaning the book catalogue...")
def load_books(path: Path) -> pd.DataFrame:
    """Load the catalogue and return a clean, consistently named DataFrame."""
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path.name}. Place it in the same folder as this file."
        )

    # Python parser is more tolerant of irregular CSV quoting; malformed lines
    # are skipped with a warning rather than crashing the whole application.
    data = pd.read_csv(path, engine="python", on_bad_lines="warn")
    data.columns = [str(column).strip().lower() for column in data.columns]

    required_columns = {"title"}
    if not required_columns.issubset(data.columns):
        raise ValueError("The CSV must contain a 'title' column.")

    # Add optional columns if they are absent, so the rest of the app has one
    # stable interface regardless of small differences in the CSV dataset.
    optional_defaults = {
        "authors": "Unknown author",
        "average_rating": 0,
        "ratings_count": 0,
        "publisher": "Not available",
        "isbn": "",
        "isbn13": "",
    }
    for column, default in optional_defaults.items():
        if column not in data.columns:
            data[column] = default

    data["title"] = data["title"].fillna("").astype(str).str.strip()
    data = data[data["title"].ne("")]

    # Remove obvious non-book/placeholder rows and duplicate titles.
    invalid_titles = {"not a book", "nan", "none", "unknown"}
    data = data[~data["title"].str.lower().isin(invalid_titles)]
    data = data.drop_duplicates(subset=["title"], keep="first").copy()

    data["authors"] = data["authors"].fillna("Unknown author").astype(str)
    data["publisher"] = data["publisher"].fillna("Not available").astype(str)
    data["average_rating"] = pd.to_numeric(
        data["average_rating"], errors="coerce"
    ).fillna(0)
    data["ratings_count"] = pd.to_numeric(
        data["ratings_count"], errors="coerce"
    ).fillna(0)

    # A single text field is used by the recommendation engine.
    data["_search_text"] = (
        data["title"] + " " + data["authors"] + " " + data["publisher"]
    ).str.lower()
    return data.reset_index(drop=True)

# Module B: Recommendation engine
# Public interface: get_recommendations(book_index, limit)
# TF-IDF and cosine-similarity implementation is hidden inside the class.

class BookRecommender:
    """Recommend books whose catalogue text is similar to a selected book."""

    def __init__(self, books: pd.DataFrame) -> None:
        self._books = books
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._book_vectors = self._vectorizer.fit_transform(
            books["_search_text"].fillna("")
        )
        self._similarity_matrix = cosine_similarity(self._book_vectors)

    def get_recommendations(
        self, book_index: int, limit: int = DEFAULT_RECOMMENDATION_COUNT
    ) -> pd.DataFrame:
        """Return the top similar books, excluding the selected book itself."""
        if book_index < 0 or book_index >= len(self._books):
            raise IndexError("Selected book index is outside the catalogue.")

        scores = list(enumerate(self._similarity_matrix[book_index]))
        scores = [item for item in scores if item[0] != book_index]
        scores.sort(key=lambda item: item[1], reverse=True)

        selected = scores[: max(0, int(limit))]
        indexes = [index for index, _ in selected]
        similarities = [float(score) for _, score in selected]

        results = self._books.iloc[indexes].copy()
        results["similarity"] = similarities
        return results

# Module C: Presentation helpers
# Each function has one responsibility (Module 2); these functions are reused
# by the main page rather than duplicating display code (Module 3).
# -----------------------------------------------------------------------------
def display_book_details(book: pd.Series) -> None:
    """Display the details of one selected book."""
    st.subheader("📖 Book Details")
    st.write(f"**Title:** {book['title']}")
    st.write(f"**Author:** {book['authors']}")
    st.write(f"**Average Rating:** {book['average_rating']:.2f}/5")
    st.write(f"**Publisher:** {book['publisher']}")

    isbn = str(book.get("isbn13", "") or book.get("isbn", "")).strip()
    if isbn and isbn.lower() not in {"nan", "none"}:
        st.image(
            f"https://covers.openlibrary.org/b/isbn/{isbn}-M.jpg",
            width=150,
        )


def display_recommendations(recommendations: pd.DataFrame) -> None:
    """Display a list of recommendations using one consistent layout."""
    st.subheader("✨ Recommended Books")
    if recommendations.empty:
        st.info("No similar books were found in this catalogue.")
        return

    for _, book in recommendations.iterrows():
        with st.container(border=True):
            st.markdown(f"### {book['title']}")
            st.write(f"**Author:** {book['authors']}")
            st.write(f"**Rating:** {book['average_rating']:.2f}/5")
            percentage = max(0.0, min(1.0, float(book["similarity"])))
            st.write(f"**Similarity:** {percentage:.0%}")
            st.progress(percentage)


def display_top_rated_books(books: pd.DataFrame, count: int = 5) -> None:
    """Display highly rated books with a minimum number of ratings."""
    st.subheader("⭐ Top-Rated Books")
    top_books = books[books["ratings_count"] >= MINIMUM_RATING_COUNT].copy()
    top_books = top_books.sort_values(
        ["average_rating", "ratings_count"], ascending=[False, False]
    ).head(count)
    st.dataframe(
        top_books[["title", "authors", "average_rating", "ratings_count"]],
        use_container_width=True,
        hide_index=True,
    )


def run_app() -> None:
    """Coordinate the application; keep workflow separate from implementation."""
    st.set_page_config(page_title=APP_TITLE, page_icon="📚", layout="wide")
    st.title("📚 BookVerse")
    st.header("Book Recommendation System")
    st.write("Discover books based on your reading interests.")

    try:
        books = load_books(DATA_FILE)
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
        st.error(str(error))
        st.stop()

    if books.empty:
        st.warning("The catalogue does not contain any valid book records.")
        st.stop()

    recommender = BookRecommender(books)

    metric_left, metric_right = st.columns(2)
    metric_left.metric("Total Books", f"{len(books):,}")
    metric_right.metric("Average Rating", f"{books['average_rating'].mean():.2f}/5")

    st.divider()
    st.subheader("🔎 Search Books")

    search_col, count_col = st.columns([3, 1])

    with search_col:
        search_text = st.text_input("Enter a book title or author")

    with count_col:
        recommendation_count = st.slider(
            "Number of recommendations",
            min_value=1,
            max_value=10,
            value=DEFAULT_RECOMMENDATION_COUNT,
        )

    visible_books = books
    if search_text.strip():
        matches = books["title"].str.contains(
            search_text.strip(), case=False, na=False
        ) | books["authors"].str.contains(
            search_text.strip(), case=False, na=False
        )
        visible_books = books[matches]

    if visible_books.empty:
        st.warning("No books match your search. Try another title or author.")
    else:
        # Keep original DataFrame indexes so they match the recommender matrix.
        selected_index = st.selectbox(
            "Select a book",
            options=visible_books.index.tolist(),
            format_func=lambda index: (
                f"{books.loc[index, 'title']} - {books.loc[index, 'authors']}"
            ),
        )

        selected_book = books.loc[selected_index]
        recommendations = recommender.get_recommendations(
            int(selected_index), recommendation_count
        )

        st.divider()
        details_column, recommendations_column = st.columns(2)
        with details_column:
            display_book_details(selected_book)
        with recommendations_column:
            display_recommendations(recommendations)

    st.divider()
    display_top_rated_books(books)

    # The explanatory sections make the design decisions visible during the
    # Software Design Studio presentation; they do not alter recommendation logic.
    st.divider()
    st.subheader("⚙️ How BookVerse Works")
    st.markdown(
        """
        1. **Load:** Read the book catalogue from `books.csv`.
        2. **Clean:** Validate titles, remove invalid/duplicate rows and prepare text.
        3. **Convert:** TF-IDF converts book text into numerical vectors.
        4. **Compare:** Cosine similarity measures how close the book vectors are.
        5. **Recommend:** Display the most similar books to the selected title.
        """
    )

    st.subheader("🏗️ Software Design Highlights")
    st.markdown(
        """
        - **Module 1 – Complexity and clean code:** meaningful names, small functions,
          a clear workflow and one place for configuration reduce code complexity.
        - **Module 2 – Modular design and abstraction:** catalogue loading,
          recommendation logic and presentation are separated. The recommender has
          a small public interface; its TF-IDF and similarity implementation is hidden.
        - **Module 3 – Generality and information hiding:** the recommendation limit
          is configurable, display functions are reusable, and `@st.cache_data` is a
          decorator that adds caching without changing the data-loading function's
          main purpose. The UI does not need to know how similarity is calculated.
        """
    )

    st.caption("BookVerse | Software Design Studio Mini Project")


if __name__ == "__main__":
    run_app()
