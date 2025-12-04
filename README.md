# 🎬 Movie Recommendation Engine

A professional **Content-Based Filtering** recommendation system built
with **Python**, **Pandas**, and **Scikit-Learn**.

This engine suggests movies based on the similarity of their genres and
plot descriptions using **Cosine Similarity**. It is designed to work
with large datasets like the **TMDB 5000 Movie Dataset**.

## 🚀 Features

-   **Content-Based Filtering**: Uses Natural Language Processing (NLP)
    techniques to analyze movie metadata.
-   **Cosine Similarity**: Mathematically computes similarity between
    feature vectors.
-   **Smart Parsing**: Automatically handles JSON-structured data from
    Kaggle datasets.
-   **CLI Interface**: Simple and easy-to-use command line interface.

## 🛠️ Tech Stack

-   **Python 3.x**
-   **Pandas** (Data Manipulation)
-   **Scikit-Learn** (CountVectorizer & Cosine Similarity)

## 📦 Installation

1.  Clone the repository:

    ``` bash
    git clone https://github.com/Dalinar69/movie-recommendation-engine.git
    ```

2.  Install dependencies:

    ``` bash
    pip install -r requirements.txt
    ```

3.  Ensure `dataset.csv` is present in the project root folder.

## ▶️ Usage

Run the script to test the recommendation engine:

``` bash
python main.py -m "The Matrix"
```

## 📝 Example Output

    🔍 Searching recommendations for: 'Watchmen'...
    ✅ Recommended movies:
       🎬 The Helix... Loaded
       🎬 I, Robot
       🎬 Gattaca
       🎬 The One
       🎬 The Boys from Brazil

## 👨‍💻 Author

This project was created by **Iker Argulo** --- *ikerarga3@gmail.com*
