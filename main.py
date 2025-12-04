import pandas as pd
import argparse
import ast
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class MovieRecommender:
    def __init__(self, dataset_path):
        """
        Initializes the MovieRecommender system.
        """
        self.dataset_path = dataset_path
        self.df = None
        self.similarity_matrix = None

    def load_data(self):
        """
        Loads the dataset and preprocesses the features.
        It handles standard CSV formats and parses JSON-structured genres.
        """
        try:
            # Load raw dataset
            raw_df = pd.read_csv(self.dataset_path)
            
            # Column mapping to standardize dataset structure
            col_title = 'title' if 'title' in raw_df.columns else 'original_title'
            col_genre = 'genres' if 'genres' in raw_df.columns else 'genre'
            col_desc = 'overview' if 'overview' in raw_df.columns else 'description'

            if not col_title or not col_genre or not col_desc:
                raise ValueError("Dataset missing required columns.")

            # Create clean DataFrame
            self.df = raw_df[[col_title, col_genre, col_desc]].copy()
            self.df.columns = ['title', 'genre', 'description']

            # Data Cleaning: Handle NaNs
            self.df['description'] = self.df['description'].fillna('')
            self.df['genre'] = self.df['genre'].fillna('[]')

            # Helper function to parse JSON genres (e.g. from TMDB dataset)
            def parse_genres(genres_input):
                try:
                    if isinstance(genres_input, str) and "[" in genres_input:
                        genres_list = ast.literal_eval(genres_input)
                        if isinstance(genres_list, list):
                            names = [g['name'] for g in genres_list]
                            return " ".join(names)
                    return str(genres_input)
                except:
                    return ""

            self.df['genres_clean'] = self.df['genre'].apply(parse_genres)
            self.df['combined_features'] = self.df['genres_clean'] + " " + self.df['description']
            
        except FileNotFoundError:
            print(f"[ERROR] File not found: {self.dataset_path}")
            exit()
        except Exception as e:
            print(f"[ERROR] Error loading data: {e}")
            exit()

    def train_model(self):
        """
        Vectorizes the text data and computes the Cosine Similarity matrix.
        """
        if self.df is not None:
            # Initialize CountVectorizer with a limit of 5000 features for performance
            cv = CountVectorizer(max_features=5000, stop_words='english')
            
            try:
                count_matrix = cv.fit_transform(self.df['combined_features'])
                self.similarity_matrix = cosine_similarity(count_matrix)
            except ValueError as e:
                print(f"[ERROR] Training failed: {e}")
                exit()
        else:
            print("[ERROR] Data not loaded.")

    def get_recommendations(self, movie_title, num_recommendations=5):
        """
        Retrieves top N recommendations based on cosine similarity scores.
        """
        movie_title = movie_title.lower()
        self.df['title_lower'] = self.df['title'].str.lower()
        
        try:
            # Exact match search
            matches = self.df[self.df['title_lower'] == movie_title]
            
            # Fallback: Partial match search
            if matches.empty:
                 matches = self.df[self.df['title_lower'].str.contains(movie_title, regex=False)]
            
            if matches.empty:
                return None

            movie_idx = matches.index[0]

        except IndexError:
            return None 

        # Calculate similarity scores
        similar_movies = list(enumerate(self.similarity_matrix[movie_idx]))
        sorted_movies = sorted(similar_movies, key=lambda x: x[1], reverse=True)

        recommendations = []
        # Start loop at 1 to exclude the movie itself
        for i in range(1, num_recommendations + 1):
            if i < len(sorted_movies):
                idx = sorted_movies[i][0]
                recommendations.append(self.df.iloc[idx]['title'])
        
        return recommendations

if __name__ == "__main__":
    # Command Line Interface (CLI) setup
    parser = argparse.ArgumentParser(description="Content-Based Movie Recommendation Engine")
    parser.add_argument("-m", "--movie", type=str, help="Movie title to search recommendations for")
    parser.add_argument("-n", "--number", type=int, default=5, help="Number of recommendations to return")
    
    args = parser.parse_args()

    # Initialize and run
    recommender = MovieRecommender("dataset.csv")
    recommender.load_data()
    recommender.train_model()

    if args.movie:
        print(f"\n🔍 Searching recommendations for: '{args.movie}'...")
        recs = recommender.get_recommendations(args.movie, args.number)
        
        if recs:
            print(f"✅ Recommended movies:")
            for r in recs:
                print(f"   🎬 {r}")
        else:
            print(f"❌ Movie '{args.movie}' not found in the database.")
    else:
        # Default behavior for testing
        test_movie = "Avatar"
        print(f"\n[INFO] No movie provided. Testing with: {test_movie}")
        print(f"-> {recommender.get_recommendations(test_movie, 3)}")