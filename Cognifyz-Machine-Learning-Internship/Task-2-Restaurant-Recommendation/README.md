# Cognifyz Machine Learning Internship — Task 2
## Restaurant Recommendation System

Objective: create a content-based restaurant recommender from user preferences, as specified in the Cognifyz PDF.

Dataset: 9,551 rows and 21 columns. Nine rows have missing cuisine descriptions and are excluded from cuisine matching.

Method: TF-IDF vectorization of cuisine descriptions; cosine similarity to user cuisine preferences; combine cuisine similarity (80%) with price-range closeness (20%); optionally filter to a requested city when that city exists in the dataset.

Sample preferences tested: Japanese, price range 3, Makati City; Italian and Pizza, price range 2, New Delhi; North Indian, price range 2, Bangalore.

Run: `pip install -r requirements.txt` then `python src/restaurant_recommender.py`.

Evaluation limitation: the supplied dataset has no user interactions or relevance labels, so precision@k, recall@k and NDCG cannot be calculated honestly. The recommendation score is a ranking heuristic, not a probability.

The ZIP shared in chat contains the full project including dataset, report and figures.