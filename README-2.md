# Car Price Prediction

Used car buyers and sellers need a fair price. This project predicts **which price group a used car falls into** (Low, Medium, High or Very High), and **groups cars with similar cars** using clustering. It was built as a Machine Learning lab project and extended for the final lab.

- **Backend:** FastAPI (`app.py`)
- **Frontend:** HTML and JavaScript (`index.html`)
- **Dataset:** `car data.csv` (301 cars)

## Algorithms in the web app

One page with one dropdown. The user picks an algorithm, enters the car details and clicks **Run algorithm**.

| Algorithm | Type | Endpoint |
|---|---|---|
| Decision Tree | Classification | `/predict/classification` |
| Naive Bayes | Classification | `/predict/classification` |
| KNN | Classification | `/predict/classification` |
| SVM | Classification | `/predict/classification` |
| K-Means | Clustering | `/cluster` |

Reinforcement Learning is not included in this project, as instructed by the course instructor.

The backend also keeps the endpoints from the earlier lab: `/predict/regression` (Linear Regression, Decision Tree, Random Forest, SVR) and Random Forest for classification. They are not shown on the page.

## How to run

In a terminal inside this folder, create the environment and install the libraries (first time only):

```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Train and save the models (this creates the `models` folder):

```
.venv/bin/python compare-models.py
```

Start the app:

```
.venv/bin/python -m uvicorn app:app --reload
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

On Windows, use `.venv/Scripts/python` instead of `.venv/bin/python`. Run the training step before starting the app. The app will not start without the files in the `models` folder.

## Dataset

- **Predict:** `Price_Category`, made from `Selling_Price`: Low (up to 2), Medium (2 to 5), High (5 to 10), Very High (over 10).
- **Inputs:** year, present price, kilometers driven, fuel type, seller type, transmission, number of previous owners.
- **Class sizes:** Low 108, Medium 86, High 79, Very High 28. "Very High" is the rare class, so the split is stratified and precision, recall and F1 are checked, not only accuracy.
- **Split:** 80% training (240 cars) and 20% testing (61 cars).

## Results

Classification accuracy on the 61 test cars:

| Model | Accuracy |
|---|---|
| Naive Bayes (Gaussian) | 0.770 |
| Decision Tree (max depth 5) | 0.836 |
| KNN (k = 3) | 0.836 |
| SVM tuned (RBF, C = 100, gamma = 0.1) | 0.934 |

KNN: k was chosen with 5-fold cross-validation on the training data. k = 1 scored 0.825 and k = 3 scored 0.804. k = 3 was used because it is almost as good and less affected by single odd neighbors.

SVM tuning used 5-fold cross-validation on the training data. With C = 1 the linear kernel scored 0.829 and the RBF kernel 0.792. The best RBF setting scored 0.854 in cross-validation.

K-Means (clustering, no labels): k = 5 was chosen using the silhouette score (0.350). The clusters, named from their average values:

| Cluster | Cars | Name |
|---|---|---|
| 0 | 12 | Premium cars (very high price) |
| 1 | 39 | Older, high-kilometer cars |
| 2 | 87 | Low-priced budget vehicles |
| 3 | 11 | Older mid-range cars |
| 4 | 152 | Newer mainstream cars |

The test set is small (61 cars, only 6 in "Very High"), so differences between the top models can change with a different split.

Regression results from the earlier lab (R²): Simple Linear 0.783, Multiple Linear 0.871, Decision Tree 0.880, Random Forest 0.921, SVR 0.941.

## Folders

```
cars-price-prediction/
├── app.py              # backend: connects the web page to the models
├── index.html          # the web page
├── compare-models.py   # trains, compares and saves all models
├── train_model.py      # first version: Random Forest only
├── requirements.txt    # Python libraries needed
├── car data.csv        # the dataset
└── models/             # saved trained models (created by compare-models.py)
```
