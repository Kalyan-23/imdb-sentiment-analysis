<p align="center">
  <a href="#the-review-test"><img width="100%" src=".github/readme/cover.svg" alt="IMDb Sentiment · Test a review"></a>
</p>

<p align="center">
  <a href="#the-review-test">The review test</a> &nbsp; · &nbsp; <a href="#train-locally">Train locally</a> &nbsp; · &nbsp; <a href="#model-comparison">Model comparison</a> &nbsp; · &nbsp; <a href="#screenshots">Screenshots</a>
</p>

**IMDb Sentiment Analyzer** trains three classifiers on the same movie reviews. Give each one the same sentence, then compare its predicted label and probability in Streamlit.

## The review test

**Can a reviewer flip the verdict with one word?** Copy these lines into the analyser one at a time.

```text
The ending was worth the wait.
The ending was not worth the wait.
```

<details>
<summary><strong>Predict the difference, then reveal the catch</strong></summary>

The vectorizer keeps **not**, **never**, **no** and other negations. The training vocabulary determines which features survive. Open the phrase breakdown to inspect their contribution to logistic regression. Two different inputs can still produce the same label.

Try replacing **worth the wait** with **a disappointment** and compare all three scores.

</details>

<details>
<summary><strong>What survives the cleaning step?</strong></summary>

Try `<b>Great</b> acting, 2 slow scenes!`. The [cleaning function](sentiment.py) removes markup, digits and punctuation, then lowercases the text. It also expands negative contractions and normalises whitespace.

```text
great acting slow scenes
```

</details>

## Train locally

Use Python 3.11 in a fresh environment with the [pinned packages](requirements.txt).

```sh
git clone https://github.com/Kalyan-23/imdb-sentiment-analysis.git
cd imdb-sentiment-analysis
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Select **Try 24 example reviews** to explore the app with [synthetic examples](demo.csv). Run `python -m unittest` to check the pipeline. For a full evaluation, follow these steps.

1. Download the [IMDb 50K movie review dataset on Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) and extract `IMDB Dataset.csv`. The CSV is a separate download.
2. Upload it in the sidebar. Use columns `review` and `sentiment` with `positive` and `negative` labels.
3. Let all three models train, select one, and try the pair above. Changing the uploaded contents retrains the models within the session.

## Model comparison

| Classifier | What to look for |
| --- | --- |
| Logistic regression | How sharply the probability changes when you swap an adjective |
| Multinomial Naive Bayes | How repeated words affect the prediction |
| Calibrated linear SVM | Whether its label agrees with the other two |

[Training code](sentiment.py) removes duplicate cleaned texts and uses a stratified 80/20 split with seed 42. Use at least eight distinct reviews per class. It fits up to 10,000 unigram and bigram features on the training portion. Compare accuracy, F1, confusion matrices and training time on the same split. The positive intensity display uses the probability of the positive class.

## Screenshots

<details>
<summary><strong>View the original four Streamlit screenshots</strong></summary>

![IMDb Sentiment — application screenshot 1](https://github.com/user-attachments/assets/63667176-c6fe-4f69-ae4c-86f8c9b73b2d)

![IMDb Sentiment — application screenshot 2](https://github.com/user-attachments/assets/d14fecc0-bb6d-4f43-8d18-d670af6c3a7e)

![IMDb Sentiment — application screenshot 3](https://github.com/user-attachments/assets/ddc5d022-e76a-4340-91bc-2ea1396b7ad8)

![IMDb Sentiment — application screenshot 4](https://github.com/user-attachments/assets/f7c3fc3f-3fac-4421-8d05-278994551e51)

</details>

Built with Python, Streamlit, scikit-learn, pandas, NumPy, Matplotlib and Seaborn. Dataset credit goes to the [Kaggle contributor](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews).

## Reproducible model benchmark

Run `python evaluate.py "IMDB Dataset.csv" --folds 5` to obtain a JSON report of
mean and standard deviation across stratified folds (accuracy, balanced accuracy,
macro F1 and log loss). TF-IDF is learned only on training data in each fold,
including the SVM's inner calibration folds. The Streamlit holdout comparison now
selects the top model by balanced accuracy, using macro F1 to break ties.

`python evaluate.py demo.csv --folds 3` is a quick synthetic-data smoke test, not
an IMDb performance estimate. Run `python -m unittest -v` for regression tests.
