# Penguin Species Classification

Machine learning project developed as part of the S6 challenge. The goal is to
automatically identify a penguin species from four biometric measurements.

The project covers the complete analysis workflow:

- reading and cleaning CSV data;
- descriptive analysis of the features by species;
- generating exploratory plots;
- comparing several classification algorithms;
- exporting the best-performing model;
- evaluating the model on an independent test set.

## Team

This project was developed collaboratively by three students from Haute École
Da Vinci as part of the machine learning challenge.

- Amine
- Fodé
- Jalal

## Main results

Three models are compared using a 75% / 25% training/test split with
`random_state=42`:

| Model | Accuracy on the test subset |
| --- | ---: |
| `RidgeClassifier` | **96.30%** |
| `DecisionTreeClassifier` | 94.18% |
| `KNeighborsClassifier` | 80.42% |

The selected model is therefore the `RidgeClassifier`. When evaluated on
[`manchots_test.csv`](manchots_test.csv), it achieves an accuracy of
**98.95%** (189 correct predictions out of 191 valid rows).

## Recognized species

The codes in the `species` column are interpreted as follows:

| Code | Species |
| ---: | --- |
| `0` | Adélie |
| `1` | Gentoo |
| `2` | Chinstrap |

## Data

Both CSV files use the same structure:

| Column | Description | Used by the model |
| --- | --- | :---: |
| `species` | target class | target |
| `culmen_length_mm` | bill length, in millimeters | yes |
| `culmen_depth_mm` | bill depth, in millimeters | yes |
| `flipper_length_mm` | flipper length, in millimeters | yes |
| `body_mass_g` | body mass, in grams | yes |
| `sex` | encoded sex | no |

Rows containing a missing value (`?`) are ignored when the data is loaded. The
`sex` column is kept in the files to preserve the original data format, but it
is not used as an explanatory feature.

## Project structure

```text
.
├── README.md
├── requirements.txt
├── manchots.csv
├── manchots_test.csv
├── manchots_analyse.py
├── manchots_test.py
├── ridge_classifier.pkl
├── Manchot analyse.txt
├── Resultat_test.txt
├── manchots_graphique_*.png
└── test_manchots_graphique_*.png
```

### File descriptions

- **`manchots_analyse.py`**: loads the training data, calculates averages by
  species, generates plots, compares the three classifiers, and exports the
  Ridge model to `ridge_classifier.pkl`.
- **`manchots_test.py`**: loads the exported model, predicts species for the
  independent test set, and produces the corresponding metrics and plots.
- **`manchots.csv`**: data used for analysis and training.
- **`manchots_test.csv`**: independent data used for the final evaluation.
- **`ridge_classifier.pkl`**: trained Ridge model serialized with `pickle`.
- **`*.png`**: visualizations of the relationships between biometric
  measurements.
- **`Manchot analyse.txt`** and **`Resultat_test.txt`**: text results recorded
  during the analyses.

## Installation

### Requirements

- Python **3.12 or later**;
- `pip`;
- a terminal opened in the project directory.

The project uses Python's modern type-alias syntax (`type Manchot = ...`) and
therefore requires Python 3.12 or later.

### Recommended virtual environment

On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS or Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Usage

The scripts use relative paths, so they must be run from the project root.

### 1. Compare classifiers and train the model

```bash
python manchots_analyse.py
```

This command:

1. ignores incomplete rows;
2. splits the data into training and validation subsets;
3. trains a `RidgeClassifier`, a decision tree, and a
   `KNeighborsClassifier`;
4. displays accuracy scores, confusion matrices, and classification reports;
5. saves the Ridge model to `ridge_classifier.pkl`.

The exploratory plotting functions are available in the script. They can be
enabled in `main()` when the figures need to be regenerated.

### 2. Evaluate the model on the independent test set

```bash
python manchots_test.py
```

The script reloads `ridge_classifier.pkl`, predicts the classes in
`manchots_test.csv`, displays the confusion matrix and classification report,
and regenerates the figures prefixed with `test_`.

## Visualizations

The plots show the separation between species using several pairs of variables:

- bill length and bill depth;
- flipper length and bill length;
- body mass and flipper length;
- scatter plots combining the three relationships.

The descriptive analysis shows that Gentoo penguins have, on average, a longer
bill, longer flippers, and a higher body mass than the other two species.
Adélie and Chinstrap penguins are more similar for some measurements, which
accounts for some of the classification errors.

## Limitations and possible improvements

- use cross-validation to obtain a more robust performance estimate;
- normalize the variables before evaluating KNN;
- set a `random_state` for models that use randomness;
- separate analysis, training, and visualization functions into dedicated
  modules;
- add automated tests for data loading and predictions;
- avoid automatically overwriting figures and the model in a production
  pipeline.

## Technologies

- Python
- [Matplotlib](https://matplotlib.org/) for plotting
- [scikit-learn](https://scikit-learn.org/) for models and metrics
- `pickle` for model serialization (part of the Python standard library)
