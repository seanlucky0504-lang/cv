# PlantDoc Disease Classification Template

This repository provides a team-oriented project template for building and benchmarking
traditional computer vision pipelines and convolutional neural network (CNN) models on the
[PlantDoc dataset](https://github.com/pratikkayal/PlantDoc-Dataset). The template reflects the
required workflow of **data preparation → feature engineering → model training → performance
analysis**, and it clearly assigns responsibilities to the project members.

## Repository Structure

```
.
├── configs/                  # Configuration files for training and evaluation
├── data/
│   ├── interim/              # Intermediate artifacts (e.g., resized images)
│   ├── processed/            # Final datasets ready for modeling
│   └── raw/                  # Original PlantDoc images after download
├── docs/                     # Project documentation (reports, meeting notes)
├── notebooks/                # Optional exploratory notebooks
├── reports/                  # Generated figures, tables, and evaluation summaries
├── src/
│   ├── data/                 # Data acquisition, preprocessing, and EDA scripts
│   ├── evaluation/           # Evaluation utilities for classical and deep models
│   ├── features/             # Traditional feature extraction scripts (HOG, LBP, SIFT)
│   └── models/
│       ├── deep_learning/    # CNN training, fine-tuning, and experiments
│       └── traditional/      # Classical ML models trained on handcrafted features
└── README.md
```

## Team Responsibilities

| Stage                                      | Lead     | Support     |
|--------------------------------------------|----------|-------------|
| Data acquisition & preprocessing           | 成员1    | 成员2, 成员3 |
| Exploratory data analysis                  | 成员1    | 成员2, 成员3 |
| Traditional feature extraction & modeling  | 成员1    | 成员2       |
| CNN model design, training & ablations     | 成员2    | 成员1       |
| Documentation & reporting                  | 成员1,2  | 成员3       |

A detailed task breakdown is provided in [`docs/project_plan.md`](docs/project_plan.md).

## Getting Started

1. **Set up the environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Download the PlantDoc dataset**
   Run [`src/data/download_plantdoc.py`](src/data/download_plantdoc.py) to obtain the dataset from
the official repository or Kaggle mirror. The script stores files under `data/raw/` by default.

3. **Preprocess the data**
   Execute [`src/data/preprocess.py`](src/data/preprocess.py) to check integrity, split the dataset
   into training/validation/test sets (if needed), resize images to a standard input size, and
   normalise pixel intensities. The outputs are written to `data/processed/`.

4. **Exploratory data analysis (EDA)**
   Use [`src/data/eda.py`](src/data/eda.py) or the Jupyter notebooks under `notebooks/` to inspect
   class distributions, sample images, and potential class imbalance issues. Export plots to the
   `reports/` directory for use in presentations and documentation.

5. **Traditional pipeline**
   * Extract handcrafted features with [`src/features/extract_traditional.py`](src/features/extract_traditional.py).
   * Train and evaluate classical classifiers (e.g., SVM, Logistic Regression, MLP) via
     [`src/models/traditional/train_classifier.py`](src/models/traditional/train_classifier.py).

6. **CNN pipeline**
   * Train baseline and advanced CNN models using scripts in `src/models/deep_learning/`.
   * Record ablation studies and hyper-parameter sweeps using configuration files in `configs/`.

7. **Evaluation and reporting**
   * Summarise metrics with [`src/evaluation/report_metrics.py`](src/evaluation/report_metrics.py).
   * Update documentation in `docs/` and visual summaries in `reports/`.

## Suggested Tooling

- **Python packages**: See [`requirements.txt`](requirements.txt) for a curated list of libraries
  covering OpenCV, scikit-learn, PyTorch, Albumentations, and visualisation utilities.
- **Experiment tracking**: Integrate optional tools such as Weights & Biases or MLflow by extending
  the configuration files under `configs/`.
- **Continuous integration**: Add linting and testing workflows as needed for your environment.

## License

This template does not bundle the PlantDoc dataset. Please respect the dataset's license when
downloading and using the data.

