
# AI-Based State-Wise Performance Trend Analysis and Predictive Intelligence System

## Project Overview

The **State-Wise Performance Trend Analysis and Predictive Intelligence System** is an Artificial Intelligence and Machine Learning-based project designed to analyze historical state-wise data across India, identify performance patterns, evaluate regional variations, and develop predictive intelligence models.

The system utilizes historical observations from 2019 to 2021 to perform statistical analysis, comparative evaluation, trend identification, and predictive modelling.

The project integrates traditional Machine Learning, Deep Learning, Artificial Immune System (AIS), and Particle Swarm Optimization (PSO) techniques to investigate model performance and hyperparameter optimization.

---

## Technologies Used

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)
![Artificial Intelligence](https://img.shields.io/badge/Artificial_Intelligence-00599C?style=for-the-badge)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-009688?style=for-the-badge)
![AIS](https://img.shields.io/badge/AIS-Optimization-purple?style=for-the-badge)
![PSO](https://img.shields.io/badge/PSO-Optimization-orange?style=for-the-badge)

---

## Project Objectives

- Analyze historical state-wise performance indicators.
- Identify increasing, decreasing, and stable trends.
- Evaluate regional variations across Indian States and Union Territories.
- Develop Machine Learning-based regression models.
- Implement Deep Learning-based predictive modelling.
- Optimize Random Forest hyperparameters using AIS.
- Optimize Random Forest hyperparameters using PSO.
- Compare baseline and optimization-based approaches.
- Generate automated statistical reports and visualizations.
- Save trained models for future reuse.
- Support data-driven research and exploratory decision-making.

---

## Dataset Information

**Dataset Name:** RS_Session_258_AU_1749_A_to_F.csv

**Dataset Type:** Historical State-Wise Government Data

**Historical Period:** 2019–2021

| Attribute | Description |
|-----------|-------------|
| Sl. No. | Serial number |
| State/UT | Indian State or Union Territory |
| 2019 | Recorded indicator value for 2019 |
| 2020 | Recorded indicator value for 2020 |
| 2021 | Recorded indicator value for 2021 |

### Dataset Characteristics

- Total State/UT records: 36
- States: 28
- Union Territories: 8
- Historical years: 3
- Original data rows: 39
- Valid state-year observations after preprocessing: 107
- Dataset format: CSV
- Problem type: Regression and Trend Analysis

The dataset also contains aggregate records for States, Union Territories, and All India.

These aggregate records are excluded from individual state-level model training.

The dataset does not explicitly identify the underlying indicator. Therefore, the target variable is represented as `Recorded_Value` throughout the implementation.

---

## Key Features

### 1. Automated Data Preprocessing

- Missing value detection
- Numerical data conversion
- Aggregate row removal
- State-wise categorical encoding
- Numerical feature standardization
- Wide-to-long dataset transformation
- Logarithmic target transformation
- Data validation

### 2. State-Wise Trend Analysis

- Historical performance analysis
- State-wise comparisons
- Year-wise comparisons
- Absolute change calculation
- Percentage change calculation
- Regional performance identification
- Correlation analysis

### 3. Machine Learning

The system implements multiple regression algorithms to investigate relationships between geographical regions, historical years, and recorded indicator values.

### 4. Deep Learning

A fully connected Artificial Neural Network is implemented using TensorFlow and Keras.

The trained neural network is exported in HDF5 format for future reuse.

### 5. Artificial Immune System Optimization

The AIS implementation utilizes the Clonal Selection Algorithm to optimize Random Forest hyperparameters.

### 6. Particle Swarm Optimization

The PSO implementation utilizes population-based swarm intelligence to search for suitable Random Forest hyperparameters.

### 7. Automated Visualization

The system generates performance graphs, correlation heatmaps, model comparison graphs, prediction graphs, and optimization convergence graphs.

---

## System Architecture

```mermaid
flowchart TD
    A[Historical State-Wise Dataset] --> B[Data Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Baseline Machine Learning]
    C --> E[Deep Learning]
    C --> F[AIS Optimization]
    C --> G[PSO Optimization]
    F --> H[AIS Optimized Random Forest]
    G --> I[PSO Optimized Random Forest]
    D --> J[Model Evaluation]
    E --> J
    H --> J
    I --> J
    J --> K[Performance Analysis]
    K --> L[Prediction Generation]
    K --> M[Graphs and Visualizations]
    K --> N[Model Export]
    N --> O[H5 and PKL Files]
    N --> P[YAML and JSON Files]
    L --> Q[CSV Reports]
```

---

## Project Workflow

1. Load the historical CSV dataset.
2. Validate dataset columns.
3. Remove aggregate records.
4. Handle missing observations.
5. Convert yearly columns into state-year observations.
6. Encode categorical variables.
7. Standardize numerical features.
8. Apply target transformation.
9. Train baseline Machine Learning models.
10. Train the Deep Learning model.
11. Execute AIS hyperparameter optimization.
12. Execute PSO hyperparameter optimization.
13. Evaluate model performance.
14. Generate predictions.
15. Generate statistical visualizations.
16. Export trained models and configuration files.
17. Save evaluation reports.

---

## Machine Learning Algorithms

| Algorithm | Application |
|-----------|-------------|
| Linear Regression | Linear relationship modelling |
| Ridge Regression | Regularized regression |
| Random Forest Regressor | Ensemble-based prediction |
| Extra Trees Regressor | Randomized ensemble learning |
| Gradient Boosting Regressor | Sequential error reduction |
| Artificial Neural Network | Nonlinear predictive modelling |
| AIS-Optimized Random Forest | Immune-inspired hyperparameter optimization |
| PSO-Optimized Random Forest | Swarm-based hyperparameter optimization |

---

## Deep Learning Architecture

The Deep Learning implementation uses a fully connected Artificial Neural Network.

| Layer | Configuration |
|-------|---------------|
| Input Layer | Encoded State/UT and normalized year |
| Dense Layer 1 | 64 neurons, ReLU |
| Dropout Layer | 0.15 |
| Dense Layer 2 | 32 neurons, ReLU |
| Dense Layer 3 | 16 neurons, ReLU |
| Output Layer | 1 neuron, Linear |

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Framework | TensorFlow/Keras |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Mean Squared Error |
| Maximum Epochs | 250 |
| Batch Size | 16 |
| Validation Split | 15% |
| Early Stopping Patience | 25 |
| Random Seed | 42 |

The neural network predicts the log-transformed target variable. Predictions are converted back into the original numerical scale using the inverse transformation.

---

## Artificial Immune System (AIS)

Artificial Immune System is a bio-inspired computational intelligence technique inspired by the adaptive behavior of biological immune systems.

This project implements the **Clonal Selection Algorithm (CLONALG)** to optimize Random Forest hyperparameters.

### AIS Workflow

1. Generate an initial antibody population.
2. Represent model hyperparameters as antibodies.
3. Evaluate antibody fitness.
4. Select high-performing antibodies.
5. Clone selected antibodies.
6. Apply mutation.
7. Preserve high-performing solutions.
8. Repeat the optimization process.
9. Select the best hyperparameter configuration.
10. Train the optimized Random Forest model.

### AIS Configuration

| Parameter | Value |
|-----------|-------|
| Population Size | 12 |
| Generations | 12 |
| Selected Antibodies | 5 |
| Clone Factor | 4 |
| Fitness Function | Inverse RMSE-based fitness |
| Optimized Model | Random Forest |
| Validation | GroupKFold |
| Number of Folds | 3 |

### AIS Fitness Function

$$
Fitness = \frac{1}{1+RMSE_{log}}
$$

A higher fitness value represents a lower validation error on the log-transformed target.

### Optimized Hyperparameters

- Number of estimators
- Maximum tree depth
- Minimum samples required to split a node
- Minimum samples required at a leaf node
- Maximum feature proportion

---

## Particle Swarm Optimization (PSO)

Particle Swarm Optimization is a population-based optimization algorithm inspired by the collective movement of bird flocks and fish schools.

Each particle represents a potential Random Forest hyperparameter configuration.

### PSO Workflow

1. Initialize particle positions.
2. Initialize particle velocities.
3. Evaluate particle fitness.
4. Identify personal-best solutions.
5. Identify the global-best solution.
6. Update particle velocities.
7. Update particle positions.
8. Apply parameter boundary constraints.
9. Repeat until the maximum iteration count.
10. Train the PSO-optimized Random Forest model.

### PSO Velocity Equation

$$
v_i^{t+1} =
wv_i^t +
c_1r_1(p_i-x_i^t) +
c_2r_2(g-x_i^t)
$$

### PSO Position Equation

$$
x_i^{t+1}=x_i^t+v_i^{t+1}
$$

### PSO Configuration

| Parameter | Value |
|-----------|-------|
| Number of Particles | 12 |
| Maximum Iterations | 15 |
| Inertia Weight | 0.7 |
| Cognitive Coefficient | 1.5 |
| Social Coefficient | 1.5 |
| Fitness Function | Log-scale RMSE |
| Optimized Model | Random Forest |
| Validation | GroupKFold |
| Number of Folds | 3 |

### PSO Hyperparameter Search Space

| Hyperparameter | Search Range |
|----------------|--------------|
| Number of Estimators | 50–250 |
| Maximum Depth | 2–10 |
| Minimum Samples Split | 2–6 |
| Minimum Samples Leaf | 1–4 |
| Maximum Features | 0.5–1.0 |

The objective of PSO is to minimize validation error while identifying suitable model hyperparameters.

---

## Model Evaluation Metrics

Since the project addresses a regression problem, model performance is evaluated using regression metrics rather than classification accuracy.

### Mean Absolute Error (MAE)

MAE measures the average absolute difference between actual and predicted values.

$$
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
$$

A lower MAE indicates a smaller average prediction error.

### Root Mean Squared Error (RMSE)

RMSE measures prediction error while assigning greater importance to large errors.

$$
RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
$$

A lower RMSE indicates better predictive performance under the same evaluation conditions.

### Coefficient of Determination (R²)

R² measures how well the model explains variation in the target variable.

$$
R^2=1-\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}{\sum_{i=1}^{n}(y_i-\bar{y})^2}
$$

An R² score closer to 1 generally indicates a better fit. Negative R² values indicate performance worse than the mean-value reference predictor.

---

## Performance Visualization

The following graph presents the R² performance of the baseline Machine Learning models across held-out years.

![Model Performance Graph](results/graphs/accuracy_graph.png)

The visualization helps identify differences in model performance and supports comparative evaluation.

The filename `accuracy_graph.png` is retained for project consistency. However, the graph represents regression performance using R² rather than classification accuracy.

Actual performance values are generated dynamically during execution.

---

## Generated Visualizations

| Visualization | Description |
|---------------|-------------|
| accuracy_graph.png | R² performance comparison |
| heatmap.png | Year-wise correlation analysis |
| comparison_graph.png | MAE and RMSE comparison |
| results_graph.png | Overall regression metrics |
| prediction_graph1_actual_vs_predicted.png | Actual versus predicted values |
| prediction_graph2_error_distribution.png | Prediction error distribution |
| prediction_graph3_state_wise.png | State-wise prediction comparison |
| prediction_graph4_year_wise.png | Year-wise prediction comparison |
| deep_learning_loss_graph.png | Neural network training history |
| ais_convergence_graph.png | AIS optimization convergence |
| pso_convergence_graph.png | PSO optimization convergence |

---

## Comparative Analysis

The project provides three experimental approaches.

| Approach | Methodology |
|----------|-------------|
| Baseline | Traditional Machine Learning and Deep Learning |
| AIS | Clonal Selection-based Random Forest optimization |
| PSO | Particle Swarm-based Random Forest optimization |

The optimization techniques are designed to investigate whether bio-inspired hyperparameter selection can improve predictive performance.

Neither AIS nor PSO is guaranteed to outperform the baseline models.

The current baseline implementation uses year-wise holdout validation, whereas the AIS and PSO implementations use State/UT-based GroupKFold validation.

Therefore, direct numerical comparison across all three approaches requires a common validation protocol.

---

## Project Directory Structure

```text
State-Wise Performance Trend Analysis and Predictive Intelligence System/
│
├── README.md
├── RS_Session_258_AU_1749_A_to_F.csv
│
├── train_models.py
├── visualize_results.py
├── ais_optimization.py
├── pso_optimization.py
│
├── models/
│   ├── state_performance_model.h5
│   ├── state_performance_models.pkl
│   └── deep_learning_preprocessing.pkl
│
├── configs/
│   ├── project_config.yaml
│   ├── dataset_information.json
│   └── project_metadata.json
│
├── results/
│   ├── cleaned_state_year_dataset.csv
│   ├── ml_evaluation_results.csv
│   ├── ml_model_summary.csv
│   ├── model_predictions.csv
│   ├── deep_learning_training_history.csv
│   ├── state_wise_trend_analysis.csv
│   ├── results.csv
│   ├── predictions.csv
│   ├── performance_report.json
│   │
│   └── graphs/
│       ├── accuracy_graph.png
│       ├── heatmap.png
│       ├── comparison_graph.png
│       ├── results_graph.png
│       ├── prediction_graph1_actual_vs_predicted.png
│       ├── prediction_graph2_error_distribution.png
│       ├── prediction_graph3_state_wise.png
│       ├── prediction_graph4_year_wise.png
│       └── deep_learning_loss_graph.png
│
├── ais_results/
│   ├── ais_cleaned_dataset.csv
│   ├── ais_results.csv
│   ├── ais_predictions.csv
│   ├── ais_convergence_results.csv
│   ├── ais_antibody_history.csv
│   ├── ais_dl_training_history.csv
│   ├── ais_performance_report.json
│   │
│   ├── ais_models/
│   │   ├── ais_state_performance_model.h5
│   │   ├── ais_state_performance_models.pkl
│   │   └── ais_dl_preprocessing.pkl
│   │
│   ├── ais_configs/
│   │   ├── ais_project_config.yaml
│   │   └── ais_project_metadata.json
│   │
│   └── ais_graphs/
│       ├── ais_accuracy_graph.png
│       ├── ais_heatmap.png
│       ├── ais_comparison_graph.png
│       ├── ais_results_graph.png
│       ├── ais_prediction_graph1.png
│       ├── ais_prediction_graph2.png
│       ├── ais_prediction_graph3.png
│       ├── ais_prediction_graph4.png
│       ├── ais_convergence_graph.png
│       └── ais_dl_loss_graph.png
│
└── pso_results/
    ├── pso_cleaned_dataset.csv
    ├── pso_results.csv
    ├── pso_predictions.csv
    ├── pso_convergence_results.csv
    ├── pso_particle_history.csv
    ├── pso_dl_training_history.csv
    ├── pso_performance_report.json
    │
    ├── pso_models/
    │   ├── pso_state_performance_model.h5
    │   ├── pso_state_performance_models.pkl
    │   └── pso_dl_preprocessing.pkl
    │
    ├── pso_configs/
    │   ├── pso_project_config.yaml
    │   └── pso_project_metadata.json
    │
    └── pso_graphs/
        ├── pso_accuracy_graph.png
        ├── pso_heatmap.png
        ├── pso_comparison_graph.png
        ├── pso_results_graph.png
        ├── pso_prediction_graph1.png
        ├── pso_prediction_graph2.png
        ├── pso_prediction_graph3.png
        ├── pso_prediction_graph4.png
        ├── pso_convergence_graph.png
        └── pso_dl_loss_graph.png
```

---

## Installation

### Prerequisites

- Python 3.10 or 3.11 recommended
- Jupyter Notebook or Visual Studio Code
- Python Package Manager (pip)
- Compatible TensorFlow installation

### Install Required Libraries

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
pip install tensorflow h5py joblib pyyaml
```

Alternatively, install all dependencies using:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn tensorflow h5py joblib pyyaml
```

---

## How to Run the Project

### Step 1: Navigate to the Project Directory

```bash
cd /d "C:\Users\sagni\Downloads\State-Wise Performance Trend Analysis and Predictive Intelligence System"
```

If running the project on another computer, update the `BASE_DIR` variable in each Python script.

### Step 2: Train Baseline Models

```bash
python train_models.py
```

This script performs preprocessing, model training, evaluation, and model serialization.

### Step 3: Generate Baseline Visualizations

```bash
python visualize_results.py
```

This script generates evaluation graphs, prediction graphs, heatmaps, and consolidated CSV reports.

### Step 4: Execute AIS Optimization

```bash
python ais_optimization.py
```

This script generates AIS-optimized models, configurations, predictions, and visualizations with the `ais_` prefix.

### Step 5: Execute PSO Optimization

```bash
python pso_optimization.py
```

This script generates PSO-optimized models, configurations, predictions, and visualizations with the `pso_` prefix.

---

## Model Serialization

The project supports multiple model and configuration formats.

| Format | Purpose |
|--------|---------|
| H5 | Deep Learning model storage |
| PKL | Machine Learning models and preprocessing pipelines |
| YAML | Project configuration |
| JSON | Model metadata and evaluation reports |
| CSV | Predictions and statistical results |
| PNG | Performance visualizations |

The H5 models generated by the AIS and PSO scripts are separately trained neural networks. The optimization algorithms specifically optimize the Random Forest models stored in PKL format.

---

## Loading a Trained Machine Learning Model

```python
import joblib
import pandas as pd
import numpy as np

bundle = joblib.load(
    "models/state_performance_models.pkl"
)

model = bundle["models"]["Random_Forest"]

sample = pd.DataFrame({
    "State/UT": ["Uttar Pradesh"],
    "Year": [2021]
})

prediction_log = model.predict(sample)

prediction = np.maximum(
    0,
    np.expm1(prediction_log)
)

print("Predicted Value:", prediction[0])
```

---

## Loading the AIS-Optimized Model

```python
import joblib
import pandas as pd
import numpy as np

bundle = joblib.load(
    "ais_results/ais_models/ais_state_performance_models.pkl"
)

model = bundle["ais_optimized_model"]

sample = pd.DataFrame({
    "State/UT": ["Uttar Pradesh"],
    "Year": [2021]
})

prediction = np.maximum(
    0,
    np.expm1(model.predict(sample))
)

print("AIS Predicted Value:", prediction[0])
```

---

## Loading the PSO-Optimized Model

```python
import joblib
import pandas as pd
import numpy as np

bundle = joblib.load(
    "pso_results/pso_models/pso_state_performance_models.pkl"
)

model = bundle["pso_optimized_model"]

sample = pd.DataFrame({
    "State/UT": ["Uttar Pradesh"],
    "Year": [2021]
})

prediction = np.maximum(
    0,
    np.expm1(model.predict(sample))
)

print("PSO Predicted Value:", prediction[0])
```

These examples demonstrate inference on a historical year rather than validated future forecasting.

Only load PKL files from trusted sources.

---

## Loading the Deep Learning Model

```python
import joblib
import numpy as np

from tensorflow.keras.models import load_model

model = load_model(
    "models/state_performance_model.h5",
    compile=False
)

preprocessing = joblib.load(
    "models/deep_learning_preprocessing.pkl"
)

state = "Uttar Pradesh"
year = 2021

state_to_index = preprocessing["state_to_index"]

if state not in state_to_index:
    raise ValueError("Unknown State/UT")

features = np.zeros(
    (1, len(state_to_index) + 1),
    dtype=np.float32
)

features[0, state_to_index[state]] = 1

features[0, -1] = (year - 2019) / 2

prediction_log = model.predict(
    features,
    verbose=0
)

prediction = np.maximum(
    0,
    np.expm1(prediction_log)
)

print("Deep Learning Prediction:", prediction[0][0])
```

---

## Applications

The proposed system can support exploratory applications in:

- Government data analytics
- Regional performance monitoring
- Public policy research
- Historical trend analysis
- Statistical reporting
- Geographical data intelligence
- Academic Machine Learning research
- Bio-inspired optimization research
- Comparative algorithm evaluation
- Data-driven decision support

The specific policy application depends on identifying the original indicator represented by the dataset.

---

## Research Contributions

The project provides an integrated experimental framework combining:

- State-wise historical data analysis
- Traditional Machine Learning
- Deep Learning-based regression
- Artificial Immune System optimization
- Particle Swarm Optimization
- Automated model evaluation
- Reusable model serialization
- Automated statistical visualization

The implementation supports the investigation of bio-inspired optimization techniques within a small historical government dataset.

---

## Advantages

- Automated data preprocessing
- Multiple regression algorithms
- Modular project architecture
- Reusable trained models
- Separate optimization experiments
- Automated graph generation
- Structured configuration management
- Reproducible random seed settings
- Comparative performance analysis
- Extensible research framework

---

## Limitations

- The dataset contains only three historical years.
- The underlying recorded indicator is not explicitly identified.
- The dataset contains a limited number of observations.
- External socioeconomic and geographical features are unavailable.
- Long-term forecasting reliability has not been established.
- Tree-based models have limited ability to extrapolate beyond observed years.
- Baseline prediction visualizations contain in-sample predictions.
- Deep Learning metrics are primarily based on fitted observations.
- Baseline and optimization experiments use different validation protocols.
- AIS and PSO hyperparameters are selected using the same grouped validation data used for subsequent evaluation, which may introduce selection bias.
- The current AIS and PSO implementations do not directly optimize neural network hyperparameters.

For rigorous research evaluation, nested cross-validation and a common evaluation protocol should be implemented.

---

## Future Enhancements

- Integrate additional historical years.
- Identify and document the original government indicator.
- Incorporate demographic and socioeconomic variables.
- Develop an interactive Streamlit dashboard.
- Implement geographical heatmaps using GeoPandas.
- Introduce state-wise clustering.
- Implement XGBoost and LightGBM.
- Explore time-series forecasting with sufficient historical data.
- Implement hybrid AIS-PSO optimization.
- Optimize Deep Learning hyperparameters using swarm intelligence.
- Implement nested cross-validation.
- Add explainable AI using SHAP.
- Develop REST API-based prediction services.
- Deploy the application using cloud infrastructure.
- Introduce uncertainty estimation and prediction intervals.

---

## Conclusion

The State-Wise Performance Trend Analysis and Predictive Intelligence System demonstrates the integration of Artificial Intelligence, Machine Learning, Deep Learning, and bio-inspired optimization techniques for historical government data analysis.

The project provides a structured framework for analyzing regional variations, investigating historical trends, evaluating regression algorithms, and exploring hyperparameter optimization.

The integration of Artificial Immune System and Particle Swarm Optimization enables experimental comparison of population-based optimization approaches.

The generated models, configuration files, prediction reports, and visualizations provide a reusable foundation for future research and system development.

With additional historical observations and improved validation methodologies, the system can be extended toward more reliable predictive intelligence applications.

---

## Author

**Sagnik Patra**

Artificial Intelligence | Machine Learning | Deep Learning |
Data Science | Bio-Inspired Optimization

---

## Acknowledgements

- Government of India historical data resources
- Python Software Foundation
- Scikit-learn development community
- TensorFlow and Keras development communities
- NumPy and Pandas development communities
- Open-source Artificial Intelligence research community

---

## Keywords

Artificial Intelligence, Machine Learning, Deep Learning,
State-Wise Analysis, Predictive Intelligence, Data Analytics,
Artificial Immune System, AIS, Particle Swarm Optimization,
PSO, Random Forest, Regression, Hyperparameter Optimization,
Clonal Selection Algorithm, Government Data Analytics,
Performance Analysis, Statistical Modelling, Python,
TensorFlow, Scikit-learn.

---

## Disclaimer

This project is developed for educational, academic, and research purposes.

Predictions are statistical estimates based on limited historical observations and should not be interpreted as official government forecasts or definitive policy recommendations.

---

**AI-Based State-Wise Performance Trend Analysis and Predictive Intelligence System**
