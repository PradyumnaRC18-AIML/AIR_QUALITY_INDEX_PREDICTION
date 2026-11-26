# Air Quality Index (AQI) Estimation Using Multiple Linear Regression

## 1. Project Overview

This project uses **Multiple Linear Regression**, a supervised machine learning algorithm, to estimate the Air Quality Index (AQI) using air-pollution measurements from different Indian cities.

The model learns relationships between pollutant concentrations, city information, and a date-related feature to estimate the numerical AQI value.

In simple terms:

- We provide the model with air-pollution measurements.
- The model learns patterns from observations where AQI is already known.
- It uses those learned relationships to estimate AQI for other observations.

**Important:** The current implementation performs **same-day AQI estimation**. It uses pollutant measurements from the same observation for which AQI is being estimated. It does not predict AQI for a future day.

## 2. Dataset Information

The project uses the `city_day.csv` dataset.

The dataset contains daily air-quality observations from **26 Indian cities**, covering dates from 2015 to July 2020.

The original dataset contains 29,531 observations. After the notebook's initial AQI-related filtering, 24,850 observations remain.

### Dataset columns

The dataset contains the following information:

| Column | Description |
|---|---|
| City | Name of the city |
| Date | Date of the observation |
| PM2.5 | Concentration of fine particulate matter |
| PM10 | Concentration of coarse particulate matter |
| NO | Nitric oxide concentration |
| NO2 | Nitrogen dioxide concentration |
| NOx | Oxides of nitrogen concentration |
| NH3 | Ammonia concentration |
| CO | Carbon monoxide concentration |
| SO2 | Sulphur dioxide concentration |
| O3 | Ozone concentration |
| Benzene | Benzene concentration |
| Toluene | Toluene concentration |
| Xylene | Xylene concentration |
| AQI | Numerical Air Quality Index |
| AQI_Bucket | AQI category, such as Poor or Severe |

**Target variable:** `AQI`

The model predicts the numerical AQI value. `AQI_Bucket` is removed before training because it is a categorical description of air quality, not the target being predicted.

## 3. Libraries and Technologies

The notebook uses the following Python libraries:

| Library | Purpose |
|---|---|
| NumPy | Numerical operations and array manipulation |
| Pandas | Loading, cleaning, and analysing tabular data |
| Matplotlib | Creating graphs and visualisations |
| Seaborn | Statistical visualisations and correlation heatmaps |
| Scikit-learn | Data preprocessing, Linear Regression, and model evaluation |
| Google Colab Drive | Accessing the dataset stored in Google Drive |

## 4. Project Workflow

The notebook follows a sequence of data analysis, preprocessing, model training, and evaluation steps.

### Step 1: Importing Libraries and Loading the Dataset

The notebook imports the required libraries and defines a `dataset()` function to load the CSV file.

The dataset is loaded using:

`dataframe = dataset('city_day')`

The current function expects the file at:

`/content/drive/MyDrive/ML_MATHS/city_day.csv`

The notebook uses Google Drive to access this location.

### Step 2: Initial Data Exploration

Before modifying the dataset, the notebook examines its structure and contents.

Some of the operations include:

- `dataframe.head()` – displays the first five observations.
- `dataframe.isna().sum()` – counts missing values in each column.
- `groupby('City')` – examines AQI availability city-wise.
- `value_counts()` – checks the number of observations for each city.
- `describe()` – provides statistical information such as mean, standard deviation, minimum, maximum, and quartiles.

The notebook also visualises the number of missing values in each column using a bar chart.

**Why is this important?**

Data exploration helps us understand the dataset before applying machine learning. It reveals missing information, differences between cities, and the general distribution of the features.

### Step 3: Removing Observations Without AQI Information

The notebook checks whether `AQI` and `AQI_Bucket` are missing together.

It then removes observations where both values are missing.

After this filtering operation, the dataset contains:

- **24,850 observations**
- **16 columns**

This ensures that the retained observations have AQI information available for the regression task.

### Step 4: Analysing Missing Values

The notebook calculates the percentage of missing values in each pollutant column.

The following percentages are obtained after the initial AQI filtering:

| Feature | Missing Values |
|---|---:|
| PM2.5 | 2.73% |
| PM10 | 28.52% |
| NO | 1.56% |
| NO2 | 1.57% |
| NOx | 7.47% |
| NH3 | 26.30% |
| CO | 1.79% |
| SO2 | 2.43% |
| O3 | 3.25% |
| Benzene | 14.23% |
| Toluene | 23.44% |
| Xylene | 61.86% |

Some pollutant columns, especially Xylene, have a substantial amount of missing data.

Instead of immediately removing all these observations, the notebook handles missing input values later using median imputation.

### Step 5: Date Processing and Feature Engineering

The original `Date` column is converted into a proper datetime format.

The notebook then calculates the first recorded date with a non-missing AQI value for each city.

Using this date, it creates a new feature:

`days_since_first_AQI`

The formula is conceptually:

`Current Day = Observation Date - First AQI Date of That City`

The result is expressed in days.

For example, if the first AQI observation for a city is on 1 January:

- 1 January → current_day = 0
- 2 January → current_day = 1
- 3 January → current_day = 2

The feature is renamed to `current_day`.

The original `Date` column is then removed.

**Why do we create this feature?**

A machine learning model cannot directly use a date string as a numerical input. Converting the date into a day count provides a numerical representation of time within each city's observation period.

### Step 6: Selecting Input Features and Target Variable

The notebook removes `AQI_Bucket` and separates the remaining data into input features and the target variable.

The input matrix is represented by:

`X`

The target variable is represented by:

`y`

The model uses **14 input features**:

1. City
2. current_day
3. PM2.5
4. PM10
5. NO
6. NO2
7. NOx
8. NH3
9. CO
10. SO2
11. O3
12. Benzene
13. Toluene
14. Xylene

The target is `AQI`.

The resulting shapes are:

| Variable | Shape |
|---|---|
| X | (24850, 14) |
| y | (24850,) |

This means there are 24,850 observations and 14 input features for each observation.

### Step 7: Train-Test Split

The dataset is divided into two parts:

- **70% Training Data:** Used to train the regression model.
- **30% Testing Data:** Used to evaluate the model on observations not used for fitting.

The notebook uses:

`train_test_split(x, y, test_size=0.3, random_state=42)`

The resulting dataset sizes are:

| Dataset | Number of Observations |
|---|---:|
| Training | 17,395 |
| Testing | 7,455 |
| Total | 24,850 |

The `random_state=42` parameter makes the random split reproducible.

**Why do we split the data?**

If we evaluate a model using only the data it has already learned from, we may get an overly optimistic idea of its performance. The testing set provides a separate set of observations for evaluation.

### Step 8: Label Encoding

The `City` feature contains text values such as Ahmedabad, Delhi, Kolkata, and Mumbai.

Linear Regression requires numerical input, so the notebook uses `LabelEncoder` to convert city names into numerical labels.

For example, a city name is represented by an integer rather than its original text.

The encoder is fitted using the training cities and then applied to the testing cities using the same mapping.

**Why do we encode cities?**

It converts categorical text into a numerical representation that the regression model can process.

**Note:** Label encoding assigns numerical identifiers to cities. These numbers do not represent geographical distance, city rankings, or any natural order.

### Step 9: Handling Missing Values Using Median Imputation

Several pollutant features contain missing values.

The notebook uses **median imputation** to replace them.

The median is the middle value of a sorted collection of observations.

For example, consider:

`10, 20, NaN, 30, 100`

The median of the available values is 25, so the missing value is replaced with 25.

The notebook follows this procedure:

1. Calculate the median of each numerical feature using the training data.
2. Replace missing training values with their respective training medians.
3. Use those same training medians to replace missing testing values.

**Why use the median instead of the mean?**

The median is less affected by extremely high or low values. This makes it useful when dealing with pollutant measurements that may contain extreme observations.

**Important:** The testing data must use the medians calculated from the training data. We should not calculate separate medians from the testing set because that would allow information from the test set to influence preprocessing.

### Step 10: Feature Scaling Using StandardScaler

Different input features have different numerical ranges.

For example, pollutant concentrations and the `current_day` feature may have very different scales.

The notebook applies `StandardScaler` to the numerical features after the encoded City column.

StandardScaler transforms a feature using:

`z = (x - mean) / standard deviation`

After standardisation, each transformed feature has approximately:

- Mean = 0
- Standard deviation = 1

The scaler is fitted on the training data and then applied to the testing data using the same fitted parameters.

**Which features are scaled?**

- current_day
- PM2.5
- PM10
- NO
- NO2
- NOx
- NH3
- CO
- SO2
- O3
- Benzene
- Toluene
- Xylene

The encoded City feature is not scaled.

### Step 11: Correlation Analysis

The notebook performs correlation analysis to understand the relationships between pollutant concentrations and AQI.

It uses two correlation methods:

#### A. Pearson Correlation

Pearson correlation measures the strength and direction of a **linear relationship** between two numerical variables.

Its value ranges from -1 to +1.

- +1 indicates a perfect positive linear relationship.
- -1 indicates a perfect negative linear relationship.
- 0 indicates no linear correlation.

#### B. Spearman Correlation

Spearman correlation measures the strength and direction of a **monotonic relationship** using the ranks of observations.

It can capture relationships that are not necessarily linear.

### Correlation Results with AQI

The notebook produces the following correlation values:

| Pollutant | Pearson Correlation | Spearman Correlation |
|---|---:|---:|
| PM10 | 0.8033 | 0.8706 |
| CO | 0.6833 | 0.5494 |
| PM2.5 | 0.6592 | 0.8462 |
| NO2 | 0.5371 | 0.4623 |
| SO2 | 0.4906 | 0.3793 |
| NOx | 0.4865 | 0.4847 |
| NO | 0.4522 | 0.4701 |
| Toluene | 0.2800 | 0.3672 |
| NH3 | 0.2520 | 0.3665 |
| O3 | 0.1990 | 0.2809 |
| Xylene | 0.1655 | 0.1763 |
| Benzene | 0.0444 | 0.2554 |

The notebook also creates a correlation heatmap to visualise relationships among the numerical variables.

**Observation:** PM10 and PM2.5 show relatively strong positive correlations with AQI in this dataset.

**Important:** Correlation indicates an association, not proof that one variable causes changes in another.

The correlation calculations are performed on the full filtered dataframe before the train-test split is used for modelling. They are exploratory analyses, not independent test-set performance measurements.

### Step 12: Training the Linear Regression Model

The notebook uses:

`LinearRegression()`

Multiple Linear Regression estimates a numerical target using multiple input features.

Its general mathematical form is:

`AQI = b0 + b1X1 + b2X2 + ... + bnXn`

Where:

- AQI is the predicted value.
- X1, X2, ..., Xn are input features.
- b0 is the intercept.
- b1, b2, ..., bn are learned coefficients.

The model is trained using:

`model.fit(x_train, y_train)`

During training, Linear Regression estimates the coefficients and intercept that minimise the sum of squared prediction errors on the training data.

### Step 13: Making Predictions

After training, the model is used to predict AQI values for the testing data.

The notebook uses:

`y_pred = model.predict(x_test)`

Here:

- `y_test` contains the actual AQI values.
- `y_pred` contains the AQI values estimated by the model.

These two arrays are compared during evaluation.

## 5. Model Evaluation

The model is evaluated using four regression metrics.

The saved notebook produces the following results:

| Metric | Result |
|---|---:|
| MAE | 31.1897 |
| MSE | 3606.0089 |
| RMSE | 60.0501 |
| R² Score | 0.8118 |

### Understanding the Evaluation Metrics

**1. Mean Absolute Error (MAE)**

MAE calculates the average absolute difference between actual and predicted values.

A lower MAE indicates that predictions are closer to the actual values on average.

Our model has an MAE of approximately 31.19 AQI points.

**2. Mean Squared Error (MSE)**

MSE calculates the average of squared prediction errors.

Because errors are squared, larger errors have a greater influence on this metric.

Our model has an MSE of approximately 3606.01.

**3. Root Mean Squared Error (RMSE)**

RMSE is the square root of MSE.

It expresses the error on the same numerical scale as the target variable.

Our model has an RMSE of approximately 60.05 AQI points.

**4. R² Score (Coefficient of Determination)**

R² measures how much of the variation in the target variable is explained by the regression model, relative to a mean-prediction baseline.

Our model achieves:

`R² = 0.8118`

This means the model explains approximately 81.18% of the variation in AQI values in this particular test split.

A higher R² is generally desirable, but it does not mean that every prediction is accurate.

## 6. Actual vs Predicted AQI

The notebook creates a scatter plot comparing actual AQI values with predicted AQI values.

- X-axis: Actual AQI
- Y-axis: Predicted AQI

It also draws a red dashed reference line representing perfect predictions.

If a point lies close to this line, the predicted AQI is close to the actual AQI.

If a point is far from the line, the model has made a larger prediction error.

This visualisation helps us understand how closely the model's predictions follow the actual values.

## 7. Residual Analysis

Residual analysis helps us examine the errors made by the regression model.

A residual is calculated as:

`Residual = Actual AQI - Predicted AQI`

There are three possible cases:

| Residual | Meaning |
|---|---|
| Positive | The model underestimated AQI |
| Negative | The model overestimated AQI |
| Zero | The prediction exactly matches the actual AQI |

The notebook creates a residual histogram using Seaborn and adds a KDE curve.

### What is a KDE curve?

KDE stands for **Kernel Density Estimation**.

It creates a smooth curve that helps us visualise the distribution of residuals instead of looking only at histogram bars.

### Why examine the residual distribution?

Residual analysis helps us understand whether prediction errors are concentrated around zero, whether they are symmetric, and whether unusually large errors may be present.

In classical linear regression, the normal-error assumption is relevant to statistical inference, such as hypothesis testing and confidence intervals.

**Important clarification about this notebook:** It plots the residual distribution but does not calculate numerical skewness or kurtosis. Therefore, no numerical skewness or kurtosis result is reported here.

A histogram that appears concentrated around zero does not automatically prove that the residuals follow a normal distribution.

## 8. Understanding the Model Coefficients

After training, the notebook extracts the learned coefficients and intercept using:

- `model.coef_`
- `model.intercept_`

The intercept represents the model's baseline value when all input features are zero.

Each coefficient represents the change in the model's estimated AQI associated with a one-unit increase in that feature, while holding the other input features constant.

However, the interpretation depends on preprocessing:

- The pollutant and `current_day` coefficients correspond to standardised features.
- The City coefficient corresponds to the label-encoded City value, which is not scaled.

Therefore, the coefficients should not be interpreted as direct pollutant effects or causal relationships.

## 9. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Google Colab

## 10. How to Run the Project

### Required Libraries

Install the required libraries using:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### Running the Notebook in Google Colab

1. Open the notebook in Google Colab.
2. Upload or place `city_day.csv` in your Google Drive.
3. Make sure the file is located at:

   `MyDrive/ML_MATHS/city_day.csv`
   `C:\Users\Admin\Documents\SCRIPT_CODE\AirQuality\city_day.csv`

4. Run the notebook cells sequentially.
5. Allow Google Colab to access Google Drive when prompted.

### Running the Notebook Locally

1. Install Python and the required libraries.
2. Download `city_day.csv`.
3. Open the notebook using Jupyter Notebook, JupyterLab, or VS Code.
4. Update the dataset path inside the `dataset()` function to point to your local CSV file.
5. Execute the notebook cells sequentially.

## 11. Limitations of the Current Implementation

Although the model achieves a useful baseline result, some limitations should be considered:

1. **Random Train-Test Split:** The notebook uses a random split rather than a chronological split. It therefore does not simulate training on past data and evaluating on later dates.
2. **Same-Day Estimation:** The model uses pollutant measurements from the same observation as the AQI target. It is not a future forecasting model.
3. **City Label Encoding:** Label encoding assigns arbitrary numerical identifiers to cities. Linear Regression treats these values numerically, which may not represent city differences appropriately.
4. **Missing Data:** Median imputation is used to fill missing pollutant measurements. Imputed values are estimates, not actual measurements.
5. **Residual Distribution:** The residual histogram provides a visual diagnostic, but the notebook does not calculate numerical skewness, kurtosis, or formal normality tests.
6. **Model Comparison:** The notebook trains Linear Regression but does not compare it against other regression algorithms or a baseline model.
7. **Correlation Analysis:** The correlation analysis is descriptive and does not establish causation. It is also calculated using the full filtered dataset, including observations later assigned to the test set.

## 12. Future Improvements

Possible extensions of this project include:

- Using chronological train-test splitting for a more realistic evaluation of future performance.
- Comparing Linear Regression with other regression algorithms.
- Comparing model performance against a simple baseline.
- Investigating large prediction errors and residual patterns.
- Exploring alternative methods of representing city information, such as One-Hot Encoding.
- Calculating residual skewness and kurtosis if numerical distribution diagnostics are required.
- Developing a separate next-day AQI forecasting model using historical pollutant and AQI measurements.

## 13. Conclusion

This project demonstrates a complete basic machine-learning workflow, starting from data exploration and preprocessing and continuing through model training, prediction, and evaluation.

Using Multiple Linear Regression, the model achieves an R² score of approximately **0.8118** on the randomly selected test set.

The results provide a useful starting point for same-day AQI estimation. At the same time, the current implementation has limitations related to random data splitting, city encoding, missing values, and residual behaviour.

Further experimentation and validation are necessary before extending this model into a reliable future AQI forecasting system.

---

**Project Category:** Machine Learning | Supervised Learning | Regression

**Model:** Multiple Linear Regression

**Dataset:** city_day.csv