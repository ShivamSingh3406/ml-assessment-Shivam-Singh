## B1. Problem Formulation

### (a) Machine Learning Problem Definition

The given business problem can be formulated as a **supervised machine learning regression problem**.

- **Target Variable:**  
  The target variable is `items_sold`, which represents the total number of units sold at a specific store in a given month.

- **Input Features:**  
  The model will utilize a combination of store-level, promotional, temporal, and external features, including:
  - Store characteristics: `store_size`, `location_type`
  - Promotion-related features: `promotion_type`
  - Temporal variables: `month`, `day_of_week`, `is_weekend`, `is_festival`
  - Market/environment factors: `competition_density`, and other available indicators such as footfall

- **Problem Type Justification:**  
  Since the goal is to predict a continuous numerical outcome (`items_sold`), this is a **regression problem**. The model aims to learn the relationship between promotional strategies and sales volume to estimate future outcomes.

This formulation enables the organization to quantitatively evaluate and compare the effectiveness of different promotional strategies across stores and time periods.

---

### (b) Justification for Using Items Sold as Target Variable

Using `items_sold` as the target variable is more appropriate than total sales revenue for the following reasons:

- **Elimination of Price Effects:**  
  Revenue is influenced by pricing strategies, discounts, and product mix, which may distort the true impact of promotions.

- **Direct Measure of Demand:**  
  `items_sold` reflects actual customer demand and purchasing behavior, independent of price variations.

- **Consistency Across Promotions:**  
  Different promotions (e.g., discounts vs. free gifts) affect revenue differently, but `items_sold` provides a standardized metric for comparison.

- **Reduced Noise and Bias:**  
  Revenue can fluctuate due to external factors such as inflation or premium product sales, whereas sales volume remains a cleaner signal.

**Broader Principle:**  
This highlights the importance of selecting a target variable that directly aligns with the business objective and is minimally influenced by confounding factors. In real-world machine learning, choosing the right target variable is critical for building reliable and interpretable models.

---

### (c) Alternative Modeling Strategy

Using a single global model across all stores may not be optimal due to heterogeneity in store behavior. A more effective approach is:

- **Segmented or Hierarchical Modeling Approach:**
  - Develop separate models for different store segments (e.g., urban, semi-urban, rural), or  
  - Use a hierarchical/multilevel model that captures both global trends and store-specific variations

- **Rationale:**
  - Customer preferences and purchasing behavior vary significantly across locations  
  - Promotion effectiveness is context-dependent (e.g., urban stores may respond differently than rural stores)  
  - A global model may average out these differences, leading to suboptimal predictions  

- **Benefits:**
  - Improved prediction accuracy  
  - Better interpretability of localized effects  
  - More actionable insights for targeted marketing strategies  

This approach ensures that the model captures both shared patterns and location-specific dynamics, leading to more effective decision-making.


## B2. Data and EDA Strategy

### (a) Data Integration and Dataset Design

The raw data is available across four tables: transactions, store attributes, promotion details, and a calendar table. These need to be combined into a single modeling dataset.

- **Join Strategy:**
  - The **transactions table** serves as the base table
  - Join with **store attributes** using `store_id`
  - Join with **promotion details** using `promotion_type` or promotion identifier
  - Join with the **calendar table** using `transaction_date` to incorporate features such as `is_weekend` and `is_festival`

- **Grain of Final Dataset:**
  - The final dataset should be at a **store-month level**
  - Each row represents:  
    → *one store in one specific month with a given promotion*

- **Required Aggregations:**
  - Aggregate transaction-level data to monthly level:
    - `items_sold` → sum (target variable)
    - `footfall` → sum or average
    - `basket_size` → average
  - Ensure consistency in time granularity across all features

- **Data Cleaning Considerations:**
  - Handle missing values appropriately (imputation or removal)
  - Ensure consistent categorical encoding (e.g., promotion types)
  - Validate joins to avoid duplication or data leakage

This structured dataset ensures that all relevant information is aligned at the correct level for modeling.

---

### (b) Exploratory Data Analysis (EDA)

Before building the model, the following analyses would be performed:

1. **Distribution of Target Variable (`items_sold`):**
   - Plot histogram or density plot  
   - Check for skewness, outliers, or extreme values  
   - Helps decide whether transformation (e.g., log scaling) is required  

2. **Promotion Effectiveness Analysis:**
   - Compare average `items_sold` across different `promotion_type`  
   - Identify which promotions perform better overall  
   - Helps in feature importance understanding and baseline insights  

3. **Time-Based Trends:**
   - Analyze monthly trends in sales  
   - Examine seasonal patterns (e.g., festival spikes)  
   - Helps validate temporal features like `month` and `is_festival`  

4. **Store-Level Variation:**
   - Compare sales across different `store_size` and `location_type`  
   - Identify whether certain store segments consistently outperform others  
   - Supports segmentation or hierarchical modeling decisions  

5. **Correlation Analysis:**
   - Use correlation heatmaps for numerical features  
   - Identify strong relationships and multicollinearity  
   - Helps in feature selection and engineering  

**Impact on Modeling:**
- Insights from EDA guide feature engineering (e.g., adding interaction terms)  
- Help identify important variables and remove redundant ones  
- Ensure better model performance and interpretability  

---

### (c) Handling Promotion Imbalance

The dataset shows that approximately 80% of transactions occur without any promotion, indicating a significant class imbalance.

- **Impact on Model:**
  - The model may become biased toward predicting outcomes for non-promotion cases  
  - Reduced sensitivity to promotional effects  
  - Poor generalization for minority promotion categories  

- **Mitigation Strategies:**
  - **Resampling Techniques:**
    - Oversample underrepresented promotion types  
    - Undersample majority class if necessary  

  - **Feature Engineering:**
    - Create a binary feature indicating presence/absence of promotion  
    - Group similar promotions into broader categories  

  - **Model-Based Approaches:**
    - Use algorithms robust to imbalance (e.g., tree-based models)  
    - Apply weighting techniques if needed  

  - **Evaluation Strategy:**
    - Evaluate performance separately across promotion categories  
    - Ensure the model performs well for both majority and minority groups  

Properly addressing imbalance ensures that the model accurately captures the impact of promotions and provides reliable business insights.


## B3. Model Evaluation and Deployment

### (a) Train-Test Split Strategy and Evaluation Metrics

Given that the dataset consists of **time-ordered monthly data across three years**, a **temporal split** must be used instead of a random split.

- **Train-Test Split Approach:**
  - Sort the data by `transaction_date`
  - Use the **first 80% of time periods** as the training set
  - Use the **most recent 20%** as the test set

- **Why Random Split is Inappropriate:**
  - It breaks the natural time dependency in the data
  - Leads to **data leakage**, where future information influences past predictions
  - Produces overly optimistic and unrealistic performance estimates

- **Evaluation Metrics:**

  1. **RMSE (Root Mean Squared Error):**
     - Penalizes larger errors more heavily
     - Useful when large prediction errors are particularly undesirable

  2. **MAE (Mean Absolute Error):**
     - Measures average prediction error in absolute terms
     - More interpretable in business context (units = items sold)

  3. **R² Score (Coefficient of Determination):**
     - Indicates how well the model explains variance in the target variable
     - Higher values indicate better explanatory power

- **Interpretation in Business Context:**
  - Lower RMSE and MAE → more accurate sales predictions  
  - Higher R² → better understanding of demand drivers  
  - These metrics ensure the model is both accurate and reliable for decision-making  

---

### (b) Interpreting Model Recommendations Using Feature Importance

The model recommends different promotions for the same store in different months (e.g., Loyalty Points in December vs Flat Discount in March). This variation is expected due to changing contextual factors.

- **How to Investigate Using Feature Importance:**
  - Analyze feature importance scores from the Random Forest model
  - Identify key drivers such as:
    - `month` (seasonality)
    - `is_festival` (holiday impact)
    - `store_size` and `location_type`
    - `competition_density`

- **Explanation Strategy:**
  - In December:
    - High festival activity may favor **loyalty-based promotions**
    - Customers are more engaged and likely to respond to reward systems  

  - In March:
    - Lower seasonal demand may require **discount-based promotions**
    - Price sensitivity is higher, making discounts more effective  

- **Communication to Marketing Team:**
  - Present findings in simple terms:
    → “Promotion effectiveness varies by time and context, not just by store.”
  - Use visual aids (feature importance charts, seasonal trends)
  - Emphasize that the model adapts recommendations based on **data-driven patterns**

This builds trust in the model and supports informed decision-making.

---

### (c) Deployment Strategy and Model Monitoring

To operationalize the model for monthly decision-making, a robust deployment pipeline is required.

- **Model Saving:**
  - Save the trained pipeline using tools like `joblib` or `pickle`
  - Ensure preprocessing steps and model are bundled together

- **Monthly Prediction Workflow:**
  1. Collect new monthly data for all stores
  2. Apply the same preprocessing pipeline (encoding, scaling, feature engineering)
  3. Generate predictions for each promotion option
  4. Select the promotion with the highest predicted `items_sold`

- **Automation:**
  - Schedule the pipeline to run at the beginning of each month
  - Integrate with internal dashboards or reporting tools

- **Monitoring and Maintenance:**
  - Track model performance over time using RMSE/MAE
  - Monitor **data drift** (changes in input feature distributions)
  - Monitor **concept drift** (changes in relationships between features and target)

- **Retraining Strategy:**
  - Retrain the model periodically (e.g., quarterly or bi-annually)
  - Trigger retraining if performance drops beyond a defined threshold

- **Business Safeguards:**
  - Allow manual override of recommendations if needed
  - Validate recommendations against business constraints

This end-to-end deployment ensures that the model remains accurate, relevant, and aligned with real-world business needs.
