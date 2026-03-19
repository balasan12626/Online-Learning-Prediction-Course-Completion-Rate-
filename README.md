# Online Learning Completion Rate Prediction 🎓📊

## Project Overview
This project aims to analyze user behavior on various online learning platforms (like Coursera, Udemy, edX, etc.) and predict the **Course Completion Rate** based on demographic and behavioral factors. By leveraging Machine Learning, we can identify key drivers that influence student success and satisfaction in digital education.

### 📊 Analysis Dashboards

| Visual 1 | Visual 2 |
| :---: | :---: |
| ![Dashboard 1](image/download.png) | ![Dashboard 2](image/download%20(1).png) |
| ![Dashboard 3](image/download%20(2).png) | ![Dashboard 4](image/download%20(3).png) |

## Key Features
- **Data Exploration**: Comprehensive analysis of student roles, age groups, and preferred learning devices.
- **Predictive Modeling**: Utilizes a **Random Forest Regressor** to estimate completion percentages.
- **Feature Importance**: Visualizes which factors (e.g., hours per week, satisfaction score) most significantly impact completion.
- **Data Preprocessing**: Handling missing values, removing duplicates, and categorical encoding using dummy variables.

## Dataset Information
The dataset (`online_learning_platform_usage_dataset.csv`) contains:
- `user_id`: Unique identifier.
- `age_group`: Standardized age brackets.
- `role`: Student, Working Professional, Freelancer, etc.
- `primary_platform`: Platform used (Coursera, Udemy, edX, etc.).
- `learning_device`: Laptop, Mobile, Tablet, Desktop.
- `hours_per_week`: Time spent learning.
- `learning_purpose`: Career Growth, Academic, Hobby, etc.
- `completion_rate_percent`: The target variable for prediction.
- `satisfaction_score`: User's rating of their learning experience.

## Technologies Used
- **Python** (Core Logic)
- **Pandas** (Data Manipulation)
- **Scikit-Learn** (Machine Learning)
- **Matplotlib & Seaborn** (Data Visualization)
- **Jupyter Notebook** (Interactive Analysis)

## How to Use
1. Clone the repository.
2. Install dependencies: `pip install pandas scikit-learn matplotlib seaborn`.
3. Open `Online_Learning_Prediction.ipynb` to view the analysis and training steps.
4. Run `Predict_Completion.py` to execute the full pipeline in a script environment.

## Results
The Random Forest model provides an automated way to forecast student outcomes, helping educational institutions and content creators optimize their offerings for better engagement.
