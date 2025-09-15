Marketing Mix Model with Mediation Analysis


This repository contains a Marketing Mix Model (MMM) built to analyze and explain weekly revenue drivers for a business. The primary goal is to provide actionable insights for a marketing team by treating the analysis as a product and measurement problem.

A key feature of this model is its explicit causal framing, which assumes that Google spend acts as a 

mediator between social media channels (Facebook, TikTok, etc.) and final revenue.


📈 Key Features

Causal Mediation: Implements a two-stage regression to model the indirect effect of social media spend on revenue via Google search.

Regularized Regression: Uses Ridge Regression (RidgeCV) to manage multicollinearity between marketing channels and prevent overfitting.

Time-Series Validation: Employs a robust TimeSeriesSplit cross-validation strategy to ensure the model's predictions are valid for time-dependent data.

Actionable Insights: Includes a sensitivity analysis to quantify the impact of key levers like price and promotions on revenue.


💾 Dataset
The model is built using a 2-year weekly dataset (

Assessment 2 - MMM Weekly.csv) containing the following key metrics:

Paid Media: facebook_spend, tiktok_spend, instagram_spend, snapchat_spend, google_spend

Direct Response: emails_send, sms_send

Business Levers: average_price, promotions

Organic Metrics: social_followers

Target Variable: revenue

⚙️ Setup and Installation
To run this analysis, you will need Python 3.x and the libraries listed below.

Clone the repository:

Bash

git clone <repository-url>
cd <repository-directory>
Create a requirements.txt file with the following content:

Plaintext

pandas
numpy
matplotlib
seaborn
scikit-learn
Install the required packages:

Bash

pip install -r requirements.txt
🚀 Usage
Execute the Python script to run the complete analysis, from data preparation to generating final insights and plots.

Bash

python mmm_model.py
The script will print model coefficients, cross-validation scores, and sensitivity analysis results to the console, and it will generate and display several plots.


📊 Methodology
The modeling approach is designed to be both statistically robust and interpretable.

Data Preparation: Input features are standardized using StandardScaler to ensure uniform scaling. Zero-spend periods are handled by replacing zeros with a small numerical value. A time index is added to account for linear trend.

Causal Framing (Two-Stage Model):

Stage 1: A linear model is trained to predict google_spend as a function of social media channel spends. This isolates the portion of Google's spend influenced by social activity.

Stage 2: A Ridge regression model is trained to predict revenue. The key feature used is the predicted Google spend from Stage 1, along with other direct drivers like emails, SMS, price, and promotions.

Validation and Diagnostics: The final model is validated using TimeSeriesSplit cross-validation. Residual plots and predicted vs. actual plots are used to diagnose model fit.

💡 Key Insights & Recommendations
The analysis produced the following actionable recommendations:

Prioritize Social Media to Drive Search: The mediated effect of social media (driving users to search on Google) is the most powerful revenue driver in the model. The analysis identified the top-performing social channel for this effect.

Recommendation: Allocate additional budget to the social channel with the highest impact on Google spend to maximize indirect revenue.

Exercise Caution with Pricing: The model reveals a negative price elasticity, where a 10% price increase is predicted to decrease overall revenue.

Recommendation: Avoid aggressive price increases, as they carry a significant risk of harming total revenue.

Leverage Promotions: Promotional activities show a clear and positive lift on revenue.

Recommendation: Continue using promotions as an effective lever for short-term revenue growth.