# train_models.py

The purpose of python script is:
1. Fetch the data from the source
2. Split the data into train/test
3. Then prepare the scaler data for X_train
4. Then for every model out of 6 models, we need to:
  4.1. Train the model
  4.2. Prepare the pkl file in /model folder (from the trained model so that it can be used later on)

# streamlit_app.py
1. Fetch the test data from the source
2. In get_cached_metrics method, we are preparing matrics around the below parameters:
Accuracy, AUC Score, Precision, Recall, F1 Score, MCC Score for every model
3. Using streamlit, we will first display a button for the user to click. When he will click on the button, then we will display to him the comparison matrics for the model. Then we will also display a chart to show the accuracy matric for the models.


a. Problem statement:
We have to evaluate 6 models (Logistic Regression, Decision Tree, KNN, Naive Bayes, Random Forest, XGBoost) using the same dataset and prepare an evaluation matrics using the matrics: Accuracy, AUC Score, Precision, Recall, F1 Score, MCC Score 

b. Dataset description
- Data Source: [Mobile Price Classification (Kaggle)](https://www.kaggle.com/datasets/iabhishekofficial/mobile-price-classification)
- Target Variable: price_range (with 4 classes)
- Records: 2000
- Features: 20

This is mix of different types of data interval, binomial, nominal etc.


c. Models used:
- Make a Comparison Table with the evaluation metrics calculated for all the 6 models as below:
![alt text](image.png)

- Add your observations on the performance of each model on the chosen dataset:

| ML Model Name | Observation about model performance |
|----------|----------|
| Logistic Regression    | This has the best accuracy which means a strong linear relation between features and target    |
| Decision Tree    | It has a bit less accuracy may be due to overfiting     |
| kNN.     | It had 3rd best accuracy. It was able to find the nearest neighbout quite efficiently |
| Naive Bayes | It is low may be because of coorelated features like pixel and screen size|
| Random Forest (Ensemble) | It shows good AUC score and F1 Score, probably because of aggregated result from 100 feature tree  |
| XGBoost (Ensemble) | It has one of the best AUC score which probably measn one of the best in distributing among category |
