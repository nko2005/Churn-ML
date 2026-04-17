import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#load dataset 
df = pd.read_excel("dataset/Telco_customer_churn.xlsx")



##initial data exploration
print(df.head())
## column names
print(df.columns)

# info (types, missing values)
print(df.info())

## summary stats (for numbers)
print(df.describe())



#data cleaning

df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
print(df["Total Charges"].dtype)
print(df["Total Charges"].isnull().sum())
print(df[df["Total Charges"].isnull()])
df["Total Charges"] = df["Total Charges"].fillna(0)
print(df.info())
# target column (IMPORTANT)
print(df["Churn Label"].value_counts())



df["Churn Label"] = df["Churn Label"].map({"Yes": 1, "No": 0})
y = df["Churn Label"]
# drop columns that are not useful for modeling
X = df.drop(columns=["CustomerID", "Churn Label", "Churn Value", "Churn Score", "CLTV","Churn Reason", "Lat Long", "Count", "Country", "State", "City", "Zip Code","Latitude", "Longitude"])
# convert categorical variables to dummy variables
X = pd.get_dummies(X, drop_first=True)
# split into train and test sets
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# # scale the features
# from sklearn.preprocessing import StandardScaler
# scaler = StandardScaler()
# X_train_scaled = scaler.fit_transform(X_train)
# X_test_scaled = scaler.transform(X_test)

#Build model
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_estimators=100,class_weight="balanced", random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
# evaluate the model
from sklearn.metrics import classification_report, confusion_matrix
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
from sklearn.metrics import accuracy_score

print("Accuracy:", accuracy_score(y_test, y_pred))