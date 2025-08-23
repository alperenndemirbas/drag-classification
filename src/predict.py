import numpy as np
import pandas as pd
import os

df = pd.read_csv("/home/alperendmrbs/projects/drag-classification/data/drug200.csv")

from sklearn.preprocessing import LabelEncoder, StandardScaler

le = LabelEncoder()

df["Drug"] = le.fit_transform(df["Drug"])


df = pd.get_dummies(df, columns=["Sex", "BP", "Cholesterol",], drop_first=True)

ss = StandardScaler()

df[["Age", "Na_to_K"]] = ss.fit_transform(df[["Age", "Na_to_K"]])

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

x = df.drop(columns="Drug")
y = df["Drug"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

my_model = joblib.load("models/my_model.pkl")

y_pred = my_model.predict(x_test)
print("pred: ", y_pred)

cr = classification_report(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("Test Seti Classification Report:\n", cr)
print("Confusion Matrix:\n", cm)
