import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
from google.colab import files

df = pd.read_csv('train_u6lujuX_CVtuZ9i.csv')

df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0}).fillna(1)
df['Married'] = df['Married'].map({'Yes': 1, 'No': 0}).fillna(0)
df['Dependents'] = df['Dependents'].replace('3+', 3).astype(float).fillna(0)
df['Education'] = df['Education'].map({'Graduate': 1, 'Not Graduate': 0}).fillna(0)
df['Self_Employed'] = df['Self_Employed'].map({'Yes': 1, 'No': 0}).fillna(0)
df['Property_Area'] = df['Property_Area'].map({'Rural': 0, 'Semiurban': 1, 'Urban': 2}).fillna(1)

df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].median())
df['Loan_Amount_Term'] = df['Loan_Amount_Term'].fillna(360.0)
df['Credit_History'] = df['Credit_History'].fillna(1.0)

df['Loan_Status'] = df['Loan_Status'].map({'Y': 1, 'N': 0})

feature_cols = [
    'Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 
    'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History', 'Property_Area'
]

X = df[feature_cols]
y = df['Loan_Status']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

model = Sequential([
    Dense(32, activation='relu', input_shape=(X_train.shape[1],)),
    BatchNormalization(),
    Dropout(0.2),
    Dense(16, activation='relu'),
    BatchNormalization(),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=25, batch_size=32, verbose=1)

model.save('loan_model.h5')

files.download('loan_model.h5')
files.download('scaler.pkl')