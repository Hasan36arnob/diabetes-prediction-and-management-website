import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib

# # Load the dataset
# data = pd.read_csv('diabetess.csv')  # Reads the CSV file into a pandas DataFrame. The file contains data for diabetes classification.

data = pd.read_csv('diabetess.csv') # Reads the CSV file into a

# # Encode categorical features
# label_encoders = {}  # Dictionary to store LabelEncoders for categorical columns.
# for column in data.columns:  # Iterate through all columns in the dataset.
#     if data[column].dtype == 'object':  # Check if the column contains categorical (non-numeric) data.
#         le = LabelEncoder()  # Initialize a LabelEncoder for encoding categorical values to numeric values.
#         data[column] = le.fit_transform(data[column])  # Fit the encoder and transform the column.
#         label_encoders[column] = le  # Store the encoder for future use (e.g., inverse transformation).

label_encoders = {}
for column in data.columns:
    if data[column].dtype == 'object':
        le = LabelEncoder()
        data[column] = le.fit_transform(data[column])
        label_encoders[column] = le


# Split features and target
# X = data.drop('class', axis=1)  # Separate the features (input variables) by dropping the 'class' column.
# y = data['class']  # The target variable is the 'class' column (the output to predict).

X = data.drop('class', axis=1)
y = data['class']


# Train-test split
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42
# )  # Split the dataset into training (80%) and testing (20%) sets, ensuring reproducibility with random_state.

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# # Train the Random Forest model
# model = RandomForestClassifier(random_state=42)  # Initialize the Random Forest Classifier with a fixed random seed.
# model.fit(X_train, y_train)  # Train the model on the training dataset.

model = RandomForestClassifier(random_state=42)  
model.fit(X_train, y_train)  


# # Evaluate the model
# y_pred = model.predict(X_test)  # Predict the target values for the test set.
# accuracy = accuracy_score(y_test, y_pred)  # Calculate accuracy as the proportion of correct predictions.
# print("Accuracy:", accuracy)  # Print the accuracy.
# print("Classification Report:\n", classification_report(y_test, y_pred))  # Print a detailed classification report.

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy) # Print the accuracy.
print("Classification Report:\n", classification_report(y_test, y_pred))

# # Save the model
# joblib.dump(model, 'diabetes_model.pkl')  # Save the trained model as a .pkl file for future use.

joblib.dump(model, 'diabetes_model.pkl')

# # Save label encoders
# joblib.dump(label_encoders, 'label_encoders.pkl')  # Save the LabelEncoders for the categorical columns.

joblib.dump(label_encoders, 'label_encoders.pkl') # Save the LabelEncod
