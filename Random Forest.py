import pandas as pd
import numpy as np
import seaborn as sns

# Load the penguins dataset
df = sns.load_dataset('penguins')
df.head()
df.shape
df.info()
df.isnull().sum()
# Drop rows with missing values
df.dropna(inplace=True)
# Check for missing values again
df.isnull().sum()

# Encode categorical variables into numerical format
df.sex.unique()
pd.get_dummies(df['sex']).head()
sex = pd.get_dummies(df['sex'], drop_first=True)
sex.head()

# for island
df.island.unique()
pd.get_dummies(df['island']).head()
island = pd.get_dummies(df['island'], drop_first=True)
island.head()

# Concatenate the new dummy variables to the original dataframe
new_data = pd.concat([df, island, sex], axis=1)
new_data.head()

# Drop the original categorical columns
new_data.drop(['sex', 'island'], axis=1, inplace=True)
new_data.head()

# create separate feature and target variables
Y = new_data.species
Y.head()
Y.unique()
Y = Y.map({'Adelie': 0, 'Chinstrap': 1, 'Gentoo': 2})
Y.head()
# drop the target variable from the feature set
new_data.drop('species', axis=1, inplace=True)
new_data.head()
X = new_data

# Split the dataset into training and testing sets
from sklearn.model_selection import train_test_split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.3, random_state=42)
print('X_train' , X_train.shape)
print('X_test' , X_test.shape)
print('Y_train' , Y_train.shape)
print('Y_test' , Y_test.shape)

# Build and train the Random Forest Classifier
from sklearn.ensemble import RandomForestClassifier
classifier = RandomForestClassifier(n_estimators = 5, criterion = 'entropy', random_state = 42) # 5 decision trees
classifier.fit(X_train, Y_train)
# Make predictions on the test set
Y_pred = classifier.predict(X_test)
Y_pred

# confusion matrix and classification report
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
cm = confusion_matrix(Y_test, Y_pred)
print('Confusion Matrix:\n', cm)
accuracy_score(Y_test, Y_pred)
print('Classification Report:\n', classification_report(Y_test, Y_pred))
# try with gini index just changing criterion to 'gini' in the RandomForestClassifier
from sklearn.ensemble import RandomForestClassifier
classifier_gini = RandomForestClassifier(n_estimators = 5, criterion = 'gini', random_state = 42) # 5 decision trees
classifier_gini.fit(X_train, Y_train)
# Make predictions on the test set
Y_pred = classifier.predict
accuracy_score(Y_test, Y_pred)
