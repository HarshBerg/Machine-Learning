import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
plt.ion()  # Enable interactive mode for matplotlib
from sklearn.datasets import load_breast_cancer
cancer = load_breast_cancer()
cancer.keys()
print(cancer['DESCR'])

# set up data frame
df_feat = pd.DataFrame(cancer['data'], columns=cancer['feature_names'])
df_feat.info()

# target
cancer['target']

# convert target to a data frame
df_target = pd.DataFrame(cancer['target'], columns=['cancer'])
df_feat.head()

# standardize the variables
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
scaler.fit(df_feat)
scaled_features = scaler.transform(df_feat)
df_feat_scaled = pd.DataFrame(scaled_features, columns=df_feat.columns)
df_feat_scaled.head()

# train test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(scaled_features, np.ravel(df_target), test_size=0.30, random_state=105)

from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=1)
knn.fit(X_train, y_train)
pred = knn.predict(X_test)

# evaluation
from sklearn.metrics import classification_report, confusion_matrix

# choose k value
error_rate = []
for i in range(1, 40):
    knn = KNeighborsClassifier(n_neighbors=i)
    knn.fit(X_train, y_train)
    pred_i = knn.predict(X_test)
    error_rate.append(np.mean(pred_i != y_test))
    plt.figure(figsize=(10,6))
    plt.plot(range(1,40), error_rate, color='blue', linestyle='dashed', marker='o',
         markerfacecolor='red', markersize=10)
    plt.title('Error Rate vs. K Value')
    plt.xlabel('K')
    plt.ylabel('Error Rate') 