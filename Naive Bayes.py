import pandas as pd
from sklearn.naive_bayes import MultinomialNB

import os 
os.chdir('C:/Users/harsh/Desktop/Study/Machine Learning')
df = pd.read_csv('golf-dataset.csv')
print(df.head())

df = df.apply(lambda x: x.astype('category'))
df1 = df.apply(lambda x: x.cat.codes)

train = df1[:10]
test = df1[-4:]

y_train = train.pop
x_train = train

y_test = test.pop('Play')
x_test = test

model = MultinomialNB()
model_obj = model.fit(x_train, y_train)

y_out = model.predict(x_test)

print ('training accuracy: ', model.score(x_train, y_train))
print ('testing accuracy: ', model.score(x_test, y_test))
