import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
df = pd.read_csv('Market_Basket_Optimisation.csv', header=None)
df.head()

# data preprocessing
df['description'] = df.['description'].str.strip() # remove leading and trailing spaces
df.dropna(axis=0, subset=['InvoiceNo'], inplace=True) # drop rows with missing invoice numbers
df['InvoiceNo'] = df['InvoiceNo'].astype('str') # convert invoice number to string
df = df[~df['InvoiceNo'].str.contains('C')] # remove credit transactions