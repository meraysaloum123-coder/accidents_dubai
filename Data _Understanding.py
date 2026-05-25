import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


df=pd.read_csv("loan_risk_dataset.csv")

#print(df.head())

#df.info()
print(df.describe())
#print(df.columns)