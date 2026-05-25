import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


df=pd.read_csv("loan_risk_dataset.csv")

# plt.figure(figsize=(6,4))

# sns.countplot(x='approved',data=df,palette='Set2')
# plt.title('Distribution of loan Approval(0= Rejected, 1=Approvel)')
# plt.xlabel('loan Status')
# plt.ylabel('Number of Clients')
# plt.show()

# plt.figure(figsize=(6,4))
# sns.boxplot(data=df,y='age', x='approved', palette='Set2')
# plt.title('Age Distribution by loan Status')
# plt.xlabel('loan Status(0=Rejected, 1=Approved)')
# plt.ylabel('Age')
# plt.show()

# sns.kdeplot(data=df, x='age', hue='approved', fill=True, palette='Set1',  alpha=0.4)

# plt.title('Relationshep Age ')
# plt.xlabel('Age')
# plt.ylabel('density')
# plt.show()

# plt.figure(figsize=(6,4))

# sns.barplot(data=df, x='approved', y='salary', palette='Set2', ci=None)
# plt.title('Average Salary by Loan Status')
# plt.xlabel('Loan Status (0 = Rejected, 1 = Approved)')
# plt.ylabel('Average Monthly Salary')
# plt.show()


# plt.figure(figsize=(6,4))
# sns.kdeplot(data=df, x='debt', hue='approved', fill=True, palette='Set1', alpha=0.5)
# plt.title('Influence of Debt Level on Loan Approval (KDE Plot)')
# plt.xlabel('Debt Level')
# plt.ylabel('density')
# plt.show()

# plt.figure(figsize=(8, 6))

# corr_matrix = df.corr()
# sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
# plt.title('Correlation Matrix of Variables')
# plt.show()

