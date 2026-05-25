import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

df=pd.read_csv("loan_risk_dataset.csv")
print(df.isnull().sum())
X = df[["age", "salary", "debt","work_years","loans_count"]]
y = df["approved"]


x_train,x_test,y_train,y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)


scaler = StandardScaler()


x_train_scaled = scaler.fit_transform(x_train)

x_test_scaled = scaler.transform(x_test)
#model = LogisticRegression()
model = DecisionTreeClassifier(max_depth=3) #الخيار الافضل لان نسبة الدقة اعلى
#model = RandomForestClassifier(n_estimators=100, random_state=42)


model.fit(x_train_scaled, y_train)
y_pred = model.predict(x_test_scaled)



# accuracy = accuracy_score(y_test, y_pred)
# print(f"1. Accuracy: {accuracy:.4f} ({accuracy * 100:.1f}%)")
# print("-" * 50)

# # 2. مصفوفة الارتباك (Confusion Matrix)
# conf_matrix = confusion_matrix(y_test, y_pred)
# print("2. Confusion Matrix:")
# print(conf_matrix)
# print("-" * 50)

# # 3 + 4 + 5. تقرير التصنيف الشامل (Precision, Recall, F1-score)
# print("3, 4, 5. Classification Report:")
# print(classification_report(y_test, y_pred, target_names=['Rejected (0)', 'Approved (1)']))
# print("==================================================")


# importance_list =  list(zip(X.columns,model.feature_importances_))
# importance_list.sort(key=lambda x: x[1],reverse=True)
# for c, i in importance_list:
#     print(f"{c}: {i * 100:.2f}%")




new_customers = pd.DataFrame({
    'age': [35, 24],
    'salary': [9500, 2000],  
    'debt': [8000, 0],
    'work_years': [10, 1],
    'loans_count': [3, 0]
})

new_customers_scaled = scaler.transform(new_customers)


new_predictions = model.predict(new_customers_scaled)

new_customers['Model_Decision'] = new_predictions
new_customers['Model_Decision'] = new_customers['Model_Decision'].map({1: 'Approved', 0: 'Rejected'})

print("Resalt:")
print(new_customers[['salary', 'debt', 'Model_Decision']].to_string(index=False))
print("==================================================================")

import joblib
joblib.dump(model,'best_decision_tree_model.pkl')
joblib.dump(scaler,'loan_scaler.pkl')
print("Model and Scaler have been successfully created intheproject folder")