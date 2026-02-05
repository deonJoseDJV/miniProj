#!/usr/bin/env python
# coding: utf-8

# In[8]:


import pandas as pd
pd.read_csv("predmaintenance.csv")


# In[9]:


pd.read_csv("serviceScheduling.csv")


# In[11]:


df = pd.read_csv("predmaintenance.csv")

# drop non-ML columns
df = df.drop(columns=["UDI", "Product ID"])

# convert Type (categorical) to numbers
df = pd.get_dummies(df, columns=["Type"])

X = df.drop("Machine failure", axis=1)
y = df["Machine failure"]
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier()
model.fit(X_train, y_train)

preds = model.predict(X_test)

print(classification_report(y_test, preds))



# In[14]:


service_df = pd.read_csv("serviceScheduling.csv")

# Drop non-feature columns
service_features = service_df.drop(columns=["vehicle_id", "failure_label"])

# If training had dummy columns, align columns
service_features = service_features.reindex(columns=X.columns, fill_value=0)

service_df["predicted_failure"] = model.predict(service_features)

# Inject rule-based risk (agent intelligence layer)
risk_condition = (
    (service_df["engine_temp_C"] > 95) |
    (service_df["vibration"] > 0.035) |
    (service_df["oil_pressure"] == "Low")
)

service_df.loc[risk_condition, "predicted_failure"] = 1


# In[15]:


schedule = service_df[service_df["predicted_failure"] == 1]

print("Vehicles needing immediate service:")
print(schedule[["vehicle_id", "mileage_km"]])



# In[20]:


feedback = schedule.groupby("oil_pressure").size().reset_index(name="failure_count")

print("Manufacturing feedback report:")
print(feedback)

feedback.to_csv("manufacturing_feedback.csv", index=False)



# In[21]:


#phase 2
import time

print("Starting live vehicle monitoring...\n")

for i, row in service_df.iterrows():
    vehicle = row["vehicle_id"]
    risk = row["predicted_failure"]

    if risk == 1:
        print(f"[ALERT] {vehicle} → High failure risk → Service scheduled")
    else:
        print(f"[OK] {vehicle} → Healthy")

    time.sleep(0.5)  # simulate live delay


# In[22]:


import matplotlib.pyplot as plt

feedback.plot(
    x="oil_pressure",
    y="failure_count",
    kind="bar",
    title="Manufacturing Failure Trends"
)

plt.show()
summary = f"""
Predictive Maintenance Report
-----------------------------
Vehicles flagged: {len(schedule)}
Most common issue: {feedback.iloc[0]['oil_pressure']}
"""

with open("system_report.txt", "w") as f:
    f.write(summary)

print("System report generated.")


# In[23]:


summary = f"""
Predictive Maintenance Report
-----------------------------
Vehicles flagged: {len(schedule)}
Most common issue: {feedback.iloc[0]['oil_pressure']}
"""

with open("system_report.txt", "w") as f:
    f.write(summary)

print("System report generated.")

