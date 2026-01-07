import pickle
import pandas as pd
import matplotlib.pyplot as plt

model = pickle.load(open("churn_model.pkl", "rb"))

imp = model.feature_importances_
features = model.feature_names_in_

df = pd.DataFrame({
    "Feature": features,
    "Importance": imp
}).sort_values(by="Importance", ascending=False)

print(df.head(10))

df.head(10).plot(kind="bar", x="Feature", y="Importance",
                 title="Top Churn Drivers")
plt.show()
