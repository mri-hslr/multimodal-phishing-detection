import pandas as pd

df = pd.read_csv("data/raw/PhiUSIIL_Phishing_URL_Dataset.csv")

# 1. How many of each label?
print(df["label"].value_counts())

# 2. Average value of some HTML features for each label
cols = ["LineOfCode", "HasPasswordField", "HasExternalFormSubmit",
        "NoOfExternalRef", "NoOfJS", "HasCopyrightInfo"]
print(df.groupby("label")[cols].mean())