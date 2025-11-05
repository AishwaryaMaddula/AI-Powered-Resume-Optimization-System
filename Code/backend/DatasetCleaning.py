import pandas as pd
import gdown
import os

def clean_dataset():

    df1 = pd.read_csv("https://drive.google.com/uc?id=15igA9qqXEn2Jbjt7hYD_BV2BELy-GE1Q")
    print(f"Columns of resume-1 before cleaning: {df1.columns}")
    df1.drop(columns = ["ID", "Resume_html"], inplace = True)
    df1.rename(columns={"Resume_str": "Resume"}, inplace=True)
    print(f"Number of nulls in resume-1: \n{df1.isnull().sum()}")
    print(f"columns of resume-1 after cleaning: {df1.columns}")

    df2 = pd.read_csv("https://drive.google.com/uc?id=1k79-5a3Ow7c5XpN8dFIYJcQ8u8qlS0N5")
    print(f"\nColumns of resume-2 before cleaning: {df2.columns}")
    df2 = df2[["Resume", "Category"]]
    print(f"Number of nulls in resume-2: \n{df2.isnull().sum()}")
    print(f"columns of resume-2 after cleaning: {df2.columns}")

    df3 = pd.read_csv("https://drive.google.com/uc?id=1iDk65gXT1w6v-7gvCouj6laDc72OnStt")
    print(f"\nColumns of resume-3 before cleaning: {df3.columns}")
    df3 = df3[["Resume", "Category"]]
    print(f"Number of nulls in resume-3: \n{df3.isnull().sum()}")
    print(f"columns of resume-3 after cleaning: {df3.columns}")

    gdown.download(f"https://drive.google.com/uc?id=16nUQ3LwEpiovs679RIn20UqDJ0WK9QaR", "Resume4.csv", quiet=False)
    df4 = pd.read_csv("Resume4.csv")
    if os.path.exists("Resume4.csv"):
        os.remove("Resume4.csv")
        print("\nResume4.csv deleted after reading")
    else:
        print("\nResume4.csv file not found to delete")
    print(f"\nColumns of resume-4 before cleaning: {df4.columns}")
    df4.rename(columns = {"Label" : "Category"}, inplace = True)
    print(f"Number of nulls in resume-4: \n{df4.isnull().sum()}")
    df4 = df4.dropna()
    print(f"Checking nulls again:\n{df4.isnull().sum()}")
    df4["Category"] = df4["Category"].apply(lambda x: x.split(",")[0].strip())
    df4["Category"] = df4["Category"].str.replace("_", " ")
    print(f"columns of resume-4 after cleaning: {df4.columns}\n")

    df = pd.concat([df1, df2, df3, df4], axis = 0)
    df = df.reset_index(drop=True)
    df.rename(columns={"Resume": "Resume_text"}, inplace=True)
    df["Resume_id"] = range(1, len(df)+1)
    df = df[["Resume_id", "Resume_text", "Category"]]
    df["Category"] = df["Category"].str.title()

    return df