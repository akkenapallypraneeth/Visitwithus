"""Clean the registered dataset, split it and push train/test back to the Hugging Face Hub."""
import os
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from sklearn.model_selection import train_test_split

token = os.getenv("HF_TOKEN")
api = HfApi(token=token)
user = api.whoami()["name"]
repo_id = f"{user}/tourism-dataset"

# 1. Load the registered dataset
path = hf_hub_download(repo_id=repo_id, filename="tourism.csv", repo_type="dataset", token=token)
df = pd.read_csv(path)
print("Raw shape:", df.shape)

# 2. Drop identifier / index columns that carry no predictive signal
drop_cols = [c for c in df.columns if c.lower().startswith("unnamed")] + ["CustomerID"]
df = df.drop(columns=[c for c in drop_cols if c in df.columns])

# 3. Standardise text columns: trim whitespace and fix inconsistent labels
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()
if "Gender" in df.columns:
    df["Gender"] = df["Gender"].replace({"Fe Male": "Female", "Fe male": "Female"})

# 4. Remove duplicates and rows without a target
before = len(df)
df = df.drop_duplicates()
df = df.dropna(subset=["ProdTaken"])
df["ProdTaken"] = df["ProdTaken"].astype(int)
print(f"Removed {before - len(df)} duplicate / unlabeled rows. Clean shape: {df.shape}")

# 5. Stratified train / test split
target = "ProdTaken"
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df[target])
print("Train:", train_df.shape, "| Test:", test_df.shape)
print("Purchase rate  train: {:.3f}  test: {:.3f}".format(train_df[target].mean(), test_df[target].mean()))

# 6. Save locally and upload to the Hugging Face dataset repo
os.makedirs("tourism_project/data", exist_ok=True)
train_df.to_csv("tourism_project/data/train.csv", index=False)
test_df.to_csv("tourism_project/data/test.csv", index=False)

for fname in ["train.csv", "test.csv"]:
    api.upload_file(
        path_or_fileobj=f"tourism_project/data/{fname}",
        path_in_repo=fname,
        repo_id=repo_id,
        repo_type="dataset",
    )
print(f"Uploaded train.csv and test.csv to https://huggingface.co/datasets/{repo_id}")
