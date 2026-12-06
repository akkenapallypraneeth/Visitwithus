"""Register the raw tourism dataset on the Hugging Face Hub (dataset repo)."""
import os
from huggingface_hub import HfApi

token = os.getenv("HF_TOKEN")
api = HfApi(token=token)
user = api.whoami()["name"]
repo_id = f"{user}/tourism-dataset"

# Create the dataset repo if it does not exist yet (public so the project can be reviewed)
api.create_repo(repo_id=repo_id, repo_type="dataset", private=False, exist_ok=True)
print(f"Dataset repo ready: {repo_id}")

api.upload_file(
    path_or_fileobj="tourism_project/data/tourism.csv",
    path_in_repo="tourism.csv",
    repo_id=repo_id,
    repo_type="dataset",
)
print(f"Uploaded tourism.csv to https://huggingface.co/datasets/{repo_id}")
