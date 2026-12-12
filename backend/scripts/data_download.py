import kagglehub
import shutil
import os

# Download dataset (downloads to KaggleHub cache)
source_path = kagglehub.dataset_download("pengcw1/market-1501")

# Your destination folder (relative path)
destination = "kaggle_dataset/market-1501"

# Create destination if it doesn't exist
os.makedirs(destination, exist_ok=True)

# Copy downloaded files
shutil.copytree(source_path, destination, dirs_exist_ok=True)

print("Dataset downloaded successfully!")
print("Copied to:", os.path.abspath(destination))
