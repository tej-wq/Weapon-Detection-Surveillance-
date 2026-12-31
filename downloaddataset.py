import kagglehub

# Download latest version
path = kagglehub.dataset_download("bhadramohit/modern-weapons-dataset")

print("Path to dataset files:", path)