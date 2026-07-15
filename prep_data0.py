from datasets import load_dataset
import pandas as pd

print("Downloading dataset from Hugging Face...")
# Load only 20,000 samples from the training split to keep training fast
dataset = load_dataset("phreshphish/phreshphish", split="train[:20000]")

print("Converting to Pandas DataFrame...")
df = dataset.to_pandas()

# Keep only the columns your model needs
df = df[['url', 'label']]

# Rename the labels to match what your Hybrid Detector expects
print("Mapping labels...")
df['label'] = df['label'].map({'phish': 'phishing', 'benign': 'suspected'})

# Save to the CSV file your main script is looking for
print("Saving to combined_dataset.csv...")
df.to_csv("combined_dataset.csv", index=False)

print("Done! You can now run your main script.")