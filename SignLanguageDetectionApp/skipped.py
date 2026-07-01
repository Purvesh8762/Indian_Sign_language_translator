import numpy as np
import pickle

# load labels from dataset
y = np.load("y_labels.npy")   # or whatever file you saved labels in

# load label map
with open("label_map.pkl", "rb") as f:
    label_map = pickle.load(f)

reverse_map = {v: k for k, v in label_map.items()}

# classes in dataset
dataset_classes = set(y)

# classes expected
all_classes = set(label_map.values())

# skipped classes
skipped_classes = all_classes - dataset_classes

print("\nSkipped phrases:")
for cls in skipped_classes:
    print(reverse_map[cls])