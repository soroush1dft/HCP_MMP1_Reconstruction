import os
import numpy as np
import matplotlib.pyplot as plt

# Subjects list
subjects = ['sub1', 'sub2', 'sub3', 'sub4', 'sub5', 'sub6', 'sub7', 'sub8']

# Load data
data = {}
for sub in subjects:
    # Uncomment if you want to load train as well
    # data[f"{sub}_train"] = np.load(
    #     f"/scratch_shared/buschhua/Soroush_Projects/03_HumanConnectomProject/data/processed_data/nsd_train_stim_{sub}.npy"
    # )
    data[f"{sub}_test"] = np.load(
        f"/scratch_shared/buschhua/Soroush_Projects/03_HumanConnectomProject/data/processed_data/nsd_test_stim_{sub}.npy"
    )

# Base save directory
save_root = "/home/buschhua/Soroush_Projects/03_HumanConnectomProject/results/Original_Images"
os.makedirs(save_root, exist_ok=True)

# Save images
for idx, sub in enumerate(subjects, start=1):
    subj_folder = f"subj{idx:02d}"

    for split in ['test']:  # Add 'train' if you want both
        key = f"{sub}_{split}"
        if key not in data:
            continue

        images = data[key]
        split_dir = os.path.join(save_root, subj_folder, split)
        os.makedirs(split_dir, exist_ok=True)

        for i, img in enumerate(images):
            img_normalized = img.astype(np.float32) / 255.0
            filename = f"image_{i:03d}.png"  # --> image_000.png, image_001.png, ...
            save_path = os.path.join(split_dir, filename)
            plt.imsave(save_path, img_normalized)
