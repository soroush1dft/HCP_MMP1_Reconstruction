from scipy.stats import pearsonr


import os
from PIL import Image
import torch
import torchvision.transforms.functional as TF
import torchvision.transforms as T
from tqdm import tqdm
import pickle
import re
from skimage.metrics import structural_similarity as ssim
import numpy as np
import sys, os, json, socket, subprocess, pickle, argparse
import torch
from PIL import Image
import torchvision.transforms as T
from tqdm import tqdm
import pickle

if 'ipykernel' in sys.modules:
    sub = 1  # choose from [1,2,5,7]
    batch_size = 30
    parcels = list(range(0, 181))  # all HCP‐MMP1 parcel IDs

else:
    parser = argparse.ArgumentParser(description='Argument Parser')
    parser.add_argument("-sub", "--sub", help="Subject Number", default=1, type=int)
    parser.add_argument("-bs", "--bs", help="Batch Size", default=30, type=int)
    parser.add_argument("--regions_start", type=int, help="Start of Parcel IDs range", default=0)
    parser.add_argument("--regions_end", type=int, help="End of Parcel IDs range", default=180)

    args = parser.parse_args()

    sub = args.sub
    batch_size = args.bs
    parcels = list(range(args.regions_start, args.regions_end + 1))  # +1 to include end value

print(f"Running for subject {sub} with batch size {batch_size}")

# Helper: natural sort
def natural_sort_key(s):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', s)]

# Helper: Load folder of PNGs into list of PIL Images (not tensors)
def load_pngs_as_pil(folder, size=(256, 256)):
    fnames = [f for f in os.listdir(folder) if f.lower().endswith('.png')]
    fnames.sort(key=natural_sort_key)
    imgs = []
    for fn in fnames:
        path = os.path.join(folder, fn)
        im = Image.open(path).convert('RGB')
        im = im.resize(size)
        imgs.append(im)
    return imgs


subj_str = f"{sub:02d}"

# paths
#
orig_folder = rf"/home/buschhua/Soroush_Projects/03_HumanConnectomProject/results/Original_Images/subj{subj_str}/test/"
#/home/buschhua/Soroush_Projects/03_HumanConnectomProject/results/generated images/VDVAE/degree1/subj01/
recon_base  = (
    rf"/home/buschhua/Soroush_Projects/03_HumanConnectomProject/results/generated images/VDVAE/degree1/subj{subj_str}"
)
# Load original images as PIL
originals = load_pngs_as_pil(orig_folder)


# %% Compute pixel correlation between originals and reconstructions
results_corr = { 'pixel_corr_scores': {} }

for pid in tqdm(parcels, desc="Pixel Correlation"):
    folder = os.path.join(recon_base, f"parcel_{pid}")
    if not os.path.isdir(folder):
        continue
    recon_imgs = load_pngs_as_pil(folder)
    if not recon_imgs:
        continue

    scores = []
    for orig_img, recon_img in zip(originals, recon_imgs):
        orig_np = np.array(orig_img).astype(np.float32).flatten()
        recon_np = np.array(recon_img).astype(np.float32).flatten()

        # Handle constant images that cause pearsonr to crash
        if np.std(orig_np) == 0 or np.std(recon_np) == 0:
            corr = 0.0
        else:
            corr, _ = pearsonr(orig_np, recon_np)
        scores.append(corr)

    results_corr['pixel_corr_scores'][pid] = scores

# Save to pickle
out_pkl_corr = (
    rf"/home/buschhua/Soroush_Projects/03_HumanConnectomProject/results"
    rf"/assessor_results/pixelcorr_scores_sub{subj_str}.pkl"
)
with open(out_pkl_corr, 'wb') as f:
    pickle.dump(results_corr, f)

print("✅ Saved pixel correlation scores to", out_pkl_corr)

import pandas as pd

# Flatten to DataFrame
rows_corr = []
for pid, scores in results_corr['pixel_corr_scores'].items():
    for idx, score in enumerate(scores):
        rows_corr.append({
            'parcel': pid,
            'image_index': idx,
            'pixel_corr': score
        })

df_corr = pd.DataFrame(rows_corr)

# Save full scores
out_csv_corr = (
    rf"/home/buschhua/Soroush_Projects/03_HumanConnectomProject/results"
    rf"/assessor_results/pixelcorr_scores_sub{subj_str}.csv"
)
df_corr.to_csv(out_csv_corr, index=False)
print("✅ Saved full pixel correlation scores to", out_csv_corr)

# Compute mean pixel correlation
mean_corr = { 'parcel': [], 'mean_pixel_corr': [] }

for pid, scores in results_corr['pixel_corr_scores'].items():
    mean_score = sum(scores) / len(scores) if scores else float('nan')
    mean_corr['parcel'].append(pid)
    mean_corr['mean_pixel_corr'].append(mean_score)

df_mean_corr = pd.DataFrame(mean_corr)

# Save mean scores
out_csv_mean_corr = (
    rf"/home/buschhua/Soroush_Projects/03_HumanConnectomProject/results"
    rf"/assessor_results/pixelcorr_means_sub{subj_str}.csv"
)
df_mean_corr.to_csv(out_csv_mean_corr, index=False)

print("✅ Saved mean pixel correlation scores to", out_csv_mean_corr)
