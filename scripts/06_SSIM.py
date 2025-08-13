import sys, os, json, socket, subprocess, pickle, argparse
import torch
from PIL import Image
import torchvision.transforms as T
from tqdm import tqdm
import pickle
import re
from skimage.metrics import structural_similarity as ssim
import numpy as np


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
#/home/buschhua/Soroush_Projects/03_HumanConnectomProject/results/Original_Images/subj01/test/
orig_folder = rf"/home/buschhua/Soroush_Projects/03_HumanConnectomProject/results/Original_Images/subj{subj_str}/test/"

#/home/buschhua/Soroush_Projects/03_HumanConnectomProject/results/generated images/VDVAE/degree1/subj01/
recon_base  = (
    rf"/home/buschhua/Soroush_Projects/03_HumanConnectomProject/results/generated images/VDVAE/degree1/subj{subj_str}"
)
# Prepare result dict
results = {
    'ssim_scores': {}
}

# Load original images as PIL
originals = load_pngs_as_pil(orig_folder)

# Loop over parcels
for pid in tqdm(parcels, desc="Parcels"):
    folder = os.path.join(recon_base, f"parcel_{pid}")
    if not os.path.isdir(folder):
        continue
    recon_imgs = load_pngs_as_pil(folder)
    if not recon_imgs:
        continue

    scores = []
    for orig_img, recon_img in zip(originals, recon_imgs):
        orig_np = np.array(orig_img)
        recon_np = np.array(recon_img)
        ssim_score = ssim(orig_np, recon_np, channel_axis=-1)
        scores.append(ssim_score)

    results['ssim_scores'][pid] = scores

# 3) save to pickle
out_pkl = (
    rf"/home/buschhua/Soroush_Projects/03_HumanConnectomProject/results/"
    rf"/assessor_results/subj{subj_str}/ssim_scores_sub{subj_str}.pkl"
)
os.makedirs(os.path.dirname(out_pkl), exist_ok=True)
with open(out_pkl, 'wb') as f:
    pickle.dump(results, f)

print("✅ Saved SSIM scores to", out_pkl)

import pandas as pd

# Flatten to DataFrame
rows = []
for pid, scores in results['ssim_scores'].items():
    for idx, score in enumerate(scores):
        rows.append({
            'parcel': pid,
            'image_index': idx,
            'ssim_score': score
        })

df_all_ssim = pd.DataFrame(rows)


# Save full scores
out_csv = (
    rf"/home/buschhua/Soroush_Projects/03_HumanConnectomProject/results/"
    rf"/assessor_results/subj{subj_str}/ssim_scores_sub{subj_str}.csv"
)
df_all_ssim.to_csv(out_csv, index=False)
print("✅ Saved full SSIM scores to", out_csv)

# Compute mean SSIM per parcel
mean_scores = {
    'parcel': [],
    'mean_ssim_score': []
}

for pid, scores in results['ssim_scores'].items():
    mean_score = sum(scores) / len(scores) if scores else float('nan')
    mean_scores['parcel'].append(pid)
    mean_scores['mean_ssim_score'].append(mean_score)

df_means = pd.DataFrame(mean_scores)

# Save
out_csv = (
    rf"/home/buschhua/Soroush_Projects/03_HumanConnectomProject/results/"
    rf"/assessor_results/subj{subj_str}/ssim_means_sub{subj_str}.csv"
)
df_means.to_csv(out_csv, index=False)
print("✅ Saved mean SSIM scores to", out_csv)
