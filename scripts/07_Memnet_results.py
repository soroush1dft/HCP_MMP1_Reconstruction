import sys, os, json, socket, subprocess, pickle, argparse
import torch
from PIL import Image
import torchvision.transforms as T
from tqdm import tqdm
import pickle
import os
import sys
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as T
import re
from pathlib import Path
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



# 1) Add GANalyze assessor path and import MemNet
sys.path.append(
    r'/home/buschhua/Soroush_Projects/03_HumanConnectomProject/models/GANalyze/pytorch'
)

from assessors import memnet

# Load mean image
mean = np.load(
    r'/home/buschhua/Soroush_Projects/03_HumanConnectomProject/models/GANalyze/pytorch/assessors/image_mean.npy'
)

# Prepare MemNet
assessor = memnet.MemNet().eval().to('cuda')

# Helper for natural sorting
def natural_sort_key(s):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', s)]

# Preprocessing and loading
def prepare_images_folder_memnet(folder: str, size=(256, 256), mean=None):
    fnames = sorted(
        [f for f in os.listdir(folder) if f.lower().endswith('.png')],
        key=natural_sort_key
    )
    transform = T.Compose([
        T.Resize(size),
        T.Lambda(lambda x: np.array(x)),
        T.Lambda(lambda x: np.subtract(x[:, :, [2, 1, 0]], mean) if mean is not None else x),
        T.Lambda(lambda x: x[15:242, 15:242]),
        T.ToTensor()
    ])
    tensors = []
    for fn in fnames:
        img = Image.open(os.path.join(folder, fn)).convert('RGB')
        tensors.append(transform(img))
    return torch.stack(tensors) if tensors else torch.empty(0, 3, 227, 227)

# Scoring
def score_batch_memnet(assessor, batch: torch.Tensor, device='cuda'):
    batch = batch.to(device)
    with torch.no_grad():
        scores = assessor(batch)
    return [s.detach().cpu().numpy()[0] for s in scores]

subj_str = f"{sub:02d}"


# paths
#
orig_folder = rf"/home/buschhua/Soroush_Projects/03_HumanConnectomProject/results/Original_Images/subj{subj_str}/test/"
#/home/buschhua/Soroush_Projects/03_HumanConnectomProject/results/generated images/VDVAE/degree1/subj01/
recon_base  = (
    rf"/home/buschhua/Soroush_Projects/03_HumanConnectomProject/results/generated images/VDVAE/degree1/subj{subj_str}"
)


results = {
    'real_img': None,
    'recon_memnet': {}
}

# Real images
real_imgs = prepare_images_folder_memnet(orig_folder, mean=mean)
results['real_img'] = score_batch_memnet(assessor, real_imgs)

# Reconstructions
for pid in tqdm(parcels, desc="Parcels"):
    folder = os.path.join(recon_base, f"parcel_{pid}")
    if not os.path.isdir(folder):
        continue
    recon = prepare_images_folder_memnet(folder, mean=mean)
    if recon.size(0) == 0:
        continue
    scores = score_batch_memnet(assessor, recon)
    results['recon_memnet'][pid] = scores

# Save to pickle
out_pkl = (
    rf"/home/buschhua/Soroush_Projects/03_HumanConnectomProject/results/"
    rf"/assessor_results/memnet_only_sub{subj_str}.pkl"
)
os.makedirs(os.path.dirname(out_pkl), exist_ok=True)
with open(out_pkl, 'wb') as f:
    pickle.dump(results, f)

print("✅ Saved MemNet scores to", out_pkl)

# %% Flatten results into DataFrame and CSV

import pandas as pd

# Flatten all scores
rows = []

# Real
for idx, score in enumerate(results['real_img']):
    rows.append({
        'parcel': 'original',
        'image_index': idx,
        'memnet_score': score
    })

# Reconstructed
for pid, scores in results['recon_memnet'].items():
    for idx, score in enumerate(scores):
        rows.append({
            'parcel': pid,
            'image_index': idx,
            'memnet_score': score
        })

df_all_scores = pd.DataFrame(rows)
out_csv = (
    rf"/home/buschhua/Soroush_Projects/03_HumanConnectomProject/results/"
    rf"/assessor_results/memnet_scores_sub{subj_str}.csv"
)
df_all_scores.to_csv(out_csv, index=False)
print("✅ Saved all MemNet scores to", out_csv)

# %% Mean scores per parcel

mean_scores = {'parcel': [], 'mean_memnet_score': []}
for pid, scores in results['recon_memnet'].items():
    mean_scores['parcel'].append(pid)
    mean_scores['mean_memnet_score'].append(sum(scores) / len(scores) if scores else float('nan'))

df_means = pd.DataFrame(mean_scores)
out_csv = (
    rf"/home/buschhua/Soroush_Projects/03_HumanConnectomProject/results/"
    rf"/assessor_results/memnet_means_sub{subj_str}.csv"
)
df_means.to_csv(out_csv, index=False)
print("✅ Saved mean MemNet scores to", out_csv)
