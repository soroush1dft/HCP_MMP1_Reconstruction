import os
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
from nilearn import plotting, image

sub = 2

# === Paths ===
base_dir = rf'C:\Users\sOrOush\SoroushProjects\17_HCP_Reconstruction\results\all_subjects\subj{sub:02}'
pixel_corr_dir = rf'C:\Users\sOrOush\SoroushProjects\17_HCP_Reconstruction\assessor_results\subj{sub:02}'
glasser_path = os.path.join(base_dir, 'HCP_MMP1.nii.gz')

# === File specs (Option A: explicit per-file columns) ===
# Keys in 'cols' are the column names present in the CSV.
# Values in 'cols' are nice labels for the figure titles.
csv_files = {
    'pixelcorr_means': {
        'path': os.path.join(pixel_corr_dir, f'pixelcorr_means_sub{sub:02}.csv'),
        'cols': {'mean_pixel_corr': 'Mean pixel corr'}
    },
    'emonet': {
        'path': os.path.join(base_dir, f'corr_emonet_orig_parcel_sub{sub:02}.csv'),
        'cols': {'pearson': 'Pearson', 'significance': 'Significance'}
    },
    'memnet': {
        'path': os.path.join(base_dir, f'corr_memnet_orig_parcel_sub{sub:02}.csv'),
        'cols': {'pearson': 'Pearson', 'significance': 'Significance'}
    },
    'arousal': {
        'path': os.path.join(base_dir, f'corr_arousal_orig_parcel_sub{sub:02}.csv'),
        'cols': {'pearson': 'Pearson', 'significance': 'Significance'}
    },
    # Add more blocks here if you have additional CSVs, e.g.:
    # 'another': {
    #     'path': os.path.join(base_dir, f'corr_another_orig_parcel_sub{sub:02}.csv'),
    #     'cols': {'pearson': 'Pearson', 'significance': 'Significance'}
    # },
}

# === Load atlas ===
glasser_img = nib.load(glasser_path)
glasser_data = glasser_img.get_fdata().astype(int)

# If your atlas labels are 1..N (typical), keep this False. If 0..N-1, set True.
ATLAS_ZERO_INDEXED = False

def build_volume_from_csv(csv_path, value_col):
    """
    Paints a scalar column (`value_col`) from CSV onto the atlas parcels.
    CSV must have: 'parcel' and `value_col`. We use 'parcel' as atlas labels.
    """
    df = pd.read_csv(csv_path)
    if not {'parcel', value_col}.issubset(df.columns):
        raise ValueError(f"{os.path.basename(csv_path)} must contain columns: parcel and {value_col}")

    parcels = df['parcel'].to_numpy()
    values  = df[value_col].to_numpy(dtype=float)

    vol = np.full_like(glasser_data, np.nan, dtype=float)

    # Assume CSV 'parcel' already matches atlas labels (e.g., 1..N).
    # If instead it's 0..N-1 indices, set ATLAS_ZERO_INDEXED=True or adjust the mapping below.
    for pid, val in zip(parcels, values):
        if np.isnan(pid):
            continue
        label = int(pid) if not ATLAS_ZERO_INDEXED else int(pid) + 1
        vol[glasser_data == label] = val

    return image.new_img_like(glasser_img, vol)

def show_brain(img, title):
    plotting.plot_glass_brain(
        img,
        title=title,
        colorbar=True,
        cmap='jet',
    )
    plotting.show()  # just display, no saving

# === Render (no saving) ===
for metric_name, spec in csv_files.items():
    csv_path = spec['path']
    if not os.path.exists(csv_path):
        print(f"WARNING: Missing file {csv_path}")
        continue

    for col, nice in spec['cols'].items():
        try:
            img = build_volume_from_csv(csv_path, value_col=col)
        except ValueError as e:
            print(f"Skipping {metric_name} ({col}): {e}")
            continue

        show_brain(img, title=f'{metric_name} {nice} - sub {sub:02}')
