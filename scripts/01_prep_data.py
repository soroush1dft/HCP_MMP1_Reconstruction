# %% cell 1: Imports & Subject/Batch/Region params
import os
import sys
import numpy as np
import h5py
import scipy.io as spio
import nibabel as nib
from nilearn.plotting import plot_roi, show
import argparse
from pathlib import Path

# If running interactively in Jupyter, override argparse:
# if 'ipykernel' in sys.modules:
#     sub = 1          # choose from [1,2,5,7]
#     batch_size = 30
#     parcels = list(range(0,181))  # all HCP‐MMP1 parcel IDs
#     sessions_shown_up = 40        # default sessions
# else:
#     parser = argparse.ArgumentParser(description='Argument Parser')
#     parser.add_argument("-sub", "--sub", help="Subject Number", default=1, type=int)
#     parser.add_argument("-bs", "--bs",  help="Batch Size", default=30, type=int)
#     parser.add_argument("--regions_start", type=int, help="Start of Parcel IDs range", default=0)
#     parser.add_argument("--regions_end", type=int, help="End of Parcel IDs range", default=1)
#     parser.add_argument("-sess", "--sessions",
#                       help="Number of sessions", default=40, type=int)
#     args = parser.parse_args()
#     sub = args.sub
#     batch_size = args.bs
#     parcels = list(range(args.regions_start,args.regions_end + 1))
#     sessions_shown_up = args.sessions
# If running interactively in Jupyter, override argparse:
if 'ipykernel' in sys.modules:
    sub = 1  # choose from [1,2,5,7]
    batch_size = 30
    parcels = list(range(0, 181))  # all HCP‐MMP1 parcel IDs
    sessions_shown_up = 40  # default sessions
else:
    parser = argparse.ArgumentParser(description='Argument Parser')
    parser.add_argument("-sub", "--sub", help="Subject Number", default=1, type=int)
    parser.add_argument("-bs", "--bs", help="Batch Size", default=30, type=int)
    parser.add_argument("--regions_start", type=int, help="Start of Parcel IDs range", default=0)
    parser.add_argument("--regions_end", type=int, help="End of Parcel IDs range", default=180)
    parser.add_argument("-sess", "--sessions", help="Number of sessions", default=40, type=int)
    args = parser.parse_args()

    sub = args.sub
    batch_size = args.bs
    parcels = list(range(args.regions_start, args.regions_end + 1))  # +1 to include end value
    sessions_shown_up = args.sessions

print(f"Running for subject {sub} with batch size {batch_size}")

# %% cell 2: loadmat utility
from scipy.io.matlab import mat_struct

def loadmat(filename):
    """
    Load .mat, converting MATLAB structs to nested dicts.
    """
    def _check_keys(d):
        for key in d:
            if isinstance(d[key], spio.matlab.mio5_params.mat_struct):
                d[key] = _todict(d[key])
        return d

    def _todict(matobj):
        d = {}
        for strg in matobj._fieldnames:
            elem = getattr(matobj, strg)
            if isinstance(elem, spio.matlab.mio5_params.mat_struct):
                d[strg] = _todict(elem)
            elif isinstance(elem, np.ndarray):
                d[strg] = _tolist(elem)
            else:
                d[strg] = elem
        return d

    def _tolist(ndarray):
        lst = []
        for sub_elem in ndarray:
            if isinstance(sub_elem, spio.matlab.mio5_params.mat_struct):
                lst.append(_todict(sub_elem))
            elif isinstance(sub_elem, np.ndarray):
                lst.append(_tolist(sub_elem))
            else:
                lst.append(sub_elem)
        return lst

    data = spio.loadmat(str(filename), struct_as_record=False, squeeze_me=True)
    return _check_keys(data)

# %% cell 3: Paths & load experimental design
# full paths from your project structure:
stim_order_f = Path(
    r"/scratch_shared/buschhua/Soroush_Projects/03_HumanConnectomProject/data/nsddata/experiments/nsd/nsd_expdesign.mat"
)
stim_order = loadmat(stim_order_f)

# build train/test dictionaries
sig_train = {}
sig_test  = {}
# sessions_shown_up = 32
num_trials = sessions_shown_up * 750
for idx in range(num_trials):
    nsdId = (
        stim_order['subjectim'][sub-1,
        stim_order['masterordering'][idx] - 1
        ] - 1
    )
    if stim_order['masterordering'][idx] > 1000:
        sig_train.setdefault(nsdId, []).append(idx)
    else:
        sig_test.setdefault(nsdId, []).append(idx)

train_im_idx = sorted(sig_train.keys())
test_im_idx  = sorted(sig_test.keys())

print(f"Found {len(train_im_idx)} training images, {len(test_im_idx)} test images.")


# %% cell 4: define ROI & betas directories, load HCP atlas
# roi_dir   = Path(
#     rf"/home/buschhua/Soroush_Projects/03_HumanConnectomProject/data/nsddata/ppdata/subj02/func1pt8mm/roi/"
# )
# betas_dir = Path(
#     rf"/home/buschhua/Soroush_Projects/03_HumanConnectomProject/data/nsddata_betas/ppdata/subj02/func1pt8mm/betas_fithrf_GLMdenoise_RR/"
# )

roi_dir   = Path(
    rf"/scratch_shared/buschhua/Soroush_Projects/03_HumanConnectomProject/data/nsddata/ppdata/subj{sub:02d}/func1pt8mm/roi/"
)
betas_dir = Path(
    rf"/scratch_shared/buschhua/Soroush_Projects/03_HumanConnectomProject/data/nsddata_betas/ppdata/subj{sub:02d}/func1pt8mm/betas_fithrf_GLMdenoise_RR/"
)


mask_nii    = nib.load(str(roi_dir/"HCP_MMP1.nii.gz"))
mask_data   = mask_nii.get_fdata()
mask_affine = mask_nii.affine

print("Mask loaded:", mask_data.shape)


# %% cell 5: (Optional) Inspect parcel‐voxel distribution
flat_data     = mask_data.flatten()
filtered_data = flat_data[flat_data != -1]
unique_vals, counts = np.unique(filtered_data, return_counts=True)

# Example bar‐plot (for debugging; skip if not needed)
# import matplotlib.pyplot as plt
# plt.figure(figsize=(12,4))
# plt.bar(unique_vals, counts, width=0.6, edgecolor='k')
# plt.title('Voxel counts per parcel')
# plt.xlabel('Parcel ID')
# plt.ylabel('Voxel count')
# plt.xticks(unique_vals, rotation=90)
# plt.grid(axis='y')
# plt.show()

print("Min voxels:", unique_vals[np.argmin(counts)], counts.min())
print("Max voxels:", unique_vals[np.argmax(counts)], counts.max())

# %% cell 7: Core extraction + FMRI‐only save functions

def extract_fmri_all(mask_data, parcel_id):
    """
    Load all 37 sessions of betas, mask to parcel, return
    array shape (37*750, n_voxels).
    """
    region_mask = (mask_data == parcel_id)
    num_voxel   = region_mask.sum()
    fmri_all    = np.zeros((num_trials, num_voxel), dtype=np.float32)

    for sess in range(sessions_shown_up):
        fn = betas_dir/f"betas_session{sess+1:02d}.nii.gz"
        beta = nib.load(str(fn)).get_fdata().astype(np.float32)
        start, end = sess*750, (sess+1)*750
        fmri_all[start:end] = beta[region_mask].T
        print(f"  → session {sess+1}/{sessions_shown_up} loaded for parcel {parcel_id}")
        del beta
    return fmri_all


def assemble_and_save_fmri(fmri_all, idx_dict, idx_list, kind, parcel_id):
    """
    Build fmri array for 'train' or 'test' and save only the FMRI data.
    """
    n_imgs = len(idx_list)
    vox    = fmri_all.shape[1]
    arr    = np.zeros((n_imgs, vox), dtype=np.float32)

    for i, img_id in enumerate(idx_list):
        trials = idx_dict[img_id]
        arr[i] = fmri_all[sorted(trials)].mean(axis=0)
        if (i+1)%100==0 or (i+1)==n_imgs:
            print(f"  • {kind} fmri {i+1}/{n_imgs}")
    out_dir = Path(
        rf"/home/buschhua/Soroush_Projects/03_HumanConnectomProject/data/processed_data/subj{sub:02d}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = out_dir/f"nsd_{kind}_fmri_hcp_reg{parcel_id}_sub{sub}.npy"
    np.save(str(fname), arr)
    print(f"  ↳ saved {kind} FMRI for parcel {parcel_id} to {fname}")

# 2) loop over parcels, extract & save FMRI only
for pid in parcels:
    print(f"\n=== Parcel {pid} ===")
    fmri_all = extract_fmri_all(mask_data, pid)
    assemble_and_save_fmri(fmri_all, sig_train, train_im_idx, "train", pid)
    assemble_and_save_fmri(fmri_all, sig_test,  test_im_idx,  "test",  pid)
print("✅ Completed FMRI extraction for all parcels.")
