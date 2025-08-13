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
if 'ipykernel' in sys.modules:
    sub = 5          # choose from [1,2,5,7]
    batch_size = 30
    parcels = list(range(98,181))  # all HCP‐MMP1 parcel IDs
else:
    parser = argparse.ArgumentParser(description='Argument Parser')
    parser.add_argument("-sub", "--sub", help="Subject Number", default=7, type=int)
    parser.add_argument("-bs", "--bs",  help="Batch Size",     default=30, type=int)
    # parser.add_argument("-r",  "--regions", nargs="+", type=int,
    #                     help="Parcel IDs", default=[69])
    parser.add_argument("-sess", "--sessions", help="Number of sessions", default=40, type=int)
    args = parser.parse_args()


    sub = args.sub
    batch_size = args.bs
    # parcels = args.regions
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
    r"/home/buschhua/Soroush_Projects/03_HumanConnectomProject/data/nsddata/experiments/nsd/nsd_expdesign.mat"
)
stim_order = loadmat(stim_order_f)

# build train/test dictionaries
sig_train = {}
sig_test  = {}
# num_trials = 37 * 750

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


# %% cell 6: Load stimuli once
import h5py

f_stim = h5py.File(
    r"/home/buschhua/Soroush_Projects/03_HumanConnectomProject/data/nsddata_stimuli/stimuli/nsd/nsd_stimuli.hdf5", 'r'
)
stim = f_stim['imgBrick'][:]   # e.g. (42500, 425, 425, 3)
f_stim.close()
print("Stimuli loaded:", stim.shape)

# %% cell 8: Save stimuli arrays once, then loop over parcels to save FMRI

# 1) save stimulus arrays for train & test once
out_dir = Path(
    rf"/home/buschhua/Soroush_Projects/03_HumanConnectomProject/data/processed_data"
)
out_dir.mkdir(parents=True, exist_ok=True)

stim_train = stim[train_im_idx]
stim_test  = stim[test_im_idx]

np.save(str(out_dir/f"nsd_train_stim_sub{sub}.npy"), stim_train)
np.save(str(out_dir/f"nsd_test_stim_sub{sub}.npy"),  stim_test)
print(f"Saved stimuli arrays: train {stim_train.shape}, test {stim_test.shape}")