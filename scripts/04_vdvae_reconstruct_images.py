path_model = '/home/buschhua/Soroush_Projects/03_HumanConnectomProject/models/vdvae'

import sys
sys.path.append(path_model)
# Check if the directory has been added
print("Current sys.path:", sys.path)

# Attempt to import the module
try:
    from model_utils import *
    print("Module model_utils successfully imported.")
except ImportError as e:
    print(f"Error importing the module: {e}")



import sys, os, json, socket, subprocess, pickle, argparse
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

from hps import Hyperparams, parse_args_and_update_hparams, add_vae_arguments
from utils import logger, local_mpi_rank, mpi_size, maybe_download, mpi_rank
from data import mkdir_p
from contextlib import contextmanager
import torch.distributed as dist
from vae import VAE
from torch.nn.parallel.distributed import DistributedDataParallel
from train_helpers import restore_params
from image_utils import *
from model_utils import set_up_data, load_vaes
from torch.utils.data import DataLoader, Dataset


if 'ipykernel' in sys.modules:
    sub = 1  # choose from [1,2,5,7]
    batch_size = 30
    parcels = list(range(0, 181))  # all HCP‐MMP1 parcel IDs
    sessions_shown_up = 40  # default sessions
else:
    parser = argparse.ArgumentParser(description='Argument Parser')
    parser.add_argument("-sub", "--sub", help="Subject Number", default=2, type=int)
    parser.add_argument("-bs", "--bs", help="Batch Size", default=30, type=int)
    parser.add_argument("--regions_start", type=int, help="Start of Parcel IDs range", default=0)
    parser.add_argument("--regions_end", type=int, help="End of Parcel IDs range", default=180)

    args = parser.parse_args()

    sub = args.sub
    batch_size = args.bs
    parcels = list(range(args.regions_start, args.regions_end + 1))  # +1 to include end value

print(f"Running for subject {sub} with batch size {batch_size}")

# Define the configuration dictionary
H = {
    'image_size': 64, 'image_channels': 3, 'seed': 0, 'port': 29500, 'save_dir': './saved_models/test',
    'data_root': './', 'desc': 'test', 'hparam_sets': 'imagenet64',
    'restore_path': '/home/buschhua/Soroush_Projects/03_HumanConnectomProject/models/vdvae/model/imagenet64-iter-1600000-model.th',
    'restore_ema_path': '/home/buschhua/Soroush_Projects/03_HumanConnectomProject/models/vdvae/model/imagenet64-iter-1600000-model-ema.th',
    'restore_log_path': '/home/buschhua/Soroush_Projects/03_HumanConnectomProject/models/vdvae/model/imagenet64-iter-1600000-log.jsonl',
    'restore_optimizer_path': '/home/buschhua/Soroush_Projects/03_HumanConnectomProject/models/vdvae/model/imagenet64-iter-1600000-opt.th',
    'dataset': 'imagenet64', 'ema_rate': 0.999, 'enc_blocks': '64x11,64d2,32x20,32d2,16x9,16d2,8x8,8d2,4x7,4d4,1x5',
    'dec_blocks': '1x2,4m1,4x3,8m4,8x7,16m8,16x15,32m16,32x31,64m32,64x12', 'zdim': 16, 'width': 512,
    'custom_width_str': '', 'bottleneck_multiple': 0.25, 'no_bias_above': 64, 'scale_encblock': False,
    'test_eval': True, 'warmup_iters': 100, 'num_mixtures': 10, 'grad_clip': 220.0, 'skip_threshold': 380.0,
    'lr': 0.00015, 'lr_prior': 0.00015, 'wd': 0.01, 'wd_prior': 0.0, 'num_epochs': 10000, 'n_batch': 4,
    'adam_beta1': 0.9, 'adam_beta2': 0.9, 'temperature': 1.0, 'iters_per_ckpt': 25000, 'iters_per_print': 1000,
    'iters_per_save': 10000, 'iters_per_images': 10000, 'epochs_per_eval': 1, 'epochs_per_probe': None,
    'epochs_per_eval_save': 1, 'num_images_visualize': 8, 'num_variables_visualize': 6, 'num_temperatures_visualize': 3,
    'mpi_size': 1, 'local_rank': 0, 'rank': 0, 'logdir': './saved_models/test/log'
}

# dotdict for attribute access
class dotdict(dict):
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

H = dotdict(H)

# Initialize model
H, preprocess_fn = set_up_data(H)
print('Model is Loading')
ema_vae = load_vaes(H).to('cuda').eval()



# 1) Load ref_latent
ref_npz = np.load(
    "/home/buschhua/Soroush_Projects/03_HumanConnectomProject/results/"
    "extracted_fetures_31_Layered/subj%02d/ref_latents_31l.npz" % sub,
    allow_pickle=True
)
ref_latent = ref_npz["ref_latent"]
print("readed the reference")


# 3) Hierarchical dims and helpers
layer_dims = np.array([
  2**4,2**4,2**8,2**8,2**8,2**8,2**10,2**10,2**10,2**10,2**10,
  2**10,2**10,2**10,2**12,2**12,2**12,2**12,2**12,2**12,2**12,
  2**12,2**12,2**12,2**12,2**12,2**12,2**12,2**12,2**12,2**14
])

def latent_transformation(latents, ref):
    transformed = []
    for i in range(31):
        start = layer_dims[:i].sum()
        end   = layer_dims[:i+1].sum()
        chunk = latents[:,start:end]
        c,h,w = ref[i]['z'].shape[1:]
        transformed.append(chunk.reshape(len(latents),c,h,w))
    return transformed

def sample_from_hier_latents(latents_list, sample_ids):
    return [
        torch.tensor(latents_list[i][sample_ids]).float().cuda()
        for i in range(len(latents_list))
    ]

#scratch_shared

# 4) Reconstruction loop
pred_base = "/scratch_shared/buschhua/Soroush_Projects/03_HumanConnectomProject/results/polynomial_regression_results/sub{sub}".format(sub=sub)
out_base  = "/home/buschhua/Soroush_Projects/03_HumanConnectomProject/results/generated images/VDVAE/degree1/subj{sub:02d}".format(sub=sub)
os.makedirs(out_base, exist_ok=True)

for pid in parcels:
    print("Parcel:", pid)
    npz_path = os.path.join(pred_base, f"parcel_{pid}", "degree1", "layer31_regression.npz")
    data = np.load(npz_path)
    pred_latents = data["predicted_test_latents"].astype(np.float32)
    hier_lat = latent_transformation(pred_latents, ref_latent)
    n = len(pred_latents)
    save_dir = os.path.join(out_base, f"parcel_{pid}")
    os.makedirs(save_dir, exist_ok=True)

    for i in range(int(np.ceil(n/batch_size))):
        idxs = list(range(i*batch_size, min((i+1)*batch_size,n)))
        samp = sample_from_hier_latents(hier_lat, idxs)
        with torch.no_grad():
            px_z = ema_vae.decoder.forward_manual_latents(len(samp[0]), samp, t=None)
            sample_img = ema_vae.decoder.out_net.sample(px_z)
        for j, im in enumerate(sample_img):
            img = Image.fromarray(im).resize((512,512),resample=Image.BICUBIC)
            img.save(f"{save_dir}/{i*batch_size + j:05d}.png")
        print(f"  batch {i+1}/{int(np.ceil(n/batch_size))} done")
print("Reconstruction complete.")