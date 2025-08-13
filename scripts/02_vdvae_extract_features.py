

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



import torch
import numpy as np
#from mpi4py import MPI
import socket
import argparse
import os
import json
import subprocess
from hps import Hyperparams, parse_args_and_update_hparams, add_vae_arguments
from utils import (logger,
                   local_mpi_rank,
                   mpi_size,
                   maybe_download,
                   mpi_rank)
from data import mkdir_p
from contextlib import contextmanager
import torch.distributed as dist
#from apex.optimizers import FusedAdam as AdamW
from vae import VAE
from torch.nn.parallel.distributed import DistributedDataParallel
from train_helpers import restore_params
from image_utils import *
from model_utils import *
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import torchvision.transforms as T
import pickle

import argparse
print("imported all the necessary libraries")

# Check if the script is running in a Jupyter Notebook
if 'ipykernel' in sys.modules:
    # Default values for Jupyter Notebook
    sub = 1  # You can specify the desired default value here
    batch_size = 30  # Default value for batch size
else:
    # Argument parser for command-line execution
    parser = argparse.ArgumentParser(description='Argument Parser')
    parser.add_argument("-sub", "--sub", help="Subject Number", default=1)
    parser.add_argument("-bs", "--bs", help="Batch Size", default=30)
    args = parser.parse_args()

    # Set the subject number and ensure it's valid
    sub = int(args.sub)
    assert sub in [1, 2, 3, 4, 5, 6, 7, 8]  # Validate allowed subject numbers

    # Set the batch size
    batch_size = int(args.bs)

# Print status messages
print('Libraries imported')
print(f'Using Subject Number: {sub}')
print(f'Using Batch Size: {batch_size}')


import os

# Check if the file exists
model_path = '/home/buschhua/Soroush_Projects/03_HumanConnectomProject/models/vdvae/model/imagenet64-iter-1600000-model-ema.th'

if os.path.exists(model_path):
    print(f"The file exists: {model_path}")
else:
    print(f"File not found: {model_path}")


import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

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

# Dot notation for dictionary
class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

H = dotdict(H)

# Assuming `set_up_data` and `load_vaes` functions are defined elsewhere
H, preprocess_fn = set_up_data(H)

print('Model is Loading')
ema_vae = load_vaes(H)



# Dataset class for external images
class batch_generator_external_images(Dataset):
    def __init__(self, data_path):
        self.data_path = data_path
        self.im = np.load(data_path).astype(np.uint8)

    def __getitem__(self, idx):
        img = Image.fromarray(self.im[idx])
        img = T.functional.resize(img, (64, 64))
        img = torch.tensor(np.array(img)).float()
        return img

    def __len__(self):
        return len(self.im)

import os



# Define the image path
image_path = "/home/buschhua/Soroush_Projects/03_HumanConnectomProject/data/processed_data/nsd_test_stim_sub{}.npy".format(sub)

# Check if the file exists
if os.path.exists(image_path):
    print(f"The file exists: {image_path}")
else:
    print(f"File not found: {image_path}")


import torch
import numpy as np


def process_latents(trainloader, testloader, num_latents, batch_size, ema_vae, preprocess_fn):
    train_latents = []
    test_latents = []
    ref_latent = None

    # Process training data
    for i, x in enumerate(trainloader):
        data_input, target = preprocess_fn(x)
        with torch.no_grad():
            print(f"Processing training batch {i*batch_size}")
            activations = ema_vae.encoder.forward(data_input)
            px_z, stats = ema_vae.decoder.forward(activations, get_latents=True)
            batch_latent = []
            for j in range(num_latents):
                batch_latent.append(stats[j]['z'].cpu().numpy().reshape(len(data_input), -1))
            train_latents.append(np.hstack(batch_latent))

    # Process test data
    for i, x in enumerate(testloader):
        data_input, _ = preprocess_fn(x)
        with torch.no_grad():
            print(f"Processing test batch {i*batch_size}")
            activations = ema_vae.encoder.forward(data_input)
            px_z, stats = ema_vae.decoder.forward(activations, get_latents=True)
            if i == 0:
                ref_latent = stats
            batch_latent = []
            for j in range(num_latents):
                batch_latent.append(stats[j]['z'].cpu().numpy().reshape(len(data_input), -1))
            test_latents.append(np.hstack(batch_latent))

    return (np.concatenate(train_latents),
            np.concatenate(test_latents),
            ref_latent)


def main():

    latent_sizes = [31]  # Updated latent sizes list

    # Load data
    train_image_path = "/home/buschhua/Soroush_Projects/03_HumanConnectomProject/data/processed_data/nsd_train_stim_sub{}.npy".format(sub)
    test_image_path = "/home/buschhua/Soroush_Projects/03_HumanConnectomProject/data/processed_data/nsd_test_stim_sub{}.npy".format(sub)

    train_images = batch_generator_external_images(data_path=train_image_path)
    test_images = batch_generator_external_images(data_path=test_image_path)

    trainloader = DataLoader(train_images, batch_size=batch_size, shuffle=False)
    testloader = DataLoader(test_images, batch_size=batch_size, shuffle=False)

    # Process each latent size
    for num_latents in latent_sizes:
        print(f"\nProcessing {num_latents} latent spaces...")

        # Create directory
        dir_path = "/home/buschhua/Soroush_Projects/03_HumanConnectomProject/results/extracted_fetures_{}_Layered/subj{:02d}".format(num_latents, sub)
        os.makedirs(dir_path, exist_ok=True)

        # Process and save latents
        train_latents, test_latents, ref_latent = process_latents(
            trainloader, testloader, num_latents, batch_size, ema_vae, preprocess_fn
        )

        # Save results
        np.savez(f"{dir_path}/nsd_vdvae_features_{num_latents}l.npz",
                 train_latents=train_latents,
                 test_latents=test_latents)
        np.savez(f"{dir_path}/ref_latents_{num_latents}l.npz",
                 ref_latent=ref_latent)

        print(f"Saved latents for {num_latents} layers")

if __name__ == "__main__":
    main()
