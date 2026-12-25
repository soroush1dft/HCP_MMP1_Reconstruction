# HCP_MMP1_Reconstruction

Code that tries to rebuild the images a person saw from their fMRI data, one brain region at a time. The data come from the Natural Scenes Dataset (NSD), and the brain regions are the parcels of the HCP-MMP1 (Glasser) atlas.

> **Status: earlier version, no longer maintained.** A newer version is being developed privately. This repository holds code only and no results. Please do not use or cite results made with this version.

## Idea

The method follows the first stage of [Brain-Diffuser](https://github.com/ozcelikfu/brain-diffuser), which uses the VDVAE image model:

1. For every training image, take the VDVAE latent variables of the image.
2. Fit a ridge regression from the fMRI responses to these latent variables.
3. For every test image, predict the latent variables from the fMRI responses and let the VDVAE decoder draw an image.

Brain-Diffuser does this once, with one mask of visual cortex. Here it is done separately for each label of the HCP-MMP1 atlas (values 0 to 180 in the NSD file `HCP_MMP1.nii.gz`), so the reconstructions from different brain regions can be compared. The second stage of Brain-Diffuser (CLIP and Versatile Diffusion) is not used here.

## What is inside

### `scripts/`: the pipeline, in running order

| Script | What it does |
|---|---|
| `01_01_prepare_images.py` | Reads the NSD experiment design, splits the images of one subject into training and test images (test = the images shared by all subjects) and saves both sets as NumPy arrays. |
| `00_save_original_images.py` | Saves the test images of every subject as PNG files. Needs the arrays from `01_01`. |
| `01_prep_data.py` | For each parcel: loads the single-trial betas of all sessions, keeps the voxels of the parcel, averages the repeated trials of each image and saves training and test fMRI arrays. |
| `02_vdvae_extract_features.py` | Runs the pretrained VDVAE (ImageNet, 64 × 64) on the training and test images and saves the latent variables of its first 31 layers. |
| `03_vdvae_regression.py` | For each parcel: z-scores the fMRI data, fits a ridge regression from fMRI to the VDVAE latent variables, predicts the latent variables of the test images and saves them together with the regression weights. |
| `04_vdvae_reconstruct_images.py` | For each parcel: gives the predicted latent variables to the VDVAE decoder and saves the generated images as PNG files. |
| `05_emonet_results.py` | Scores the original and the reconstructed images with EmoNet (first output of the model) and saves the score of every image and the mean per parcel. |
| `06_SSIM.py` | Structural similarity (SSIM) between each original image and its reconstruction, per parcel. |
| `07_Memnet_results.py` | Scores the original and the reconstructed images with MemNet (memorability). |
| `08_pixel_corr.py` | Pearson correlation between the pixels of each original image and its reconstruction, per parcel. |

Most scripts take `--sub` (subject, 1 to 8) and `--regions_start` / `--regions_end` (range of parcels, 0 to 180).

### `jobs/`

One Slurm batch file per script. Arguments after the file name are passed on to the Python script, for example:

```bash
sbatch jobs/03_vdvae_regression_job.sh --sub 1 --regions_start 0 --regions_end 180
```

The job files are written for the cluster the code ran on (module names, conda environment, folders) and must be changed for any other system.

### `scripts/local_codes/`

Notebook versions of steps 01 and 03 to 08 that were used on a laptop, and a few extra files:

| File | What it does |
|---|---|
| `download_nsd_data.ipynb` | Downloads the NSD files of one subject (betas, ROI files, stimuli, experiment design) from the public NSD storage. |
| `09_data_analysis.ipynb` | For each parcel: Pearson correlation between the assessor scores of the reconstructed images and the scores of the original images. The saved version does this for the MemNet scores. |
| `10_brain_visualization.ipynb` | Writes one value per parcel into the atlas volume and plots it with nilearn. |
| `12_assessor_implemention.py` | The pixel correlation and EmoNet steps in one file. |
| `13_voxels_counter.ipynb` | Counts the voxels of each parcel. |
| `11_make_HCP_excel.ipynb`, `14_CSVtoExcelGlasser.ipynb` | Empty or unfinished. |
| `trash/` | Old drafts of the brain plots and a snippet for mapping to MNI space. Kept only for reference. |

Some notebooks still show output from old runs. That output is outdated too.

## What you need to run it

- **Data:** the [Natural Scenes Dataset](https://naturalscenesdataset.org/), under its terms of use. The code uses the 1.8 mm single-trial betas (`betas_fithrf_GLMdenoise_RR`), the ROI file `HCP_MMP1.nii.gz`, the stimulus file `nsd_stimuli.hdf5` and the design file `nsd_expdesign.mat`. The data are large and are not part of this repository.
- **Models:** the VDVAE code with the helper files from the `vdvae` folder of Brain-Diffuser, the ImageNet 64 × 64 checkpoint of [VDVAE](https://github.com/openai/vdvae), and the EmoNet and MemNet assessors from [GANalyze](https://github.com/LoreGoetschalckx/GANalyze).
- **Python libraries:** PyTorch, torchvision, NumPy, SciPy, scikit-learn, scikit-image, pandas, nibabel, nilearn, h5py, Pillow, matplotlib, tqdm. Steps 02, 04, 05 and 07 use a GPU.
- **Paths:** all folders are written into the scripts as absolute paths of the machines the code ran on. Change them before running. There is no requirements file.

## Status

This is an earlier version of the project, kept public for reference. It is no longer maintained and no fixes are planned here. A newer version is being developed privately.

## References

- Ozcelik, F., & VanRullen, R. (2023). Natural scene reconstruction from fMRI signals using generative latent diffusion. *Scientific Reports*. Code: [Brain-Diffuser](https://github.com/ozcelikfu/brain-diffuser).
- Allen, E. J., et al. (2022). A massive 7T fMRI dataset to bridge cognitive neuroscience and artificial intelligence. *Nature Neuroscience*. (Natural Scenes Dataset)
- Glasser, M. F., et al. (2016). A multi-modal parcellation of human cerebral cortex. *Nature*. (HCP-MMP1 atlas)
