import os
import numpy as np
import pickle
from sklearn.linear_model import Ridge
from pathlib import Path
import argparse
import sys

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


base_path = "/home/buschhua/Soroush_Projects/03_HumanConnectomProject/results"
#scratch_shared
#save_path = "/home/buschhua/Soroush_Projects/03_HumanConnectomProject/results/polynomial_regression_results/sub{}".format(sub)
save_path = "/scratch_shared/buschhua/Soroush_Projects/03_HumanConnectomProject/results/polynomial_regression_results/sub{}".format(sub)
os.makedirs(save_path, exist_ok=True)

# We only want layer 31 and degree 1
latent_sizes = [31]
degrees      = [1]



# %% cell 10: define regression function

def process_layer(layer, degree, parcel_id):
    """
    Fits Ridge regression from current train_fmri → train_latents,
    predicts test_latents, normalizes back to the latent distribution,
    and saves results under save_path/parcel_<id>/degree<degree>/.
    """
    print(f"Parcel {parcel_id} | Layer {layer} | Degree {degree}")

    # Load latent features for this layer
    layer_path = Path(base_path) / f"extracted_fetures_{layer}_Layered" \
                 / f"subj{sub:02d}" / f"nsd_vdvae_features_{layer}l.npz"
    nsd = np.load(str(layer_path))
    train_latents = nsd['train_latents'].astype(np.float32)
    test_latents  = nsd['test_latents'].astype(np.float32)

    # Polynomial expansion (degree=1 returns X itself)
    def expand_features(X, deg):
        if deg < 2:
            return X
        X = X.astype(np.float32)
        parts = [X]
        for d in range(2, deg+1):
            parts.append((X**d).astype(np.float32))
        return np.hstack(parts).astype(np.float32)

    X_tr = expand_features(train_fmri, degree)
    X_te = expand_features(test_fmri,  degree)

    # Fit Ridge
    reg = Ridge(alpha=50000, max_iter=10000, fit_intercept=True)
    reg.fit(X_tr, train_latents)
    pred = reg.predict(X_te).astype(np.float32)

    # Normalize predictions back to train_latent distribution
    mu_tr = train_latents.mean(axis=0).astype(np.float32)
    sd_tr = train_latents.std(axis=0).astype(np.float32)
    # first z-score the preds
    z_pred = ((pred - pred.mean(axis=0)) / pred.std(axis=0)).astype(np.float32)
    pred_latents = (z_pred * sd_tr + mu_tr).astype(np.float32)

    # Score
    r2 = reg.score(X_te, test_latents)
    print(f" → R² on test set: {r2:.4f}")

    # Save results
    parcel_dir = Path(save_path) / f"parcel_{parcel_id}" / f"degree{degree}"
    parcel_dir.mkdir(parents=True, exist_ok=True)

    # npz: coefficients, intercept, predicted latents
    np.savez(parcel_dir / f"layer{layer}_regression.npz",
             coefficients=reg.coef_.astype(np.float32),
             intercept=reg.intercept_.astype(np.float32),
             predicted_test_latents=pred_latents)

    # pickle weights
    with open(parcel_dir / f"layer{layer}_regression_weights.pkl", "wb") as f:
        pickle.dump({"weight": reg.coef_.astype(np.float32),
                     "bias":   reg.intercept_.astype(np.float32)}, f)

    # append R²
    with open(parcel_dir / "r2_scores.txt", "a") as f:
        f.write(f"Layer {layer}: R² = {r2:.4f}\n")

    print(f" ✓ Saved results in {parcel_dir}\n")

    # free memory
    del train_latents, test_latents, pred, z_pred, pred_latents


# %% cell 11: Loop over parcels, load & preprocess fMRI, then regress

for pid in parcels:
    print(f"\n===== Parcel {pid} =====")

    # Load this parcel's train/test fmri
    fmri_dir = Path(
        "/scratch_shared/buschhua/Soroush_Projects/03_HumanConnectomProject/data/processed_data/"
    ) / f"subj{sub:02d}"

    train_fmri = np.load(str(fmri_dir / f"nsd_train_fmri_hcp_reg{pid}_sub{sub}.npy"))
    test_fmri  = np.load(str(fmri_dir / f"nsd_test_fmri_hcp_reg{pid}_sub{sub}.npy"))

    # Scale
    train_fmri /= 300.0
    test_fmri  /= 300.0

    # Z-normalize using train stats
    mu = train_fmri.mean(axis=0)
    sd = train_fmri.std(axis=0, ddof=1)
    train_fmri = (train_fmri - mu) / sd
    test_fmri  = (test_fmri  - mu) / sd

    print(f"  Loaded & normalized fMRI: train {train_fmri.shape}, test {test_fmri.shape}")

    # Run regression for each (degree, layer) combo
    for degree in degrees:
        for layer in latent_sizes:
            process_layer(layer, degree, pid)

print("✅ All parcels complete.")
