#%%
##########################
##### LOAD PACKAGES ######
##########################

import numpy as np
np.float = float 
import neurokit2 as nk
import pandas as pd
import os
import gc
import scipy.io
from collections import Counter

import nibabel as nib
from nilearn import image, masking, plotting
from nilearn.glm.first_level import FirstLevelModel

from nsdcode.nsd_mapdata import NSDmapdata
from nsdcode.nsd_datalocation import nsd_datalocation
from nsdcode.nsd_output import nsd_write_fs
from nsdcode.utils import makeimagestack

#%%
#################################
####### MNI NORMALIZATION #######
#################################

base_path = os.path.join('/path', 'to', 'NSD')

# initiate NSDmapdata
sourcedata = f'your_correlation_in_nii.gz_format' 
sourcespace = 'func1pt8'
targetspace = 'MNI'
interpmethod = 'cubic'

nsd = NSDmapdata(base_path)
nsd_dir = nsd_datalocation(base_path=base_path)
nsd_betas = nsd_datalocation(base_path=base_path, dir0='betas') # change to path to your correlation file - should be in nii.gz format

normalized_data = nsd.fit(subjix="subject_index",
    sourcespace = sourcespace,
    targetspace = targetspace,
    sourcedata = sourcedata,
    interptype=interpmethod,
    badval=0,
    outputfile='where_to_save_data.nii.gz'
)

