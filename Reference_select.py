#!/usr/bin/python3

import numpy as np
from astropy.io import fits
import os
from datetime import datetime
import sys

def header_(fit_link):
	header = (fits.open(fit_link))[0].header
	return header


main_directory = sys.argv[1]
reference_image_path = sys.argv[2]
sdss_filter = sys.argv[3]

# Have the naming convention as 'Reference_set_[DATE]'

if not os.path.isdir(reference_image_path):
    os.makedirs(reference_image_path)

# for file in os.listdir(reference_image_path):
#     os.remove(os.path.join(reference_image_path, file))

frame_dir = []
for subdir, dirs, files in os.walk(main_directory):
    for file in files:
        m = os.path.join(subdir, file)
        if m.endswith('.fits'):
            frame_dir.append(m)

RA_list = []
for path in frame_dir:
    try:
        RA_list.append(header_(path)['RA'])
    except Exception as e:
        continue

RA_list_new = ['0:00:00.000']
for RA_1 in RA_list:
    c = 0
    for RA in RA_list_new:
        time_difference = datetime.strptime(RA_1[:-4], "%H:%M:%S") - datetime.strptime(RA[:-4], "%H:%M:%S")
        if abs(time_difference.total_seconds())/60 < 3:
            c = 1
    if c != 1:
        RA_list_new.append(RA_1)
RA_list_unique = RA_list_new[1:]

ref_path = []
for RA in RA_list_unique:
    min_fwhm = 7
    for path in frame_dir:
        try:
            time_difference = datetime.strptime(header_(path)['RA'][:-4], "%H:%M:%S") - datetime.strptime(RA[:-4], "%H:%M:%S")
            if (abs(time_difference.total_seconds())/60 < 3) and header_(path)['FILTER'][:1] == sdss_filter:
                if header_(path)['FWHM'] < min_fwhm:
                    min_fwhm = header_(path)['FWHM']
                    best_path = path
        except Exception as e:
            continue
    try:
        ref_path.append(best_path)
        print('minimum FWHM for RA '+RA+' = '+str(min_fwhm))
    except Exception as e:
        print('No good FWHM found for RA ='+RA)
    
        
for path in ref_path:
    os.system('cp '+path+' '+reference_image_path)