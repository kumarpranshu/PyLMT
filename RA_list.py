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

frame_dir = []
for subdir, dirs, files in os.walk(main_directory):
    for file in files:
        m = os.path.join(subdir, file)
        if m.endswith('.fits'):
            frame_dir.append(m)

for path in frame_dir:
    try:
        print(header_(path)['RA'])
    except Exception as e:
        continue
    
