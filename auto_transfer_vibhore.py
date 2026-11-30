#!/usr/bin/python3

import os
import subprocess
import time
import json
from pathlib import Path
from datetime import datetime
import argparse
from glob import glob

parser = argparse.ArgumentParser(description='Process FIT images and synchronize them.')
parser.add_argument('--utd', default=None, help='Formatted date in YYYYMMDD format (default is current UTC date).')
args = parser.parse_args()

if args.utd is not None:
    formatted_date = args.utd

start = time.time()
hr_limit = 8765 # set time limit
path_directory = './' # directory of .FIT images
outpath = '/home/ilmt/Main_working_directory/' # path of the json file

# json file will store list of filenames that has been processed
# json file will be checked everytime to see if processed filename is present. If not then the file is processed by the required code (e.g. astrometry code) and the newly processed file name is added to the json file

while True:
    if args.utd is None:
        current_utc_datetime = datetime.utcnow()
        formatted_date = current_utc_datetime.strftime('%Y%m%d')
        
    os.system('rsync -a -u --progress --include="*.FIT" --exclude="*" qqqq@qqqq:c/images/'+formatted_date+'/ ./')
    if 'processed_filename_list.json' in os.listdir(outpath):
        with open(os.path.join(outpath,'processed_filename_list.json'), 'r') as json_file:
            processed_files = json.load(json_file)

    elif 'processed_filename_list.json' not in os.listdir(outpath):
        processed_files = []
    
    FIT_files = glob(os.path.join(path_directory, '*.FIT'))
    FIT_files = sorted(FIT_files)
    
    for path_file in FIT_files:
#         print(os.path.getsize(path_file))
        if path_file not in processed_files and ('dark' not in path_file) and ('flat' not in path_file):
             
            try:
                os.system('preprocess '+path_file+' && imcal -x250 -y250 *.fits && sh ~/Main_working_directory/astrometrically_calibrated_frames/do_astrometry_python.sh *.fits && mv *.fits /home/ilmt/Main_working_directory/astrometrically_calibrated_frames/')
                processed_files.append(path_file)                # append new path to list. Will be added to json in the end 
                with open(os.path.join(outpath,'processed_filename_list.json'), 'w') as json_file:
                    json.dump(processed_files, json_file)        # Added new path to json here
            except Exception as e:
                print(e)
                os.system('mv *.fits /home/ilmt/Main_working_directory/astrometrically_calibrated_frames/')
                processed_files.append(path_file)                # append new path to list. Will be added to json in the end 
                with open(os.path.join(outpath,'processed_filename_list.json'), 'w') as json_file:
                    json.dump(processed_files, json_file)        # Added new path to json here
                continue
                
#     The line below will be removed after vibhores implementation of astrometry
#     os.system('rsync -a --update /home/ilmt/Main_working_directory/astrometrically_calibrated_frames/*.fits qqqq@000.00.0.000:/home/ilmt/transient_detection/Science_images/')
    
#     The line below will be added after vibhores implementation astrometry
    
#     os.system(vibhores astrometery --> file transfer from dir astrometrically_calibrated_frames to astrometry_vibhore)
    os.system('rsync -a --update /home/ilmt/Main_working_directory/astrometry_vibhore/*.fits qqqq@000.00.0.000:/home/ilmt/transient_detection/Science_images/')

    time.sleep(20)
    if (time.time() - start)/3600 >= hr_limit:  # time limit: after hr limit, the while loop will be exited
        os.remove(os.path.join(outpath,'processed_filename_list.json'))
        break
