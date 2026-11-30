import sys
from PyLMT import PyLMT

candidates = PyLMT(dir1=sys.argv[1],dir2=sys.argv[2],alignment_sigma=30, realign = False, wcs_align = True, extend_size = int(sys.argv[7]), delta_extend_size = 1, selection_thresh=(20000,20000,1,5), show_PyLMT=False, advanced_filtering = True, background_grid_size=(512,512), show_stellar=True, over_detection_exit=True, detection_threshold=float(sys.argv[8]), peak_thresh_ = 500, delta_peak_thresh = 150, band='i',outpath=sys.argv[3], archive_path=sys.argv[4], filtered_archive_path=sys.argv[5],hr_limit=float(sys.argv[6]), astrometry_method = 'Paul')
