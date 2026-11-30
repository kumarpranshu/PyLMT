import numpy as np
import os
import sys
import time
from scipy import ndimage
from ILMTDiff_ import subtraction
from TransiSearch import TransiSearch
from astropy.io import fits
from astropy import wcs
from astropy.coordinates import FK5
import astroalign as aa
from astropy.stats import sigma_clipped_stats
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import gc
from NovaNet import NovaNet
import warnings
import time
from datetime import datetime
import json

from astropy.wcs.wcs import FITSFixedWarning
warnings.filterwarnings(action='ignore', category=FITSFixedWarning, module='astropy')

class FunArray(np.ndarray):                                 # Courtesy: M.Seifert from Stackoverflow
    def __getitem__(self, item):

        all_in_slices = []
        pad = []
        for dim in range(self.ndim):
            # If the slice has no length then it's a single argument.
            # If it's just an integer then we just return, this is
            # needed for the representation to work properly
            # If it's not then create a list containing None-slices
            # for dim>=1 and continue down the loop
            try:
                len(item)
            except TypeError:
                if isinstance(item, int):
                    return super().__getitem__(item)
                newitem = [slice(None)]*self.ndim
                newitem[0] = item
                item = newitem
            # We're out of items, just append noop slices
            if dim >= len(item):                              # This class zero pads cutouts being extracted from edge or corner
                all_in_slices.append(slice(0, self.shape[dim]))
                pad.append((0, 0))
            # We're dealing with an integer (no padding even if it's
                        # out of bounds)
            if isinstance(item[dim], int):
                all_in_slices.append(slice(item[dim], item[dim]+1))
                pad.append((0, 0))
            # Dealing with a slice, here it get's complicated, we need
            # to correctly deal with None start/stop as well as with
            # out-of-bound values and correct padding
            elif isinstance(item[dim], slice):
                # Placeholders for values
                start, stop = 0, self.shape[dim]
                this_pad = [0, 0]
                if item[dim].start is None:
                    start = 0
                else:
                    if item[dim].start < 0:
                        this_pad[0] = -item[dim].start
                        start = 0
                    else:
                        start = item[dim].start
                if item[dim].stop is None:
                    stop = self.shape[dim]
                else:
                    if item[dim].stop > self.shape[dim]:
                        this_pad[1] = item[dim].stop - self.shape[dim]
                        stop = self.shape[dim]
                    else:
                        stop = item[dim].stop
                all_in_slices.append(slice(start, stop))
                pad.append(tuple(this_pad))

        # Let numpy deal with slicing
        ret = super().__getitem__(tuple(all_in_slices))
        # and padding
        ret = np.pad(ret, tuple(pad), mode='constant', constant_values=0)

        return ret
    
def progressbar(it, prefix="", size=60, shall_print = True, out=sys.stdout): # Python3.3+
    count = len(it)
    def show(j):
        x = int(size*j/count)
        if shall_print:
            print("{}[{}{}] {}/{}".format(prefix, "#"*x, "."*(size-x), j, count), 
                    end='\r', file=out, flush=True)
    show(0)
    for i, item in enumerate(it):
        yield item
        show(i+1)
    if shall_print:
        print("\n", flush=True, file=out)


def opener_(fit_link):
    return (fits.open(fit_link))[0].data                              # this function extracts data from the fits file

def header_(fit_link):
	header = (fits.open(fit_link))[0].header
	return header


def paths_mono(dir_1, dir_2, print_checkpoints):
    ref_paths = [os.path.join(dir_1,filename) for filename in sorted(os.listdir(dir_1))]
    sci_paths = [os.path.join(dir_2,filename) for filename in sorted(os.listdir(dir_2))]
    common_path_sci = []
    common_path_ref = []
    for path_sci in sci_paths:
        try:
            time_sci = header_(path_sci)['RA'][:-4]
            NAXIS_sci = header_(path_sci)['NAXIS2']
            Filter_sci = header_(path_sci)['FILTER'][:1]
        except Exception as e:
            print(e, path_sci)
            continue
        for path_ref in ref_paths:
            try:
                time_ref = header_(path_ref)['RA'][:-4]
                NAXIS_ref = header_(path_ref)['NAXIS2']
                Filter_ref = header_(path_ref)['FILTER'][:1]
                time_difference = datetime.strptime(time_sci, "%H:%M:%S") - datetime.strptime(time_ref, "%H:%M:%S")
                print(f'Science filter is: {Filter_sci}') if print_checkpoints else None
                print(f'Science centre pixel RA is: {time_sci}') if print_checkpoints else None
                print(f'Reference centre pixel RA is: {time_ref}') if print_checkpoints else None
                print(f'time difference calculated is: {abs(time_difference.total_seconds())/60}') if print_checkpoints else None
            except Exception as e:
                print(e, path_ref)
                continue
            if (abs(time_difference.total_seconds())/60 <= 3) and (abs(NAXIS_sci - NAXIS_ref) <= 5) and (Filter_sci == Filter_ref and ('nan' not in path_sci) and ('nan' not in path_ref)):
                common_path_sci.append(path_sci)
                common_path_ref.append(path_ref)
    return common_path_ref, common_path_sci                          # this lists the paths of common files in directory     

def print_cutouts(images):                                   # returns the small cutouts of candidates
    columns = 5
    fig, axs = plt.subplots(1, columns, figsize=(columns, 1), facecolor='w', edgecolor='k')
    fig.subplots_adjust(hspace=0.05, wspace=0.05)
    axs = axs.ravel()
    [axi.set_axis_off() for axi in axs.ravel()]
    for i, image in enumerate(images):
        mean, median, std = sigma_clipped_stats(image)
        axs[i].imshow(image, vmin = median - 5*std, vmax = median + 5*std, cmap = 'gray',interpolation='none')
    plt.pause(0.01)
    
def print_cutouts_lim(images):                        # returns the small cutouts of candidates in case of too many candidates
    columns = 5
    count = 0
    fig, axs = plt.subplots(1, columns, figsize=(columns, 1), facecolor='w', edgecolor='k')
    fig.subplots_adjust(hspace=0.05, wspace=0.05)
    axs = axs.ravel()
    [axi.set_axis_off() for axi in axs.ravel()]
    for i, image in enumerate(images):
        mean, median, std = sigma_clipped_stats(image)
        axs[i].imshow(image, vmin = median - 5*std, vmax = median + 5*std, cmap = 'gray',interpolation='none')
        count += 1
        if count >=  5:
            break
    plt.pause(0.01)
    
def wcs_convert(w,x,y):
    try:
        RA = np.float_(w.pixel_to_world(x,y).transform_to(FK5(equinox='J2000')).ra)
        Dec = np.float_(w.pixel_to_world(x,y).transform_to(FK5(equinox='J2000')).dec)
    except Exception as e:
        RA = np.float_(w.pixel_to_world(x,y))[0]
        Dec = np.float_(w.pixel_to_world(x,y))[1]
    return (RA,Dec)
    

def print_regions(coordinates, science_image, reference_image, difference_image, overlap_width):
    (x_coordinates, y_coordinates) = ([int(np.sum(x))+overlap_width for (x,y) in coordinates],[int(np.sum(y))+overlap_width for (x,y) in coordinates])
    fig, ax = plt.subplots(1, 3)
    fig.tight_layout()
    
    science_image_ = np.flipud(science_image)            # flipping the images column-wise
    reference_image_ = np.flipud(reference_image)
    difference_image_ = np.flipud(difference_image)
    
    mean, median, std = sigma_clipped_stats(science_image_)
    ax[0].imshow(science_image_, vmin = median - 5*std, vmax = median + 5*std, cmap = 'gray',interpolation='none')
    ax[0].set_title('Science Image')
    ax[0].tick_params(axis='x', labelsize=8)
    ax[0].tick_params(axis='y', labelsize=8)
    
    mean, median, std = sigma_clipped_stats(reference_image_)
    ax[1].imshow(reference_image_, vmin = median - 5*std, vmax = median + 5*std, cmap = 'gray',interpolation='none')
    ax[1].set_title('Reference Image')
    ax[1].tick_params(axis='x', labelsize=8)
    ax[1].tick_params(axis='y', labelsize=8)
    
    mean, median, std = sigma_clipped_stats(difference_image_)
    ax[2].imshow(difference_image_, vmin = median - 5*std, vmax = median + 5*std, cmap = 'gray',interpolation='none')
    ax[2].set_title('Difference Image')
    ax[2].tick_params(axis='x', labelsize=8)
    ax[2].tick_params(axis='y', labelsize=8)
    for xx,yy in zip(x_coordinates,y_coordinates):
        circ = Circle((xx,((1024+2*overlap_width) - yy)),20, fill = False, color='gold', lw=1.0, alpha=1)
        ax[2].add_patch(circ)
    plt.show()                                         # returns science, refernce and difference images
    
    
def PyLMT(dir1, dir2, alignment_sigma = 5, realign = False, wcs_align = True, background_grid_size = (500,500), diff_method = 'Bramich', extend_size = 0, delta_extend_size = 1, print_images = True, ILMT_ramping_exclude = True, sensitive_mode = False, show_PyLMT = True, show_extragalactic=True, show_stellar=True, show_asteroids=True, advanced_filtering=False, selection_thresh=(30000,30000,2,6), peak_thresh_ = 2500, delta_peak_thresh = 1000, overlap_width=26,  detection_threshold = 5, band = 'i', classification_threshold = 0.5, sensitivity = 1, overdetection_sensitivity = 1.5, over_detection_exit=False, print_checkpoints = False, outpath='/home/pranshu/', archive_path='/home/pranshu/', filtered_archive_path='/home/pranshu/', gallery='/home/ilmt/transient_detection/gallery/', diff_path='/home/ilmt/transient_detection/difference_images/', hr_limit = 5, astrometry_method = 'Paul'):
    candidate_global = []
    
    if 2*delta_peak_thresh > peak_thresh_:
        raise ValueError('Total delta_peak_thresh cant exceed peak_thresh!')
    
    if astrometry_method == 'Paul':
        from WCS_align_Paul import Align
    elif astrometry_method == 'vibhore':
        from WCS_align_vibhore import Align
    else:
        raise ValueError('Invalid argument for astrometry method. Valid methods are Paul and vibhore.')
    
    realign = realign and (not wcs_align)
    
    if band == 'i' or band == 'r':
        a=3
        b=5
        b_=50
    elif band == 'g':
        a=2
        b=4
        b_=50
            
    start = time.time()
    
    while True:
        
        if 'temp_file_list.json' in os.listdir(outpath):
            with open(os.path.join(outpath,'temp_file_list.json'), 'r') as json_file:
                processed_files = json.load(json_file)
                print('Existing JSON processed frames state file uploaded') if print_checkpoints else None

        elif 'temp_file_list.json' not in os.listdir(outpath):
            processed_files = []
            print('New JSON processed frames state file will be created') if print_checkpoints else None
        
        for path1, path2 in zip(paths_mono(dir1, dir2, print_checkpoints)[0],paths_mono(dir1, dir2, print_checkpoints)[1]):
            candidate = []
            candidate_nov = []
            
            print('Paths selected') if print_checkpoints else None
            try:
                size_sci_path = os.path.getsize(path2)
            except Exception as e:
                print(e)
                continue
            
            expected_size = 603996480 if astrometry_method == 'Paul' else 603999360
            
            if (size_sci_path != expected_size):
                print('expected image size: '+str(expected_size)+' science image size: '+str(size_sci_path))
        
            if (path2 not in processed_files) and (os.path.getsize(path2) == expected_size):
                
                if not wcs_align:
                    try:
                        fits.HDUList([fits.PrimaryHDU(ndimage.median_filter(aa.register(np.array(opener_(path2), dtype="<f4"), np.array(opener_(path1), dtype="<f4"), detection_sigma = alignment_sigma)[0]), size=3)]).writeto(gallery+'Science_image.fits', overwrite=True)
                    except Exception as e:
                        print('images at '+path1+' and '+path2+' couldnt be aligned, so passing on to next pair of images')
                        continue
                        
                elif wcs_align:               
                    try:
                        fits.HDUList([fits.PrimaryHDU(ndimage.median_filter(Align(path1, path2)[0], size=3))]).writeto(gallery+'Science_image.fits', overwrite=True)
                    except Exception as e:
                        print('images at'+path1+'and'+path2+'couldnt be astrometrically aligned (check if the image is astrometrically caliberated), trying astroalign!')
                        try:
                            fits.HDUList([fits.PrimaryHDU(ndimage.median_filter(aa.register(np.array(opener_(path2), dtype="<f4"), np.array(opener_(path1), dtype="<f4"), detection_sigma = alignment_sigma)[0], size=3))]).writeto(gallery+'Science_image.fits', overwrite=True)
                        except Exception as e:
                            print('images at'+path1+'and'+path2+'couldnt be aligned, so passing on to next pair of images')
                            continue
                    
                processed_files.append(path2)
                
                print('images aligned and paths appended') if print_checkpoints else None
                w = wcs.WCS(header_(path1))
                RA_span = opener_(gallery+'Science_image.fits').shape[0]//1024

                if (2*extend_size+1) >= RA_span:
                    raise ValueError('Invalid value for extend_size parameter! cutouts can not be extended beyond RA span') 

                if show_PyLMT == True:
                    print('RA_span =',RA_span)

                if show_PyLMT == False:
                    print('reference frame path :',path1)
                    print('science frame path :', path2)

                region = 1

                if ILMT_ramping_exclude == True:
                    Dec_min = RA_span - 36                                # To exclude the ramping region in ILMT images
                elif ILMT_ramping_exclude == False:
                    Dec_min = 0
                
                od_flag = 0
#                 Dec_min = 26
                for n in progressbar(range(Dec_min, RA_span), "Searching: ", 40, shall_print = not show_PyLMT):
        
                    if over_detection_exit and od_flag>3:
                        print('\nToo many candidates detected. Reference frame might not be appropriate. Skipping the current frame')
                        break
                    m = int(n*1024)

                    low_ext = min(abs((m-Dec_min*1024)//1024),extend_size)
                    up_ext = min(abs(((m+1024)-RA_span*1024)//1024),extend_size)
                    low_ext = abs(extend_size-up_ext)+low_ext
                    up_ext = abs(extend_size-low_ext)+up_ext
                                                                # m and k being used to slice the full frame into 1kX1k chunks
                    for k in range(1,5):
                        science_frame = opener_(gallery+'Science_image.fits').view(FunArray)[m-overlap_width:m+1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width]

                        if show_PyLMT == True:
                            print('\nREGION NO --',region)
                        region += 1
                        # Series of steps below performs image subtraction. if peak_thresh is too high, it is reduced subsequently
                        try:
                            peak_thresh = peak_thresh_
                            Difference_frame_ext, science_frame_ext = subtraction(opener_(gallery+'Science_image.fits').view(FunArray)[m-low_ext*1024-overlap_width:m+1024+up_ext*1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], opener_(path1).view(FunArray)[m-low_ext*1024-overlap_width:m+1024+up_ext*1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], peak_thresh = peak_thresh, background_grid_size = background_grid_size, align_images = realign, n_stamps = 5, stamp_size = 31, kernel_size = 7, method=diff_method)
#                             fits.HDUList([fits.PrimaryHDU(Difference_frame_ext)]).writeto(gallery+'Difference_image_temp.fits',overwrite=True)
                            Difference_frame = Difference_frame_ext[low_ext*1024:low_ext*1024+1024+2*overlap_width,:]
                            science_frame_ = science_frame_ext[low_ext*1024:low_ext*1024+1024+2*overlap_width,:]
                            ins = TransiSearch(science_frame_, opener_(path1).view(FunArray)[m-overlap_width:m+1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], Difference_frame, selection_thresh=selection_thresh, overlap_width=overlap_width, flag=show_PyLMT, detection_threshold = detection_threshold, classification_threshold = classification_threshold, sensitive_mode = False, sensitivity = sensitivity)                         
#                            hdu = fits.PrimaryHDU(Difference_frame)
#                            hdul = fits.HDUList([hdu])
#                            hdul.writeto('/home/pranshu/temp_files/Diff_image_zzz_no_header.fits',overwrite=True)
                        except (ValueError, TypeError) as vte:
                            extend_size_delta = extend_size + delta_extend_size
                            low_ext = min(abs((m-Dec_min*1024)//1024),extend_size_delta)
                            up_ext = min(abs(((m+1024)-RA_span*1024)//1024),extend_size_delta)
                            low_ext = abs(extend_size_delta-up_ext)+low_ext
                            up_ext = abs(extend_size_delta-low_ext)+up_ext
                            try:
                                peak_thresh = peak_thresh_
                                Difference_frame_ext, science_frame_ext = subtraction(opener_(gallery+'Science_image.fits').view(FunArray)[m-low_ext*1024-overlap_width:m+1024+up_ext*1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], opener_(path1).view(FunArray)[m-low_ext*1024-overlap_width:m+1024+up_ext*1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], peak_thresh = peak_thresh, background_grid_size = background_grid_size, align_images = realign, n_stamps = 5, stamp_size = 31, kernel_size = 7, method=diff_method)
#                                 fits.HDUList([fits.PrimaryHDU(Difference_frame_ext)]).writeto(gallery+'Difference_image_temp.fits',overwrite=True)
                                Difference_frame = Difference_frame_ext[low_ext*1024:low_ext*1024+1024+2*overlap_width,:]
                                science_frame_ = science_frame_ext[low_ext*1024:low_ext*1024+1024+2*overlap_width,:]
                                ins = TransiSearch(science_frame_, opener_(path1).view(FunArray)[m-overlap_width:m+1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], Difference_frame, selection_thresh=selection_thresh, overlap_width=overlap_width, flag=show_PyLMT, detection_threshold = detection_threshold, classification_threshold = classification_threshold, sensitive_mode = False, sensitivity = sensitivity)

                            except (ValueError, TypeError) as vte:
                                print(vte)
                                print('Not enough sources found for subtraction! reducing peak threshold by '+str(delta_peak_thresh)+' counts')
                                peak_thresh = peak_thresh_ - delta_peak_thresh
                                try:
                                    Difference_frame_ext, science_frame_ext = subtraction(opener_(gallery+'Science_image.fits').view(FunArray)[m-low_ext*1024-overlap_width:m+1024+up_ext*1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], opener_(path1).view(FunArray)[m-low_ext*1024-overlap_width:m+1024+up_ext*1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], peak_thresh = peak_thresh, background_grid_size = background_grid_size, align_images = realign, n_stamps = 5, stamp_size = 31, kernel_size = 7, method=diff_method)
#                                     fits.HDUList([fits.PrimaryHDU(Difference_frame_ext)]).writeto(gallery+'Difference_image_temp.fits',overwrite=True)
                                    Difference_frame = Difference_frame_ext[low_ext*1024:low_ext*1024+1024+2*overlap_width,:]
                                    science_frame_ = science_frame_ext[low_ext*1024:low_ext*1024+1024+2*overlap_width,:]
                                    ins = TransiSearch(science_frame_, opener_(path1).view(FunArray)[m-overlap_width:m+1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], Difference_frame, selection_thresh=selection_thresh, overlap_width=overlap_width, flag=show_PyLMT, detection_threshold = detection_threshold, classification_threshold = classification_threshold, sensitive_mode = False, sensitivity = sensitivity)

                                except (ValueError, TypeError) as vte:
                                    print('Still not enough sources found for subtraction! reducing peak threshold further by '+str(2*delta_peak_thresh)+' counts')
                                    peak_thresh = peak_thresh_ - 2*delta_peak_thresh
                                    try:
                                        Difference_frame_ext, science_frame_ext = subtraction(opener_(gallery+'Science_image.fits').view(FunArray)[m-low_ext*1024-overlap_width:m+1024+up_ext*1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], opener_(path1).view(FunArray)[m-low_ext*1024-overlap_width:m+1024+up_ext*1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], peak_thresh = peak_thresh, background_grid_size = background_grid_size, align_images = realign, n_stamps = 5, stamp_size = 31, kernel_size = 7, method=diff_method)
#                                         fits.HDUList([fits.PrimaryHDU(Difference_frame_ext)]).writeto(gallery+'Difference_image_temp.fits',overwrite=True)
                                        Difference_frame = Difference_frame_ext[low_ext*1024:low_ext*1024+1024+2*overlap_width,:]
                                        science_frame_ = science_frame_ext[low_ext*1024:low_ext*1024+1024+2*overlap_width,:]
                                        ins = TransiSearch(science_frame_, opener_(path1).view(FunArray)[m-overlap_width:m+1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], Difference_frame, selection_thresh=selection_thresh, overlap_width=overlap_width, flag=show_PyLMT, detection_threshold = detection_threshold, classification_threshold = classification_threshold, sensitive_mode = False, sensitivity = sensitivity)

                                    except (ValueError, TypeError) as vte:
                                        print('Still not enough sources found for subtraction for section ['+str(m)+':'+str(m+1024)+','+str((k-1)*1024)+':'+str(k*1024)+']. Passing on to new section.')
                                        continue

                        ins = list(ins)

                        if show_PyLMT == True:
                            print('no. of candidates in section ['+str(m)+':'+str(m+1024)+','+str((k-1)*1024)+':'+str(k*1024)+'] =', len(ins[4]))
                        local_coordinates = ins[0]
                        if (len(ins[4]) == 0):
                            if print_images == True and show_PyLMT == True:
                                print_regions([((),())], science_frame, opener_(path1).view(FunArray)[m-overlap_width:m+1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], Difference_frame, overlap_width=overlap_width)

                            if show_PyLMT == True:
                                print('reference frame path :',path1)
                                print('science frame path :', path2)


                        elif (a >= len(ins[4]) > 0):
                            ins[0] = [(x+(k-1)*1024, y+m) for (x,y) in ins[0]]      # to transform from local coord to full frame coord
                            columns = 5

                            if show_PyLMT == True:
                                print('Difference cutout(s):')
                                print_cutouts(ins[3])


                                print('Science cutout(s):')
                                print_cutouts(ins[1])


                                print('Reference cutout(s):')
                                print_cutouts(ins[2])
                                wcs_ = [wcs_convert(w,x,y) for (x,y) in ins[0]] # Calculate wcs coord from x-y coord
            #                     candidate.append((ins[0],wcs_,ins[5],ins[6],path1,path2))

                                print('x-y coordinates(wrt.reference) :',ins[0])
                                print('WCS coordinates :',wcs_)
                                print('peak value(s) :',ins[5])                  # output required results
                                print('flux :',ins[6])
                                print('confidence score(s) :',ins[4])
                                if print_images == True:
                                    print_regions(local_coordinates, science_frame, opener_(path1).view(FunArray)[m-overlap_width:m+1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], Difference_frame, overlap_width=overlap_width)

                            if show_PyLMT == True:
                                print('reference frame path :',path1)
                                print('science frame path :', path2)

                            wcs_ = [wcs_convert(w,x,y) for (x,y) in ins[0]] # Calculate wcs coord from x-y coord
                            candidate.append((ins[0],wcs_,ins[5],ins[6],path1,path2))
                            candidate_nov.append((ins[0],wcs_,ins[5],ins[6],path1,path2,ins[4]))

                        elif (b > len(ins[4]) > a):
        #                     print('too many to print. Only printing first few!')
                            ins[0] = [(x+(k-1)*1024, y+m) for (x,y) in ins[0]]       # to transform from local coord to full frame coord
                            columns = 5

                            if show_PyLMT == True:
                                print('too many to print. Only printing first few!')
                                print('Difference cutout(s):')
                                print_cutouts_lim(ins[3])


                                print('Science cutout(s):')
                                print_cutouts_lim(ins[1])


                                print('Reference cutout(s):')
                                print_cutouts_lim(ins[2])
                                wcs_ = [wcs_convert(w,x,y) for (x,y) in ins[0]] # Calculate wcs coord from x-y coord
            #                     candidate.append((ins[0],wcs_,ins[5],ins[6],path1,path2))

                                print('x-y coordinates(wrt.reference) :',ins[0])
                                print('WCS coordinates :',wcs_)
                                print('peak value(s) :',ins[5])                       # output required results
                                print('flux :',ins[6])
                                print('confidence score(s) :',ins[4])
                                if print_images == True:
                                    print_regions(local_coordinates, science_frame, opener_(path1).view(FunArray)[m-overlap_width:m+1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], Difference_frame, overlap_width=overlap_width)

                                if show_PyLMT == True:
                                    print('reference frame path :',path1)
                                    print('science frame path :', path2)

                            wcs_ = [wcs_convert(w,x,y) for (x,y) in ins[0]] # Calculate wcs coord from x-y coord
                            candidate.append((ins[0],wcs_,ins[5],ins[6],path1,path2))
                            candidate_nov.append((ins[0],wcs_,ins[5],ins[6],path1,path2,ins[4]))

                        elif (len(ins[4]) >= b):    #Too many detection might imply that subtraction of that region went wrong
                            print('subtraction was not performed well for section ['+str(m)+':'+str(m+1024)+','+str((k-1)*1024)+':'+str(k*1024)+'], '+str(len(ins[4]))+' candidates were detected. Interchanging science and reference images.')
                            if over_detection_exit:
                                od_flag += 1
                            science_frame = opener_(gallery+'Science_image.fits').view(FunArray)[m-overlap_width:m+1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width]  
                            # Series of steps below performs image subtraction. if peak_thresh is too high, it is reduced subsequently
                            try:
                                peak_thresh = peak_thresh_
                                Difference_frame_ext, science_frame_ext = subtraction(opener_(path1).view(FunArray)[m-low_ext*1024-overlap_width:m+1024+up_ext*1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], opener_(gallery+'Science_image.fits').view(FunArray)[m-low_ext*1024-overlap_width:m+1024+up_ext*1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], peak_thresh = peak_thresh, background_grid_size = background_grid_size, align_images = realign, n_stamps = 5, stamp_size = 31, kernel_size = 7, method=diff_method)
#                                 fits.HDUList([fits.PrimaryHDU(Difference_frame_ext)]).writeto(gallery+'Difference_image_temp.fits',overwrite=True)
                                Difference_frame = Difference_frame_ext[low_ext*1024:low_ext*1024+1024+2*overlap_width,:]
                                science_frame_ = science_frame_ext[low_ext*1024:low_ext*1024+1024+2*overlap_width,:]
                                ins = TransiSearch(science_frame_, opener_(path1).view(FunArray)[m-overlap_width:m+1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], -Difference_frame, selection_thresh=selection_thresh, overlap_width=overlap_width, flag=show_PyLMT, detection_threshold = detection_threshold, classification_threshold = classification_threshold, sensitive_mode = False, sensitivity = sensitivity)

                            except (ValueError, TypeError) as vte:
                                extend_size_delta = extend_size + delta_extend_size
                                low_ext = min(abs((m-Dec_min*1024)//1024),extend_size_delta)
                                up_ext = min(abs(((m+1024)-RA_span*1024)//1024),extend_size_delta)
                                low_ext = abs(extend_size_delta-up_ext)+low_ext
                                up_ext = abs(extend_size_delta-low_ext)+up_ext
                                try:
                                    peak_thresh = peak_thresh_
                                    Difference_frame_ext, science_frame_ext = subtraction(opener_(path1).view(FunArray)[m-low_ext*1024-overlap_width:m+1024+up_ext*1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], opener_(gallery+'Science_image.fits').view(FunArray)[m-low_ext*1024-overlap_width:m+1024+up_ext*1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], peak_thresh = peak_thresh, background_grid_size = background_grid_size, align_images = realign, n_stamps = 5, stamp_size = 31, kernel_size = 7, method=diff_method)
#                                     fits.HDUList([fits.PrimaryHDU(Difference_frame_ext)]).writeto(gallery+'Difference_image_temp.fits',overwrite=True)
                                    Difference_frame = Difference_frame_ext[low_ext*1024:low_ext*1024+1024+2*overlap_width,:]
                                    science_frame_ = science_frame_ext[low_ext*1024:low_ext*1024+1024+2*overlap_width,:]
                                    ins = TransiSearch(science_frame_, opener_(path1).view(FunArray)[m-overlap_width:m+1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], -Difference_frame, selection_thresh=selection_thresh, overlap_width=overlap_width, flag=show_PyLMT, detection_threshold = detection_threshold, classification_threshold = classification_threshold, sensitive_mode = False, sensitivity = sensitivity)

                                except (ValueError, TypeError) as vte:
                                    print('Not enough sources found for subtraction! reducing peak threshold by '+str(delta_peak_thresh)+' counts')
                                    peak_thresh = peak_thresh_ - delta_peak_thresh
                                    try:
                                        Difference_frame_ext, science_frame_ext = subtraction(opener_(path1).view(FunArray)[m-low_ext*1024-overlap_width:m+1024+up_ext*1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], opener_(gallery+'Science_image.fits').view(FunArray)[m-low_ext*1024-overlap_width:m+1024+up_ext*1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], peak_thresh = peak_thresh, background_grid_size = background_grid_size, align_images = realign, n_stamps = 5, stamp_size = 31, kernel_size = 7, method=diff_method)
#                                         fits.HDUList([fits.PrimaryHDU(Difference_frame_ext)]).writeto(gallery+'Difference_image_temp.fits',overwrite=True)
                                        Difference_frame = Difference_frame_ext[low_ext*1024:low_ext*1024+1024+2*overlap_width,:]
                                        science_frame_ = science_frame_ext[low_ext*1024:low_ext*1024+1024+2*overlap_width,:]
                                        ins = TransiSearch(science_frame_, opener_(path1).view(FunArray)[m-overlap_width:m+1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], -Difference_frame, selection_thresh=selection_thresh, overlap_width=overlap_width, flag=show_PyLMT, detection_threshold = detection_threshold, classification_threshold = classification_threshold, sensitive_mode = False, sensitivity = sensitivity)

                                    except (ValueError, TypeError) as vte:
                                        print('Still not enough sources found for subtraction! reducing peak threshold further by '+str(2*delta_peak_thresh)+' counts')
                                        peak_thresh = peak_thresh_ - 2*delta_peak_thresh
                                        try:
                                            Difference_frame_ext, science_frame_ext = subtraction(opener_(path1).view(FunArray)[m-low_ext*1024-overlap_width:m+1024+up_ext*1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], opener_(gallery+'Science_image.fits').view(FunArray)[m-low_ext*1024-overlap_width:m+1024+up_ext*1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], peak_thresh = peak_thresh, background_grid_size = background_grid_size, align_images = realign, n_stamps = 5, stamp_size = 31, kernel_size = 7, method=diff_method)
#                                             fits.HDUList([fits.PrimaryHDU(Difference_frame_ext)]).writeto(gallery+'Difference_image_temp.fits',overwrite=True)
                                            Difference_frame = Difference_frame_ext[low_ext*1024:low_ext*1024+1024+2*overlap_width,:]
                                            science_frame_ = science_frame_ext[low_ext*1024:low_ext*1024+1024+2*overlap_width,:]
                                            ins = TransiSearch(science_frame_, opener_(path1).view(FunArray)[m-overlap_width:m+1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], -Difference_frame, selection_thresh=selection_thresh, overlap_width=overlap_width, flag=show_PyLMT, detection_threshold = detection_threshold, classification_threshold = classification_threshold, sensitive_mode = False, sensitivity = sensitivity)

                                        except (ValueError, TypeError) as vte:
                                            print('Still not enough sources found for subtraction for section ['+str(m)+':'+str(m+1024)+','+str((k-1)*1024)+':'+str(k*1024)+']. Passing on to new section.')
                                            continue

                            ins = list(ins)

                            if show_PyLMT == True:
                                print('no. of candidates in section ['+str(m)+':'+str(m+1024)+','+str((k-1)*1024)+':'+str(k*1024)+'] =', len(ins[4]))

                            local_coordinates = ins[0]

                            if (len(ins[4]) == 0):
                                if print_images == True and show_PyLMT == True:
                                    print_regions([((),())], opener_(path1).view(FunArray)[m-overlap_width:m+1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], science_frame, -Difference_frame, overlap_width=overlap_width)

                                print('reference frame path :',path1)
                                print('science frame path :', path2)

                            elif (a > len(ins[4]) > 0):
                                ins[0] = [(x+(k-1)*1024,y+m) for (x,y) in ins[0]]   # to transform from local coord to full frame coord
                                columns = 5

                                if show_PyLMT == True:
                                    print('Difference cutout(s):')
                                    print_cutouts(ins[3])


                                    print('Science cutout(s):')
                                    print_cutouts(ins[1])


                                    print('Reference cutout(s):')
                                    print_cutouts(ins[2])
                                    wcs_ = [wcs_convert(w,x,y) for (x,y) in ins[0]] # Calculate wcs coord from x-y coord
            #                         candidate.append((ins[0],wcs_,ins[5],ins[6],path1,path2))

                                    print('x-y coordinates(wrt.reference) :',ins[0])
                                    print('WCS coordinates :',wcs_)
                                    print('peak value(s) :',ins[5])
                                    print('flux :',ins[6])                                  # output required results
                                    print('confidence score(s) :',ins[4])
                                    if print_images == True:
                                        print_regions(local_coordinates, opener_(path1).view(FunArray)[m-overlap_width:m+1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], science_frame, -Difference_frame, overlap_width=overlap_width)

                                    if show_PyLMT == True:
                                        print('reference frame path :',path1)
                                        print('science frame path :', path2)

                                wcs_ = [wcs_convert(w,x,y) for (x,y) in ins[0]] # Calculate wcs coord from x-y coord
                                candidate.append((ins[0],wcs_,ins[5],ins[6],path1,path2))
                                candidate_nov.append((ins[0],wcs_,ins[5],ins[6],path1,path2,ins[4]))

                            elif (b > len(ins[4]) >= a):

        #                         print('too many to print. Only printing first few!')
                                ins[0] = [(x+(k-1)*1024,y+m) for (x,y) in ins[0]]     # to transform from local coord to full frame coord

                                if show_PyLMT == True:
                                    print('too many to print. Only printing first few!')
                                    print('Difference cutout(s):')
                                    print_cutouts_lim(ins[3])


                                    print('Science cutout(s):')
                                    print_cutouts_lim(ins[1])


                                    print('Reference cutout(s):')
                                    print_cutouts_lim(ins[2])
                                    wcs_ = [wcs_convert(w,x,y) for (x,y) in ins[0]] # Calculate wcs coord from x-y coord
            #                         candidate.append((ins[0],wcs_,ins[5],ins[6],path1,path2))

                                    print('x-y coordinates(wrt.reference) :',ins[0])
                                    print('WCS coordinates :',wcs_)
                                    print('peak value(s) :',ins[5])
                                    print('flux :',ins[6])                                   # output required results
                                    print('confidence score(s) :',ins[4])
                                    if print_images == True:
                                        print_regions(local_coordinates, opener_(path1).view(FunArray)[m-overlap_width:m+1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], science_frame, -Difference_frame, overlap_width=overlap_width)

                                    if show_PyLMT == True:
                                        print('reference frame path :',path1)
                                        print('science frame path :', path2)

                                wcs_ = [wcs_convert(w,x,y) for (x,y) in ins[0]] # Calculate wcs coord from x-y coord
                                candidate.append((ins[0],wcs_,ins[5],ins[6],path1,path2))
                                candidate_nov.append((ins[0],wcs_,ins[5],ins[6],path1,path2,ins[4]))

                            elif (len(ins[4]) >= b):     ###$$$$$#####
                                print('Again subtraction was not performed well for section ['+str(m)+':'+str(m+1024)+','+str((k-1)*1024)+':'+str(k*1024)+'], '+str(len(ins[4]))+' candidates were detected. Interchanging science and reference images and setting over-detection sensitivity limit.')
                                if over_detection_exit:
                                    od_flag += 1
                                science_frame = opener_(gallery+'Science_image.fits').view(FunArray)[m-overlap_width:m+1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width]  
                                # Series of steps below performs image subtraction. if peak_thresh is too high, it is reduced subsequently
                                try:
                                    peak_thresh = peak_thresh_
                                    Difference_frame_ext, science_frame_ext = subtraction(opener_(path1).view(FunArray)[m-low_ext*1024-overlap_width:m+1024+up_ext*1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], opener_(gallery+'Science_image.fits').view(FunArray)[m-low_ext*1024-overlap_width:m+1024+up_ext*1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], peak_thresh = peak_thresh, background_grid_size = background_grid_size, align_images = realign, n_stamps = 5, stamp_size = 31, kernel_size = 7, method=diff_method)
#                                     fits.HDUList([fits.PrimaryHDU(Difference_frame_ext)]).writeto(gallery+'Difference_image_temp.fits',overwrite=True)
                                    Difference_frame = Difference_frame_ext[low_ext*1024:low_ext*1024+1024+2*overlap_width,:]
                                    science_frame_ = science_frame_ext[low_ext*1024:low_ext*1024+1024+2*overlap_width,:]
                                    ins = TransiSearch(science_frame_, opener_(path1).view(FunArray)[m-overlap_width:m+1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], -Difference_frame, selection_thresh=selection_thresh, overlap_width=overlap_width, flag=show_PyLMT, detection_threshold = detection_threshold, classification_threshold = classification_threshold, sensitive_mode = False, sensitivity = sensitivity)

                                except (ValueError, TypeError) as vte:
                                    extend_size_delta = extend_size + delta_extend_size
                                    low_ext = min(abs((m-Dec_min*1024)//1024),extend_size_delta)
                                    up_ext = min(abs(((m+1024)-RA_span*1024)//1024),extend_size_delta)
                                    low_ext = abs(extend_size_delta-up_ext)+low_ext
                                    up_ext = abs(extend_size_delta-low_ext)+up_ext
                                    try:
                                        peak_thresh = peak_thresh_
                                        Difference_frame_ext, science_frame_ext = subtraction(opener_(path1).view(FunArray)[m-low_ext*1024-overlap_width:m+1024+up_ext*1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], opener_(gallery+'Science_image.fits').view(FunArray)[m-low_ext*1024-overlap_width:m+1024+up_ext*1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], peak_thresh = peak_thresh, background_grid_size = background_grid_size, align_images = realign, n_stamps = 5, stamp_size = 31, kernel_size = 7, method=diff_method)
#                                         fits.HDUList([fits.PrimaryHDU(Difference_frame_ext)]).writeto(gallery+'Difference_image_temp.fits',overwrite=True)
                                        Difference_frame = Difference_frame_ext[low_ext*1024:low_ext*1024+1024+2*overlap_width,:]
                                        science_frame_ = science_frame_ext[low_ext*1024:low_ext*1024+1024+2*overlap_width,:]
                                        ins = TransiSearch(science_frame_, opener_(path1).view(FunArray)[m-overlap_width:m+1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], -Difference_frame, selection_thresh=selection_thresh, overlap_width=overlap_width, flag=show_PyLMT, detection_threshold = detection_threshold, classification_threshold = classification_threshold, sensitive_mode = False, sensitivity = sensitivity)

                                    except (ValueError, TypeError) as vte:
                                        print('Not enough sources found for subtraction! reducing peak threshold by '+str(delta_peak_thresh)+' counts')
                                        peak_thresh = peak_thresh_ - delta_peak_thresh
                                        try:
                                            Difference_frame_ext, science_frame_ext = subtraction(opener_(path1).view(FunArray)[m-low_ext*1024-overlap_width:m+1024+up_ext*1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], opener_(gallery+'Science_image.fits').view(FunArray)[m-low_ext*1024-overlap_width:m+1024+up_ext*1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], peak_thresh = peak_thresh, background_grid_size = background_grid_size, align_images = realign, n_stamps = 5, stamp_size = 31, kernel_size = 7, method=diff_method)
#                                             fits.HDUList([fits.PrimaryHDU(Difference_frame_ext)]).writeto(gallery+'Difference_image_temp.fits',overwrite=True)
                                            Difference_frame = Difference_frame_ext[low_ext*1024:low_ext*1024+1024+2*overlap_width,:]
                                            science_frame_ = science_frame_ext[low_ext*1024:low_ext*1024+1024+2*overlap_width,:]
                                            ins = TransiSearch(science_frame_, opener_(path1).view(FunArray)[m-overlap_width:m+1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], -Difference_frame, selection_thresh=selection_thresh, overlap_width=overlap_width, flag=show_PyLMT, detection_threshold = detection_threshold, classification_threshold = classification_threshold, sensitive_mode = False, sensitivity = sensitivity)

                                        except (ValueError, TypeError) as vte:
                                            print('Still not enough sources found for subtraction! reducing peak threshold further by '+str(2*delta_peak_thresh)+' counts')
                                            peak_thresh = peak_thresh - 2*delta_peak_thresh
                                            try:
                                                Difference_frame_ext, science_frame_ext = subtraction(opener_(path1).view(FunArray)[m-low_ext*1024-overlap_width:m+1024+up_ext*1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], opener_(gallery+'Science_image.fits').view(FunArray)[m-low_ext*1024-overlap_width:m+1024+up_ext*1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], peak_thresh = peak_thresh, background_grid_size = background_grid_size, align_images = realign, n_stamps = 5, stamp_size = 31, kernel_size = 7, method=diff_method)
#                                                 fits.HDUList([fits.PrimaryHDU(Difference_frame_ext)]).writeto(gallery+'Difference_image_temp.fits',overwrite=True)
                                                Difference_frame = Difference_frame_ext[low_ext*1024:low_ext*1024+1024+2*overlap_width,:]
                                                science_frame_ = science_frame_ext[low_ext*1024:low_ext*1024+1024+2*overlap_width,:]
                                                ins = TransiSearch(science_frame_, opener_(path1).view(FunArray)[m-overlap_width:m+1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], -Difference_frame, selection_thresh=selection_thresh, overlap_width=overlap_width, flag=show_PyLMT, detection_threshold = detection_threshold, classification_threshold = classification_threshold, sensitive_mode = False, sensitivity = sensitivity)

                                            except (ValueError, TypeError) as vte:
                                                print('Still not enough sources found for subtraction for section ['+str(m)+':'+str(m+1024)+','+str((k-1)*1024)+':'+str(k*1024)+']. Passing on to new section.')
                                                continue

                                ins = list(ins)

                                if show_PyLMT == True:
                                    print('no. of candidates in section ['+str(m)+':'+str(m+1024)+','+str((k-1)*1024)+':'+str(k*1024)+'] =', len(ins[4]))

                                local_coordinates = ins[0]

                                if (len(ins[4]) == 0):
                                    if print_images == True and show_PyLMT == True:
                                        print_regions([((),())], opener_(path1).view(FunArray)[m-overlap_width:m+1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], science_frame, -Difference_frame, overlap_width=overlap_width)

                                    print('reference frame path :',path1)
                                    print('science frame path :', path2)

                                elif (a > len(ins[4]) > 0):
                                    ins[0] = [(x+(k-1)*1024,y+m) for (x,y) in ins[0]]   # to transform from local coord to full frame coord
                                    columns = 5

                                    if show_PyLMT == True:
                                        print('Difference cutout(s):')
                                        print_cutouts(ins[3])


                                        print('Science cutout(s):')
                                        print_cutouts(ins[1])


                                        print('Reference cutout(s):')
                                        print_cutouts(ins[2])
                                        wcs_ = [wcs_convert(w,x,y) for (x,y) in ins[0]] # Calculate wcs coord from x-y coord
                #                         candidate.append((ins[0],wcs_,ins[5],ins[6],path1,path2))

                                        print('x-y coordinates(wrt.reference) :',ins[0])
                                        print('WCS coordinates :',wcs_)
                                        print('peak value(s) :',ins[5])
                                        print('flux :',ins[6])                                  # output required results
                                        print('confidence score(s) :',ins[4])
                                        if print_images == True:
                                            print_regions(local_coordinates, opener_(path1).view(FunArray)[m-overlap_width:m+1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], science_frame, -Difference_frame, overlap_width=overlap_width)

                                        if show_PyLMT == True:
                                            print('reference frame path :',path1)
                                            print('science frame path :', path2)

                                    wcs_ = [wcs_convert(w,x,y) for (x,y) in ins[0]] # Calculate wcs coord from x-y coord
                                    candidate.append((ins[0],wcs_,ins[5],ins[6],path1,path2))
                                    candidate_nov.append((ins[0],wcs_,ins[5],ins[6],path1,path2,ins[4]))

                                elif (b_ > len(ins[4]) >= a):

            #                         print('too many to print. Only printing first few!')
                                    ins[0] = [(x+(k-1)*1024,y+m) for (x,y) in ins[0]]     # to transform from local coord to full frame coord

                                    if show_PyLMT == True:
                                        print('too many to print. Only printing first few!')
                                        print('Difference cutout(s):')
                                        print_cutouts_lim(ins[3])


                                        print('Science cutout(s):')
                                        print_cutouts_lim(ins[1])


                                        print('Reference cutout(s):')
                                        print_cutouts_lim(ins[2])
                                        wcs_ = [wcs_convert(w,x,y) for (x,y) in ins[0]] # Calculate wcs coord from x-y coord
                #                         candidate.append((ins[0],wcs_,ins[5],ins[6],path1,path2))

                                        print('x-y coordinates(wrt.reference) :',ins[0])
                                        print('WCS coordinates :',wcs_)
                                        print('peak value(s) :',ins[5])
                                        print('flux :',ins[6])                                   # output required results
                                        print('confidence score(s) :',ins[4])
                                        if print_images == True:
                                            print_regions(local_coordinates, opener_(path1).view(FunArray)[m-overlap_width:m+1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], science_frame, -Difference_frame, overlap_width=overlap_width)

                                        if show_PyLMT == True:
                                            print('reference frame path :',path1)
                                            print('science frame path :', path2)

                                    wcs_ = [wcs_convert(w,x,y) for (x,y) in ins[0]] # Calculate wcs coord from x-y coord
                                    candidate.append((ins[0],wcs_,ins[5],ins[6],path1,path2))
                                    candidate_nov.append((ins[0],wcs_,ins[5],ins[6],path1,path2,ins[4]))

                                elif (len(ins[4]) >= b_):
                                    print('subtraction was still not performed well. '+str(len(ins[4]))+' candidates were found. Passing on to next region')
                                    if print_images == True and show_PyLMT == True:
                                        print_regions(local_coordinates, opener_(path1).view(FunArray)[m-overlap_width:m+1024+overlap_width, (k-1)*1024-overlap_width:k*1024+overlap_width], science_frame, -Difference_frame, overlap_width=overlap_width)

                                    if show_PyLMT == True:
                                        print('reference frame path :',path1)
                                        print('science frame path :', path2)
                        fits.HDUList([fits.PrimaryHDU(Difference_frame.astype('>f4'))]).writeto(diff_path+'DiffIm_S_'+path2.split('/')[-1]+'_R_'+path1.split('/')[-1]+'_'+str(m+512)+'_'+str(k*1024-512)+'.fits',overwrite=True)
                        
                candidate_global.append(candidate)     #####$$$$$$#####
                print('Entering NovaNet') if print_checkpoints else None
                extend_size_to_use = extend_size_delta if 'extend_size_delta' in locals() else extend_size
                NovaNet(candidate_nov, ref_path = path1, aligned_sci_path = gallery+'Science_image.fits', peak_thresh = peak_thresh, outpath=outpath, archive_path=archive_path, filtered_archive_path=filtered_archive_path, background_grid_size=background_grid_size, show_extragalactic=show_extragalactic, show_stellar=show_stellar, show_asteroids=show_asteroids, advanced_filtering=advanced_filtering, over_detection_exit=over_detection_exit, print_checkpoints = print_checkpoints, wcs_h=w, header=header_(path2), path1=path1, path2=path2, extend_size=extend_size_to_use, RA_span=RA_span, Dec_min=Dec_min, diff_method=diff_method)
                print('Exited NovaNet') if print_checkpoints else None
                with open(os.path.join(outpath,'temp_file_list.json'), 'w') as json_file:
                    json.dump(processed_files, json_file)
                del ins, science_frame, candidate
                _ = gc.collect()
        time.sleep(1)
        if (time.time() - start)/3600 >= hr_limit:
            os.remove(os.path.join(outpath,'temp_file_list.json'))
            break
    def flatten(l):
        return [item for sublist in l for item in sublist]
##    
    return flatten(candidate_global)
