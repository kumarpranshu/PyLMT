import numpy as np
import keras
import tensorflow as tf
from photutils.detection import find_peaks
import math
from astropy.stats import sigma_clipped_stats
from photutils.aperture import CircularAperture
from photutils.aperture import aperture_photometry
import scipy
import scipy.optimize as opt
from scipy.ndimage import rotate
from scipy.signal import medfilt2d
from keras import backend as K
import gc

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
    
def Image_preprocess(img):
    img = img.astype('float32')
    mean = np.mean(img)
    std = np.std(img)
    img_std = (img - mean)/std
    return np.reshape(img_std,(1,31,31,1))
    
def Gaussian(xy, amp, sigma_x, sigma_y, x0, y0, offset):
    (x, y) = xy
    N = amp*np.exp(-((1/(2*sigma_x**2))*(x-x0*np.ones((y.shape[0],x.shape[1])))**2 + (1/(2*sigma_y**2))*(y - y0*np.ones((y.shape[0],x.shape[1])))**2)) + offset
    return N.ravel()

def Gaussian_parameters(img):
    x = np.linspace(0, img.shape[1], img.shape[1])
    y = np.linspace(0, img.shape[0], img.shape[0])
    x, y = np.meshgrid(x, y)
    xy = (x, y)
    initial_guess = (1,5,5,img.shape[1]/2,img.shape[0]/2,0)
    popt, pcov = opt.curve_fit(Gaussian, xy, img.ravel(), p0=initial_guess, bounds = ((0.5, 0.5,0.5, 0.4*img.shape[1], 0.4*img.shape[0], -3000),(65000,15,15,0.6*img.shape[1], 0.6*img.shape[0], 3000)))
    amp, sigma_x, sigma_y, x0, y0, offset = popt[0], popt[1], popt[2], popt[3], popt[4], popt[5]
    return amp, sigma_x, sigma_y


def Stars_pos(data, peak_thresh):
    peaks_tbl = find_peaks(data, threshold=peak_thresh, box_size = 11)
    return peaks_tbl

def flux_count(img):
    positions = [(math.floor(51/2),math.floor(51/2))]
    aperture = CircularAperture(positions, r=math.floor(21/2))
    phot_table_science = aperture_photometry(img, aperture)
    phot_table_science['aperture_sum'].info.format = '%.8g'  # for consistent table output
    flux_i = np.sum(phot_table_science['aperture_sum'].data)
    return flux_i


def TransiSearch(image_data_science, image_data_reference, image_data_difference, kernel_size= 31, selection_thresh = (30000, 30000, 2, 6), overlap_width=15, flag=1, detection_threshold = 5, classification_threshold = 0.5, sensitivity = 1.5, sensitive_mode = False):
	
    (amp_s_up, amp_r_up, sigma_c_low, sigma_c_up) = selection_thresh
    
    mean, median, std = sigma_clipped_stats(image_data_difference)
    peak_thresh = mean + detection_threshold*std
    if peak_thresh > 70:                               # Adaptive thresholding
        peak_thresh = mean + (detection_threshold-1)*std
    std_r = np.std(image_data_science,axis=1)
    std_c = np.std(image_data_science,axis=0)
    index_r = np.where(std_r > 0.01)
    index_c = np.where(std_c > 0.01)
    
#     peak_thresh = 25000
    if flag == 1:
        print('\ndetection_thresh=', peak_thresh)
    coordinate_table = Stars_pos(image_data_difference, peak_thresh)
    if flag == 1:
        print('no. of sources found =',len(coordinate_table))
    transient_coord = []
    transient_cand = []
    transient_sci = []
    transient_ref = []
    peak_count = []
    flux = []
    score = []
    ref_val_list = []
    
    image_data_science = image_data_science.view(FunArray)
    image_data_reference = image_data_reference.view(FunArray)
    image_data_difference = image_data_difference.view(FunArray)
    
    coordinate_table = [(x,y,peak_val) for (x,y,peak_val) in coordinate_table if (overlap_width < x < 1024+overlap_width) and (overlap_width < y < 1024+overlap_width) and (x in index_c[0]) and (y in index_r[0])]
    
    # We use one CNN with high recall to make prediction for non stellar sources, one with high precision for stellar sources and one for checking the reference cutout.
    
    model_hp = tf.keras.models.load_model('/home/ilmt/transient_detection/PyLMT/CNN_Models/model_71_sen.hdf5',compile=False)
    model_hp.compile(optimizer='adam', loss='binary_crossentropy', metrics= ['accuracy'])
    
    model_hr = tf.keras.models.load_model('/home/ilmt/transient_detection/PyLMT/CNN_Models/model_63_sen.hdf5',compile=False)
    model_hr.compile(optimizer='adam', loss='binary_crossentropy', metrics= ['accuracy'])
#     model_hr = tf.keras.models.load_model('/media/pranshu/UUI/ILMT/CNN Models/model_18.hdf5',compile=False)

    model_check = tf.keras.models.load_model('/home/ilmt/transient_detection/PyLMT/CNN_Models/Novanet-(31by31)-ver7.hdf5',compile=False)
    model_check.compile(optimizer='adam', loss='categorical_crossentropy', metrics= ['accuracy'])
    
    for coordinates in coordinate_table:
        
        difference_cropped_un = image_data_difference[(coordinates[1]-math.floor(kernel_size/2)):(coordinates[1]+math.floor(kernel_size/2)+1),(coordinates[0]-math.floor(kernel_size/2)):(coordinates[0]+math.floor(kernel_size/2)+1)]
        
        ref_check = image_data_reference[(coordinates[1]-math.floor(31/2)):(coordinates[1]+math.floor(31/2)+1),(coordinates[0]-math.floor(31/2)):(coordinates[0]+math.floor(31/2)+1)]
        
       
        ref_check = Image_preprocess(ref_check)
        ref_val = model_check(ref_check).numpy()         # 'background check' of reference cutout
       
        norm = np.std(difference_cropped_un)                # Image preprocessing for R/B classifier
        difference_cropped = np.reshape(((difference_cropped_un) / norm - np.mean((difference_cropped_un) / norm)).astype('float32'),(1,31,31,1))
        
        val = 0
        if np.max(-difference_cropped_un)>sensitivity*peak_thresh and np.argmax(ref_val)!=0:   # Less sensitive (high precision) network
            try:
                if sensitive_mode:
                    difference_cropped_denoised = medfilt2d(np.reshape(difference_cropped,(31,31)), 5)
                    difference_cropped_denoised = np.reshape(difference_cropped_denoised, (1,31,31,1))
                    difference_cutout = difference_cropped_denoised
                else:
                    difference_cutout = difference_cropped
                # classification score by the R/B model
                val = model_hp(difference_cutout).numpy()
            except Exception as e:
                  continue 

        elif np.max(-difference_cropped_un)<=sensitivity*peak_thresh and np.argmax(ref_val)!=0:  # More sensitive (high recall) network
            try:
                if sensitive_mode:
                    difference_cropped_denoised = medfilt2d(np.reshape(difference_cropped,(31,31)), 5)
                    difference_cropped_denoised = np.reshape(difference_cropped_denoised, (1,31,31,1))
                    difference_cutout = difference_cropped_denoised
                else:
                    difference_cutout = difference_cropped
                # classification score by the R/B model
                val = model_hr(difference_cutout).numpy()
            except Exception as e:
                  continue
                    
        elif np.argmax(ref_val)==0:
            try:
                if sensitive_mode:
                    difference_cropped_denoised = medfilt2d(np.reshape(difference_cropped,(31,31)), 5)
                    difference_cropped_denoised = np.reshape(difference_cropped_denoised, (1,31,31,1))
                    difference_cutout = difference_cropped_denoised
                else:
                    difference_cutout = difference_cropped
                # classification score by the R/B model
                val = model_hr(difference_cutout).numpy()
            except Exception as e:
                  continue

        if val > classification_threshold:                                                  # Val conditioning
                cand_cropped = image_data_difference[(coordinates[1]-math.floor(51/2)):(coordinates[1]+math.floor(51/2)+1),(coordinates[0]-math.floor(51/2)):(coordinates[0]+math.floor(51/2)+1)]
                cand_cropped_rot = image_data_difference[(coordinates[1]-math.floor(101/2)):(coordinates[1]+math.floor(101/2)+1),(coordinates[0]-math.floor(101/2)):(coordinates[0]+math.floor(101/2)+1)]
                sci_cropped = image_data_science[(coordinates[1]-math.floor(51/2)):(coordinates[1]+math.floor(51/2)+1),(coordinates[0]-math.floor(51/2)):(coordinates[0]+math.floor(51/2)+1)]
                ref_cropped = image_data_reference[(coordinates[1]-math.floor(51/2)):(coordinates[1]+math.floor(51/2)+1),(coordinates[0]-math.floor(51/2)):(coordinates[0]+math.floor(51/2)+1)]
                
                try:
                    amp_s, sigma_s_x, sigma_s_y = Gaussian_parameters(sci_cropped)
                except RuntimeError as re:                                     # In case gaussian doesn't fit
                    amp_s = 5001
                    sigma_s_x = 5
                    sigma_s_y = 5
                try:
                    amp_r, sigma_r_x, sigma_r_y = Gaussian_parameters(ref_cropped)
                except RuntimeError as re:                                     # In case gaussian doesn't fit
                    amp_r = 5001
                    sigma_r_x = 5
                    sigma_r_y = 5
                try:
                    amp_c, sigma_c_x, sigma_c_y = Gaussian_parameters(cand_cropped)
                    amp_c_45, sigma_c_x_45, sigma_c_y_45 = Gaussian_parameters(rotate(cand_cropped_rot,angle=45)[46:97,46:97])
                    amp_c_315, sigma_c_x_315, sigma_c_y_315 = Gaussian_parameters(rotate(cand_cropped_rot,angle=-45)[46:97,46:97])
                except RuntimeError as re:                                     # In case gaussian doesn't fit
                    amp_c,amp_c_45,amp_c_315 = 5001,5001,5001
                    sigma_c_x,sigma_c_x_45,sigma_c_x_315 = 5,5,5
                    sigma_c_y,sigma_c_y_45,sigma_c_y_315 = 5,5,5
                    
                flux_i = flux_count(cand_cropped)
                
#                 if True:                
                if amp_s < amp_s_up and amp_r < amp_r_up and sigma_c_low < sigma_c_x < sigma_c_up and sigma_c_low < sigma_c_y < sigma_c_up and sigma_c_low < sigma_c_x_45 < sigma_c_up and sigma_c_low < sigma_c_y_45 < sigma_c_up and sigma_c_low < sigma_c_x_315 < sigma_c_up and sigma_c_low < sigma_c_y_315 < sigma_c_up and (0.2 < (sigma_c_x/sigma_c_y) < 2) and flux_i>1000:
#                     Threshold to reject obvious bad candidates
#                     print(amp_s, amp_r, sigma_c_x, sigma_c_y, sigma_c_x_45, sigma_c_y_45, sigma_c_x_315, sigma_c_y_315, (sigma_c_x/sigma_c_y), flux_i)
                    transient_coord.append([coordinates[0]-overlap_width, coordinates[1]-overlap_width])
                    transient_cand.append(cand_cropped)
                    transient_sci.append(sci_cropped)
                    transient_ref.append(ref_cropped)
                    peak_count.append(coordinates[2])
                    flux.append(flux_i)
                    score.append(np.sum(val))
    del model_hr, model_hp
    gc.collect()
    K.clear_session()
    return transient_coord, transient_sci, transient_ref, transient_cand, score, peak_count, flux
