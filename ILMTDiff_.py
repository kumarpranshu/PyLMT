import numpy as np
import scipy
from scipy import signal
import scipy.optimize as opt
from photutils.aperture import CircularAperture
from photutils.aperture import aperture_photometry
from astropy.stats import SigmaClip
from astropy.stats import sigma_clipped_stats
from photutils.background import Background2D, MedianBackground
import astroalign as aa
import random
import math
import time
from scipy.ndimage import shift
from WCS_align import finetune

from scipy.optimize import OptimizeWarning
from photutils.detection.peakfinder import NoDetectionsWarning
import warnings

warnings.filterwarnings(action='ignore', category=OptimizeWarning, module='scipy')
warnings.filterwarnings(action='ignore', category=NoDetectionsWarning, module='photutils')
warnings.filterwarnings(action='ignore', category=RuntimeWarning, module='scipy')

kernel = 17

def Alard_Lupton(xy, k01, k11, k21, k31, k41, k51, k61, k71, k81, k91, k02, k12, k22, k32, k42, k52, k62, k72, k82, k92, k03, k13, k23, k33, k43, k53, k63, k73, k83, k93, sigma_1, sigma_2, sigma_3, x0=15, y0=15): #Returns kernel for AL method
    (x, y) = xy
    x_0 = (x - x0*np.ones((kernel,kernel)))
    y_0 = (y - y0*np.ones((kernel,kernel)))
    x_1 = (x - x0*np.ones((kernel,kernel)))/sigma_1
    y_1 = (y - y0*np.ones((kernel,kernel)))/sigma_1
    x_2 = (x - x0*np.ones((kernel,kernel)))/sigma_2
    y_2 = (y - y0*np.ones((kernel,kernel)))/sigma_2
    x_3 = (x - x0*np.ones((kernel,kernel)))/sigma_3
    y_3 = (y - y0*np.ones((kernel,kernel)))/sigma_3
    Kernel = k01*np.exp(-(x_1**2 + y_1**2)) + k11*np.exp(-(x_1**2 + y_1**2))*x_0 + k21*np.exp(-(x_1**2 + y_1**2))*y_0 + k31*np.exp(-(x_1**2 + y_1**2))*x_0**2
    + k41*np.exp(-(x_1**2 + y_1**2))*y_0**2 + k51*np.exp(-(x_1**2 + y_1**2))*x_0*y_0 + k61*np.exp(-(x_1**2 + y_1**2))*x_0**3 + k71*np.exp(-(x_1**2 + y_1**2))*y_0**3
    + k81*np.exp(-(x_1**2 + y_1**2))*y_0*x_0**2 + k91*np.exp(-(x_1**2 + y_1**2))*x_0*y_0**2 + k02*np.exp(-(x_2**2 + y_2**2)) + k12*np.exp(-(x_2**2 + y_2**2))*x_0 + k22*np.exp(-(x_2**2 + y_2**2))*y_0 + k32*np.exp(-(x_2**2 + y_2**2))*x_0**2
    + k42*np.exp(-(x_2**2 + y_2**2))*y_0**2 + k52*np.exp(-(x_2**2 + y_2**2))*x_0*y_0 + k62*np.exp(-(x_2**2 + y_2**2))*x_0**3 + k72*np.exp(-(x_2**2 + y_2**2))*y_0**3
    + k82*np.exp(-(x_2**2 + y_2**2))*y_0*x_0**2 + k92*np.exp(-(x_2**2 + y_2**2))*x_0*y_0**2 + k03*np.exp(-(x_3**2 + y_3**2)) + k13*np.exp(-(x_3**2 + y_3**2))*x_0 + k23*np.exp(-(x_3**2 + y_3**2))*y_0 + k33*np.exp(-(x_3**2 + y_3**2))*x_0**2
    + k43*np.exp(-(x_3**2 + y_3**2))*y_0**2 + k53*np.exp(-(x_3**2 + y_3**2))*x_0*y_0 + k63*np.exp(-(x_3**2 + y_3**2))*x_0**3 + k73*np.exp(-(x_3**2 + y_3**2))*y_0**3
    + k83*np.exp(-(x_3**2 + y_3**2))*y_0*x_0**2 + k93*np.exp(-(x_3**2 + y_3**2))*x_0*y_0**2
    return Kernel

def Simple_Gaussian(xy, k0, k1, sigma_0, sigma_1, x0=15, y0=15): #Returns kernel for AL method
    (x, y) = xy
    x_0 = (x - x0*np.ones((kernel,kernel)))/sigma_0
    y_0 = (y - y0*np.ones((kernel,kernel)))/sigma_0
    x_1 = (x - x0*np.ones((kernel,kernel)))/sigma_1
    y_1 = (y - y0*np.ones((kernel,kernel)))/sigma_1
    Kernel = k0*np.exp(-(x_0**2 + y_0**2)) + k1*np.exp(-(x_1**2 + y_1**2))
    return Kernel

def Return_func_SG(params, stars_g, stars_b, pixel_noise):    #Function that is being optimized for AL method
    k0, k1, sigma_0, sigma_1 = params
    Diff = []
    x = np.linspace(0, kernel, kernel)
    y = np.linspace(0, kernel, kernel)
    x, y = np.meshgrid(x, y)
    xy = (x, y)
    Kernel = Simple_Gaussian(xy, k0, k1, sigma_0, sigma_1, x0=kernel/2, y0=kernel/2)
    for star_g, star_b in zip(stars_g, stars_b):
        diff = star_b - scipy.signal.fftconvolve(star_g, Kernel,  mode= 'same')
        Diff.append(diff)
    Diff = np.array(Diff)/pixel_noise
    return Diff.ravel()

def Return_func_AD(args, stars_g, stars_b, pixel_noise):        #Function that is being optimized for Bramich method
    Diff = []
#     arr1 = np.array(stars_g)
#     arr2 = np.array(stars_b)
    Kernel = np.array(list(args)).reshape(kernel, kernel)
    for star_g, star_b in zip(stars_g, stars_b):
        diff = star_b - scipy.signal.fftconvolve(star_g, Kernel,  mode= 'same')
        Diff.append(diff)
    Diff = np.array(Diff)/pixel_noise
    return Diff.ravel()


def Return_func_AL(params, stars_g, stars_b, pixel_noise):    #Function that is being optimized for AL method
    k01, k11, k21, k31, k41, k51, k61, k71, k81, k91, k02, k12, k22, k32, k42, k52, k62, k72, k82, k92, k03, k13, k23, k33, k43, k53, k63, k73, k83, k93, sigma_1, sigma_2, sigma_3 = params
    Diff = []
    x = np.linspace(0, kernel, kernel)
    y = np.linspace(0, kernel, kernel)
    x, y = np.meshgrid(x, y)
    xy = (x, y)
    Kernel = Alard_Lupton(xy, k01, k11, k21, k31, k41, k51, k61, k71, k81, k91, k02, k12, k22, k32, k42, k52, k62, k72, k82, k92, k03, k13, k23, k33, k43, k53, k63, k73, k83, k93, sigma_1, sigma_2, sigma_3, x0=kernel/2, y0=kernel/2)
    for star_g, star_b in zip(stars_g, stars_b):
        diff = star_b - scipy.signal.fftconvolve(star_g, Kernel,  mode= 'same')
        Diff.append(diff)
    Diff = np.array(Diff)/pixel_noise
    return Diff.ravel()

def subtraction(science_frame, reference_frame, align_images = True, background_thresh = 5, background_grid_size = (500, 500), diff_thresh = 3, sigma_thresh_low=1.5, sigma_thresh_up=7, diff_grid_size = (500, 500), kernel_size = 7, stamp_size=31 , peak_thresh=2500, method = 'Alard-Lupton', pixel_noise = None, detection_sigma=7, n_stamps=50, full_well_cap = 50000, isolated_stars = False, fine_align = True):
    global kernel
    kernel = kernel_size
    
    #print('starting fine alignment')
    if fine_align:
        mean, median, std = sigma_clipped_stats(science_frame)
        del_x, del_y = finetune(science_frame, reference_frame, peak_thresh)
        science_frame = shift(science_frame, (-del_y, -del_x), cval=median, order=0)
    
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
    
    def remove_background(image, background_thresh, background_grid_size):
        sigma_clip = SigmaClip(sigma = background_thresh)
        bkg_estimator = MedianBackground()       
        bkg = Background2D(image, background_grid_size, filter_size=(3, 3), sigma_clip=sigma_clip, bkg_estimator=bkg_estimator)
        return_image = image - bkg.background
        return return_image
    
    def Photometric_flux_factor(coordinate_table, science_image, reference_image, peak_thresh=peak_thresh):  #Returns flux correction factor
        flux_factor = []
        count = 0
        for coordinates in coordinate_table:
            science_image_cropped = science_image[(coordinates[1]-math.floor(stamp_size/2)):(coordinates[1]+math.floor(stamp_size/2)),(coordinates[0]-math.floor(stamp_size/2)):(coordinates[0]+math.floor(stamp_size/2))]      
            positions = [(math.floor(stamp_size/2),math.floor(stamp_size/2))]
            aperture = CircularAperture(positions, r=math.floor(stamp_size/2))
            phot_table_science = aperture_photometry(science_image_cropped, aperture)
            phot_table_science['aperture_sum'].info.format = '%.8g'  # for consistent table output
            flux_i_science = np.sum(phot_table_science['aperture_sum'].data)
            
            reference_image_cropped = reference_image[(coordinates[1]-math.floor(stamp_size/2)):(coordinates[1]+math.floor(stamp_size/2)),(coordinates[0]-math.floor(stamp_size/2)):(coordinates[0]+math.floor(stamp_size/2))]      
            positions = [(math.floor(stamp_size/2),math.floor(stamp_size/2))]
            aperture = CircularAperture(positions, r=math.floor(stamp_size/2))
            phot_table_reference = aperture_photometry(reference_image_cropped, aperture)
            phot_table_reference['aperture_sum'].info.format = '%.8g'  # for consistent table output
            flux_i_reference = np.sum(phot_table_reference['aperture_sum'].data)
            try:
                amp_r, sigma_x_r, sigma_y_r = Gaussian_parameters(reference_image_cropped)
                amp_s, sigma_x_s, sigma_y_s = Gaussian_parameters(science_image_cropped)
                # checking for isolated star condition
                if isolated_stars == True:
                    tbl = Stars_pos(reference_image_cropped, 0.05*peak_thresh)
                    truth_val = (len(tbl)==1)
                elif isolated_stars == False:
                    truth_val = True
                # Applying selection cut    
                if (sigma_thresh_low<sigma_x_r<sigma_thresh_up) and (0.75 < sigma_x_r/sigma_y_r < 1.2) and truth_val:
                    flux_factor.append(flux_i_science/flux_i_reference)
                    count = count + 1
            except Exception as e:
                continue
            if count > n_stamps:
                break
        return np.median(flux_factor)
    
    def Stars_pos(data, peak_thresh):            # Returns position of stars
        from photutils.detection import find_peaks
        peaks_tbl = find_peaks(data, threshold=peak_thresh, box_size = 11)  
        peaks_tbl['peak_value'].info.format = '%.8g'  # for consistent table output  
        #print(peaks_tbl)
        size = stamp_size
        hsize = (size - 1) / 2
        x = peaks_tbl['x_peak']  
        y = peaks_tbl['y_peak']  
        mask = ((x > hsize) & (x < (data.shape[1] -1 - hsize)) & (y > hsize) & (y < (data.shape[0] -1 - hsize)))
        from astropy.table import Table
        stars_tbl = Table()
        stars_tbl['x'] = x[mask]  
        stars_tbl['y'] = y[mask]
        return stars_tbl
        
    def Stars(data_sci, data_ref, stars_tbl):          # Returns images of stars given position table
        stars_sci = []
        stars_ref = []
        for coordinates in stars_tbl:
            try:
                image_cropped_sci = data_sci[(coordinates[1]-math.floor(stamp_size/2)):(coordinates[1]+math.floor(stamp_size/2)+1),(coordinates[0]-math.floor(stamp_size/2)):(coordinates[0]+math.floor(stamp_size/2))+1]
                image_cropped_ref = data_ref[(coordinates[1]-math.floor(stamp_size/2)):(coordinates[1]+math.floor(stamp_size/2)+1),(coordinates[0]-math.floor(stamp_size/2)):(coordinates[0]+math.floor(stamp_size/2))+1]
                stars_sci.append(image_cropped_sci)
                stars_ref.append(image_cropped_ref)
            except Exception as e:
                continue
        return stars_sci, stars_ref
    
    image_data_reference = reference_frame
    image_data_science = science_frame
     #Remove median background from science and reference images
    image_data_science_subtracted = remove_background(image_data_science, background_thresh, background_grid_size)
    image_data_reference_subtracted = remove_background(image_data_reference,  background_thresh, background_grid_size)    
    if align_images == True:
        target = np.array(image_data_reference_subtracted, dtype="<f4")      #Align science and refernce frames
        source = np.array(image_data_science_subtracted, dtype="<f4")
        aligned_image_data_science_subtracted, footprint = aa.register(source, target, detection_sigma=detection_sigma)
    elif align_images == False:
        aligned_image_data_science_subtracted = image_data_science_subtracted
    
    table_science_ordered = Stars_pos(aligned_image_data_science_subtracted, peak_thresh)
    table_science = np.random.permutation(table_science_ordered)
    stars_aligned_science, stars_reference = Stars(aligned_image_data_science_subtracted, image_data_reference_subtracted, table_science)
    
    new_stars_science = []
    new_stars_reference = []
    count = 0
    for star_sci, star_ref in zip(stars_aligned_science, stars_reference):  #selecting stars for kernel generation
        try:
            amp_s, sigma_x_s, sigma_y_s = Gaussian_parameters(star_sci)
            amp_r, sigma_x_r, sigma_y_r = Gaussian_parameters(star_ref)
        except Exception as e:
            continue
            
#         import matplotlib.pyplot as plt
#         plt.imshow(star_sci)
#         plt.show()
#         plt.imshow(star_ref)
#         plt.show()
#         print(amp_s, sigma_x_s, sigma_y_s, amp_r, sigma_x_r, sigma_y_r)
            
        # checking for isolated star condition
        if isolated_stars == True:
            tbl = Stars_pos(star_ref, 0.05*peak_thresh)
            truth_val = (len(tbl)==1)
        elif isolated_stars == False:
            truth_val = True
        # Applying selection cut    
        if (sigma_thresh_up > sigma_x_s > sigma_thresh_low) and (0.5 < (sigma_x_s/sigma_y_s) < 1.5) and (0 < np.max(star_sci) < full_well_cap) and (sigma_thresh_up > sigma_x_r > sigma_thresh_low) and (0.5 < (sigma_x_r/sigma_y_r) < 1.5) and (0 < np.max(star_ref) < full_well_cap) and truth_val:                                          #criteria for stars making the cut
#             print(amp_s, np.max(star_sci), amp_r, np.max(star_ref))
            new_stars_science.append(star_sci)
            new_stars_reference.append(star_ref)
            count = count + 1
        if count > n_stamps:
            break

#     print('\nno. of stars found =', count)
    if count < 1:
        raise ValueError('No stars found! Try lowering the detection threshold')
        
    if pixel_noise == None:
        pixel_noise = sigma_clipped_stats(image_data_reference_subtracted)[2]    # computing the pixel noise of image
        
    Data = (new_stars_reference, new_stars_science, pixel_noise)
    
    if method == 'Double-Gaussian':
        initial_guess = np.array([1, 1, 1, 1])
        popt, pcov = opt.leastsq(func=Return_func_SG, x0=initial_guess, args=Data)
        k0, k1, sigma_0, sigma_1 = popt[0], popt[1], popt[2], popt[3]

        x = np.linspace(0, kernel_size, kernel_size)
        y = np.linspace(0, kernel_size, kernel_size)                      # Optimizing SG kernel
        x, y = np.meshgrid(x, y)
        xy = (x, y)

        Kernel = Simple_Gaussian(xy, k0, k1, sigma_0, sigma_1, x0=kernel_size/2, y0=kernel_size/2)
        
    
    elif method == 'Alard-Lupton':
        
        initial_guess = np.array([1]*33)
        popt, pcov = opt.leastsq(func=Return_func_AL, x0=initial_guess, args=Data)
        k01, k11, k21, k31, k41, k51, k61, k71, k81, k91, k02, k12, k22, k32, k42, k52, k62, k72, k82, k92, k03, k13, k23, k33, k43, k53, k63, k73, k83, k93, sigma_1, sigma_2, sigma_3 = popt

        x = np.linspace(0, kernel_size, kernel_size)
        y = np.linspace(0, kernel_size, kernel_size)                      # Optimizing AL kernel
        x, y = np.meshgrid(x, y)
        xy = (x, y)

        Kernel = Alard_Lupton(xy, k01, k11, k21, k31, k41, k51, k61, k71, k81, k91, k02, k12, k22, k32, k42, k52, k62, k72, k82, k92, k03, k13, k23, k33, k43, k53, k63, k73, k83, k93, sigma_1, sigma_2, sigma_3, x0=kernel_size/2, y0=kernel_size/2)
#         print('kernel optimized!')
        
    elif method == 'Bramich':
        
        initial_guess = np.array([1e-6]*(kernel_size**2))
        result = opt.least_squares(fun=Return_func_AD, x0=initial_guess, bounds=(0, math.inf), args=Data)   # Optimizing Bramich kernel
        Kernel = np.array(result.x).reshape(kernel_size,kernel_size)
#         print('kernel optimized!')
    
    reference_convolved = scipy.signal.fftconvolve(image_data_reference_subtracted, Kernel, mode = 'same')
#     reference_convolved_subtracted = remove_background(reference_convolved, background_thresh, background_grid_size)
    if align_images:
        try:
            target = np.array(reference_convolved_subtracted, dtype="<f4")
            source = np.array(aligned_image_data_science_subtracted, dtype="<f4")
            aligned_image_data_science_subtracted, footprint = aa.register(source, target, detection_sigma=detection_sigma)
        except Exception as e:
            pass
#     k = Photometric_flux_factor(table_science, aligned_image_data_science_subtracted, reference_convolved)
    Subtracted_frame = aligned_image_data_science_subtracted - reference_convolved
    if align_images:
        try:
            Subtracted_frame = remove_background(aligned_image_data_science_subtracted - reference_convolved,  background_thresh = diff_thresh, background_grid_size = diff_grid_size)
        except Exception as e:
            pass
    Kernel = Data = k = []
    return Subtracted_frame, aligned_image_data_science_subtracted

