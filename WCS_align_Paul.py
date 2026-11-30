import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import FK5
from scipy.ndimage import shift
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.stats import sigma_clipped_stats
import re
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

from scipy.optimize import OptimizeWarning
from photutils.detection.peakfinder import NoDetectionsWarning
import warnings
warnings.filterwarnings(action='ignore', category=OptimizeWarning, module='scipy')
warnings.filterwarnings(action='ignore', category=NoDetectionsWarning, module='photutils')
warnings.filterwarnings(action='ignore', category=RuntimeWarning, module='scipy')

def Align(ref_path, sci_path):
    
    # Open FITS files and extract header information
    ref_header = fits.open(ref_path)[0].header
    sci_header = fits.open(sci_path)[0].header
    
    w_sci = WCS(sci_header)
    w_ref = WCS(ref_header)

    RA_ref, Dec_ref = w_ref.pixel_to_world(2048, 2048).transform_to(FK5(equinox='J2000')).ra, w_ref.pixel_to_world(2048, 2048).transform_to(FK5(equinox='J2000')).dec
 

    def dms_to_arcsec(string_):
        str_D, str_M, str_S = re.findall(r'\d+\.\d+|\d+', str(string_) )
        return [str_D, str_M, str_S]


    ra_dms = dms_to_arcsec(RA_ref)
    dec_dms = dms_to_arcsec(Dec_ref)

    ra_decimal = float(ra_dms[0]) + float(ra_dms[1])/60 + float(ra_dms[2])/3600
    dec_decimal = float(dec_dms[0]) + float(dec_dms[1])/60 + float(dec_dms[2])/3600

    # Create a SkyCoord object
    sky_coord = SkyCoord(ra=ra_decimal*u.deg, dec=dec_decimal*u.deg, frame="icrs")

    # Convert celestial coordinates to pixel coordinates
    pixel_coords = w_sci.world_to_pixel(sky_coord)
    delta_y = pixel_coords[1] - 2048
    delta_x = pixel_coords[0] - 2048

    # Align the image using scipy.ndimage.shift
    frame = fits.open(sci_path)[0].data
    
    mean, median, std = sigma_clipped_stats(frame)
    frame_aligned = shift(frame, (-delta_y, -delta_x), cval=median, order=0)
     
#     fine_delta_x, fine_delta_y = finetune(frame_aligned, fits.open(ref_path)[0].data)
#     fine_aligned = shift(frame_aligned, (-fine_delta_y, -fine_delta_x), cval=median)
#     del frame_aligned

    return frame_aligned, delta_y, delta_x

def finetune(science_img, reference_img, peak_thresh):
    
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
    
    def remove_background(image, background_thresh=5, background_grid_size=(1051,1051)):
        sigma_clip = SigmaClip(sigma = background_thresh)
        bkg_estimator = MedianBackground()
        bkg = Background2D(image, background_grid_size, filter_size=(3, 3), sigma_clip=sigma_clip, bkg_estimator=bkg_estimator)
        return_image = image - bkg.background
        return return_image
    
    def Stars_pos(data, peak_thresh):            # Returns position of stars
        from photutils.detection import find_peaks
        peaks_tbl = find_peaks(data, threshold=peak_thresh, box_size = 11)  
        peaks_tbl['peak_value'].info.format = '%.8g'  # for consistent table output  
        #print(peaks_tbl)
        stamp_size = 31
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
        
    def Shift(data_sci, data_ref, stars_tbl):          # Returns images of stars given position table
        delta_x = []
        delta_y = []
        count = 0
        stamp_size=31
        for coordinates in stars_tbl:
            try:
                image_cropped_sci = data_sci[(coordinates[1]-math.floor(stamp_size/2)):(coordinates[1]+math.floor(stamp_size/2)+1),(coordinates[0]-math.floor(stamp_size/2)):(coordinates[0]+math.floor(stamp_size/2))+1]
                image_cropped_ref = data_ref[(coordinates[1]-math.floor(stamp_size/2)):(coordinates[1]+math.floor(stamp_size/2)+1),(coordinates[0]-math.floor(stamp_size/2)):(coordinates[0]+math.floor(stamp_size/2))+1]
                try:
                    amp_s, sigma_x_s, sigma_y_s = Gaussian_parameters(image_cropped_sci)
                    amp_r, sigma_x_r, sigma_y_r = Gaussian_parameters(image_cropped_ref)
                except Exception as e:
                    continue
#                 print(sigma_x_s, sigma_y_s, sigma_x_r, sigma_y_r)
                if (7 > sigma_x_s > 1.5) and (0.5 < (sigma_x_s/sigma_y_s) < 1.5) and (0 < np.max(image_cropped_sci) < 60000) and (7 > sigma_x_r > 1.5) and (0.5 < (sigma_x_r/sigma_y_r) < 1.5) and (0 < np.max(image_cropped_ref) < 60000):   
                    count += 1
                    delta_x.append(np.median(np.where(image_cropped_sci == np.max(image_cropped_sci))[1]) - np.median(np.where(image_cropped_ref == np.max(image_cropped_ref))[1]))
                    delta_y.append(np.median(np.where(image_cropped_sci == np.max(image_cropped_sci))[0]) - np.median(np.where(image_cropped_ref == np.max(image_cropped_ref))[0]))
                if count > 21:
                    break
            except Exception as e:
                print(e)
                continue
        return np.median(delta_x), np.median(delta_y)
    
    reference_img = remove_background(reference_img)
    science_img = remove_background(science_img)    
    table_science_ordered = Stars_pos(reference_img, peak_thresh)
    table_science = np.random.permutation(table_science_ordered)
    delta_x, delta_y = Shift(science_img, reference_img, table_science)
    return delta_x, delta_y
