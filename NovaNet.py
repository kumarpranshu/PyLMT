import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from ILMTDiff_ import subtraction
from astropy.stats import sigma_clipped_stats
from astropy import wcs
from astropy.coordinates import FK5
from astropy.io import fits
import math
from astroquery.imcce import Skybot
from astroquery.vizier import Vizier
from astroquery.simbad import Simbad
from astropy.coordinates import SkyCoord
from astropy.time import Time, TimeDelta
import astropy.units as u
from fpdf import FPDF
from zipfile import ZipFile
from PIL import Image
import os
import warnings
import requests
import re
import time
import signal
import signal

class TimeoutException(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutException("Function timed out")

Simbad.add_votable_fields('otype(opt)')

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=Warning, module="astroquery.utils.commons")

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
    
def opener_(fit_link):
    return (fits.open(fit_link))[0].data                              # this function extracts data from the fits file
    
def Image_preprocess(img):
    img = img.astype('float32')
    mean = np.mean(img)
    std = np.std(img)
    img_std = (img - mean)/std
    return img_std

def wcs_convert(w,x,y):
    try:
        RA = np.float_(w.pixel_to_world(x,y).transform_to(FK5(equinox='J2000')).ra.hms)
        Dec = np.float_(w.pixel_to_world(x,y).transform_to(FK5(equinox='J2000')).dec.dms)
        (RA,Dec) = (str(int(RA[0]))+'h '+str(int(RA[1]))+'m '+str(round(RA[2],1))+'s','+'+str(int(Dec[0]))+'d '+str(int(Dec[1]))+'m '+str(round(Dec[2]))+'s')
    except Exception as e:
        RA = np.float_(w.pixel_to_world(x,y))[0]
        Dec = np.float_(w.pixel_to_world(x,y))[1]
    return (RA,Dec)

def rect_y(y, y_len):
    y_1 = y if (y - 512)>=0 else 512
    y_2 = -(y - (y_len//512 - 1)*512) if (y - (y_len//512 - 1)*512)>0 else 0
    return y_1 + y_2

def rect_x(x, x_len):
    y_1 = x if (x - 512)>=0 else 512
    y_2 = -(x - (x_len//512 - 1)*512) if (x - (x_len//512 - 1)*512)>0 else 0
    return y_1 + y_2
        
def sub_file(path, coordinates, y_len, x_len, low_ext, up_ext):
    (x,y) = coordinates
		
    image_ret = opener_(path).view(FunArray)[rect_y(y, y_len)-512-low_ext*1024:rect_y(y, y_len)+512+up_ext*1024,rect_x(x, x_len)-512:rect_x(x, x_len)+512]
    return image_ret
		
def query_jpl_sb_ident(ra, dec, epoch, print_checkpoints):

    start_time = time.perf_counter()
    
    # Format RA to hh:mm:ss.ssss
    ra_low_els = f"{(ra - 10*u.arcsec).to_string(unit=u.hour, sep=':')}".split(':')
    ra_low = ''
    for el in ra_low_els:
        if len(el) == 1:
            el = '0'+el  # Add leading zero if the element is a single digit
        ra_low = ra_low + el + '-'
    ra_low = ra_low[:-1]  # Remove the last ':'
    
    ra_high_els = f"{(ra + 10*u.arcsec).to_string(unit=u.hour, sep=':')}".split(':')
    ra_high = ''
    for el in ra_high_els:
        if len(el) == 1:
            el = '0'+el  # Add leading zero if the element is a single digit
        ra_high = ra_high + el + '-'
    ra_high = ra_high[:-1]  # Remove the last ':'

    ra_range = f"{ra_low},{ra_high}"

    # Format Dec to dd:mm:ss.ssss
    dec_low_els = f"{(dec - 10*u.arcsec).to_string(unit=u.degree, sep=':')}".split(':')
    dec_low = ''
    for el in dec_low_els:
        if len(el) == 1:
            el = '0'+el  # Add leading zero if the element is a single digit
        dec_low = dec_low + el + '-'
    dec_low = dec_low[:-1]  # Remove the last ':'
    
    dec_high_els = f"{(dec + 10*u.arcsec).to_string(unit=u.degree, sep=':')}".split(':')
    dec_high = ''
    for el in dec_high_els:
        if len(el) == 1:
            el = '0'+el  # Add leading zero if the element is a single digit
        dec_high = dec_high + el + '-'
    dec_high = dec_high[:-1]  # Remove the last ':'

    dec_range = f"{dec_low},{dec_high}"

    # API request parameters
    url = "https://ssd-api.jpl.nasa.gov/sb_ident.api"
    params = {
        "sb-kind": "a",
        "mpc-code": "N50",
        "obs-time": epoch.iso[:-4],
        "mag-required": "true",
        "two-pass": "true",
        "suppress-first-pass": "true",
        "req-elem": "false",
        "vmag-lim": "24",
        "fov-ra-lim": ra_range,
        "fov-dec-lim": dec_range
    }

    # Make the request to the API
    response = requests.get(url, params=params)
    
    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(f"NASA JPL query executed in: {elapsed_time:.4f} seconds") if print_checkpoints else None
    
    return response.json()

        
def print_regions(coordinates, ref_path, aligned_sci_path, peak_thresh, background_grid_size, y_len, x_len, extend_size, RA_span, Dec_min, print_checkpoints, diff_method='Bramich'):
    signal.signal(signal.SIGALRM, timeout_handler)
    TIMEOUT = 2000 
    (x,y) = coordinates
    science_image_ = np.flipud(opener_(aligned_sci_path).view(FunArray)[y-51:y+51,x-51:x+51])            # flipping the images column-wise
    reference_image_ = np.flipud(opener_(ref_path).view(FunArray)[y-51:y+51,x-51:x+51])
    
    low_ext = min(abs((y-Dec_min*1024)//1024),extend_size)
    up_ext = min(abs((y-RA_span*1024)//1024),extend_size)
    low_ext = abs(extend_size-up_ext)+low_ext
    up_ext = abs(extend_size-low_ext)+up_ext    
    
    print(f"Initiated subtraction in print_region : first attempt") if print_checkpoints else None
    try:
        signal.alarm(TIMEOUT)
        difference_image_ = subtraction(sub_file(aligned_sci_path, (x,y), y_len, x_len, low_ext, up_ext), sub_file(ref_path, (x,y), y_len, x_len, low_ext, up_ext), peak_thresh = peak_thresh, background_grid_size = background_grid_size, align_images = False, n_stamps = 20, stamp_size = 21, kernel_size = 7, method=diff_method)[0].view(FunArray)
        signal.alarm(0)
    except (ValueError, TypeError, TimeoutException) as vte:
        print(f"Initiated subtraction in print_region : second attempt") if print_checkpoints else None
        try:
            signal.alarm(TIMEOUT)
            difference_image_ = subtraction(sub_file(aligned_sci_path, (x,y), y_len, x_len, low_ext, up_ext), sub_file(ref_path, (x,y), y_len, x_len, low_ext, up_ext), peak_thresh = peak_thresh - 500, background_grid_size = background_grid_size, align_images = False, n_stamps = 20, stamp_size = 21, kernel_size = 7, method=diff_method)[0].view(FunArray)
            signal.alarm(0)
        except (ValueError, TypeError, TimeoutException) as vte:
            print(f"Initiated subtraction in print_region : third attempt") if print_checkpoints else None
            try:
                signal.alarm(TIMEOUT)
                difference_image_ = subtraction(sub_file(aligned_sci_path, (x,y), y_len, x_len, low_ext, up_ext), sub_file(ref_path, (x,y), y_len, x_len, low_ext, up_ext), peak_thresh = peak_thresh - 1500, background_grid_size = background_grid_size, align_images = False, n_stamps = 20, stamp_size = 21, kernel_size = 7, method=diff_method)[0].view(FunArray)
                signal.alarm(0)
            except (ValueError, TypeError, TimeoutException) as vte:
                difference_image_ = (sub_file(aligned_sci_path, (x,y), y_len, x_len, low_ext, up_ext) - sub_file(ref_path, (x,y), y_len, x_len, low_ext, up_ext)).view(FunArray)
    x_c = (x - rect_x(x, x_len)) + 512
    y_c = (y - rect_y(y, y_len)) + 512 + low_ext*1024
    difference_image_ = np.flipud(difference_image_[y_c-51:y_c+51,x_c-51:x_c+51]) # Converting global coordinates to local
#     fig, ax = plt.subplots(1, 3)
#     fig.tight_layout()
    mean, median, std = sigma_clipped_stats(science_image_)
    
    arr_sci = np.clip(science_image_, median-5*std, median+5*std)
    arr_sci = (arr_sci - np.min(arr_sci))/(np.max(arr_sci) - np.min(arr_sci))
    arr_sci = arr_sci*255
    
#     ax[0].set_axis_off()
#     ax[0].imshow(science_image_, vmin = median - 5*std, vmax = median + 5*std, cmap = 'gray',interpolation='none')
    
    mean, median, std = sigma_clipped_stats(reference_image_)
    
    arr_ref = np.clip(reference_image_, median-5*std, median+5*std)
    arr_ref = (arr_ref - np.min(arr_ref))/(np.max(arr_ref) - np.min(arr_ref))
    arr_ref = arr_ref*255
    
#     ax[1].set_axis_off()
#     ax[1].imshow(reference_image_, vmin = median - 5*std, vmax = median + 5*std, cmap = 'gray',interpolation='none')
    
    mean, median, std = sigma_clipped_stats(difference_image_)
        
    arr_diff = np.clip(difference_image_, median-5*std, median+5*std)
    arr_diff = (arr_diff - np.min(arr_diff))/(np.max(arr_diff) - np.min(arr_diff))
    arr_diff = arr_diff*255
    
#     ax[2].set_axis_off()
#     ax[2].imshow(difference_image_, vmin = median - 5*std, vmax = median + 5*std, cmap = 'gray',interpolation='none')        # returns science, refernce and difference images
    plt.show()
    
    return arr_sci, arr_ref, arr_diff 
        
def get_star_magnitude(ra, dec, print_checkpoints):
    start_time = time.perf_counter()
    try:
        v = Vizier(columns=['_RAJ2000', '_DEJ2000', 'Gmag'])
        result = v.query_region(f"{ra} {dec}", radius="0d0m1s", catalog="I/345/gaia2")
    except Exception as e:
        print(e)
        return None
    if result is None:
        return None
    elif len(result) == 0:
        return None
    else:
        table = result[0]
        return table['Gmag'][0]
    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(f"Gaia query executed in: {elapsed_time:.4f} seconds") if print_checkpoints else None
    
def NovaNet(candidates, ref_path, aligned_sci_path, peak_thresh, background_grid_size, wcs_h, header, path1, path2, RA_span, Dec_min, outpath, archive_path, filtered_archive_path, gallery='/home/ilmt/transient_detection/gallery/', extend_size=0, diff_method='Bramich', use_skybot = True, use_nasa_jpl = False, show_extragalactic=True, show_stellar=True, show_asteroids=True, advanced_filtering=False, over_detection_exit=False, print_checkpoints = False):
    
    model_102 = tf.keras.models.load_model('/home/ilmt/transient_detection/PyLMT/CNN_Models/Novanet-(102by102)-ver9.hdf5',compile=False)
    model_102.compile(optimizer='adam', loss='categorical_crossentropy', metrics= ['accuracy'])
    model_102_ = tf.keras.models.load_model('/home/ilmt/transient_detection/PyLMT/CNN_Models/Novanet-(102by102)-ver8.hdf5',compile=False)
    model_102_.compile(optimizer='adam', loss='categorical_crossentropy', metrics= ['accuracy'])
    model_31 = tf.keras.models.load_model('/home/ilmt/transient_detection/PyLMT/CNN_Models/Novanet-(31by31)-ver7.hdf5',compile=False)
    model_31.compile(optimizer='adam', loss='categorical_crossentropy', metrics= ['accuracy'])
    
    pdf_ex = FPDF()  #For writing results in pdf
    pdf_ex.add_page()  
    pdf_ex.set_font("Arial")
    pdf_ex.multi_cell(0,5,txt='science_frame_path: '+path2+'\nreference_frame_path: '+path1+'\nDate: '+header['DATE']+'\nUT-Start: '+header['UTSTART']+'\nRA: '+header['RA'])
    pdf_ex.add_page()  
    pdf_ex.set_font("Arial")
    y_pdf_ex = 0
    stat = 0
    
    pdf_pt = FPDF()  #For writing results in pdf
    pdf_pt.add_page()  
    pdf_pt.set_font("Arial")
    pdf_pt.multi_cell(0,5,txt='science_frame_path: '+path2+'\nreference_frame_path: '+path1+'\nDate: '+header['DATE']+'\nUT-Start: '+header['UTSTART']+'\nRA: '+header['RA'])
    pdf_pt.add_page()  
    pdf_pt.set_font("Arial")
    y_pdf_pt = 0
    
    pdf_hl = FPDF()  #For writing results in pdf
    pdf_hl.add_page()  
    pdf_hl.set_font("Arial")
    pdf_hl.multi_cell(0,5,txt='science_frame_path: '+path2+'\nreference_frame_path: '+path1+'\nDate: '+header['DATE']+'\nUT-Start: '+header['UTSTART']+'\nRA: '+header['RA'])
    pdf_hl.add_page()  
    pdf_hl.set_font("Arial")
    y_pdf_hl = 0
    
    pdf_filtered_ex = FPDF()  #For writing results in pdf
    pdf_filtered_ex.add_page()  
    pdf_filtered_ex.set_font("Arial")
    pdf_filtered_ex.multi_cell(0,5,txt='science_frame_path: '+path2+'\nreference_frame_path: '+path1+'\nDate: '+header['DATE']+'\nUT-Start: '+header['UTSTART']+'\nRA: '+header['RA'])
    pdf_filtered_ex.add_page()  
    pdf_filtered_ex.set_font("Arial")
    y_pdf_filtered_ex = 0
    
    pdf_filtered_pt = FPDF()  #For writing results in pdf
    pdf_filtered_pt.add_page()  
    pdf_filtered_pt.set_font("Arial")
    pdf_filtered_pt.multi_cell(0,5,txt='science_frame_path: '+path2+'\nreference_frame_path: '+path1+'\nDate: '+header['DATE']+'\nUT-Start: '+header['UTSTART']+'\nRA: '+header['RA'])
    pdf_filtered_pt.add_page()  
    pdf_filtered_pt.set_font("Arial")
    y_pdf_filtered_pt = 0
    
    pdf_filtered_hl = FPDF()  #For writing results in pdf
    pdf_filtered_hl.add_page()  
    pdf_filtered_hl.set_font("Arial")
    pdf_filtered_hl.multi_cell(0,5,txt='science_frame_path: '+path2+'\nreference_frame_path: '+path1+'\nDate: '+header['DATE']+'\nUT-Start: '+header['UTSTART']+'\nRA: '+header['RA'])
    pdf_filtered_hl.add_page()  
    pdf_filtered_hl.set_font("Arial")
    y_pdf_filtered_hl = 0
    
    (y_len,x_len) = (opener_(ref_path).view(FunArray).shape[0],opener_(ref_path).view(FunArray).shape[1])
    EG = []
    Stellar = []
    Asteroids = []
    for candidate in candidates:
        for (x,y),conf_psf in zip(candidate[0],candidate[6]):
            
            try:
                start_time = time.perf_counter()
                simbad_table = Simbad.query_region(SkyCoord(ra=np.float_(wcs_h.pixel_to_world(x,y).transform_to(FK5(equinox='J2000')).ra), dec=np.float_(wcs_h.pixel_to_world(x,y).transform_to(FK5(equinox='J2000')).dec),
                                       unit=(u.deg, u.deg), frame='fk5'),
                                       radius=0.002777778 * u.deg)                # 10 arc-second search radius
                if simbad_table is not None:
                    host_class = simbad_table[0]['OTYPE_opt']                     #host classification with SIMBAD catalog
                elif simbad_table is None:
                    host_class = None
                end_time = time.perf_counter()
                elapsed_time = end_time - start_time
                print(f"SIMBAD query executed in: {elapsed_time:.4f} seconds") if print_checkpoints else None
            except Exception as e:
                print(e) if print_checkpoints else None
                host_class = None
            
            cropped_view_102 = Image_preprocess(opener_(ref_path).view(FunArray)[y-51:y+51,x-51:x+51])
            cropped_view_102 = np.reshape(cropped_view_102,(1,102,102,1))
            cropped_view_31 = Image_preprocess(opener_(ref_path).view(FunArray)[y-math.floor(31/2):y+math.floor(31/2)+1,x-math.floor(31/2):x+math.floor(31/2)+1])
            cropped_view_31 = np.reshape(cropped_view_31,(1,31,31,1))            
            val_102 = model_102(cropped_view_102).numpy()
            val_102_ = model_102_(cropped_view_102).numpy()
            val_31 = model_31(cropped_view_31).numpy()
            val = (1/3)*val_102 + (1/3)*val_102_+ (1/3)*val_31
            if ((np.argmax(val_102) == 0 and np.argmax(val_102_) == 0 and np.argmax(val_31) == 0)) or (host_class in ['G','G?','AG','AG?','GGG','LSB','bCG','SBG','H2G','EmG','SyG','Sy1','Sy2','rG','LIN','GiP','GiG','GiC','BiC','IG','PaG','GrG','CGG','CIG','PCG','SCG','vid']):       # Is the host type a known extra-galactic source?
                if host_class is not None:
                    EG.append((x,y,val[0][0],conf_psf,simbad_table[0]['MAIN_ID'],' ('+simbad_table[0]['OTYPE_opt']+')'))
                elif host_class is None:
                    EG.append((x,y,val[0][0],conf_psf,'--','-'))
            elif np.argmax(val_102) == 1 or np.argmax(val_102_) == 1 or np.argmax(val_31) == 1:
                if host_class is not None:
                    Stellar.append((x,y,val[0][1],conf_psf,simbad_table[0]['MAIN_ID'],' ('+simbad_table[0]['OTYPE_opt']+')'))
                elif host_class is None:
                    Stellar.append((x,y,val[0][1],conf_psf,'--','-'))
            elif np.argmax(val_102) == 2 or np.argmax(val_102_) == 2 or np.argmax(val_31) == 2:
                if host_class is not None:
                    Asteroids.append((x,y,val[0][2],conf_psf,simbad_table[0]['MAIN_ID'],' ('+simbad_table[0]['OTYPE_opt']+')'))
                elif host_class is None:
                    Asteroids.append((x,y,val[0][2],conf_psf,'--','-'))
					
    print('\nNo. of possible candidates with extended host found = ',len(EG)*show_extragalactic)
    print('No. of possible candidates with point source host found = ',len(Stellar)*show_stellar)
    print('No. of possible hostless candidates found = ',len(Asteroids)*show_asteroids)
    
    if (over_detection_exit) and (len(EG)*show_extragalactic > 20 or len(Stellar)*show_stellar > 40):  #Usually failed subtractions have lot of variable star detection.
        print('\nToo many detections. Setting all gate flags to False.')
        show_extragalactic = show_stellar = show_asteroids = False
    
    if advanced_filtering:
        print('\nfiltered alert list will be prepared separately')

    wcs_list=[]                                            # To be written in csv files
    pred_class_list = []
    host_name_list = []
    host_type_list = []
    ast_check = []
    conf_host_list = []
    conf_source_list = []
    obs_date_list = []
    obs_UTC_list = []
    wcs_list_filtered=[]
    pred_class_list_filtered = []
    host_name_list_filtered = []
    host_type_list_filtered = []
    ast_check_filtered = []
    conf_host_list_filtered = []
    conf_source_list_filtered = []
    obs_date_list_filtered = []
    obs_UTC_list_filtered = []
    
    if (len(EG) > 0) and show_extragalactic:
        EG_adv = 0
#         print('\nExtended host')
#         print('\n      Science----------------Reference-----------------Difference')
        for (x,y,conf_host,conf_psf,host_name,host_type) in EG:
            conf_scores = (conf_host,conf_psf)
            xy_coord = (x,y)
            wcs_coord = wcs_convert(wcs_h,x,y)
            # Checking for asteroids cataloged in the MPC database
            field = SkyCoord(np.float_(wcs_h.pixel_to_world(x,y).transform_to(FK5(equinox='J2000')).ra)*u.deg, np.float_(wcs_h.pixel_to_world(x,y).transform_to(FK5(equinox='J2000')).dec)*u.deg)
            epoch = Time(header['DATE']+' '+header['UTSTART'], format='iso') + TimeDelta(((y/4096)*102+51)*u.s)
            print('Entering SkyBoT crosmmatch for extended host') if print_checkpoints else None 
            try:
                if use_skybot:
                   start_time = time.perf_counter()
                   results = Skybot.cone_search(field, 10*u.arcsec, epoch, location='N50')
                   end_time = time.perf_counter()
                   elapsed_time = end_time - start_time
                   print(f"SkyBoT query executed in: {elapsed_time:.4f} seconds") if print_checkpoints else None
                   cataloged_ast = 'Yes'+' ('+results['Name'][0]+' '+'Mv:'+str(results['V'][0])+')'
                else:
                   raise ValueError('IMCCE SkyBoT crossmatch set to False')
            except Exception as e:
                print(e) if print_checkpoints else None
                try:
                   if use_nasa_jpl:
                      results = query_jpl_sb_ident(field.ra, field.dec, epoch, print_checkpoints)
                      if "data_second_pass" in results and results["data_second_pass"]:
                          name = re.search(r'\((.*?)\)', results['data_second_pass'][0][0]).group(1)
                          cataloged_ast = f"Yes ({name} Mv:{results['data_second_pass'][0][6]} mag)"
                      else:
                          cataloged_ast = "No"
                   else:
                      raise ValueError('NASA JPL crossmatch set to False')
                except Exception as e:
                    print(e) if print_checkpoints else None
                    cataloged_ast = "No"
            wcs_list.append(wcs_coord)
            pred_class_list.append('Extended-host')
            host_name_list.append(host_name)
            host_type_list.append(host_type)
            ast_check.append(cataloged_ast)
            conf_host_list.append(conf_host)
            conf_source_list.append(conf_psf)
            obs_date_list.append(header['DATE'])
            obs_UTC_list.append(header['UTSTART'])
            arr_sci, arr_ref, arr_diff = print_regions((x,y),ref_path, aligned_sci_path, peak_thresh=peak_thresh, background_grid_size=background_grid_size, y_len=y_len, x_len=x_len, extend_size=extend_size, RA_span=RA_span, Dec_min=Dec_min, print_checkpoints=print_checkpoints)

            stat += 1
            im = Image.fromarray(arr_sci).convert("L")
            im.save(outpath+"science_image_temp_"+str(stat)+".png")
            im.save(gallery+"science_"+"("+header['DATE']+")"+str(wcs_coord).replace(' ', '_')+".png")
            im = Image.fromarray(arr_ref).convert("L")
            im.save(outpath+"reference_image_temp_"+str(stat)+".png")
            im.save(gallery+"reference_"+"("+header['DATE']+")"+str(wcs_coord).replace(' ', '_')+".png")
            im = Image.fromarray(arr_diff).convert("L")
            im.save(outpath+"difference_image_temp_"+str(stat)+".png")
            im.save(gallery+"difference_"+"("+header['DATE']+")"+str(wcs_coord).replace(' ', '_')+".png")

            if y_pdf_ex>250:
                pdf_ex.add_page()
                pdf_ex.set_font("Arial") 
                y_pdf_ex=0

            pdf_ex.set_xy(10,y_pdf_ex)
            pdf_ex.multi_cell(0, 5, txt = 'solar system object: '+cataloged_ast+'\nconfidence score: '+str(conf_scores)+'\nx-y coordinates of candidate: '+str(xy_coord)+'\nwcs coordinates of candidate: '+str(wcs_coord)+'\nhost type: extended host       host name: '+host_name+host_type)
            pdf_ex.image(outpath+'science_image_temp_'+str(stat)+'.png',10,y_pdf_ex+25, h=49)
            pdf_ex.image(outpath+'reference_image_temp_'+str(stat)+'.png',70,y_pdf_ex+25, h=49)
            pdf_ex.image(outpath+'difference_image_temp_'+str(stat)+'.png',130,y_pdf_ex+25, h=49)

            os.remove(outpath+'science_image_temp_'+str(stat)+'.png')
            os.remove(outpath+'reference_image_temp_'+str(stat)+'.png')
            os.remove(outpath+'difference_image_temp_'+str(stat)+'.png')

            y_pdf_ex = y_pdf_ex+74
            
            if cataloged_ast == 'No' and advanced_filtering:
                wcs_list_filtered.append(wcs_coord)
                pred_class_list_filtered.append('Extended-host')
                host_name_list_filtered.append(host_name)
                host_type_list_filtered.append(host_type)
                ast_check_filtered.append(cataloged_ast)
                conf_host_list_filtered.append(conf_host)
                conf_source_list_filtered.append(conf_psf)
                obs_date_list_filtered.append(header['DATE'])
                obs_UTC_list_filtered.append(header['UTSTART'])

                stat += 1
                im = Image.fromarray(arr_sci).convert("L")
                im.save(outpath+"science_image_temp_"+str(stat)+".png")
                im.save(gallery+"science_"+"("+header['DATE']+")"+str(wcs_coord).replace(' ', '_')+".png")
                im = Image.fromarray(arr_ref).convert("L")
                im.save(outpath+"reference_image_temp_"+str(stat)+".png")
                im.save(gallery+"reference_"+"("+header['DATE']+")"+str(wcs_coord).replace(' ', '_')+".png")
                im = Image.fromarray(arr_diff).convert("L")
                im.save(outpath+"difference_image_temp_"+str(stat)+".png")
                im.save(gallery+"difference_"+"("+header['DATE']+")"+str(wcs_coord).replace(' ', '_')+".png")

                if y_pdf_filtered_ex>250:
                    pdf_filtered_ex.add_page()
                    pdf_filtered_ex.set_font("Arial") 
                    y_pdf_filtered_ex=0

                pdf_filtered_ex.set_xy(10,y_pdf_filtered_ex)
                pdf_filtered_ex.multi_cell(0, 5, txt = 'solar system object: '+cataloged_ast+'\nconfidence score: '+str(conf_scores)+'\nx-y coordinates of candidate: '+str(xy_coord)+'\nwcs coordinates of candidate: '+str(wcs_coord)+'\nhost type: extended host       host name: '+host_name+host_type)
                pdf_filtered_ex.image(outpath+'science_image_temp_'+str(stat)+'.png',10,y_pdf_filtered_ex+25, h=49)
                pdf_filtered_ex.image(outpath+'reference_image_temp_'+str(stat)+'.png',70,y_pdf_filtered_ex+25, h=49)
                pdf_filtered_ex.image(outpath+'difference_image_temp_'+str(stat)+'.png',130,y_pdf_filtered_ex+25, h=49)

                os.remove(outpath+'science_image_temp_'+str(stat)+'.png')
                os.remove(outpath+'reference_image_temp_'+str(stat)+'.png')
                os.remove(outpath+'difference_image_temp_'+str(stat)+'.png')

                y_pdf_filtered_ex = y_pdf_filtered_ex+74

    if (len(Stellar) > 0) and show_stellar:
#         print('\nPoint source host')
#         print('\n      Science----------------Reference-----------------Difference')
        for (x,y,conf_host,conf_psf,host_name,host_type) in Stellar:
            conf_scores = (conf_host,conf_psf)
            xy_coord = (x,y)
            wcs_coord = wcs_convert(wcs_h,x,y)
            # Checking for asteroids cataloged in the MPC database
            field = SkyCoord(np.float_(wcs_h.pixel_to_world(x,y).transform_to(FK5(equinox='J2000')).ra)*u.deg, np.float_(wcs_h.pixel_to_world(x,y).transform_to(FK5(equinox='J2000')).dec)*u.deg)
            epoch = Time(header['DATE']+' '+header['UTSTART'], format='iso') + TimeDelta(((y/4096)*102+51)*u.s)
            print('Entering SkyBoT crosmmatch for stellar') if print_checkpoints else None
            try:
                if use_skybot:
                   start_time = time.perf_counter()
                   results = Skybot.cone_search(field, 10*u.arcsec, epoch, location='N50')
                   end_time = time.perf_counter()
                   elapsed_time = end_time - start_time
                   print(f"SkyBoT query executed in: {elapsed_time:.4f} seconds") if print_checkpoints else None
                   cataloged_ast = 'Yes'+' ('+results['Name'][0]+' '+'Mv:'+str(results['V'][0])+')'
                else:
                   raise ValueError('IMCCE SkyBoT crossmatch set to False')
            except Exception as e:
                print(e) if print_checkpoints else None
                try:
                   if use_nasa_jpl:
                      results = query_jpl_sb_ident(field.ra, field.dec, epoch, print_checkpoints)
                      if "data_second_pass" in results and results["data_second_pass"]:
                          name = re.search(r'\((.*?)\)', results['data_second_pass'][0][0]).group(1)
                          cataloged_ast = f"Yes ({name} Mv:{results['data_second_pass'][0][6]} mag)"
                      else:
                          cataloged_ast = "No"
                   else:
                      raise ValueError('NASA JPL crossmatch set to False')
                except Exception as e:
                    print(e) if print_checkpoints else None
                    cataloged_ast = "No"
            wcs_list.append(wcs_coord)
            pred_class_list.append('Point-host')
            host_name_list.append(host_name)
            host_type_list.append(host_type)
            ast_check.append(cataloged_ast)
            conf_host_list.append(conf_host)
            conf_source_list.append(conf_psf)
            obs_date_list.append(header['DATE'])
            obs_UTC_list.append(header['UTSTART'])            
            arr_sci, arr_ref, arr_diff = print_regions((x,y),ref_path, aligned_sci_path, peak_thresh=peak_thresh, background_grid_size=background_grid_size, y_len=y_len, x_len=x_len, extend_size=extend_size, RA_span=RA_span, Dec_min=Dec_min, print_checkpoints=print_checkpoints)

            stat += 1
            im = Image.fromarray(arr_sci).convert("L")
            im.save(outpath+"science_image_temp_"+str(stat)+".png")
            im.save(gallery+"science_"+"("+header['DATE']+")"+str(wcs_coord).replace(' ', '_')+".png")
            im = Image.fromarray(arr_ref).convert("L")
            im.save(outpath+"reference_image_temp_"+str(stat)+".png")
            im.save(gallery+"reference_"+"("+header['DATE']+")"+str(wcs_coord).replace(' ', '_')+".png")
            im = Image.fromarray(arr_diff).convert("L")
            im.save(outpath+"difference_image_temp_"+str(stat)+".png")
            im.save(gallery+"difference_"+"("+header['DATE']+")"+str(wcs_coord).replace(' ', '_')+".png")

            if y_pdf_pt>250:
                pdf_pt.add_page()
                pdf_pt.set_font("Arial") 
                y_pdf_pt=0

            pdf_pt.set_xy(10,y_pdf_pt)
            pdf_pt.multi_cell(0, 5, txt = 'solar system object: '+cataloged_ast+'\nconfidence score: '+str(conf_scores)+'\nx-y coordinates of candidate: '+str(xy_coord)+'\nwcs coordinates of candidate: '+str(wcs_coord)+'\nhost type: point host       host name: '+host_name+host_type)
            pdf_pt.image(outpath+'science_image_temp_'+str(stat)+'.png',10,y_pdf_pt+25, h=49)
            pdf_pt.image(outpath+'reference_image_temp_'+str(stat)+'.png',70,y_pdf_pt+25, h=49)
            pdf_pt.image(outpath+'difference_image_temp_'+str(stat)+'.png',130,y_pdf_pt+25, h=49)

            os.remove(outpath+'science_image_temp_'+str(stat)+'.png')
            os.remove(outpath+'reference_image_temp_'+str(stat)+'.png')
            os.remove(outpath+'difference_image_temp_'+str(stat)+'.png')

            y_pdf_pt = y_pdf_pt+74
            
            if cataloged_ast == 'No' and advanced_filtering:
                magnitude = get_star_magnitude(np.float_(wcs_h.pixel_to_world(x,y).transform_to(FK5(equinox='J2000')).ra), np.float_(wcs_h.pixel_to_world(x,y).transform_to(FK5(equinox='J2000')).dec), print_checkpoints)
                if (magnitude is None) or (magnitude > 19): 
                    wcs_list_filtered.append(wcs_coord)
                    pred_class_list_filtered.append('Point-host')
                    host_name_list_filtered.append(host_name)
                    host_type_list_filtered.append(host_type)
                    ast_check_filtered.append(cataloged_ast)
                    conf_host_list_filtered.append(conf_host)
                    conf_source_list_filtered.append(conf_psf)
                    obs_date_list_filtered.append(header['DATE'])
                    obs_UTC_list_filtered.append(header['UTSTART'])

                    stat += 1
                    im = Image.fromarray(arr_sci).convert("L")
                    im.save(outpath+"science_image_temp_"+str(stat)+".png")
                    im.save(gallery+"science_"+"("+header['DATE']+")"+str(wcs_coord).replace(' ', '_')+".png")
                    im = Image.fromarray(arr_ref).convert("L")
                    im.save(outpath+"reference_image_temp_"+str(stat)+".png")
                    im.save(gallery+"reference_"+"("+header['DATE']+")"+str(wcs_coord).replace(' ', '_')+".png")
                    im = Image.fromarray(arr_diff).convert("L")
                    im.save(outpath+"difference_image_temp_"+str(stat)+".png")
                    im.save(gallery+"difference_"+"("+header['DATE']+")"+str(wcs_coord).replace(' ', '_')+".png")

                    if y_pdf_filtered_pt>250:
                        pdf_filtered_pt.add_page()
                        pdf_filtered_pt.set_font("Arial") 
                        y_pdf_filtered_pt=0

                    pdf_filtered_pt.set_xy(10,y_pdf_filtered_pt)
                    pdf_filtered_pt.multi_cell(0, 5, txt = 'solar system object: '+cataloged_ast+'\nconfidence score: '+str(conf_scores)+'\nx-y coordinates of candidate: '+str(xy_coord)+'\nwcs coordinates of candidate: '+str(wcs_coord)+'\nhost type: point host       host name: '+host_name+host_type)
                    pdf_filtered_pt.image(outpath+'science_image_temp_'+str(stat)+'.png',10,y_pdf_filtered_pt+25, h=49)
                    pdf_filtered_pt.image(outpath+'reference_image_temp_'+str(stat)+'.png',70,y_pdf_filtered_pt+25, h=49)
                    pdf_filtered_pt.image(outpath+'difference_image_temp_'+str(stat)+'.png',130,y_pdf_filtered_pt+25, h=49)

                    os.remove(outpath+'science_image_temp_'+str(stat)+'.png')
                    os.remove(outpath+'reference_image_temp_'+str(stat)+'.png')
                    os.remove(outpath+'difference_image_temp_'+str(stat)+'.png')

                    y_pdf_filtered_pt = y_pdf_filtered_pt+74

    if (len(Asteroids) > 0) and show_asteroids:
#         print('\nHostless candidates')
#         print('\n      Science----------------Reference-----------------Difference')
        for (x,y,conf_host,conf_psf,host_name,host_type) in Asteroids:
            conf_scores = (conf_host,conf_psf)
            xy_coord = (x,y)
            wcs_coord = wcs_convert(wcs_h,x,y)
            # Checking for asteroids cataloged in the MPC database
            field = SkyCoord(np.float_(wcs_h.pixel_to_world(x,y).transform_to(FK5(equinox='J2000')).ra)*u.deg, np.float_(wcs_h.pixel_to_world(x,y).transform_to(FK5(equinox='J2000')).dec)*u.deg)
            epoch = Time(header['DATE']+' '+header['UTSTART'], format='iso') + TimeDelta(((y/4096)*102+51)*u.s)
            print('Entering SkyBoT crosmmatch for hostless') if print_checkpoints else None
            try:
                if use_skybot:
                   start_time = time.perf_counter()
                   results = Skybot.cone_search(field, 10*u.arcsec, epoch, location='N50')
                   end_time = time.perf_counter()
                   elapsed_time = end_time - start_time
                   print(f"SkyBoT query executed in: {elapsed_time:.4f} seconds") if print_checkpoints else None
                   cataloged_ast = 'Yes'+' ('+results['Name'][0]+' '+'Mv:'+str(results['V'][0])+')'
                else:
                   raise ValueError('IMCCE SkyBoT crossmatch set to False')
            except Exception as e:
                print(e) if print_checkpoints else None
                try:
                   if use_nasa_jpl:
                      results = query_jpl_sb_ident(field.ra, field.dec, epoch, print_checkpoints)
                      if "data_second_pass" in results and results["data_second_pass"]:
                          name = re.search(r'\((.*?)\)', results['data_second_pass'][0][0]).group(1)
                          cataloged_ast = f"Yes ({name} Mv:{results['data_second_pass'][0][6]} mag)"
                      else:
                          cataloged_ast = "No"
                   else:
                      raise ValueError('NASA JPL crossmatch set to False')
                except Exception as e:
                    print(e) if print_checkpoints else None
                    cataloged_ast = "No"
            print('Preparing lists for printing') if print_checkpoints else None
            wcs_list.append(wcs_coord)
            pred_class_list.append('Hostless')
            host_name_list.append(host_name)
            host_type_list.append(host_type)
            ast_check.append(cataloged_ast)
            conf_host_list.append(conf_host)
            conf_source_list.append(conf_psf)
            obs_date_list.append(header['DATE'])
            obs_UTC_list.append(header['UTSTART'])
            print('Entering print region to get cutouts') if print_checkpoints else None            
            arr_sci, arr_ref, arr_diff = print_regions((x,y), ref_path, aligned_sci_path, peak_thresh=peak_thresh, background_grid_size=background_grid_size, y_len=y_len, x_len=x_len, extend_size=extend_size, RA_span=RA_span, Dec_min=Dec_min, print_checkpoints=print_checkpoints)

            stat += 1
            print('saving cutouts to gallery') if print_checkpoints else None
            im = Image.fromarray(arr_sci).convert("L")
            im.save(outpath+"science_image_temp_"+str(stat)+".png")
            im.save(gallery+"science_"+"("+header['DATE']+")"+str(wcs_coord).replace(' ', '_')+".png")
            im = Image.fromarray(arr_ref).convert("L")
            im.save(outpath+"reference_image_temp_"+str(stat)+".png")
            im.save(gallery+"reference_"+"("+header['DATE']+")"+str(wcs_coord).replace(' ', '_')+".png")
            im = Image.fromarray(arr_diff).convert("L")
            im.save(outpath+"difference_image_temp_"+str(stat)+".png")
            im.save(gallery+"difference_"+"("+header['DATE']+")"+str(wcs_coord).replace(' ', '_')+".png")

            if y_pdf_hl>250:
                pdf_hl.add_page()
                pdf_hl.set_font("Arial") 
                y_pdf_hl=0

            print('Preparing PDF format') if print_checkpoints else None
            pdf_hl.set_xy(10,y_pdf_hl)
            pdf_hl.multi_cell(0, 5, txt = 'solar system object:'+cataloged_ast+'\nconfidence score: '+str(conf_scores)+'\nx-y coordinates of candidate: '+str(xy_coord)+'\nwcs coordinates of candidate: '+str(wcs_coord)+'\nhost type: hostless       host name: '+host_name+host_type)
            pdf_hl.image(outpath+'science_image_temp_'+str(stat)+'.png',10,y_pdf_hl+25, h=49)
            pdf_hl.image(outpath+'reference_image_temp_'+str(stat)+'.png',70,y_pdf_hl+25, h=49)
            pdf_hl.image(outpath+'difference_image_temp_'+str(stat)+'.png',130,y_pdf_hl+25, h=49)

            os.remove(outpath+'science_image_temp_'+str(stat)+'.png')
            os.remove(outpath+'reference_image_temp_'+str(stat)+'.png')
            os.remove(outpath+'difference_image_temp_'+str(stat)+'.png')

            y_pdf_hl = y_pdf_hl+74
            
            print('Preparing PDF format for advanced_filtering mode') if print_checkpoints else None
            
            if cataloged_ast == 'No' and advanced_filtering:
                wcs_list_filtered.append(wcs_coord)
                pred_class_list_filtered.append('Hostless')
                host_name_list_filtered.append(host_name)
                host_type_list_filtered.append(host_type)
                ast_check_filtered.append(cataloged_ast)
                conf_host_list_filtered.append(conf_host)
                conf_source_list_filtered.append(conf_psf)
                obs_date_list_filtered.append(header['DATE'])
                obs_UTC_list_filtered.append(header['UTSTART'])

                stat += 1
                im = Image.fromarray(arr_sci).convert("L")
                im.save(outpath+"science_image_temp_"+str(stat)+".png")
                im.save(gallery+"science_"+"("+header['DATE']+")"+str(wcs_coord).replace(' ', '_')+".png")
                im = Image.fromarray(arr_ref).convert("L")
                im.save(outpath+"reference_image_temp_"+str(stat)+".png")
                im.save(gallery+"reference_"+"("+header['DATE']+")"+str(wcs_coord).replace(' ', '_')+".png")
                im = Image.fromarray(arr_diff).convert("L")
                im.save(outpath+"difference_image_temp_"+str(stat)+".png")
                im.save(gallery+"difference_"+"("+header['DATE']+")"+str(wcs_coord).replace(' ', '_')+".png")

                if y_pdf_filtered_hl>250:
                    pdf_filtered_hl.add_page()
                    pdf_filtered_hl.set_font("Arial") 
                    y_pdf_filtered_hl=0

                pdf_filtered_hl.set_xy(10,y_pdf_filtered_hl)
                pdf_filtered_hl.multi_cell(0, 5, txt = 'solar system object: '+cataloged_ast+'\nconfidence score: '+str(conf_scores)+'\nx-y coordinates of candidate: '+str(xy_coord)+'\nwcs coordinates of candidate: '+str(wcs_coord)+'\nhost type: hostless       host name: '+host_name+host_type)
                pdf_filtered_hl.image(outpath+'science_image_temp_'+str(stat)+'.png',10,y_pdf_filtered_hl+25, h=49)
                pdf_filtered_hl.image(outpath+'reference_image_temp_'+str(stat)+'.png',70,y_pdf_filtered_hl+25, h=49)
                pdf_filtered_hl.image(outpath+'difference_image_temp_'+str(stat)+'.png',130,y_pdf_filtered_hl+25, h=49)

                os.remove(outpath+'science_image_temp_'+str(stat)+'.png')
                os.remove(outpath+'reference_image_temp_'+str(stat)+'.png')
                os.remove(outpath+'difference_image_temp_'+str(stat)+'.png')

                y_pdf_filtered_hl = y_pdf_filtered_hl+74
            
    dict = {'WCS_coordinates':wcs_list, 'predicted_class':pred_class_list, 'score_host':conf_host_list, 'score_source':conf_source_list, 'Obs_date':obs_date_list, 'Obs_UTC':obs_UTC_list, 'solar_sys_obj':ast_check, 'host_name':host_name_list, 'host_type':host_type_list}
    dict_filtered = {'WCS_coordinates':wcs_list_filtered, 'predicted_class':pred_class_list_filtered, 'score_host':conf_host_list_filtered, 'score_source':conf_source_list_filtered, 'Obs_date':obs_date_list_filtered, 'Obs_UTC':obs_UTC_list_filtered, 'solar_sys_obj':ast_check_filtered, 'host_name':host_name_list_filtered, 'host_type':host_type_list_filtered}
    df = pd.DataFrame(dict)
    df_filtered = pd.DataFrame(dict_filtered)
    pdf_ex.output(archive_path+'outpdf_ext_'+header['DATE']+'_'+header['RA']+'.pdf','F')
    pdf_pt.output(archive_path+'outpdf_pt_'+header['DATE']+'_'+header['RA']+'.pdf','F')
    pdf_hl.output(archive_path+'outpdf_hstl_'+header['DATE']+'_'+header['RA']+'.pdf','F')
    df.to_csv(archive_path+'outcsv_'+header['DATE']+'_'+header['RA']+'.csv')
    
    if advanced_filtering:
        pdf_filtered_ex.output(filtered_archive_path+'outpdf_ext_filtered_'+header['DATE']+'_'+header['RA']+'.pdf','F')
        pdf_filtered_pt.output(filtered_archive_path+'outpdf_pt_filtered_'+header['DATE']+'_'+header['RA']+'.pdf','F')
        pdf_filtered_hl.output(filtered_archive_path+'outpdf_hl_filtered_'+header['DATE']+'_'+header['RA']+'.pdf','F')
        df_filtered.to_csv(filtered_archive_path+'outcsv_filtered_'+header['DATE']+'_'+header['RA']+'.csv')
        
    print('Saving ZIP files') if print_checkpoints else None        
    with ZipFile(archive_path+'detections_'+header['DATE']+'_'+header['RA']+'.zip', 'w') as zip_object:
        zip_object.write(archive_path+'outpdf_ext_'+header['DATE']+'_'+header['RA']+'.pdf', arcname = 'outpdf_ext_'+header['DATE']+'_'+header['RA']+'.pdf')
        os.remove(archive_path+'outpdf_ext_'+header['DATE']+'_'+header['RA']+'.pdf')
        zip_object.write(archive_path+'outpdf_pt_'+header['DATE']+'_'+header['RA']+'.pdf', arcname = 'outpdf_pt_'+header['DATE']+'_'+header['RA']+'.pdf')
        os.remove(archive_path+'outpdf_pt_'+header['DATE']+'_'+header['RA']+'.pdf')
        zip_object.write(archive_path+'outpdf_hstl_'+header['DATE']+'_'+header['RA']+'.pdf', arcname = 'outpdf_hstl_'+header['DATE']+'_'+header['RA']+'.pdf')
        os.remove(archive_path+'outpdf_hstl_'+header['DATE']+'_'+header['RA']+'.pdf')
        zip_object.write(archive_path+'outcsv_'+header['DATE']+'_'+header['RA']+'.csv', arcname = 'outcsv_'+header['DATE']+'_'+header['RA']+'.csv')
        os.remove(archive_path+'outcsv_'+header['DATE']+'_'+header['RA']+'.csv')
        zip_object.write(filtered_archive_path+'outpdf_ext_filtered_'+header['DATE']+'_'+header['RA']+'.pdf', arcname = 'outpdf_ext_filtered_'+header['DATE']+'_'+header['RA']+'.pdf')
        os.remove(filtered_archive_path+'outpdf_ext_filtered_'+header['DATE']+'_'+header['RA']+'.pdf')
        zip_object.write(filtered_archive_path+'outpdf_pt_filtered_'+header['DATE']+'_'+header['RA']+'.pdf', arcname = 'outpdf_pt_filtered_'+header['DATE']+'_'+header['RA']+'.pdf')
        os.remove(filtered_archive_path+'outpdf_pt_filtered_'+header['DATE']+'_'+header['RA']+'.pdf')
        zip_object.write(filtered_archive_path+'outpdf_hl_filtered_'+header['DATE']+'_'+header['RA']+'.pdf', arcname = 'outpdf_hl_filtered_'+header['DATE']+'_'+header['RA']+'.pdf')
        os.remove(filtered_archive_path+'outpdf_hl_filtered_'+header['DATE']+'_'+header['RA']+'.pdf')
        zip_object.write(filtered_archive_path+'outcsv_filtered_'+header['DATE']+'_'+header['RA']+'.csv', arcname = 'outcsv_filtered_'+header['DATE']+'_'+header['RA']+'.csv')
        os.remove(filtered_archive_path+'outcsv_filtered_'+header['DATE']+'_'+header['RA']+'.csv')

			
			
