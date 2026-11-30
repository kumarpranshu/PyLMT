from astropy.nddata import CCDData
from astropy.io import fits
import matplotlib.pyplot as plt
import numpy as np
import sep
from astropy.wcs import WCS

def remove_wcs(parent_header):
    '''
    Adapted from https://github.com/Astro-Sean/autophot 
    '''

    if 'UPWCS' in parent_header.keys():
	    del parent_header['UPWCS']

    keywords = ['CD1_1','CD1_2', 'CD2_1','CD2_2', 'CRVAL1','CRVAL2', 'CRPIX1','CRPIX2',
                'CUNIT1','CUNIT2', 'CTYPE1','CTYPE2', 'WCSAXES','EQUINOX', 'LONPOLE','LATPOLE',
                'CDELT1','CDELT2', 'A_ORDER', 'A_0_0', 'A_0_1','A_0_2', 'A_1_0','A_1_1',
                'A_2_0', 'B_ORDER', 'B_0_0','B_0_1', 'B_0_2','B_1_0', 'B_1_1','B_2_0',
                'AP_ORDER', 'AP_0_0','AP_0_1', 'AP_0_2','AP_1_0', 'AP_1_1','AP_2_0',
                'BP_ORDER', 'BP_0_0','BP_0_1', 'BP_0_2','BP_1_0', 'BP_1_1','BP_2_0',
                'PROJP1','PROJP3', 'RADECSYS', 'PV1_1','PV1_2', 'PV2_1','PV2_2', 'LTV1','LTV2',
                'LTM1_1','LTM2_2', 'PC1_1','PC1_2', 'PC2_1','PC2_2', 'RADESYS']

    for i in keywords:
        if i in parent_header.keys():
            del parent_header[i]

    return parent_header

import sys
if len(sys.argv) == 1:
    print('Run as \n cutout.py filename.fits xpix ypix')
    sys.exit()

################################################################################
############################   Cutout    #######################################
################################################################################

fname = sys.argv[1]
x = int(sys.argv[2])
y = int(sys.argv[3])
size=1024

print('x, y', x, y)

data, header = fits.getdata(fname, header=True)
wcs = WCS(header)
h, w = data.shape
print('w, h', w, h)

x = max(x, size)
x = min(x, w-size)
y = max(y, size)
y = min(y, h-size)
c = wcs.pixel_to_world(x, y)
xlo, xhigh = max(0, x-size), x+size
ylo, yhigh = max(0, y-size), y+size

print(xlo, xhigh, ylo, yhigh)
data2 = data[ylo:yhigh, xlo:xhigh]

################################################################################
############################  Astrometry #######################################
################################################################################

print('Performing Astrometry.')

from astroquery.astrometry_net import AstrometryNet
ast = AstrometryNet()
ast.api_key = 'qqqqqqqqqqq'

try_again = True
submission_id = None

data2 = data2.astype('float32')
bkg = sep.Background(data2)
data_sub = data2 - bkg

print(c)

threshold = 25
while True:
    sources = sep.extract(data_sub, threshold, err=bkg.globalrms)
    if len(sources) < 20:
        threshold = int(threshold/2)
    elif len(sources) > 50:
        threshold *= 2
    else: 
        break
    if threshold < 2 or threshold > 1000:
        print('source detection failed.')
        sys.exit()
        break
        
print(f'Number of extracted objects : {len(sources)}')


from astropy.visualization import ZScaleInterval
z = ZScaleInterval()
z1,z2 = z.get_limits(data2)
plt.figure()
plt.imshow(data2, vmin=z1, vmax=z2)
plt.scatter(sources['x'], sources['y'], fc='none', ec='k', s=20)
plt.colorbar()
plt.show()


image_width, image_height = data2.shape
try_again=True
while try_again:
    try:
        print('trying')
        if not submission_id:
            wcs_header = ast.solve_from_source_list(sources['x'], sources['y'],
                                    image_width, image_height,
                                    center_ra = c.icrs.ra.degree, center_dec = c.icrs.dec.degree, 
                                    radius=size*0.32/3600,
                                    solve_timeout=120, submission_id=submission_id)
        else:
            wcs_header = ast.monitor_submission(submission_id,
                                                solve_timeout=120)
    except TimeoutError as e:
        submission_id = e.args[1]
    else:
        try_again = False

if wcs_header:
    while 'COMMENT' in wcs_header:
        wcs_header.remove('COMMENT')
    header = remove_wcs(header)
    header.extend(wcs_header)
    
    header.set('TELESCOP', 'ILMT')
    header.set('INSTRUME', '4K-IMG3')
    header.set('GAIN', 1)
    header.set('RDNOISE', 8)
    header.set('AIRMASS', 1)
else:
    print('Astrometry Failed.')
    sys.exit()

hdu = fits.PrimaryHDU(data2)
hdul = fits.HDUList([hdu])
hdu.header = header

new_name = ''.join(fname.split('.')[:-1]) + '_cutout.fits'
hdu.writeto(new_name, overwrite=True)
