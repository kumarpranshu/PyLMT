# PyLMT

**PyLMT** is an automated transient-detection pipeline for the **International Liquid Mirror Telescope (ILMT)**, a 4-m zenith-pointing liquid-mirror telescope that observes in drift-scan (TDI) mode.

It takes each night's science frames, pairs them with reference frames of the same sky strip, does image subtraction, and finds and classifies transient and variable candidates with convolutional neural networks. Candidates are then cross-matched against solar-system and stellar catalogues, and the pipeline writes per-frame PDF and CSV reports.

PyLMT has been used in operations at ILMT and led to the discovery of new supernova candidates and new variable stars (see [Citation](#citation)).

---

## How it works

```
 raw .FIT frames
       │   auto_transfer*.py   (sync → preprocess → calibrate → astrometry)
       ▼
 science frames ──┐
                  ├─► PyLMT.py
 reference frames ┘     1. pair frames by RA, filter and frame size
                        2. align science to reference (WCS, astroalign fallback)
                        3. split the strip into 1024×1024 regions with overlap
                        4. ILMTDiff_.py    PSF-matched subtraction (Bramich / Alard–Lupton)
                        5. TransiSearch.py real/bogus CNNs (high-precision + high-recall)
                        6. NovaNet.py      host classification CNNs
                                           (extended host / point source / hostless),
                                           SIMBAD host lookup, SkyBoT/JPL asteroid check,
                                           Gaia magnitude filter
                        ▼
              zipped PDF + CSV report per frame
```

Built-in robustness for unattended running:
- If there are too few stars to fit the kernel, the subtraction region is enlarged and the peak threshold is lowered step by step.
- If a region has too many detections, the science and reference images are swapped and the subtraction is retried.
- Frames with obviously failed subtractions are skipped (`over_detection_exit`).
- A JSON file records which frames are done, so the pipeline can resume after a restart.

## Files

| File | Purpose |
|---|---|
| `PyLMT.sh` | Main entry point; runs the pipeline in a loop and restarts it if it fails |
| `Bash_PyLMT.py` | Called by `PyLMT.sh`; sets the operational parameters and calls `PyLMT()` |
| `PyLMT.py` | Pipeline driver: frame pairing, alignment, region loop, candidate handling |
| `ILMTDiff_.py` | Image subtraction (Bramich, Alard–Lupton, double-Gaussian kernels), used by the pipeline |
| `ILMTDiff.py` | Earlier version of the subtraction module (kept for reference, not used) |
| `WCS_align.py` | WCS alignment, plus the `finetune` sub-pixel alignment used by `ILMTDiff_.py` |
| `WCS_align_Paul.py`, `WCS_align_vibhore.py` | Alignment variants for the two astrometric calibration methods (`astrometry_method='Paul'` / `'vibhore'`) |
| `TransiSearch.py` | Candidate detection and real/bogus CNN classification |
| `NovaNet.py` | Host classification, catalogue cross-matching and report generation |
| `CNN_Models/` | Trained Keras models (`.hdf5`) |
| `auto_transfer*.py` | Real-time data ingestion at the telescope (rsync, preprocessing, astrometry) |
| `Reference_select.py` | Chooses the best-seeing (lowest FWHM) frame per RA strip as the reference |
| `Directory_splitter.py` | Splits frames into even/odd folders (symlinks) for parallel runs |
| `RA_list.py`, `FWHM_list.py` | Print the RA / FWHM header values of all frames in a folder |
| `cutout.py` | Makes a 2048×2048 cutout around a pixel and solves its astrometry with astrometry.net |

## Requirements

- Python 3.9–3.11
- Packages listed in `requirements.txt`
- External tools used only by `auto_transfer*.py`: `rsync`, and the ILMT `preprocess` and `imcal` programs

```bash
conda create -n pylmt python=3.10
conda activate pylmt
pip install -r requirements.txt
```

`cutout.py` needs an [astrometry.net](https://nova.astrometry.net) API key, read from an environment variable:

```bash
export ASTROMETRY_NET_API_KEY='your-key'
```

## Setup

Several paths are hard-coded for the ILMT machines. Before running, edit these for your system:

- **Model paths:** `TransiSearch.py` and `NovaNet.py` load models from `/home/ilmt/transient_detection/PyLMT/CNN_Models/`.
- **`gallery` and `diff_path` defaults:** set in `PyLMT()` (`PyLMT.py`) and `NovaNet()`.
- **Output paths and the remote archive host:** at the top of `PyLMT.sh`. The script path inside `PyLMT.sh` must also point to `Bash_PyLMT.py`.
- **Ingestion hosts:** `SOURCE_HOST_PATH` / `DEST_HOST_PATH` at the top of `auto_transfer*.py`.

The pipeline expects ILMT frames. These are 4096 pixels wide, with FITS headers containing `RA` (as `HH:MM:SS.sss`), `FILTER`, `NAXIS2`, `DATE` and `UTSTART`, and a fixed file size (checked in `PyLMT.py`).

## Usage

Set `outpath`, `archive_path` and `filtered_archive_path` in `PyLMT.sh`. Keeping all three as the same dedicated folder is recommended.

Then go to the folder with the science images and run `PyLMT.sh` with the reference-image folder:

```bash
cd /path/to/science_frames/
/path/to/PyLMT.sh /path/to/reference_frames/
```

Optional arguments (see `PyLMT.sh`):

```bash
PyLMT.sh REFERENCE_DIR [EXTEND_SIZE] [DETECTION_THRESHOLD] [HR_LIMIT]
PyLMT.sh REFERENCE_DIR SCIENCE_DIR OUTPATH ARCHIVE_PATH FILTERED_ARCHIVE_PATH HR_LIMIT EXTEND_SIZE DETECTION_THRESHOLD
```

To build a reference set from a folder of frames (one best-seeing frame per RA strip):

```bash
python Reference_select.py /path/to/frames/ /path/to/Reference_set_DATE/ i
```

## Output

Results are saved in `archive_path` as one zip file per processed frame, `detections_<DATE>_<RA>.zip`. Each zip contains:

| File | Contents |
|---|---|
| `outcsv_*` | All detections, including asteroids and bright variable stars |
| `outcsv_filtered_*` | Detections with known asteroids and probable bright variable stars removed |
| `outpdf_ext_*` | Candidates with an extended (galaxy) host |
| `outpdf_pt_*` | Variable / transient point sources |
| `outpdf_hstl_*` | Hostless candidates |
| `outpdf_*_filtered_*` | The same three categories, filtered |

Each PDF entry shows science, reference and difference cutouts, along with coordinates, CNN scores, host name and type, and the solar-system cross-match.

## Status and known limitations

This is research code. It was developed during active ILMT operations, so it reflects the constraints of real-time observing rather than software-engineering best practice. It is released as used for the publications below, so that the results can be reproduced. Known issues:

- **Built specifically for ILMT:** frame geometry, header keywords and the observatory code (`N50`) are assumed throughout.
- **`advanced_filtering=False` crashes at the zip step,** because the filtered files are always zipped. The operational setup in `Bash_PyLMT.py` uses `True`.
- **SkyBoT outages are not flagged:** if the query fails and the JPL fallback is off (the default), the candidate is marked as not a known solar-system object.
- **The restart check in `PyLMT.sh` is wrong:** it checks the exit status of `rsync`, not of the Python script.
- **The Alard–Lupton kernel is incomplete:** line continuations in `Alard_Lupton()` mean it uses only its first terms. Bramich (the default) is not affected.
- **No RA wrap-around:** frame pairing doesn't handle RA near 0h.
- **Older library versions needed:** the code needs NumPy < 2 (it uses `np.float_`) and loads models in legacy HDF5 Keras format.

Contributions are welcome.

## Citation

If you use PyLMT, please cite the pipeline paper, and the census paper for ILMT detections:

**Pipeline paper**
Pranshu, K., Misra, K., Ailawadhi, B., Dubey, M., Dukiya, N., Filali, S., Hickson, P., Kumar, B., Negi, V., Surdej, J. (2025).
*PyLMT: a transient detection pipeline for the 4-m International Liquid Mirror Telescope.*
MNRAS, 538(1), 133–152. [doi:10.1093/mnras/staf206](https://doi.org/10.1093/mnras/staf206) · [arXiv:2502.00556](https://arxiv.org/abs/2502.00556) · [ADS](https://ui.adsabs.harvard.edu/abs/2025MNRAS.538..133P/abstract)

**Transient and variable census**
Pranshu, K., Misra, K., Ailawadhi, B., Dubey, M., Dukiya, N., Filali, S., Hickson, P., Kumari, P., Mehra, G. S., Negi, V., Pandey, J. C., Pospieszalska-Surdej, A., Surdej, J., Yadav, S. (2026).
*Demonstrating the Time-domain Capabilities of the 4 m International Liquid Mirror Telescope: An Early Census of Transient and Variable Detections.*
PASP, 138(10), 104503. [doi:10.1088/1538-3873/aea3e4](https://doi.org/10.1088/1538-3873/aea3e4) · [arXiv:2609.02221](https://arxiv.org/abs/2609.02221) · [ADS](https://ui.adsabs.harvard.edu/abs/2026PASP..138j4503P/abstract)

```bibtex
@article{2025MNRAS.538..133P,
  author  = {Pranshu, Kumar and Misra, Kuntal and Ailawadhi, Bhavya and Dubey, Monalisa and
             Dukiya, Naveen and Filali, Sara and Hickson, Paul and Kumar, Brajesh and
             Negi, Vibhore and Surdej, Jean},
  title   = {{PyLMT: a transient detection pipeline for the 4-m International Liquid Mirror Telescope}},
  journal = {Monthly Notices of the Royal Astronomical Society},
  year    = {2025},
  volume  = {538},
  number  = {1},
  pages   = {133--152},
  doi     = {10.1093/mnras/staf206},
  eprint  = {2502.00556},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.IM}
}

@article{2026PASP..138j4503P,
  author  = {Pranshu, Kumar and Misra, Kuntal and Ailawadhi, Bhavya and Dubey, Monalisa and
             Dukiya, Naveen and Filali, Sara and Hickson, Paul and Kumari, Priyanshi and
             Mehra, Gokul Singh and Negi, Vibhore and Pandey, Jeewan C. and
             Pospieszalska-Surdej, Anna and Surdej, Jean and Yadav, Sarvesh},
  title   = {{Demonstrating the Time-domain Capabilities of the 4 m International Liquid Mirror Telescope: An Early Census of Transient and Variable Detections}},
  journal = {Publications of the Astronomical Society of the Pacific},
  year    = {2026},
  volume  = {138},
  number  = {10},
  eid     = {104503},
  doi     = {10.1088/1538-3873/aea3e4},
  eprint  = {2609.02221},
  archivePrefix = {arXiv}
}
```

## Author

**Kumar Pranshu**: design and development of the pipeline.

## Acknowledgements

Thanks to the ILMT collaboration. The two astrometric alignment variants (`WCS_align_Paul.py`, `WCS_align_vibhore.py`) correspond to the astrometric calibration approaches of Paul Hickson and Vibhore Negi. The `FunArray` padded-slicing helper is adapted from a Stack Overflow answer by M. Seifert. `remove_wcs` in `cutout.py` is adapted from [AutoPhOT](https://github.com/Astro-Sean/autophot).

## License

Released under the MIT License; see [`LICENSE`](LICENSE).
