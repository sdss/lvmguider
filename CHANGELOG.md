# Changelog

## Next release

### ✨ Improved

* [#49](https://github.com/sdss/lvmguider/pull/49): Read the data model only once, which reduces the time needed to update the files and the database after each exposure.
* In the guide loop, update the files and the database during the next exposure instead of before it. The guider waits for the updates before it stops. The next exposure starts right after the telescope correction finishes.
* Focus sweeps now fit by default a parabola to the FWHM at each focus position (`binned-parabola`). In archived sweeps the best focus has about 30% less scatter than with the spline, which is still available. The default method can be changed with `focus.fit_method` in the configuration, and for a single sweep with `--fit-method`.
* Warn during acquisition if the position angle of the field cannot be corrected because it requires a negative rotation of the k-mirror. Previously it was only output as a debug message.
* Increase the maximum rotation correction (`max_rot_correction`) from 3 to 5 degrees. With larger errors the guider does not finish the acquisition.

### 🔧 Fixed

* [#45](https://github.com/sdss/lvmguider/pull/45): Create the summary files of the night if the exposure number is larger than 32767. The type of the `spec_frameno` column is now `Int32`.
* [#46](https://github.com/sdss/lvmguider/pull/46): Do not delete the rows of other nights with the same frame number when loading data to `agcam_frame`, and do not duplicate the rows of the second camera when a frame is updated. The existing rows are kept if the new ones cannot be loaded.
* [#47](https://github.com/sdss/lvmguider/pull/47): Save the time needed to solve each camera in the `lvm.agcam` files (keyword `SOLVET`), so that the `solve_time` column of the co-added data is not empty. Loading that data to `lvmopsdb.guider_frame` requires adding the column to the table.
* [#49](https://github.com/sdss/lvmguider/pull/49): Several bugs found while replacing `pandas` with `polars`:
  * The Gaia `source_id` in the tables of sources was rounded, and did not correspond to the matched star, if any of the sources in the frame did not have a match.
  * Exposing the cameras does not fail if the data of the frames cannot be loaded because the database is not available. Guiding still needs the database to query Gaia. The connections are now always closed.
  * Focus sweeps do not fail, or return a wrong best focus, if there is a single star in some of the points. Those points have the same weight in the fit as the point with the largest scatter.
  * `Focuser.reprocess()` reads the sources from the `.parquet` files.
  * Measured offsets that are exactly zero are not loaded as null in the co-added data.
  * `WARNFWHM` compares the FWHM of the co-added frame with the median of the individual frames, instead of with itself, and does not depend on the zero point.
  * Sort the summary files of the night by telescope and frame number.
  * Fix co-adding guider frames without cameras, querying a field without Gaia sources, and reprocessing old frames that cannot be solved.
* Subtract the dark before extracting the sources. Previously it was only used to measure the zero points. The measured FWHM is about 8% smaller, and some faint stars may no longer be detected.
* The `guide` command fails, instead of finishing successfully, if it is rejected because the guider is not idle.
* If a focus sweep fails or is cancelled, move the focuser back to its position before the sweep. The sweep does not start if that position cannot be read.
* The position angle of a field that is not rotated is 0, not 360.
* Use the same pixel convention for all the astrometric solutions of the cameras. The WCS from astrometry.net was shifted by 1.5 pixels in each axis, and the positions of the Gaia sources by half a pixel, so some sources were not matched. The pointing measured with the full frame is not affected.
* Measure the position angle at the centre of the field, instead of at the centre of the matched sources. If only one camera was solved the position angle was wrong by about 0.5 degrees times the tangent of the declination, and so was the correction applied to the k-mirror. The global co-adds are also fixed (`PAMEAS` and `WARNPA`).
* Use double precision for the Gaia coordinates with which the WCS is fitted. The type of the `ra_epoch` and `dec_epoch` columns in the tables of sources is now `Float64`.
* The columns with the fits to the marginal distributions of the sources (`x1`, `xstd`, `xrms`, `xfitvalid`, and the same for `y`) had the values for the other axis, and the centres were wrong. The FWHM is not affected.
* A `guide` command that is rejected does not replace the guider that is running. Previously, commands such as `corrections` or `reset-pixel` stopped having an effect on the guide loop.
* The guider does not remain set if the cameras fail before the guide loop starts, so commands such as `corrections` fail, as they do when the guider is not running. They also fail while the `guide` command is waiting for the cameras to be idle.
* Guide loop:
  * Increase the exposure time, up to 18 seconds, while the frames cannot be solved. It goes back to the requested exposure time when a frame is solved.
  * Do not leave the `PROCESSING` bit set in the status after a frame that cannot be solved.
  * `GUIDMODE` in the `lvm.guider` files is the mode with which the frame was solved, not the one after it. The frame that completes the acquisition is now `acquisition`, and is not included in the statistics of the co-adds that use only guide frames.
* Cameras:
  * If the last dark was taken in a previous night, use that file. Previously a file with the same name in the new night was used, which could be a sky frame. In that case `DARKFILE` has the full path to the dark.
  * `expose --loop` can be stopped with `stop`, and is rejected if the guider is running.
  * Wait for the cameras, and reconnect them after a timeout, if they do not report their status. Previously they were considered idle.
  * Keep the additional header keywords, such as `ISFSWEEP`, if the exposure is retried.
* Focus:
  * Repeat the sweep with a step twice as large if the best focus is outside its range, also when fitting a spline, which is the default. Previously the end of the range was accepted as the best focus.
  * Fail if the parabola does not have a minimum, instead of moving to its maximum.
  * Fit a spline to sweeps with only three points, and never add an additional point to the sweep.
  * `adjust-focus` reports the correct reference temperature.
  * Fix importing `lvmguider.focus` before the actor.
* Co-adds:
  * `WARNPA` compares the PA with that of the field including the 180 degrees between them. Previously it was always true if the full frame was solved.
  * `NSTACKED` is the number of frames that were stacked, not the range of frame numbers.
  * `PADRIFT`, and the QA plots of the PA, are correct if the PA crosses 360 or, for the error with respect to the field, 180 degrees.
  * If none of the frames of one camera can be stacked, create the co-add with the other one. The file does not include the extension for the missing camera.
  * Close all the figures of the QA plots.
* Processing of the co-adds:
  * `coadds-watch` exits with an error if it cannot continue. Previously it stopped working but the process did not exit.
  * Create the summary files of the night, with the correct exposure numbers, if the tables of some of the co-adds are missing.
  * `coadd_to_database()` uses the exposure number in the name of the file if it is not provided, and fails if there is none, instead of deleting all the data of the telescope.
  * Create the directory for the reprocessed guider files if it does not exist.
* Sources and astrometry:
  * Return the output of astrometry.net also if the field is not solved.
  * Fix the limits of the pixel scale used by astrometry.net if their mean is not one. The default values do not change.
  * `AstrometrySolution.pixel_scale` does not depend on the rotation of the field.
  * `get_crota2()` is correct for a WCS with `PC` and different values of `CDELT`.
  * `full_frame_to_ag()` is the inverse of `ag_to_full_frame()`.
  * Extract sources close to the border of the image if `exclude_border=False`.
* Files and command line:
  * Fail with a clear message if the actor is started without a configuration file, from `--config-file` or `LVMGUIDER_CONFIG_FILE`. The default file did not exist.
  * `update_fits()` keeps the data of the extension if only the header is updated, and accepts a dictionary for new extensions.
  * `create_summary_table()` works with the current format of the files.
  * `get_guider_files_from_spec()` selects the camera also when matching by time, and `get_guider_path()` ignores the names of the directories.

### ⚙️ Engineering

* [#44](https://github.com/sdss/lvmguider/pull/44): Prepare the repository for development with AI agents:
  * Add `AGENTS.md` with instructions for AI agents.
  * Declare `click` and `packaging` as dependencies, split the development dependencies in groups, and fix all the errors reported by `ty`.
  * Check types in CI, and use the locked versions of the dependencies in all the workflows.
  * Build the documentation with Python 3.13.
  * Add a test suite that runs the guider and the co-adds against a simulated telescope. Tests for known bugs are marked as expected failures.
* [#49](https://github.com/sdss/lvmguider/pull/49): Replace `pandas` with `polars`:
  * Remove `pandas`, `fastparquet`, and `pyarrow`. `pandas` is still installed as a dependency of `seaborn`. The columns and types of the `.parquet` files do not change, but they do not include the `pandas` metadata and index (`__index_level_0__`) anymore. To read them with `pandas` use `dtype_backend="pyarrow"`, since otherwise the columns of integers with missing values, such as `source_id`, are converted to floats.
  * Spawn the processes used to co-add frames in parallel, since `polars` cannot be used after a fork.


## 0.9.0 - December 27, 2026

### ✨ Improved

* [#36](https://github.com/sdss/lvmguider/pull/36) Improves handling of rotator corrections. This PR also introduces the `acquire_in_rot` option which allows defining whether to acquire or guide in rotation separately. Note that `guide_in_rot` now applies only while guiding; previously it applied only during acquisition. By default, both `acquire_in_rot` and `guide_in_rot` are set to `false`. When acquiring in rotation, guiding does not start if the PA could not be measured.
* [#39](https://github.com/sdss/lvmguider/pull/39): Stagger the exposures of the telescopes so that their cameras do not read out at the same time, which makes them more likely to drop off the network. This can be configured or disabled in the `exposure_stagger` section of the configuration.

### ⚙️ Engineering

* Update configuration for Ruff and ty and reformat files.
* Update workflows.


## 0.8.1 - November 11, 2025

### ✨ Improved

* Report offset from temperature focus.
* Upgrade to `sdsstools>=1.9.5` and `sdss-clu>=2.6.0`.


## 0.8.0 - October 25, 2025

### ✨ Improved

* [#27](https://github.com/sdss/lvmguider/pull/27) Apply rotation and translation corrections independently, starting with rotation until the rotator has converged. The first correction, however, applies both rotation and translation at once to minimize the number of telescope offsets.
* Add solve time to the guider solution metadata and output files.

### ⚙️ Engineering

* Back to using the official `sep` package from `sep-developers/sep` now that it's maintained again.
* Test using Python 3.14.


## 0.7.0 - February 27, 2025

### ✨ Improved

* Add `BENTEMPI` and `BENTEMPO` keywords to the co-added frames and Parquet files.
* By default, `wait_until_cameras_are_idle` will reconnect the cameras if they are not idle after the timeout.

### ⚙️ Engineering

* Remove `nptyping` which is not compatible with Numpy 2.0.
* Ensure support for 3.10-3.13.
* Update workflows and Docker image building.


## 0.6.0 - November 28, 2024

### ✨ Improved

* Improve stopping the guider when it is sleeping between exposures.

### 🔧 Fixed

* Do not show `PROCESSING` status after processing completes.

### ⚙️ Engineering

* Use `uv` for packaging and update workflows.


## 0.5.4 - July 23, 2024

### ✨ Improved

* [#24](https://github.com/sdss/lvmguider/pull/24) Ensure group write permissions for new files in Docker container.

### ⚙️ Engineering

* Format and lint using `ruff`.
* Relax Python requirement to `>=3.10,<4`.


## 0.5.3 - June 1, 2024

### 🔧 Fixed

* Fixed dynamically setting `additionalProperties: true` in the schama. Apparently something has changed with `jsonschema 4.22.0` and now changing the schema in the actor is not sufficient; one must then recreate the validator with the modified schema.


## 0.5.2 - June 1, 2024

### 🔧 Fixed

* Fix comment for keyword `REFFILE` being too long when the keyword is populated.


## 0.5.1 - February 12, 2024

### ✨ Improved

* Added `AIRMASS` and `GUIDERV` keywords to co-add FITS files and data frames.


## 0.5.0 - February 7, 2024

### 🚀 New

* Added `RA`, `DEC`, `FWHM`, `ISFSWEEP` to the `PROC` headers, `FrameData`, and `lvmops.agcam_frame`. All AG frames are now loaded to the database, not only those associated with an exposure.
* `Focuser` now uses a temperature model to estimate the initial best focus.
* Added `adjust-focus` and `focus-info` commands. If a focus sweep has been previously executed, `adjust-focus` can be used to adjust the focuser position based on the delta temperature between the bench temperature during the focus sweep and the current temperature.

### ✨ Improved

* Use inverse standard deviation as weights for the focus spline fit.
* `Focuser` now has an option to require the best resulting focus to be in the range of focuser positions tested or it will automatically repeat the focus sweep with a larger step size.


## 0.4.2 - January 31, 2024

### ✨ Improved

* Upgraded `astropy` to 6.0.0. The docker image now tries (but continues if it fails) to update the `astropy-iers-data` package before running the actor and internally `lvmguider` should never try to download IERS data over the internet.

### 🔧 Fixed

* Fixed `pandas` deprecation in `lvmguider.extraction`.


## 0.4.1 - November 5, 2023

### 🔧 Fixed

* Actually import the `corrections` command.
* Use WCS to determine `RAMEAS`, `DECMEAS`, `PAMEAS` in co-added images.
* Wrap `offset_pa` in the -180 to 180 range.


## 0.4.0 - September 28, 2023

In addition to the changes listed under `0.4.0b2`, this version provides:

### 🚀 New

* [#8](https://github.com/sdss/lvmguider/pull/8) Added `corrections` command.

### 🔧 Fixed

* Reported FWHM were actually Gaussian sigmas. This has not been fixed.
* Improved matching of extracted sources with Gaia DR3.


## 0.4.0b2 - September 14, 2023

In addition to the changes listed under `0.4.0b1`, this version provides:

### 🚀 New

* [#7](https://github.com/sdss/lvmguider/pull/7) `stop` command now cancels the guider task for faster performance.

### ✨ Improved

* If a single camera fails to match with Gaia during guiding, retry that camera using astrometry.net.
* Use 25% percentile to calculate the FWHM.

### 🔧 Fixed

* The co-add file watcher seemed to skip files. Apparently this happens because some events are detected as a file being moved (from a temporary file to the final `.fits.gz` file) instead of a file creation. This version handles both kinds of events.
* Various fixes for the co-added code when dealing with missing data.


## 0.4.0b1 - September 12, 2023

### 🚀 New

* [#5](https://github.com/sdss/lvmguider/pull/5) Major refactor of the guider code.
  * Extracted sources are always matched to Gaia DR3 regardless of whether the solution was obtained using astrometry.net or kd-tree. `lmag` zero points are calculated for each source.
  * Once acquisition is complete the WCS of the individual cameras is determined from the Gaia cross-match, and not by tranlating the reference WCS using the measured offset. This allows each new WCS to also reflect changes in PA.
  * Average zero points and PAs are output.
  * All the metadata is carried out in two dataclasess, `CameraSolution` and `GuiderSolution`.
  * The output data model has changed. Former `proc-` files are now named `lvm.{telescope}.guider`, and sources are saved as `parquet` tables. The latter allows to preserve the column types in the presence of missing data.
* [#6](https://github.com/sdss/lvmguider/pull/6) Major improvements to co-adding code. QA plots generated during the co-adding process and the results are loaded to the database.
* Implemented guiding in rotation/PA.
* Added script to reprocess all MJDs at LCO and generate co-added products.
* Added file watcher to generate co-adds during the night. Updated the container image to support running the file watcher as a Kubernetes service.

### ✨ Improved

* Improved the sigma clipping of FWHM outliers.

### 🏷️ Changed

* Renamed references to "master frame" to "full frame". Coordinates are now referred to as `x_ff` and `y_ff`.


## 0.3.0 - September 1, 2023

### 🚀 New

* [#3](https://github.com/sdss/lvmguider/pull/3) Plotting of focus sweep and fit data using a cubic spline.
* [#4](https://github.com/sdss/lvmguider/pull/4) Added code to generate co-added frames and QA metrics. This code will probably change significantly before it's used routinely.

### ✨ Improved

* Command telescope offsets with more relaxed thresholds for axis errors. Timeout and continue guiding if the offset takes longer than a certain amount of time.
* Command PlaneWave offsets with more relaxed `axis_error` and a reasonable timeout to prevent offsets taking long to complete under windy conditions.


## 0.2.1 - August 20, 2023

### ✨ Improved

* Use actor model for `lvm.TEL.foc` to reduce polling.
* Round up `focus_position`.
* Prevent `astropy` from downloading data from the internet.

### 🔧 Fixed

* Set guider to `IDLE`` after` `stop --now`.


## 0.2.0 - August 14, 2023

### ✨ Improved

* [#2](https://github.com/sdss/lvmguider/pull/2) Improvements to `proc-` file and WCS:
  * Set `WCSMODE` in header.
  * Solve both cameras at the same time.
  * Store WCS for individual images in PROC extension (only for acquisition frames).
  * Add reference frames to `proc-` file.
  * Update `proc-` file WCS during guiding using reference WCS and offsets.
  * Fix offsets in header.
* Take into account the offset of the reference image when guiding.
* Handle compressed AG images.

### 🔧 Fixed

* Fix a cosine of the declination in the calculation of the offsets during guiding, which caused guiding to drift away and revert to acquisition.
* Fix cases in which the measured position would not be reported.
* Fix repeated `-t` flag in `expose` command.
* Fix some cases in which the sequence number for the next AG exposure would be off or would use a sequence number for which exposures already existed.

### ⚙️ Engineering

* Lint using `ruff`.


## 0.1.0 - July 26, 2023

### 🚀 New

* Initial version of the guider with functioning focus, acquisition, and guiding routines.
