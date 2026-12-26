'''
Several plots/figures describing the dataset.
'''
import matplotlib.pyplot as plt
import numpy as np
import geopandas as gpd
import pandas as pd
import rasterio as rio
import os
from PIL import Image
from glob import glob
import math
import argparse
from datetime import datetime
from shapely import wkt
from matplotlib.patches import Patch

# HARD-CODED US STATE POLYGONS SOURCE
STATE_SHP = "../cb_2024_us_state_500k/cb_2024_us_state_500k.shp"
PLOT_CRS  = "EPSG:5070"

# DYNAMICWORLD COLORS & LABELS
dw_colors = {
0:"419bdf",
1:"397d49",
2:"88b053",
3:"7a87c6",
4:"e49635",
5:"dfc35a",
6:"c4281b",
7:"a59b8f",
8:"b39fe1"}

dw_labels = {
0:"water",
1:"trees",
2:"grass",
3:"flooded_vegetation",
4:"crops",
5:"shrub_and_scrub",
6:"built",
7:"bare",
8:"snow_and_ice"}

# MATPLOTLIB PRESETS
plt.style.use('fast')
plt.rcParams['font.family'] = 'Courier'
plt.rcParams['font.size'] = 10
fig_size_normal=(8,5)
fig_size_wide=(16,4)

################################################################################
# POLYGONS
################################################################################
def filter_tiles(geo_df,drop):
	'''
	Parameters:
	-----------
	geo_df: gpd.GeoDataFrame
	drop: [str]
	'''
	pass


def plot_tile_polygons():
	'''
	Plot a combined set of polygons for AOI and MGRS tiles.

	Parameters:
	----------
	us_geom: str
		path to a .shp file for US state geometries.
	'''
	# ---------------------------------------------------------------------------
	# 1. LOAD FILES
	# ---------------------------------------------------------------------------	
	# LOAD US GEOM
	states      = gpd.read_file(STATE_SHP)
	territories = ['PR','AS','VI','MP','GU','AK','HI']
	contiguous  = states[~states['STUSPS'].isin(territories)]

	# TILES IN DATASET
	tile_geometries_file = "./search/search_results_geometries.tsv"
	with open(tile_geometries_file,'r') as fp:
		lines = fp.readlines()
	safe_ids  = [l.split('\t')[0] for l in lines]
	tile_geom = [l.split('\t')[1].split(';')[1].rstrip("'") for l in lines]

	# ---------------------------------------------------------------------------
	# 2. EXTRACT MGRS TILE ID/SEPARATE DROPPED
	# ---------------------------------------------------------------------------
	mgrs = [s.split("_")[5] for s in safe_ids]
	unique_mgrs,unique_mgrs_idx = np.unique(mgrs,return_index=True)
	unique_tile_geom = np.array(tile_geom)[unique_mgrs_idx]

	dropped_tiles = ["T11SKD","T11TKE"]

	bad_mask = np.isin(unique_mgrs,dropped_tiles)
	bad_mgrs      = unique_mgrs[bad_mask]
	bad_tile_geom = unique_tile_geom[bad_mask]
	good_mgrs      = unique_mgrs[~bad_mask]
	good_tile_geom = unique_tile_geom[~bad_mask]

	# ---------------------------------------------------------------------------
	# 3. PARSE WKT GEOMETRIES
	#    Raw format: geography'SRID=4326;POLYGON ((...))' — strip the prefix.
	# ---------------------------------------------------------------------------
	good_tile_wkts = [wkt.loads(s) for s in good_tile_geom]
	tile_df = pd.DataFrame({"tile": good_mgrs})
	tile_gdf = gpd.GeoDataFrame(
	    tile_df,
	    geometry=good_tile_wkts,
	    crs="EPSG:4326"
	)

	bad_tile_wkts = [wkt.loads(s) for s in bad_tile_geom]
	bad_tile_df   = pd.DataFrame({"tile": bad_mgrs})
	bad_tile_gdf  = gpd.GeoDataFrame(
	    bad_tile_df,
	    geometry=bad_tile_wkts,
	    crs="EPSG:4326"
	)

	# ---------------------------------------------------------------------------
	# 4. PROJECT TO COMMON CRS
	# ---------------------------------------------------------------------------
	contiguous    = contiguous.to_crs(PLOT_CRS)
	tile_gdf      = tile_gdf.to_crs(PLOT_CRS)
	bad_tile_gdf  = bad_tile_gdf.to_crs(PLOT_CRS)

	# ---------------------------------------------------------------------------
	# 5. PLOT
	# ---------------------------------------------------------------------------
	fig, ax = plt.subplots(1,1,figsize=(12,12))

	contiguous.plot(ax=ax,color='white',alpha=1.0,edgecolor='black',linewidth=0.25)
	tile_gdf.plot(ax=ax,color='blue',alpha=0.2,edgecolor='blue',linewidth=1.0)
	bad_tile_gdf.plot(ax=ax,color='red',alpha=0.1,edgecolor='red',linewidth=1.0)

	# zoom in
	xmin, ymin, xmax, ymax = contiguous.total_bounds
	# print(f"X:{xmin}--{xmax} | Y: {ymin}--{ymax}")
	x_range = xmax - xmin
	y_range = ymax - ymin
	xmax = x_range*0.3 + xmin
	ymax = y_range*0.85 + ymin	
	ymin = y_range*0.25 + ymin


	ax.set_xlim(xmin,xmax)
	ax.set_ylim(ymin,ymax)

	# title, layout, etc
	# ax.set_title("Sentinel-2 Tiles",fontsize=24)
	ax.set_axis_off()
	plt.tight_layout()
	plt.savefig("./figures/tiles.png")


def plot_tile_polygons_with_split():

	# with open('./split.txt','r') as fp:
	# 	lines = fp.readlines()
	# ...etc etc

	te_tiles = ['T11SQV', 'T10TEL', 'T10SFG']
	va_tiles = ['T10TFK', 'T11SLC', 'T10SEH']
	tr_tiles = ['T10TFL', 'T12TVK', 'T11SQA', 'T10SEJ', 'T10SGJ', 'T11SPS', 'T12TXL', 'T12TUL', 'T10TFM', 'T11SQU', 'T12TVM', 'T10TGK', 'T12SVG']
	tile_geometries_file = "./search/search_results_geometries.tsv"

	# ---------------------------------------------------------------------------
	# 1. LOAD FILES
	# ---------------------------------------------------------------------------	
	# LOAD US GEOM
	states      = gpd.read_file(STATE_SHP)
	territories = ['PR','AS','VI','MP','GU','AK','HI']
	contiguous  = states[~states['STUSPS'].isin(territories)]

	# TILES IN DATASET
	tile_geometries_file = "./search/search_results_geometries.tsv"
	with open(tile_geometries_file,'r') as fp:
		lines = fp.readlines()
	safe_ids  = [l.split('\t')[0] for l in lines]
	tile_geom = [l.split('\t')[1].split(';')[1].rstrip("'") for l in lines]

	# ---------------------------------------------------------------------------
	# 2. EXTRACT MGRS TILE ID/SEPARATE DROPPED
	# ---------------------------------------------------------------------------
	mgrs = [s.split("_")[5] for s in safe_ids]
	unique_mgrs,unique_mgrs_idx = np.unique(mgrs,return_index=True)
	unique_tile_geom = np.array(tile_geom)[unique_mgrs_idx]

	dropped_tiles = ["T11SKD","T11TKE"]

	bad_mask = np.isin(unique_mgrs,dropped_tiles)
	bad_mgrs      = unique_mgrs[bad_mask]
	bad_tile_geom = unique_tile_geom[bad_mask]
	good_mgrs      = unique_mgrs[~bad_mask]
	good_tile_geom = unique_tile_geom[~bad_mask]

	te_mask = np.isin(good_mgrs,te_tiles)
	va_mask = np.isin(good_mgrs,va_tiles)
	tr_mask = np.isin(good_mgrs,tr_tiles)

	te_mgrs = good_mgrs[te_mask]
	va_mgrs = good_mgrs[va_mask]
	tr_mgrs = good_mgrs[tr_mask]
	te_geom = good_tile_geom[te_mask]
	va_geom = good_tile_geom[va_mask]
	tr_geom = good_tile_geom[tr_mask]

	# ---------------------------------------------------------------------------
	# 3. PARSE WKT GEOMETRIES
	# ---------------------------------------------------------------------------
	te_wkts = [wkt.loads(s) for s in te_geom]
	te_df = pd.DataFrame({"tile": te_mgrs})
	te_gdf = gpd.GeoDataFrame(
	    te_df,
	    geometry=te_wkts,
	    crs="EPSG:4326"
	)

	va_wkts = [wkt.loads(s) for s in va_geom]
	va_df = pd.DataFrame({"tile": va_mgrs})
	va_gdf = gpd.GeoDataFrame(
	    va_df,
	    geometry=va_wkts,
	    crs="EPSG:4326"
	)

	tr_wkts = [wkt.loads(s) for s in tr_geom]
	tr_df = pd.DataFrame({"tile": tr_mgrs})
	tr_gdf = gpd.GeoDataFrame(
	    tr_df,
	    geometry=tr_wkts,
	    crs="EPSG:4326"
	)

	# ---------------------------------------------------------------------------
	# 4. PROJECT TO COMMON CRS
	# ---------------------------------------------------------------------------
	contiguous    = contiguous.to_crs(PLOT_CRS)
	te_gdf      = te_gdf.to_crs(PLOT_CRS)
	va_gdf      = va_gdf.to_crs(PLOT_CRS)
	tr_gdf      = tr_gdf.to_crs(PLOT_CRS)

	# ---------------------------------------------------------------------------
	# 5. PLOT
	# ---------------------------------------------------------------------------
	fig, ax = plt.subplots(1,1,figsize=(12,12))

	contiguous.plot(ax=ax,color='white',alpha=1.0,edgecolor='black',linewidth=0.25)
	te_gdf.plot(ax=ax,color='blue',alpha=0.2,edgecolor='blue',linewidth=1.0)
	va_gdf.plot(ax=ax,color='red',alpha=0.2,edgecolor='red',linewidth=1.0)
	tr_gdf.plot(ax=ax,color='green',alpha=0.2,edgecolor='red',linewidth=1.0)

	# zoom in
	xmin, ymin, xmax, ymax = contiguous.total_bounds
	# print(f"X:{xmin}--{xmax} | Y: {ymin}--{ymax}")
	x_range = xmax - xmin
	y_range = ymax - ymin
	xmax = x_range*0.3 + xmin
	ymax = y_range*0.85 + ymin	
	ymin = y_range*0.25 + ymin
	ax.set_xlim(xmin,xmax)
	ax.set_ylim(ymin,ymax)

	# title, layout, etc
	# ax.set_title("Sentinel-2 Tiles",fontsize=24)
	ax.set_axis_off()
	plt.tight_layout()
	plt.savefig("./figures/tiles_split.png")


################################################################################
# ENTIRE TILE RASTERS
################################################################################
def plot_s2(band_folder):
	'''
	Plot an RGB image.
	'''

	assert os.path.isdir(band_folder), f"No directory found in {band_folder}"

	# GET PATHS AND RASTERIO READERS/POINTERS
	band_regex = f"{band_folder}/GRANULE/*/IMG_DATA/R10m/*_B0[2348]_10m.jp2"
	band_paths = sorted(glob.glob(band_regex))
	# band_paths = band_paths[::-1][1:] + [band_paths[-1]]
	band_paths = band_paths[::-1][1:] # RGB
	band_readers = [rio.open(p,'r',tiled=True) for p in band_paths]

	# BAND METADATA
	band_kwargs = band_readers[0].meta.copy()
	band_kwargs.update({
		'count':3,
		'driver':'JP2OpenJPEG','codec':'J2K',
		'dtype':'uint8',
		'quality':100,
		'reversible':True
		})


	#LOAD BANDS
	r,g,b = (_.read(1) for _ in band_readers[0:3])
	rgb   = np.stack([r,g,b],axis=0).astype(np.uint16)

	# GET ZEROS
	zero_mask = rgb == 0
	and_zero_mask = zero_mask.all(axis=0)

	# CLIP AND NORMALIZE -- FOR PLOT
	# max_cutoff = [np.percentile(b[~rgb_zero_mask[i]],99) for i,b in enumerate(rgb)]
	max_cutoff = np.percentile(rgb[~zero_mask],99)
	rgb = np.clip(rgb,0,max_cutoff)
	rgb = np.round(rgb/max_cutoff * 255).astype(np.uint8)

	# SET ZEROS
	rgb[:,and_zero_mask] = [[0],[0],[0]]

	# SET OUT PATH
	safe_id  = img_path.split('/')[-1].split(".SAFE")[0]
	out_path = f"./figures/{safe_id}_bands.tif"

	# OUT PTR WRITE
	out_ptr.open(out_path,'w',**kwargs)
	out_ptr.write(rgb,indexes=[1,2,3])
	out_ptr.close()

	# STDOUT
	print(f"file written to {out_path}")


def plot_dw(img_path):
	'''
	Plot a DynamicWorld V1 image.
	'''

	assert os.path.isfile(img_path), f"No file in {img_path}"

	# READ METADATA
	in_ptr = rio.open(img_path,'r')

	# READ ARRAY
	dw_arr = in_ptr.read(1)

	# FIND CATEGORIES
	white_mask = dw_arr == 1 #water
	gray_mask  = dw_arr == 0 #no data
	black_mask = ~(white_mask | gray_mask) #land/everything else

	# SET COLORS
	dw_arr[white_mask] = 255
	dw_arr[black_mask] = 0
	dw_arr[gray_mask]  = 128
	arr_3d = np.repeat(dw_arr[np.newaxis,:,:],repeats=3,axis=0)

	# SET OUT PATH
	dw_tile_id = img_path.split('/')[-1].split('.')[0]
	out_path   = f"./figures/{dw_tile_id}_binary.tif"	

	# OUT POINTER WRITE
	meta_kwargs = in_ptr.meta.copy()	
	meta_kwargs.update({'count':3,'compress':'lzw'})
	out_ptr = rio.open(out_path,'w',**meta_kwargs)
	out_ptr.write(arr_3d)
	out_ptr.close()
	print(f"file written to {out_path}")


def plot_dw_original(img_path):
	'''
	Plot a DynamicWorld V1 image. All 8 original classes.
	'''

	assert os.path.isfile(img_path), f"No file in {img_path}"

	# READ METADATA
	in_ptr = rio.open(img_path,'r')
	meta_kwargs = in_ptr.meta.copy()

	# READ ARRAY
	dw_arr = in_ptr.read(1)

	# FINAL ARRAY
	out_arr = np.zeros((3,dw_arr.shape[0],dw_arr.shape[1])).astype(np.uint8)

	for original_label in dw_colors:
		hex_value = dw_colors[original_label]
		r = int(hex_value[0:2], 16)
		g = int(hex_value[2:4], 16)
		b = int(hex_value[4:6], 16)
		mask = dw_arr == original_label+1 #stored images are shifted

		out_arr[:,mask] = [[r],[g],[b]]

	# SET NO-DATA AS BLACK
	no_data_mask = dw_arr == 0
	out_arr[:,no_data_mask] = [[0],[0],[0]]

	# SET OUT PATH
	dw_tile_id = img_path.split('/')[-1].split('.')[0]
	out_path = f"./figures/{dw_tile_id}_color.tif"

	# POINTER WRITE
	meta_kwargs = in_ptr.meta.copy()	
	meta_kwargs.update({'count':3,'compress':'lzw'})
	out_ptr = rio.open(out_path,'w',**meta_kwargs)
	out_ptr.write(out_arr)
	out_ptr.close()
	print(f"file written to {out_path}")


################################################################################
# ENTIRE TILE RASTERS -- GRIDS
################################################################################
def get_borders(s2_reader,dw_reader):
	'''
	Align and get usable are as done in chipping (chip.py)
	'''
	########## 1. REMOVE DW NO-DATA BORDERS(~1-2px each side) ##########
	dw_top    = 0
	dw_bottom = dw_src.height-1
	dw_left   = 0
	dw_right  = dw_src.width-1

	while(True):
		row = dw_src.read(1,window=rio.windows.Window(0,dw_top,dw_src.width,1))
		if row.sum() == 0:
			dw_top += 1
		else:
			break

	while(True):
		row = dw_src.read(1,window=rio.windows.Window(0,dw_bottom,dw_src.width,1))
		if row.sum() == 0:
			dw_bottom -= 1
		else:
			break

	while(True):
		col = dw_src.read(1,window=rio.windows.Window(dw_left,0,1,dw_src.height))
		if col.sum() == 0:
			dw_left += 1
		else:
			break

	while(True):
		col = dw_src.read(1,window=rio.windows.Window(dw_right,0,1,dw_src.height))
		if col.sum() == 0:
			dw_right -= 1
		else:
			break

	dw_ij = {'top':dw_top, 'bottom':dw_bottom, 'left':dw_left, 'right':dw_right}

	########### 2.MATCH DW to S2 (DW has ~20px less on each side) ##########
	# DW ij's (px indices) to DW xy's (coords)
	dw_xy_ul = dw_src.xy(dw_ij['top'],dw_ij['left'],offset='center')
	dw_xy_lr = dw_src.xy(dw_ij['bottom'],dw_ij['right'],offset='center')

	# DW xy's (coords) to S2 ij's (px indices) -- DW is smaller
	s2_ij = {}
	s2_ij['top'],s2_ij['left']     = s2_src.index(dw_xy_ul[0],dw_xy_ul[1],op=math.floor)
	s2_ij['bottom'],s2_ij['right'] = s2_src.index(dw_xy_lr[0],dw_xy_lr[1],op=math.floor)

	########## 3.REMOVE S2 TILE OVERLAP & MATCH DW ##########
	if s2_ij['top'] < 492: #shift top border down
		delta        = 492 - s2_ij['top']
		s2_ij['top'] = 492
		dw_ij['top'] = dw_ij['top'] + delta

	if s2_ij['bottom'] > 10487: #shift bottom border up
		delta           = s2_ij['bottom'] - 10487
		s2_ij['bottom'] = 10487	
		dw_ij['bottom'] = dw_ij['bottom'] - delta

	if s2_ij['left'] < 492: #shift left border right
		delta         = 492 - s2_ij['left']
		s2_ij['left'] = 492	
		dw_ij['left'] = dw_ij['left'] + delta

	if s2_ij['right'] > 10487: #shift right border left
		delta          = s2_ij['right'] - 10487
		s2_ij['right'] = 10487		
		dw_ij['right'] = dw_ij['right'] - delta

	# Return two dicts
	return s2_ij,dw_ij


def get_windows(borders):
	# number of pixel rows and cols within borders	
	n_px_rows = borders['bottom'] + 1 - borders['top']
	n_px_cols = borders['right'] + 1 - borders['left']

	#nr of blocks
	block_rows = (n_px_rows - CHIP_SIZE) // STRIDE + 1
	block_cols = (n_px_cols - CHIP_SIZE) // STRIDE + 1
	N_blocks = block_rows * block_cols

	windows = []
	for k in range(N_blocks):
		i = k // block_cols
		j = k % block_cols
		row_start = i * STRIDE + borders['top']
		col_start = j * STRIDE + borders['left']
		W = Window(col_start,row_start,CHIP_SIZE,CHIP_SIZE)
		windows += [[(i,j),W]]

	return windows

	
def plot_bands_windows(img_path):
	pass


def plot_label_windows(s2_img_path,dw_img_path,chip_size=256,stride=256):

	assert os.path.isfile(dw_img_path), f"No file in {dw_img_path}"
	assert os.path.isfile(s2_img_path), f"No file in {s2_img_path}"

	# INPUT READERS
	s2_reader = rio.open(s2_img_path,'r',tiled=True)
	dw_reader = rio.open(dw_img_path,'r',tiled=True)

	# COPY METADATA AND SET OUTPUT PTR
	meta_kwargs = dw_reader.meta.copy()	
	meta_kwargs.update({'count':3,'compress':'lzw','height':s2_reader.height,'width':s2_reader.width})
	out_ptr = rio.open(out_path,'w',**meta_kwargs)

	# FIND ALIGNED BOUNDARIES
	s2_borders,dw_borders = get_borders(s2_reader,dw_reader)
	s2_windows = get_windows(s2_borders)
	dw_windows = get_windows(dw_borders)

	# LABEL ARRAY
	dw_arr = dw_reader.read(1)

	# FIND CATEGORIES/ADJUST LABEL
	dw_water_mask  = dw_arr == 1 #water
	dw_nodata_mask = dw_arr == 0 #no data
	dw_land_mask   = ~(dw_water_mask | dw_nodata_mask) #land/everything else
	dw_arr[dw_water_mask]  = 255
	dw_arr[dw_land_mask]   = 0
	dw_arr[dw_nodata_mask] = 128
	dw_arr_3d = np.repeat(dw_arr[np.newaxis,:,:],repeats=3,axis=0)

	# COPY ADJUSTED LABEL TO (LARGER) S2-SIZED ARRAY
	out_arr = np.zeros((3,s2_reader.height,s2_reader.width)).astype(np.uint8)
	out_arr[:,s2_borders['top']:s2_borders['bottom'],s2_borders['left']:s2_borders['right']] = dw_arr_3d	

	# LINES TO DRAW
	red_line       = np.zeros((3,chip_size))
	red_line[0]    = 255
	yellow_line    = np.zeros((3,chip_size))
	yellow_line[0] = 255
	yellow_line[1] = 255

	# PARAM FOR SELECTION OF GOOD/BAD CHIPS
	WATER_MIN = chip_size*chip_size//4 
	WATER_MAX = chip_size*chip_size - WATER_MIN

	# SET OUT PATH
	dw_tile_id = dw_img_path.split('/')[-1].split('.')[0]
	out_path   = f"./figures/{dw_tile_id}_GRID.tif"


	for k,(rowcol,w) in enumerate(s2_windows):

		# LOAD LABEL WINDOW
		# dw_win_array = dw_reader.read(1,window=dw_windows[k][1])
		w2 = dw_windows[k][1]
		dw_win_array = dw_arr[w2.row_off:w2.row_off+chip_size, w2.col_off:w2.col_off+chip_size]

		# Copy label
		# out_arr[0,w.row_off:w.row_off+chip_size,w.col_off:w.col_off+chip_size] = dw_win_array
		# out_arr[1,w.row_off:w.row_off+chip_size,w.col_off:w.col_off+chip_size] = dw_win_array
		# out_arr[2,w.row_off:w.row_off+chip_size,w.col_off:w.col_off+chip_size] = dw_win_array

		# WINDOW IN NO-DATA -- plot just label
		if (dw_win_array==128).any():
			continue

		# WINDOW BAD RATIO -- plot label & lines
		n_water = (dw_win_arr==255).sum()
		if n_water < WATER_MIN or n_water > WATER_MAX:
			# Set lines
			for i in range(3): #3px width
				out_arr[:, w.row_off+i, w.col_off:w.col_off+chip_size]             = red_line # top row
				out_arr[:, w.row_off+chip_size-(i), w.col_off:w.col_off+chip_size] = red_line # bottom
				out_arr[:, w.row_off:w.row_off+chip_size, w.col_off+i]             = red_line # left
				out_arr[:, w.row_off:w.row_off+chip_size, w.col_off+chip_size-i]   = red_line # right
			continue

		# WINDOW GOOD RATIO -- plot label & lines
		# Set lines
		for i in range(3): #3px width
			out_arr[:, w.row_off+i, w.col_off:w.col_off+chip_size]             = yellow_line # top row
			out_arr[:, w.row_off+chip_size-(i), w.col_off:w.col_off+chip_size] = yellow_line # bottom
			out_arr[:, w.row_off:w.row_off+chip_size, w.col_off+i]             = yellow_line # left
			out_arr[:, w.row_off:w.row_off+chip_size, w.col_off+chip_size-i]   = yellow_line # right
	

	out_ptr.write(out_arr)
	out_ptr.close()
	s2_reader.close()
	dw_reader.close()
	print(f"file written to {out_path}")


################################################################################
# CHIPS
################################################################################
def plot_chip_bands(chip_path):

	assert os.path.isfile(chip_path), f"No file in {chip_path}"

	# LOAD & SEPARATE BANDS
	r,g,b,nir = Image.open(chip_path).split()
	rgb = Image.merge(mode='RGB',bands=[r,g,b])
	false_ir = Image.merge(mode='RGB',bands=[nir,r,g])

	#PATHS
	rgb_path      = f"./figures/{chip_path.split('/')[-1].replace('.tif','_rgb.tif')}"
	false_ir_path = f"./figures/{chip_path.split('/')[-1].replace('.tif','_nir.tif')}"

	# SAVE
	rgb.save(rgb_path)
	false_ir.save(false_ir_path)

	# LOG/STDOUT
	print(f"File saved to {rgb_path}.")
	print(f"File saved to {false_ir_path}.")


def plot_chip_label(chip_path):
	'''
	Copy label in dataset to same directory.
	'''

	lbl_path = chip_path.replace("_B0X.tif","_LBL.tif")
	img      = Image.open(lbl_path)
	out_path = f"./figures/{lbl_path.split('/')[-1]}"
	img.save(out_path)
	print(f"File saved to {out_path}.")


def plot_chip_panel(chip_path):
	'''
	Single figure. Plot RGB, false-color, and label side by side.
	'''

	# CHECK PATH
	assert os.path.isfile(chip_path), f"No file in {chip_path}"

	# LOAD & SEPARATE BANDS
	r,g,b,nir = Image.open(chip_path).split()
	rgb = Image.merge(mode='RGB',bands=[r,g,b])
	false_ir = Image.merge(mode='RGB',bands=[nir,r,g])
	label = Image.open(chip_path.replace("_B0X.tif","_LBL.tif"))

	# SET OUT PATH
	chip_id  = chip_path.split('/')[-1].split("_B0X.tif")[0]
	out_path = f"./figures/{chip_id}_panel.png"

	# PLOT
	fig, axes = plt.subplots(1, 3, figsize=(15, 5))
	axes[0].imshow(rgb)
	# axes[0].set_title("RGB Bands")
	axes[0].axis("off")
	axes[1].imshow(false_ir)
	# axes[1].set_title("False-color IR")
	axes[1].axis("off")
	axes[2].imshow(label,cmap='gray')
	# axes[2].set_title("Label")
	axes[2].axis("off")
	plt.tight_layout()
	plt.savefig(out_path, bbox_inches="tight", dpi=300)
	plt.close()

	# if need to adjust brightness
	# r = np.array(red)
	# g = np.array(grn)
	# b = np.array(blu)
	# n = np.array(nir)
	# factor = 255
	# new_r = Image.fromarray(((r - r.min())/(r.max()-r.min()) * factor).astype(np.uint8))
	# new_g = Image.fromarray(((g - g.min())/(g.max()-g.min()) * factor).astype(np.uint8))
	# new_b = Image.fromarray(((b - b.min())/(b.max()-b.min()) * factor).astype(np.uint8))
	# new_n = Image.fromarray(((n - n.min())/(n.max()-n.min()) * factor).astype(np.uint8))
	# rgb = Image.merge('RGB',[new_r,new_g,new_b])
	# rgb.save("./chip_rgb.jpg")
	# nrg = Image.merge('RGB',[new_n,new_r,new_g])
	# nrg.save("./chip_ngr.jpg")

	# LOG/STDOUT
	print(f"File saved to {out_path}.")


def plot_refined_label_examples(chip_dir,split='validation',seed=1,extremes=True,n_median=2,n_random=1,ndwi=False):
	'''
	DW labels (_LBL.tif) vs refine_labels.py output (_RLB.tif), both 0/255, for chips
	of a split. Default (six rows): the two with the most net water -> land change and
	the one with the most net land -> water change (extremes=True), n_median=2 chips
	around the median change and n_random=1 random chips. With extremes=False the
	figure is written as refined_labels_{split}_typical.png.
	Columns: RGB | false colour (NIR,R,G) | [NDWI] | LBL | RLB | changes (red: DW
	water -> refined land, blue: DW land -> refined water). chip_dir is the sorted dir.
	ndwi=True adds NDWI = (G-NIR)/(G+NIR) on the 8-bit chip bands, colored with each
	chip's own 2-98% range: chip.py divides every band by a different per-scene p99,
	so NDWI values (and the 0 threshold) don't compare across scenes. The file name
	then ends in _ndwi.
	'''
	split_dir = f"{chip_dir}/{split}"
	ids = sorted(f[:-len("_RLB.tif")] for f in glob("*_RLB.tif",root_dir=split_dir))
	assert ids, f"No _RLB.tif in {split_dir} (run refine_labels.py first)"

	# CHANGES PER CHIP
	rows = []
	for cid in ids:
		lbl = (np.asarray(Image.open(f"{split_dir}/{cid}_LBL.tif")) > 0).astype(np.uint8) # 0/1
		rlb = (np.asarray(Image.open(f"{split_dir}/{cid}_RLB.tif")) > 0).astype(np.uint8)
		to_land  = ((lbl == 1) & (rlb == 0)).mean()
		to_water = ((lbl == 0) & (rlb == 1)).mean()
		rows.append({'chip': cid,'to_land': to_land,'to_water': to_water,'chg': to_land+to_water,'net': to_land-to_water})
	changed = [r for r in rows if r['chg'] > 0] or rows # CHIPS THAT KEPT DW ENTIRELY ARE NOT INFORMATIVE
	by_net  = sorted(changed,key=lambda r: r['net'])
	by_chg  = sorted(changed,key=lambda r: r['chg'])
	picks   = []
	if extremes:
		picks += [(by_net[-1],'most water -> land'),(by_net[-2],'2nd most water -> land'),(by_net[0],'most land -> water')]
	lo      = max(len(by_chg)//2 - n_median//2,0)
	picks  += [(r,'around the median change') for r in by_chg[lo:lo+n_median]]
	taken   = {r['chip'] for r,_ in picks}
	pool    = [r for r in changed if r['chip'] not in taken]
	picks  += [(pool[k],'random') for k in np.random.default_rng(seed).choice(len(pool),min(n_random,len(pool)),replace=False)]

	# PER-CHIP 2-98% DISPLAY STRETCH, ALL CHANNELS TOGETHER
	def stretch(x):
		x = x.astype(np.float32)
		lo,hi = np.percentile(x,2),np.percentile(x,98)
		return np.clip((x-lo)/max(hi-lo,1e-6),0,1)

	# COLORS OF THE CHANGE PANEL
	c_water,c_land = (0.35,0.35,0.35),(0.08,0.08,0.08)
	c_to_land,c_to_water = (1.0,0.25,0.2),(0.2,0.75,1.0)

	# PLOT
	n_col    = 6 if ndwi else 5
	fig,axes = plt.subplots(len(picks),n_col,figsize=(3*n_col+(0.4 if ndwi else 0),3.1*len(picks)),squeeze=False)
	for i,(r,why) in enumerate(picks):
		cid = r['chip']
		img = np.asarray(Image.open(f"{split_dir}/{cid}_B0X.tif"))     # (H,W,4) R,G,B,NIR
		lbl = (np.asarray(Image.open(f"{split_dir}/{cid}_LBL.tif")) > 0).astype(np.uint8) # 0/1
		rlb = (np.asarray(Image.open(f"{split_dir}/{cid}_RLB.tif")) > 0).astype(np.uint8) # 0/1
		chg = np.zeros(lbl.shape+(3,))
		chg[lbl == 1] = c_water
		chg[lbl == 0] = c_land
		chg[(lbl == 1) & (rlb == 0)] = c_to_land
		chg[(lbl == 0) & (rlb == 1)] = c_to_water
		panels = [(stretch(img[...,:3]),"RGB"),(stretch(img[...,[3,0,1]]),"False colour (NIR, R, G)")]
		if ndwi:
			g,n = img[...,1].astype(np.float32),img[...,3].astype(np.float32)
			panels.append(((g-n)/np.maximum(g+n,1),"NDWI (G-NIR)/(G+NIR), per-chip range"))
		panels += [(lbl,f"LBL (DW)  water {lbl.mean():.1%}"),(rlb,f"RLB (refined)  water {rlb.mean():.1%}"),
			(chg,f"changed {r['chg']:.1%}  (-> land {r['to_land']:.1%}, -> water {r['to_water']:.1%})")]
		for j,(p,t) in enumerate(panels):
			ax = axes[i,j]
			if t.startswith("NDWI"): # PER-CHIP 2-98% RANGE, BLUE = WATER-LIKE
				lo,hi = np.percentile(p,2),np.percentile(p,98)
				im = ax.imshow(p,cmap='RdBu',vmin=lo,vmax=hi,interpolation='nearest')
				cb = fig.colorbar(im,ax=ax,fraction=0.046,pad=0.02)
				cb.ax.tick_params(labelsize=6)
			else:
				ax.imshow(p,cmap='gray' if p.ndim == 2 else None,vmin=0,vmax=1,interpolation='nearest')
			ax.set_xticks([])
			ax.set_yticks([])
			ax.set_title(t,fontsize=8.5)
		axes[i,0].set_ylabel(f"{why}\n{cid}",fontsize=6)

	fig.legend(handles=[Patch(color=c_to_land,label='DW water -> refined land'),Patch(color=c_to_water,label='DW land -> refined water'),
		Patch(color=c_water,label='water (unchanged)'),Patch(color=c_land,label='land (unchanged)')],
		loc='lower center',ncol=4,fontsize=9,frameon=False)
	fig.suptitle(f"S2DW {split}: Dynamic World labels (LBL) vs unmixing-refined labels (RLB); masks white = water",fontsize=11)
	fig.tight_layout(rect=(0,0.15/len(picks),1,1-0.12/len(picks)))

	# SAVE
	out_path = f"./figures/refined_labels_{split}{'' if extremes else '_typical'}{'_ndwi' if ndwi else ''}.png"
	fig.savefig(out_path,dpi=150)
	plt.close(fig)

	# LOG/STDOUT
	for r,why in picks:
		print(f"  {why:<24} {r['chip']}  changed {r['chg']:.1%}")
	print(f"File saved to {out_path}.")


################################################################################
# BARS & HISTOGRAMS -- CHIPS
################################################################################
def plot_chip_band_histogram(chip_path):

	# CHECK DIR
	assert os.path.isfile(chip_path), f"No chip file found in path {chip_path}"
	red,grn,blu,nir = Image.open(chip_path).split()

	chip_id  = chip_path.split('/')[-1].split("_B0X.tif")[0]
	out_path = f"./figures/{chip_id}_hist.png"

	# PLOT
	bins = 256
	y_max = 25000 # < 65536?

	fig,axes = plt.subplots(nrows=1,ncols=4,figsize=fig_size_wide,dpi=300,sharey=True)
	axes[0].hist(np.array(nir).flatten(),bins=bins,histtype='bar',color='darkred')
	axes[0].set_title("Near-infrared")
	axes[0].set_xlim(0,255)
	axes[0].set_ylabel("Count")
	axes[1].hist(np.array(red).flatten(),bins=bins,histtype='bar',color='red')
	axes[1].set_title("Red")
	axes[1].set_xlim(0,255)
	axes[2].hist(np.array(grn).flatten(),bins=bins,histtype='bar',color='green')
	axes[2].set_title("Green")
	axes[2].set_xlim(0,255)
	axes[3].hist(np.array(blu).flatten(),bins=bins,histtype='bar',color='blue')
	axes[3].set_title("Blue")
	axes[3].set_xlim(0,255)
	plt.tight_layout()
	plt.savefig(out_path)
	plt.close()

	print(f"File saved to {out_path}.")


################################################################################
# BARS & HISTOGRAMS -- DATASET DISTRIBUTION
################################################################################
def plot_chips_per_raster(chip_dir):
	'''
	Histogram. Distribution of chips per raster.
	'''	
	# CHECK DIR
	assert os.path.isdir(chip_dir), f"No chip file found in path {chip_dir}"

	# LIST DIR
	chips_tr = glob("*_B0X.tif",root_dir=f"{chip_dir}/training")
	chips_va = glob("*_B0X.tif",root_dir=f"{chip_dir}/validation")
	chips_te = glob("*_B0X.tif",root_dir=f"{chip_dir}/testing")
	chips    = chips_tr + chips_va + chips_te
	chip_rasters = [_[0:-19] for _ in chips]
	
	# FIND UNIQUE RASTER NAMES AND COUNT
	rasters,chips_per_raster = np.unique(chip_rasters,return_counts=True)

	# PLOT
	plt.figure(figsize=fig_size_normal)
	plt.hist(chips_per_raster,histtype='bar',bins=100)
	plt.title(f"Distribution of Chips Produced by Each Raster (N={len(rasters)})")
	# plt.ylabel("Count")
	plt.xlabel("Chips") #this is correct
	plt.tight_layout()
	plt.savefig('./figures/chips_per_raster.png',dpi=300)
	plt.close()


def plot_chips_per_tile(chip_dir):
	'''
	Bar plot. Count of chips in each of the 21 tiles.
	'''

	# CHECK DIR
	assert os.path.isdir(chip_dir), f"No chip file found in path {chip_dir}"

	# LIST CHIPS IN DIR
	chips_tr = glob("*_B0X.tif",root_dir=f"{chip_dir}/training")
	chips_va = glob("*_B0X.tif",root_dir=f"{chip_dir}/validation")
	chips_te = glob("*_B0X.tif",root_dir=f"{chip_dir}/testing")
	chips    = chips_tr + chips_va + chips_te

	# GET TILES IN LIST
	chip_tiles   = [_[32:-19] for _ in chips]	


	# FIND UNIQUE TILES AND COUNT
	tiles, chips_per_tile = np.unique(chip_tiles,return_counts=True) 

	# PLOT
	plt.figure(figsize=fig_size_wide)
	plt.bar(tiles,chips_per_tile,color='C0')
	plt.ylabel("Chips")
	plt.xlabel("Tile")
	plt.xticks(tiles,rotation=90)	
	plt.tight_layout()
	plt.savefig("./figures/chips_per_tile.png",dpi=300)
	plt.close()


def plot_chips_per_month(chip_dir):
	'''
	Bar plot.
	'''

	# CHECK DIR
	assert os.path.isdir(chip_dir), f"No chip file found in path {chip_dir}"

	# CHIPS IN DIR
	chips_tr = glob("*_B0X.tif",root_dir=f"{chip_dir}/training")
	chips_va = glob("*_B0X.tif",root_dir=f"{chip_dir}/validation")
	chips_te = glob("*_B0X.tif",root_dir=f"{chip_dir}/testing")
	chips    = chips_tr + chips_va + chips_te

	# GET DATES
	# chip_dates  = [_[0:8] for _ in chips]
	chip_months = [_[0:6] for _ in chips]

	# GET UNIQUE DATES AND COUNT
	# dates, chips_per_date = np.unique(chip_tiles,return_counts=True)
	months, chips_per_month = np.unique(chip_months,return_counts=True)

	# PLOT
	month_ticks = [datetime.strptime(_,"%Y%m").strftime("%b-'%y") for _ in months]
	plt.figure(figsize=fig_size_normal)
	plt.bar(month_ticks,chips_per_month,color='C0')
	plt.ylabel("Chips")
	plt.xlabel("Month")
	plt.xticks(rotation=90)		
	plt.tight_layout()
	plt.savefig("./figures/chips_per_month.png",dpi=300)
	plt.close()


def plot_chips_per_week(chip_dir):
	'''
	Bar plot. Count of chips per week, for 52 weeks of year 2025.
	'''

	# CHECK DIR
	assert os.path.isdir(chip_dir), f"No chip file found in path {chip_dir}"

	# LIST DIR
	chips_tr = glob("*_B0X.tif",root_dir=f"{chip_dir}/training")
	chips_va = glob("*_B0X.tif",root_dir=f"{chip_dir}/validation")
	chips_te = glob("*_B0X.tif",root_dir=f"{chip_dir}/testing")
	chips    = chips_tr + chips_va + chips_te	

	# GET DATES, EXTRACT WEEK
	chip_dates     = [_[0:8] for _ in chips]
	chip_dates_obj = [datetime.strptime(_,"%Y%m%d") for _ in chip_dates]	
	chip_weeks     = [f"{_.isocalendar().year}-{_.isocalendar().week:02}" for _ in chip_dates_obj]

	# GET UNIQUE WEEKS AND COUNT CHIPS
	weeks,chips_per_week = np.unique(chip_weeks,return_counts=True)

	# PLOT
	plt.figure(figsize=fig_size_wide)
	plt.bar(weeks,chips_per_week,color='C0')
	plt.ylabel("Chips")
	plt.xlabel("Week")
	plt.xticks(rotation=90)		
	plt.tight_layout()
	plt.savefig("./figures/chips_per_week.png",dpi=300)
	plt.close()


def plot_rasters_per_week(chip_dir):
	'''
	Bar plot.
	'''
	# CHECK DIR
	assert os.path.isdir(chip_dir), f"No data directory in {chip_dir}"

	# LIST DIR
	chips_tr = glob("*_B0X.tif",root_dir=f"{chip_dir}/training")
	chips_va = glob("*_B0X.tif",root_dir=f"{chip_dir}/validation")
	chips_te = glob("*_B0X.tif",root_dir=f"{chip_dir}/testing")
	chips    = chips_tr + chips_va + chips_te
	chip_rasters = [_[0:-19] for _ in chips]
	
	# FIND UNIQUE RASTER NAMES
	rasters,chips_per_raster = np.unique(chip_rasters,return_counts=True)

	# GET DATES, EXTRACT WEEK
	raster_dates     = [_[0:8] for _ in rasters]
	raster_dates_obj = [datetime.strptime(_,"%Y%m%d") for _ in raster_dates]
	raster_weeks     = [f"{_.isocalendar().year}-{_.isocalendar().week:02}" for _ in raster_dates_obj]

	# GET UNIQUE WEEKS
	weeks,rasters_per_week = np.unique(raster_weeks,return_counts=True)	

	# PLOT
	plt.figure(figsize=fig_size_wide)
	plt.bar(weeks,rasters_per_week,color='C0')
	plt.ylabel("Rasters")
	plt.xlabel("Week")
	plt.xticks(rotation=90)		
	plt.tight_layout()
	plt.savefig("./figures/rasters_per_week.png",dpi=300)
	plt.close()


def plot_rasters_per_tile(chip_dir):
	'''
	Bar plot.
	'''
	# CHECK DIR
	assert os.path.isdir(chip_dir), f"No data directory in {chip_dir}"

	# LIST DIR
	chips_tr = glob("*_B0X.tif",root_dir=f"{chip_dir}/training")
	chips_va = glob("*_B0X.tif",root_dir=f"{chip_dir}/validation")
	chips_te = glob("*_B0X.tif",root_dir=f"{chip_dir}/testing")
	chips    = chips_tr + chips_va + chips_te

	# FIND UNIQUE RASTER NAMES
	rasters = [_[0:-19] for _ in chips]
	unique_rasters,chips_per_raster = np.unique(rasters,return_counts=True)

	# GET TILES
	tiles = [_[-6:] for _ in unique_rasters]		

	# GET UNIQUE TILES AND COUNT
	unique_tiles, rasters_per_tile = np.unique(tiles,return_counts=True) 

	# PLOT
	plt.figure(figsize=fig_size_wide)
	plt.bar(unique_tiles,rasters_per_tile,color='C0')
	plt.ylabel("Raster")
	plt.xlabel("Tiles")
	plt.xticks(rotation=90)		
	plt.tight_layout()
	plt.savefig("./figures/rasters_per_tile.png",dpi=300)
	plt.close()


def plot_chips_per_window(chip_dir):
	'''
	Histogram and average. Count of chips produced by each window.
	'''
	# CHECK DIR
	assert os.path.isdir(chip_dir), f"No data directory in {chip_dir}"

	# LIST DIR
	chips_tr = glob("*_B0X.tif",root_dir=f"{chip_dir}/training")
	chips_va = glob("*_B0X.tif",root_dir=f"{chip_dir}/validation")
	chips_te = glob("*_B0X.tif",root_dir=f"{chip_dir}/testing")
	chips    = chips_tr + chips_va + chips_te


	windows = ['_'.join([_[32:38],_[-13:-8]]) for _ in chips]
	unique_windows,chips_per_window = np.unique(windows,return_counts=True)

	print(f"Mean chips per window: {chips_per_window.mean()}")

	# PLOT
	plt.figure(figsize=fig_size_normal)
	plt.hist(chips_per_window,histtype='bar',bins=50)
	plt.title(f"Distribution of Chips Produced by Each Window (N={len(unique_windows)})")
	# plt.ylabel("Count")
	plt.xlabel("Chips")
	plt.tight_layout()
	plt.savefig('./figures/chips_per_window.png',dpi=300)
	plt.close()


def plot_window_intervals(chip_dir):
	'''
	Histogram. Average revisit (distance between dates in days) of each window.
	'''
	# CHECK DIR
	assert os.path.isdir(chip_dir), f"No data directory in {chip_dir}"

	# LIST DIR
	chips_tr = glob("*_B0X.tif",root_dir=f"{chip_dir}/training")
	chips_va = glob("*_B0X.tif",root_dir=f"{chip_dir}/validation")
	chips_te = glob("*_B0X.tif",root_dir=f"{chip_dir}/testing")
	chips    = chips_tr + chips_va + chips_te

	# ARRAYS
	windows = np.array(['_'.join([_[32:38],_[-13:-8]]) for _ in chips])
	dates   = np.array([_[0:8] for _ in chips])
	unique_windows = np.unique(windows)

	# CALCULATE REVISIT TIMES PER WINDOW
	all_revisit_times = []
	for w in unique_windows:
		window_dates = dates[windows == w]
		dates_obj    = sorted([datetime.strptime(_,"%Y%m%d") for _ in window_dates])
		# day_of_year  = [int(_.strftime("%j")) for _ in dates_obj]
		revisit_time = [(dates_obj[i] - dates_obj[i-1]).days for i in range(1,len(dates_obj))]
		all_revisit_times += revisit_time


	mean_revisit = np.array(all_revisit_times).mean()
	print(f"Mean window revisit time: {mean_revisit}")

	# PLOT
	plt.figure(figsize=fig_size_normal)
	plt.hist(all_revisit_times,histtype='bar',bins=100)
	plt.title(f"Revisit Times per Individual Chip Location")
	# plt.ylabel("Count")
	plt.xlabel("Revisit time (in days)")
	plt.tight_layout()
	plt.savefig('./figures/window_revisit.png',dpi=300)
	plt.close()


################################################################################
# LABEL EDGE: SHORELINE PROFILES AND IoU VS SHIFT (numbers from check_labels.py)
################################################################################
# (NAME, CACHE ('s2dw'|'s1f11'), SPLIT, COLOUR, LINE STYLE): COLOUR = LABEL SOURCE, SOLID = VALIDATION,
# DASHED = TRAINING. THE WEAK SET HAS NO VALIDATION SPLIT.
PROFILE_SETS = [
	('S2DW training (DW labels)',     's2dw', 'training',  '#257de0','--'),
	('S2DW validation (DW labels)',   's2dw', 'validation','#257de0','-'),
	('S1F11 training (hand labels)',  's1f11','train',     '#f47230','--'),
	('S1F11 validation (hand labels)','s1f11','valid',     '#f47230','-'),
	('S1F11 training (weak labels)',  's1f11','weak',      '#00b894','--'),
]
# STYLE OF THE PAPER'S LABEL-EDGE FIGURES (NOT THE COURIER PRESET ABOVE)
EDGE_RC = {'font.family':'DejaVu Sans','font.size':10,'axes.edgecolor':'#666666',
	'xtick.color':'#666666','ytick.color':'#666666'}


def plot_shoreline_profiles(s2dw_cache='~/Desktop/s2dw_cached',s1f11_cache='~/Desktop/s1f11_cached_nooffset',
	out_path='./figures/offset_vs_f.png',label_sets=PROFILE_SETS):
	'''
	Shoreline profiles: pooled median water fraction f~ (two-endmember unmixing of all 4 bands against the
	label's water and land 6-15 px from its shoreline) at each signed distance p to the label's shoreline
	(+ = label water), one line per label set, a diamond where the profile crosses f~ = 0.5 (the edge
	offset, also in the legend), IQR over pixels shaded for the validation sets only. S2DW: {split}_{bands,masks}.npy in s2dw_cache; Sen1Floods11:
	s1f11_{split}_{bands,masks,ids}.npy in s1f11_cache, per 512 px tile. Numbers from
	check_labels.offset_profile (needs scipy). Prints the units used and the offsets.
	'''
	from check_labels import offset_profile,s2dw_chips,s1f11_chips,DMAX

	cache = {'s2dw':os.path.expanduser(s2dw_cache),'s1f11':os.path.expanduser(s1f11_cache)}
	chips = {'s2dw':lambda split: s2dw_chips(cache['s2dw'],split),
	         's1f11':lambda split: s1f11_chips(cache['s1f11'],(split,))}
	res = {}
	for name,src,split,_,_ in label_sets:
		pos,med,iqr,off,used,seen = offset_profile(chips[src](split),{'4 bands':[0,1,2,3]})
		res[name] = (med['4 bands'],iqr['4 bands'],off['4 bands'])
		print(f"{name}: {used} of {seen} {'chips' if src == 's2dw' else 'tiles'}, offset {off['4 bands']:+.2f} px",flush=True)

	INK2,GRID = '#666666','#e6e6e6'
	sel = np.abs(pos) <= DMAX-0.5
	with plt.rc_context(EDGE_RC):
		fig,ax = plt.subplots(figsize=(10,5))
		for name,_,split,col,ls in label_sets:
			med,iqr,off = res[name]
			if split in ('validation','valid'):   # IQR OF THE VALIDATION SETS ONLY: FIVE BANDS BLUR INTO GRAY
				ax.fill_between(pos[sel],iqr[0][sel],iqr[1][sel],color=col,alpha=0.08,lw=0)
			ax.plot(pos[sel],med[sel],color=col,lw=2,ls=ls,marker='o',ms=3.5,zorder=4,label=f'{name}, $p$ = {off:+.2f}')
			ax.plot([off],[0.5],marker='D',ms=8,color=col,mec='white',mew=1.5,zorder=5)
		ax.axvline(0,color=INK2,lw=1,ls=':')
		ax.axhline(0.5,color=INK2,lw=0.8,ls=':')
		ax.set_xticks(np.arange(-int(DMAX)+1,int(DMAX)))
		ax.set_xlabel('signed distance to shoreline ($p$)')
		ax.set_ylabel(r'$\tilde{f}$')
		ax.set_ylim(-0.02,1.02)
		ax.grid(color=GRID,lw=0.6)
		ax.set_axisbelow(True)
		ax.legend(frameon=False,fontsize=9,loc='lower right')
		for side in ('top','right'):
			ax.spines[side].set_visible(False)
		fig.tight_layout()
		fig.savefig(out_path,dpi=150)
		plt.close(fig)
	print(f'Wrote {out_path}')
	return {name:r[2] for name,r in res.items()}


def plot_iou_vs_shift(s2dw_cache='~/Desktop/s2dw_cached',s1f11_cache='~/Desktop/s1f11_cached_nooffset',
	out_path='./figures/iou_vs_shift.png'):
	'''
	Edge-offset cost: water IoU of each label against itself with its shoreline shifted s px (Euclidean;
	+ grows water, - shrinks it), mean per chip, for S2DW validation and training (DW labels) and
	Sen1Floods11 validation and training (hand labels) and the weak set (weak labels), the sets of
	check_labels.IOU_SHIFT_SETS ({split}_masks.npy in s2dw_cache, s1f11_{split}_masks.npy in s1f11_cache,
	256 px chips). Numbers from check_labels.iou_vs_shift (needs scipy). Prints pooled and per-chip IoU.
	'''
	from check_labels import iou_vs_shift,IOU_SHIFT_SETS,SHIFTS

	cache = {'s2dw':os.path.expanduser(s2dw_cache),'s1f11':os.path.expanduser(s1f11_cache)}
	res = {}
	for name,src,fname,ignore,_,_ in IOU_SHIFT_SETS:
		res[name] = iou_vs_shift(np.load(f'{cache[src]}/{fname}',mmap_mode='r'),SHIFTS,ignore)
		print(f'{name}\n  pooled   '+'  '.join(f'{v:.3f}' for v in res[name][0])+
		      '\n  per chip '+'  '.join(f'{v:.3f}' for v in res[name][1]),flush=True)

	INK2,GRID = '#666666','#e6e6e6'
	with plt.rc_context(EDGE_RC):
		fig,ax = plt.subplots(figsize=(10,5))
		for name,_,_,_,col,ls in IOU_SHIFT_SETS:
			ax.plot(SHIFTS,res[name][1],color=col,lw=2,ls=ls,marker='o',ms=4.5,label=f'{name}, mean per chip')
		ax.axvline(0,color=INK2,lw=1,ls=':')
		ticks = np.arange(int(np.floor(min(SHIFTS))),int(np.ceil(max(SHIFTS)))+1)
		ax.set_xticks(ticks)
		ax.set_xticklabels([f'{t:+d}' if t else '0' for t in ticks])
		ax.set_xlabel('shoreline shift (pixels)')
		ax.set_ylabel('Water IoU')
		ax.set_ylim(0,1.02)
		ax.grid(color=GRID,lw=0.6)
		ax.set_axisbelow(True)
		ax.legend(frameon=False,fontsize=9,loc='center right',bbox_to_anchor=(1.0,0.6))
		for side in ('top','right'):
			ax.spines[side].set_visible(False)
		fig.tight_layout()
		fig.savefig(out_path,dpi=150)
		plt.close(fig)
	print(f'Wrote {out_path}')
	return res


def parse_args():
	parser = argparse.ArgumentParser()
	parser.add_argument('--chip-dir',required=True,default=None,help='Dataset (chip) directory.')
	args = parser.parse_args()

	# if args.chip_dir is not None:
	assert os.path.isdir(args.chip_dir), f"Chip dir {args.chip_dir} not found."
		# if args.chip_dir[-1] == '/':
			# args.chip_dir = args.chip_dir[:-1]
	args.chip_dir = args.chip_dir.rstrip('/')

	return args

################################################################################
# MAIN
################################################################################
if __name__ == '__main__':

	args = parse_args()

	# sample_dw_tile = "20250627T184941_20250627T185915_T10SEJ.tif"
	# dw_tile_path = f"../{sample_dw_tile}"
	# plot_tile_label(dw_tile_path)
	# plot_tile_label_original(dw_tile_path)

	# POLYGONS/GEOGRAPHICAL DISTRIBUTION OF TILES
	if os.path.isfile(STATE_SHP):
		plot_tile_polygons()
		plot_tile_polygons_with_split()

	# ONE CHIP
	chips_va = glob("*_B0X.tif",root_dir=f"{args.chip_dir}/validation")
	sample_chip = f"validation/{chips_va[0]}"
	chip_path = f"{args.chip_dir}/{sample_chip}"
	plot_chip_panel(chip_path)
	plot_chip_bands(chip_path)
	plot_chip_label(chip_path)
	plot_chip_band_histogram(chip_path)

	# DW VS REFINED LABELS (ONLY AFTER refine_labels.py HAS WRITTEN _RLB.tif)
	if glob("*_RLB.tif",root_dir=f"{args.chip_dir}/validation"):
		plot_refined_label_examples(args.chip_dir,'validation')

	# DATASET PLOTS
	plot_chips_per_raster(args.chip_dir)
	plot_chips_per_tile(args.chip_dir)
	plot_chips_per_month(args.chip_dir)	
	plot_chips_per_week(args.chip_dir)
	plot_rasters_per_week(args.chip_dir)
	plot_rasters_per_tile(args.chip_dir)
	plot_chips_per_window(args.chip_dir)
	plot_window_intervals(args.chip_dir)
