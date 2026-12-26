'''
Refine S2DW water labels (Dynamic World, DW) with NDWI and two-endmember unmixing.

Three masks per chip, all 0 = land, 1 = water:
	dw      -- the DW label (_LBL.tif).
	ndwi    -- [ndwi_mask] water where NDWI - c > NDWI_OFFSET, with c a per-chip centre set from DW
	           (midpoint of the median NDWI of the top-quartile DW water and of all DW land). DW land
	           turns to water only if its 4-connected region of land -> water pixels comes within
	           CONN_REACH px of DW water: extensions of DW's water body, lakes DW missed and ponds
	           behind a thin levee are kept, isolated blobs inside land (urban speckle) are not. The chip keeps DW when either class is too
	           small or NDWI doesn't separate its water from its land (gap < MIN_GAP).
	unmixed -- [strip_unmixing, interior_unmixing] per-pixel 4-band unmixing between the median
	           DW water and DW land spectra of a ring REF_NEAR..REF_FAR px from DW's shoreline.
	           Water where the water fraction f >= F_EDGE, land elsewhere. The strip (<= R_BAND px
	           from DW's shoreline) and the interior use the same references and the same rule.
	           The chip keeps DW when the ring is too small or its medians are too close.
The refined label is the [rule] on the three masks (w = water, l = land):
	DW  unmixed  NDWI  ->  label
	w   w        w         w
	w   w        l         w
	w   l        w         w
	w   l        l         l
	l   w        w         w
	l   w        l         l
	l   l        w         w
	l   l        l         l
i.e. where NDWI and the unmixing agree they overrule DW; where they disagree, DW water stays water
and DW land follows NDWI. Equivalently water = NDWI or (DW and unmixed): only the unmixing and NDWI
together turn water into land (DW's water edge is ~1.4 px too far out), only NDWI turns land into
water (missed lakes and ponds). NDWI overruling the unmixing on DW water (wlw -> w) keeps water
brighter than the ring's water reference (muddy rivers, bright shallows, brine, glint, algae),
which the unmixing alone calls land; this holds in the strip too, where the band of such water
along a bright river's banks matches the image (figures/refine_labels_wlw_interior_vs_everywhere.png).

Linear unmixing works on the 8-bit chips because chip.py scales each band linearly (x / p99 * 255),
which keeps a mixed pixel a weighted average of its pure components. For the same reason NDWI values
don't transfer across scenes (each band is divided by its own per-scene p99), hence the per-chip c.

Validation (2,707 chips, means over chips): water 48.0% (DW) -> 45.9%; 4.01% of pixels change
(water -> land 3.07%, land -> water 0.94%); the connectivity check blocks 0.28% of pixels (NDWI land ->
water); NDWI keeps DW on 55 chips, the unmixing on 36; 7.7% of chips fall outside chip.py's 25-75%
water filter. Earlier rules: 2026-12-01, DW water -> unmixed label (water 44.9%, water -> land 4.11%,
11.1% outside 25-75%; removed bright water, > 5% of the chip on ~1,000 chips, e.g. the muddy river in
20250108T185751_20250108T185745_T10SEH_R113_27_31); 2026-12-02 (morning), wlw -> w outside the 5 px
strip only (water 45.4%, water -> land 3.53%, 9.7% outside 25-75%; kept a 1-5 px band of bright water
along river banks as land). Also tested: NDWI/unmixing agreement with DW on disagreement (loses lakes
DW missed: llw -> l). Tested and not adopted: NDWI references from interior pixels only (0.08% of
pixels change), a land quartile instead of the median (shifts c by ~0.04), c from the chip's own NDWI
(median or Otsu: 3-5x more far land -> water), references cross-derived between the two masks, the
connectivity check on the unmixed mask (the rule never reads it on DW land), CONN_REACH 0-4 px
(<= 0.06% of pixels differ), unmixing references other than the 6-15 px ring (overall DW medians, top-quartile
DW water with all DW land, interior medians: they turn turbid nearshore water and beach-side water to land).
Figures: figures/refine_labels_final.png, figures/refine_labels_conn_kernels.png,
figures/refine_labels_keep_ndwi_interior.png, figures/refine_labels_wlw_interior_vs_everywhere.png.

All splits (training / validation / testing, means over chips): water 46.7 -> 44.4% / 48.0 -> 45.9% /
47.0 -> 46.1%; pixels changed 4.48 / 4.01 / 3.78% (water -> land 3.39 / 3.07 / 2.36%, land -> water
1.09 / 0.94 / 1.42%); NDWI keeps DW on 1,379 / 55 / 18 chips, the unmixing on 973 / 36 / 8; outside
25-75% water 6.3 / 7.7 / 2.9% of chips. Written to ~/Desktop/chips_256_sorted/{split}/<id>_RLB.tif on
2026-12-02 (replacing the earlier labels, no backup).

Output, one per chip: <id>_<suffix>.tif (default RLB), uint8, 0 = land, 255 = water -- the same
encoding as _LBL.tif, so dataloader.build_cached_dataset(..., label='RLB') caches it like the DW
labels. Plus refine_stats.tsv per chip. Needs opencv-python: run with ~/miniconda3/envs/geo/bin/python.

Usage (from the repo root; chip dirs are the split.py output, e.g. ${CHIP_DIR}_sorted):
	python3 refine_labels.py --chip-dir DATA/validation --out-dir REFINED/validation
'''
import os
import glob
import argparse
import numpy as np
import cv2
from PIL import Image

####################################################################################################
# PARAMETERS
####################################################################################################
R_BAND      = 5      # strip = pixels <= R_BAND px from DW's shoreline
REF_NEAR    = 6      # unmixing references: DW water / land REF_NEAR..REF_FAR px from DW's shoreline
REF_FAR     = 15
MIN_REF_PX  = 50     # fewer reference pixels than this -> that step keeps DW
MIN_SEP     = 20.0   # unmixing: water/land ring medians closer than this (8-bit units) -> keeps DW
F_EDGE      = 0.7    # unmixing: f >= F_EDGE -> water, else land
WATER_Q     = 75     # NDWI water reference: DW water with NDWI >= this percentile (open water, not marsh/boats)
MIN_GAP     = 0.1    # NDWI: median NDWI of water reference - of land reference < MIN_GAP -> keeps DW
NDWI_OFFSET = 0.025  # NDWI: water where NDWI - c > NDWI_OFFSET
CONN_REACH  = 7      # NDWI: DW land -> water only if its region comes within this many px of DW water

LAND, WATER = 0, 1
REACH = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*CONN_REACH+1,2*CONN_REACH+1))   # disk, radius CONN_REACH

####################################################################################################
# HELPERS
####################################################################################################
def shoreline_distances(dw):
	'''
	Distance (px) from each pixel to the other class.
	  d_in : for water pixels, distance to the nearest land pixel (1 = touching land), 0 on land
	  d_out: for land pixels, distance to the nearest water pixel, 0 on water
	'''
	d_in  = cv2.distanceTransform(dw,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
	d_out = cv2.distanceTransform(1-dw,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
	return d_in,d_out


def ndwi(img):
	'''(G-NIR)/(G+NIR) on the 8-bit chip bands (R,G,B,NIR).'''
	g,n = img[...,1].astype(np.float32),img[...,3].astype(np.float32)
	return (g-n)/np.maximum(g+n,1)


def touches(cand,target):
	'''Pixels of cand whose 4-connected region of cand pixels comes within CONN_REACH px of a target pixel.'''
	n,comp = cv2.connectedComponents(cand.astype(np.uint8),connectivity=4)
	edge   = cv2.dilate(target.astype(np.uint8),REACH).astype(bool) & cand
	ok     = np.zeros(n,bool)
	ok[np.unique(comp[edge])] = True
	ok[0]  = False   # background
	return ok[comp]


def unmix(x,w,l):
	'''
	Two-endmember linear unmixing. A mixed pixel is x = f*w + (1-f)*l, a point on the segment
	from l to w. The water fraction f is the position of x projected onto that line:
	  f = (x-l).(w-l) / |w-l|^2      0 = land reference, 1 = water reference
	'''
	d = w - l
	return (x - l) @ d / (d @ d)


def ring_references(img,d_in,d_out):
	'''
	Median spectra of DW water and DW land REF_NEAR..REF_FAR px from DW's shoreline: local pure
	water and land. (None, None, stats) if either ring has < MIN_REF_PX px or the medians are
	closer than MIN_SEP.
	'''
	water_ring = (d_in >= REF_NEAR) & (d_in <= REF_FAR)
	land_ring  = (d_out >= REF_NEAR) & (d_out <= REF_FAR)
	if water_ring.sum() < MIN_REF_PX or land_ring.sum() < MIN_REF_PX:
		return None,None,{'unmix_status':'no_refs','sep':''}
	w,l = np.median(img[water_ring],axis=0),np.median(img[land_ring],axis=0)
	sep = float(np.linalg.norm(w-l))
	if sep < MIN_SEP:
		return None,None,{'unmix_status':'low_sep','sep':round(sep,2)}
	return w,l,{'unmix_status':'ok','sep':round(sep,2)}


def unmix_region(img,dw,w,l,region):
	'''
	Unmixing label for the pixels in region, DW elsewhere: water where f >= F_EDGE, land elsewhere
	(DW land -> water if f >= F_EDGE, DW water -> land if f < F_EDGE).
	'''
	f   = unmix(img[region],w,l)
	out = dw.copy()
	out[region] = np.where(f >= F_EDGE,WATER,LAND)
	return out

####################################################################################################
# STEPS
####################################################################################################
def ndwi_mask(img,dw):
	'''
	Water where NDWI - c > NDWI_OFFSET, c = midpoint of the median NDWI of the top-quartile
	(WATER_Q) DW water and of all DW land. DW land turns to water only if its 4-connected region
	of such pixels comes within CONN_REACH px of DW water. Returns DW when either class has < MIN_REF_PX px or the NDWI
	gap is < MIN_GAP. Returns (mask, stats).
	'''
	nd = ndwi(img)
	wi,li = dw == WATER,dw == LAND
	if wi.sum() < MIN_REF_PX or li.sum() < MIN_REF_PX:
		return dw.copy(),{'ndwi_status':'no_refs','ndwi_c':'','ndwi_gap':'','ndwi_blocked':0}
	mw  = np.median(nd[wi & (nd >= np.percentile(nd[wi],WATER_Q))])   # OPEN WATER
	ml  = np.median(nd[li])
	c   = 0.5*(mw + ml)
	gap = float(mw - ml)
	if gap < MIN_GAP:   # NDWI DOESN'T SEPARATE THIS CHIP'S WATER FROM ITS LAND (SALT, BRINE, SNOW, HAZE)
		return dw.copy(),{'ndwi_status':'low_gap','ndwi_c':round(float(c),4),'ndwi_gap':round(gap,4),'ndwi_blocked':0}
	mask = (nd - c > NDWI_OFFSET).astype(np.uint8)

	# DW LAND -> WATER ONLY IF CONNECTED TO DW WATER
	cand    = (dw == LAND) & (mask == WATER)
	blocked = cand & ~touches(cand,dw == WATER)
	mask[blocked] = LAND
	return mask,{'ndwi_status':'ok','ndwi_c':round(float(c),4),'ndwi_gap':round(gap,4),'ndwi_blocked':int(blocked.sum())}


def strip_unmixing(img,dw,w,l,strip):
	'''Unmixing label for the strip (pixels <= R_BAND px from DW's shoreline), DW elsewhere.'''
	return unmix_region(img,dw,w,l,strip)


def interior_unmixing(img,dw,w,l,strip):
	'''Unmixing label for the interior (pixels > R_BAND px from DW's shoreline), DW elsewhere.'''
	return unmix_region(img,dw,w,l,~strip)


def rule(dw,unmixed,ndwi):
	'''
	Combine the three masks (see the table at the top): water for (DW, unmixed, NDWI) =
	www, wwl, wlw, lww, llw; land otherwise. NDWI and unmixed agree -> their label; they disagree ->
	DW water stays water, DW land follows NDWI. Same as: water = NDWI or (DW and unmixed).
	'''
	dw,um,nd = dw == WATER,unmixed == WATER,ndwi == WATER
	water = (dw & um & nd) | (dw & um & ~nd) | (dw & ~um & nd) | (~dw & um & nd) | (~dw & ~um & nd)
	return water.astype(np.uint8)


def process_label(img,dw):
	'''
	img: (H,W,4) uint8 R,G,B,NIR; dw: (H,W) uint8 {0,1}. Returns the refined label (H,W) uint8
	{0,1} and a dict of per-chip stats.
	'''
	img = img.astype(np.float32)
	d_in,d_out = shoreline_distances(dw)

	nd,stats = ndwi_mask(img,dw)

	w,l,st = ring_references(img,d_in,d_out)
	stats.update(st)
	strip = np.maximum(d_in,d_out) <= R_BAND
	if w is None:
		unmixed = dw.copy()
	else:
		unmixed = np.where(strip,strip_unmixing(img,dw,w,l,strip),interior_unmixing(img,dw,w,l,strip))

	out = rule(dw,unmixed,nd)
	stats.update(to_land=int(((dw == WATER) & (out == LAND)).sum()),to_water=int(((dw == LAND) & (out == WATER)).sum()),
		water_dw=round(float(dw.mean()),4),water_out=round(float(out.mean()),4))
	return out,stats

####################################################################################################
# PLOTS: THE REFINEMENT STEP BY STEP, ONE ROW PER CHIP (matplotlib, imported on use)
####################################################################################################
# (SPLIT, CHIP ID, ROW NAME): THE ROWS OF figures/refine_labels_final.png
PANEL_EXAMPLES = [
	('validation','20250617T184941_20250617T190057_T10SEH_R113_36_15','bay shore, city'),
	('validation','20250619T185831_20250619T190031_T10TFK_R113_14_27','bay, marsh islands'),
	('validation','20250602T184919_20250602T190151_T10SEH_R113_38_20','harbour, boats'),
	('validation','20250518T184931_20250518T190400_T10SEH_R113_31_15','bay, fields'),
	('validation','20250617T184941_20250617T190057_T10SEH_R113_31_36','marsh'),
	('training',  '20251230T182659_20251230T182946_T12TUL_R127_28_25','training: lake partly missed by DW'),
	('validation','20250108T185751_20250108T185745_T10SEH_R113_27_31','muddy river'),
]
# COLUMN 5: (DW, NDWI, UNMIXED) AGREEMENT CLASSES 0-5
AGREE = [('agree land (= DW)','#141414'),('agree water (= DW)','#5a5a5a'),
	('agree land, DW water (both -> land)','#e8402a'),('agree water, DW land (both -> water)','#3fd0a0'),
	('disagree: NDWI water, unmixing land','#f4e04d'),('disagree: NDWI land, unmixing water','#2f7fe0')]


def _agreement(nd,um,dw):
	'''Class 0-5 of AGREE per pixel: NDWI and unmixed agree (with DW or not) or disagree (which one says water).'''
	m  = np.zeros(dw.shape,np.uint8)
	ag = nd == um
	m[ag & (nd == dw)] = nd[ag & (nd == dw)]
	m[ag & (nd != dw) & (nd == LAND)]  = 2
	m[ag & (nd != dw) & (nd == WATER)] = 3
	m[~ag & (nd == WATER)] = 4
	m[~ag & (nd == LAND)]  = 5
	return m


def _stretch(x):
	'''2-98 percentile stretch to [0, 1] for display.'''
	x = x.astype(np.float32)
	lo,hi = np.percentile(x,2),np.percentile(x,98)
	return np.clip((x-lo)/max(hi-lo,1e-6),0,1)


def _plot_rows(examples,chip_dir,out_path,titles=True,legend=True,strip_colour='#f5a030'):
	'''
	One row per (split, chip id, name) in examples, six columns: false colour (NIR, R, G) | DW label |
	NDWI mask (amber: water blocked by the connectivity check) | unmixed mask (strip_colour: strip edge;
	cyan: outer edge of the reference ring) | agreement of the two masks (AGREE) | refined label.
	Chips from {chip_dir}/{split}/<id>_{B0X,LBL}.tif. titles=False drops the figure title, the panel
	titles and the row labels (name and chip id), and shortens the rows to fit; legend=False drops the
	legend (the paper's caption describes the colours instead).
	'''
	import matplotlib
	matplotlib.use('Agg')
	import matplotlib.pyplot as plt
	from matplotlib.colors import ListedColormap
	from matplotlib.patches import Patch
	from matplotlib.lines import Line2D

	chip_dir = os.path.expanduser(chip_dir)
	acmap    = ListedColormap([c for _,c in AGREE])
	ndcmap   = ListedColormap(['#141414','#eeeeee','#f2a93b'])
	ncol     = 6
	bottom,top = 0.04*31.15,0.025*31.15   # LEGEND AND TITLE MARGINS (in) AND ROW HEIGHT OF THE 7-ROW FIGURE, 31.15 in TALL
	row      = (31.15-bottom-top)/7
	if not titles:   # NO FIGURE TITLE, NO PANEL TITLES: ROWS JUST TALLER THAN THE SQUARE PANELS, THIN MARGINS
		bottom,top,row = 0.8,0.1,3.55
	if not legend:
		bottom = 0.1
	height   = bottom + top + len(examples)*row
	fig,axes = plt.subplots(len(examples),ncol,figsize=(3.4*ncol,height),squeeze=False)
	for r,(split,cid,name) in enumerate(examples):
		img = np.asarray(Image.open(f'{chip_dir}/{split}/{cid}_B0X.tif'))
		dw  = (np.asarray(Image.open(f'{chip_dir}/{split}/{cid}_LBL.tif')) // 255).astype(np.uint8)
		x   = img.astype(np.float32)
		d_in,d_out = shoreline_distances(dw)

		# THE THREE MASKS AND THE REFINED LABEL, AS IN process_label
		nd,st   = ndwi_mask(x,dw)
		blocked = np.zeros(dw.shape,bool)
		if st['ndwi_status'] == 'ok':
			blocked = (dw == LAND) & (ndwi(x) - st['ndwi_c'] > NDWI_OFFSET) & (nd == LAND)
		w,l,su = ring_references(x,d_in,d_out)
		strip  = np.maximum(d_in,d_out) <= R_BAND
		um     = dw.copy() if w is None else np.where(strip,strip_unmixing(x,dw,w,l,strip),interior_unmixing(x,dw,w,l,strip))
		out,_  = process_label(img,dw)
		assert (out == rule(dw,um,nd)).all() and (out == (nd | (dw & um))).all()

		# PANEL TITLES: WATER FRACTION AND CHANGES AGAINST DW
		wat  = lambda m: f'water {100*m.mean():.1f}%'
		far  = lambda m: (m == WATER) & (dw == LAND) & (d_out > R_BAND)
		chg  = lambda m: f'{100*(m != dw).mean():.1f}% of DW changed, far land->water {100*far(m).mean():.2f}%'
		ntxt = f"c = {st['ndwi_c']:.2f}, gap {st['ndwi_gap']:.2f}" if st['ndwi_status'] == 'ok' else f"DW kept ({st['ndwi_status']})"
		utxt = f"sep {su['sep']:g}" if su['unmix_status'] == 'ok' else f"{su['unmix_status']} {su['sep']}: DW kept"
		A    = _agreement(nd,um,dw)
		panels = [
			(np.stack([_stretch(img[...,3]),_stretch(img[...,0]),_stretch(img[...,1])],-1),'False colour (NIR, R, G)',None),
			(dw,f'LBL (DW)\n{wat(dw)}','gray'),
			(np.where(blocked,2,nd),f'NDWI - c > {NDWI_OFFSET:g} ({ntxt})\n{wat(nd)}\n{chg(nd)}\n'
				f'amber: blocked by connectivity {100*blocked.mean():.2f}%',ndcmap),
			(um,f'unmixed, ring medians ({utxt}), water where f >= {F_EDGE:g}\n{wat(um)}\n{chg(um)}','gray'),
			(A,f'agreement, NDWI (col 3) vs unmixed (col 4)\ndisagree {100*(nd != um).mean():.1f}%\n'
				f'both change DW: ->land {100*(A == 2).mean():.1f}%, ->water {100*(A == 3).mean():.1f}%',acmap),
			(out,f'refined label (RLB)\n{wat(out)}\n{chg(out)}\n'
				f'DW water->land {100*((dw == WATER) & (out == LAND)).mean():.1f}%, land->water {100*((dw == LAND) & (out == WATER)).mean():.1f}%','gray'),
		]
		for j,(im,title,cm) in enumerate(panels):
			ax = axes[r,j]
			if cm is None:
				ax.imshow(im)
			elif cm == 'gray':
				ax.imshow(im,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
			else:
				ax.imshow(im,cmap=cm,vmin=0,vmax=cm.N-1,interpolation='nearest')
			if titles:
				ax.set_title(title,fontsize=7.5)
			ax.set_xticks([])
			ax.set_yticks([])
		sd,R,F = d_in-d_out,R_BAND+0.5,REF_FAR+0.5
		axes[r,3].contour(sd,levels=[-R,R],colors=strip_colour,linewidths=0.6)
		axes[r,3].contour(sd,levels=[-F,F],colors='#00e5ff',linewidths=0.6)
		if titles:
			axes[r,0].set_ylabel(f'{name}\n{cid}',fontsize=6)

	handles  = [Line2D([],[],color=strip_colour,label=f"column 4: strip edge, {R_BAND} px from DW's shoreline"),
		Line2D([],[],color='#00e5ff',label=f'column 4: ring outer edge, {REF_FAR} px (medians from {REF_NEAR}-{REF_FAR} px)'),
		Patch(color='#f2a93b',label='column 3: NDWI water blocked by the connectivity check')]
	handles += [Patch(color=c,label=f'column 5: {lab}') for lab,c in AGREE]
	if legend:
		fig.legend(handles=handles,loc='lower center',ncol=3,fontsize=8,frameon=False)
	if titles:
		fig.suptitle('refine_labels.py, final. Column 3: NDWI - c > 0.025, c = midpoint of the median NDWI of the top-quartile DW water and of all DW land; '
			'DW land turns to water only if its 4-connected region comes within 7 px of DW water.\nColumn 4: 4-band unmixing against the median DW water and DW land 6-15 px '
			"from DW's shoreline, water where f >= 0.7 (strip and interior alike). Column 6 (final rule): NDWI and unmixed agree -> their label; disagree -> DW water stays water, DW land follows NDWI (water = NDWI or (DW and unmixed)).",fontsize=9)
	fig.tight_layout(rect=(0,bottom/height,1,1-top/height))
	fig.savefig(out_path,dpi=110)
	plt.close(fig)
	print('wrote',out_path)


def plot_panel_full(chip_dir='~/Desktop/s2dw_sorted',out_path='./figures/refine_labels_final.png'):
	'''figures/refine_labels_final.png: the refinement step by step on the seven chips of PANEL_EXAMPLES.'''
	_plot_rows(PANEL_EXAMPLES,chip_dir,out_path)


# THE ROWS OF figures/refine_labels_panel.png (Fig. refine of temp/tex/igarss_draft_2*.tex), TOP TO BOTTOM:
# ROWS 1 AND 6 OF refine_labels_final.png. THE FIGURE HAS NO ROW LABELS: THIS LIST IS THE RECORD OF WHICH CHIPS IT SHOWS.
PANEL_ROWS = [
	('validation','20250617T184941_20250617T190057_T10SEH_R113_36_15','bay shore, city'),
	('training',  '20251230T182659_20251230T182946_T12TUL_R127_28_25','training: Great Salt Lake partly missed by DW'),
]


def plot_panel(chip_dir='~/Desktop/s2dw_sorted',out_path='./figures/refine_labels_panel.png',examples=PANEL_ROWS):
	'''
	The figure of plot_panel_full on the chips of PANEL_ROWS, for the paper: no figure title, panel titles,
	row labels or legend (the caption in temp/tex/igarss_draft_2*.tex describes the colours), and the strip
	edge in column 4 in magenta (amber in column 3 is the NDWI water blocked by the connectivity check).
	Prints the chips, top to bottom.
	'''
	_plot_rows(examples,chip_dir,out_path,titles=False,legend=False,strip_colour='#e040fb')
	for i,(split,cid,name) in enumerate(examples):
		print(f'  row {i+1}: {split}/{cid} ({name})')

####################################################################################################
# MAIN
####################################################################################################
def parse_args():
	parser = argparse.ArgumentParser()
	parser.add_argument('--chip-dir',required=True,help='Dir with <id>_B0X.tif and <id>_LBL.tif.')
	parser.add_argument('--out-dir',required=True,help='Where to write <id>_<suffix>.tif and refine_stats.tsv.')
	parser.add_argument('--suffix',default='RLB',help='Output is <id>_<suffix>.tif (default RLB).')
	return parser.parse_args()


if __name__ == '__main__':
	args = parse_args()
	os.makedirs(args.out_dir,exist_ok=True)

	label_paths = sorted(glob.glob(f"{args.chip_dir}/*_LBL.tif"))
	rows = []
	for i,label_path in enumerate(label_paths):
		chip_id = os.path.basename(label_path)[:-len('_LBL.tif')]
		img = np.asarray(Image.open(f"{args.chip_dir}/{chip_id}_B0X.tif"))     # (H,W,4) R,G,B,NIR
		dw  = (np.asarray(Image.open(label_path)) // 255).astype(np.uint8)       # {0,1}
		out,stats = process_label(img,dw)
		Image.fromarray(out*255).save(f"{args.out_dir}/{chip_id}_{args.suffix}.tif")   # 0/255 LIKE _LBL.tif
		rows.append((chip_id,stats))
		if i % 500 == 0:
			print(f"{i}/{len(label_paths)} chips",flush=True)

	# PER-CHIP STATS + SUMMARY
	keys = ['ndwi_status','ndwi_c','ndwi_gap','ndwi_blocked','unmix_status','sep','to_land','to_water','water_dw','water_out']
	with open(f"{args.out_dir}/refine_stats.tsv",'w') as fp:
		fp.write('chip\t'+'\t'.join(keys)+'\n')
		for chip_id,s in rows:
			fp.write(chip_id+'\t'+'\t'.join(str(s[k]) for k in keys)+'\n')

	n,px = len(rows),256*256
	mean = lambda k: sum(s[k] for _,s in rows)/n
	print(f"\n{n} chips: NDWI keeps DW on {sum(s['ndwi_status'] != 'ok' for _,s in rows)}, "
		f"unmixing keeps DW on {sum(s['unmix_status'] != 'ok' for _,s in rows)}")
	print(f"means over chips: water {100*mean('water_dw'):.1f}% (DW) -> {100*mean('water_out'):.1f}%, "
		f"pixels changed {100*(mean('to_land')+mean('to_water'))/px:.2f}% (water -> land {100*mean('to_land')/px:.2f}%, "
		f"land -> water {100*mean('to_water')/px:.2f}%), NDWI land -> water blocked {100*mean('ndwi_blocked')/px:.2f}%")
	print(f"chips outside 25-75% water: {sum(not 0.25 <= s['water_out'] <= 0.75 for _,s in rows)} "
		f"({100*sum(not 0.25 <= s['water_out'] <= 0.75 for _,s in rows)/n:.1f}%)")
