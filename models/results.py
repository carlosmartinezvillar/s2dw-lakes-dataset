'''
Gathers per-run epoch logs (epochs_<id>.tsv, written by train.py / train_s1f11.py)
Summarizes nn variant x lrate/decay draws. 

Run:
	python3 results.py --log-dir ~/Desktop/s2dw-logs/experiments_1 [--params hparams/experiments_1.json]
		[--out <csv>] [--plot-dir ../figures] [--common-lr 3.5e-4]

--params defaults to ./hparams/<log dir name>.json, with a trailing "_refined" dropped (k8s/train_refined.sh
logs to <run>_refined). Writes <log dir>/results.csv by default. --plot-dir (matplotlib, imported on use)
writes <run>_iou_grid.png, <run>_lr_curves.png and <run>_lr_decay.png. Parameter counts in the layer table need torch (.venv).

A run's score is what train.py selects its checkpoint by: the best validation water IoU (viou1) from epoch 10 on.

Sen1Floods11 lr sweeps (rows with train_set: hand_labeled, weak_labeled, fine_tune) get summarize_s1f11 instead:
fit_common_lr_curve (one quadratic in log10 lrate through all runs, per-variant offsets) and a loss table around
its peak (lr_steps), then f_test_common_curve (does the curve differ by encoder or variant). Seed files (one lrate/decay pair) get print_sorted + print_seed_results.

Test results over seeds (no CLI; run from models/): scores = load_test_scores('~/Desktop/s2dw-logs/tests'), then
print_test_tables(scores) (per arm: variants x test sets, mean ± sd), print_best_variant_table(scores) (BEST_VARIANT:
arms x test sets) and print_test_tables_max_mean(scores) (max and mean). Pooled and per-tile IoU, separate tables.

Steps (each a function): load_runs -> write_csv -> summarize (status, best per architecture, top 10,
print_averages, print_layer_comparison, print_lr_curves, print_lr_bins, repeats) -> plot_iou_grid, plot_lr_curves, plot_lr_decay.
Statistics helpers: paired_t (paired t-test with p-value), additive_fit (overall + variant + pair effects and the
per-run noise), fit_lr_curve / curve_peak / loss_at_lr (quadratic in log10 lrate), lr_interaction_test (does the
lrate curve differ by variant). Needs numpy and scipy (../.venv/bin/python; plain python3 has no scipy).
'''
import argparse
import csv
import json
import math
import os
import re
import statistics
from decimal import Decimal

import numpy as np
from scipy import stats

MIN_EPOCH = 10   # train.py saves best_* checkpoints only from this epoch on (end of LR warmup)
EMA_ALPHA = 0.3  # smoothed IoU, to spot runs whose best epoch is a lucky spike
HP_KEYS   = ('id','encoder','decoder','cnn_layers','vit_layers','init_chan','batch','lrate','decay','seed',
	'train_set','mean_stdd')
CURVE_POINTS  = 300                           # grid on which a fitted curve's peak is searched
EXP1_CHOSEN = ['cnn-cnn cnn2 vit0','cnn-vit cnn2 vit2','vit-cnn cnn3 vit1','vit-vit cnn3 vit1']

####################################################################################################
# FILE I/O, LOGS -> ONE ROW PER RUN, ETC.
####################################################################################################
def read_log(path):
	'''
	Rows of epochs_<id>.tsv (one per epoch, no epoch column) as dicts of floats. [] if the run never started.
	'''
	if not os.path.exists(path):
		return []
	with open(path) as fp:
		return [{k: float(v) for k,v in row.items()} for row in csv.DictReader(fp,delimiter='\t')]


def saved_epoch(path):
	'''
	Epoch of the best_* checkpoint from train.py's final stdout line, or None (no log, or run unfinished).
	'''
	if not os.path.exists(path):
		return None
	with open(path) as fp:
		m = re.search(r'Best validation IoU:\s+[\d.]+ -- Epoch (\d+)',fp.read())
	return int(m.group(1)) if m else None


def ema(values,alpha=EMA_ALPHA):
	out = []
	for v in values:
		out.append(v if not out else alpha*v + (1-alpha)*out[-1])
	return out


def load_runs(params,log_dir):
	'''
	One dict per experiment in params: its hyperparameters, how far it got, and the validation scores at its
	selected epoch. Ranked by the selected epoch's viou1 (runs without one last).
	'''
	with open(params) as fp:
		hps = [json.loads(l) for l in fp if l.strip()]
	if any(hp.get('template') for hp in hps):
		print(f'WARNING: {params} is a template (stand-in ids); these logs may not match it.\n')
	keys = [k for k in HP_KEYS if any(k in hp for hp in hps)]

	results = []
	for hp in hps:
		rows = read_log(f"{log_dir}/epochs_{hp['id']:03}.tsv")
		res  = {k: hp.get(k) for k in keys}

		# HOW FAR IT GOT
		done = len(rows)
		res['epochs_done'] = done
		if done == 0:
			res['status'] = 'not started'
		elif done >= hp['epochs']:
			res['status'] = 'finished'
		else:
			res['status'] = f'stopped@{done}'  # crashed or still running

		# SELECTED EPOCH: BEST RAW viou1 FROM MIN_EPOCH ON (= the best_<id>_e<epoch> checkpoint)
		# train.py compares full precision, so on a tie at the log's 5 decimals (e.g. id 488) the epoch comes
		# from its stdout log when present; otherwise the first maximum, as train.py's strict '>' would pick.
		eligible = range(MIN_EPOCH,done)
		best = max(eligible,key=lambda e: rows[e]['viou1']) if eligible else None
		saved = saved_epoch(f"{log_dir}/model_{hp['id']:03}_stdout.log")
		if saved is not None and saved < done:
			best = saved
		for k in ('viou1','vppv1','vtpr1','vacc1'):
			res[f'best_{k}'] = rows[best][k] if best is not None else math.nan
		res['best_epoch'] = best if best is not None else math.nan
		res['checkpoint'] = f"best_{hp['id']:03}_e{best:02}.pth.tar" if best is not None else ''

		# CONTEXT: SMOOTHED BEST, LAST EPOCH
		smooth = ema([r['viou1'] for r in rows])[MIN_EPOCH:]
		res['best_ema_viou1'] = max(smooth) if smooth else math.nan
		res['last_viou1']     = rows[-1]['viou1'] if rows else math.nan
		res['final_tloss']    = rows[-1]['tloss'] if rows else math.nan
		res['final_vloss']    = rows[-1]['vloss'] if rows else math.nan

		results.append(res)

	results.sort(key=lambda r: -math.inf if math.isnan(r['best_viou1']) else r['best_viou1'],reverse=True)
	return results


def write_csv(results,out):
	with open(out,'w',newline='') as fp:
		writer = csv.DictWriter(fp,fieldnames=list(results[0].keys()))
		writer.writeheader()
		for r in results:
			writer.writerow({k: (f'{v:.5g}' if isinstance(v,float) and not math.isnan(v) else
								 '' if isinstance(v,float) else v) for k,v in r.items()})


def collect_results(params,log_dir,out):
	'''
	load_runs + write_csv + summarize. Returns the rows.
	'''
	results = load_runs(params,log_dir)
	write_csv(results,out)
	summarize(results)
	print(f'\nWrote {len(results)} rows to {out}')
	return results


####################################################################################################
# NAMES AND GROUPING
####################################################################################################
def arch_name(r):
	return f"{r['encoder']}-{r['decoder']} cnn{r['cnn_layers']} vit{r['vit_layers']}"


def parse_arch_name(name):
	'''
	Inverse of arch_name: "vit-cnn cnn3 vit1" -> {'encoder': 'vit', 'decoder': 'cnn', 'cnn_layers': 3, 'vit_layers': 1}.
	'''
	pairing,cnn,vit = name.split()
	encoder,decoder = pairing.split('-')
	return {'encoder': encoder,'decoder': decoder,'cnn_layers': int(cnn[3:]),'vit_layers': int(vit[3:])}


def variant_label(name):
	'''
	Display label of an arch_name, e.g. "ViT-CNN  enc 6c+3v | dec 15c" (c = conv layers, v = ViT layers).
	'''
	r = parse_arch_name(name)
	ec,ev,dv,dc = layer_split(r['encoder'],r['decoder'],r['cnn_layers'],r['vit_layers'])
	enc = f'{ec}c' + (f'+{ev}v' if ev else '')
	dec = (f'{dv}v+' if dv else '') + f'{dc}c'
	name = f"{r['encoder']}-{r['decoder']}".upper().replace('VIT','ViT')
	return f'{name}  enc {enc} | dec {dec}'


def layer_split(encoder,decoder,cnn_layers,vit_layers):
	'''
	Layers per side, from model.py: cnn_layers/vit_layers are per-stage depths. CNN side: 5 conv stages.
	ViT encoder: 2 conv stages then 3 ViT stages; ViT decoder: 3 ViT stages then 2 conv stages.
	vit2 encoder: 2 single-conv stem stages then 3 ViT stages. Fixed glue (input conv, down/up-sampling,
	1x1 channel mixing, output conv) is not counted. Returns (enc_conv, enc_vit, dec_vit, dec_conv).
	'''
	enc = {'cnn': (5*cnn_layers,0), 'vit': (2*cnn_layers,3*vit_layers), 'vit2': (2,3*vit_layers)}[encoder]
	dec = {'cnn': (0,5*cnn_layers), 'vit': (3*vit_layers,2*cnn_layers)}[decoder]
	return enc + dec


def count_parameters(encoder,decoder,cnn_layers,vit_layers,init_chan):
	'''
	Total parameters in millions (4 input bands, 2 classes, as train.py builds it), or None without torch.
	'''
	try:
		from model import UNet
	except ImportError:
		return None
	net = UNet(0,encoder=encoder,decoder=decoder,in_channels=4,out_labels=2,cnn_layers=cnn_layers,
		vit_layers=max(vit_layers,1),init_channels=init_chan)  # vit_layers is unused by cnn-cnn (0 in hparams)
	return sum(p.numel() for p in net.parameters()) / 1e6


def group_by_variant(results):
	'''
	{variant name: {(lrate, decay): viou1}} plus a representative row per variant, or (None, None) unless this is a
	crossed sweep (>= 2 variants and some lrate/decay pair run with >= 2 of them).
	'''

	# Check missing values
	scored = [r for r in results if not math.isnan(r['best_viou1'])]

	table= {}
	for r in scored:
		table.setdefault(arch_name(r),{})[(r['lrate'],r['decay'])] = r['best_viou1']

	return table


def variants_to_ndarray(grouped):
	'''
	grouped is {variant:{(lrate,decay):viou1}} (from group_by_variant). Returns (iou, pairs, names):
	iou   (n_pairs, n_variants) viou1, NaN where a variant lacks a pair (40 x 14 on experiments_1),
	pairs (n_pairs, 2) lrate, decay of each row, sorted by (lrate, decay),
	names the variant of each column.
	'''
	names = list(grouped)
	pairs = sorted({p for row in grouped.values() for p in row})
	iou   = np.array([[grouped[k].get(p,np.nan) for k in names] for p in pairs])
	return iou,np.array(pairs),names


####################################################################################################
# STATISTICS
####################################################################################################

####################################################################################################
# LEARNING-RATE CURVES (quadratic in log10 lrate)
####################################################################################################
def fit_lr_curve(lrates,ious,degree=2):
	'''
	Least-squares polynomial (default quadratic) of IoU in x = log10(lrate).
	Returns numpy polyfit coefficients (highest power first). Decay is ignored.
	'''
	return np.polyfit(np.log10(np.asarray(lrates,dtype=float)),np.asarray(ious,dtype=float),degree)


def fit_wd_curve(decays,ious,degree=2):
	'''
	Least-squares polynomial (default quadratic) of IoU in x = log10(weight decay).
	Returns numpy polyfit coefficients (highest power first). Lrate is ignored.
	'''
	return np.polyfit(np.log10(np.asarray(decays,dtype=float)),np.asarray(ious,dtype=float),degree)


def curve_value(coef,lrate):
	return float(np.polyval(coef,math.log10(lrate)))


def curve_peak(coef,lr_lo,lr_hi,points=CURVE_POINTS):
	'''
	Highest point of a fitted curve within the searched range [lr_lo, lr_hi]. Returns (lrate, IoU, at_edge);
	at_edge = the curve is still rising (or falling) at a range end, so the true optimum may lie outside.
	'''
	grid = np.linspace(math.log10(lr_lo),math.log10(lr_hi),points)
	vals = np.polyval(coef,grid)
	i    = int(np.argmax(vals))
	return 10**grid[i],float(vals[i]),i in (0,points-1)


def loss_at_lr(coef,lrate,lr_lo,lr_hi):
	'''
	Fitted IoU at the curve's own peak minus fitted IoU at lrate.
	What a variant is expected to lose by training at lrate.
	'''
	return curve_peak(coef,lr_lo,lr_hi)[1] - curve_value(coef,lrate)


def loss_cells(coef,lrs,lo,hi,peak_iou=None):
	'''
	Loss-table cells (width 8, 4 decimals): fitted IoU at the peak minus the curve at each lrate in lrs, clipped
	at 0. peak_iou None = the curve's own peak in [lo, hi] (= loss_at_lr); pass the common peak IoU for the common
	curve. '-' = lrate outside [lo, hi] (no runs there) or <= 0.
	'''
	if peak_iou is None:
		peak_iou = curve_peak(coef,lo,hi)[1]
	return [f'{max(0.0,peak_iou - curve_value(coef,lr)):>8.4f}' if lr > 0 and lo <= lr <= hi else f"{'-':>8}" for lr in lrs]


def lr_curves(vious,lr_wd,names,degree=2):
	'''
	Per variant: {'label', 'lrates', 'ious', 'coef', 'peak', 'peak_iou', 'edge'} plus searched range
	'''
	
	# vious,lr_wd,names, = variants_to_ndarray(group_by_variant(results))


	lo = lr_wd[:,0].min()
	hi = lr_wd[:,0].max()
	curves = {}

	for variant in range(vious.shape[1]):

		lrs  = lr_wd[:,0]
		ious = vious[:,variant]                # column = one variant over the draws

		coef = fit_lr_curve(lrs,ious,degree)

		peak,peak_iou,edge = curve_peak(coef,lo,hi)

		curves[names[variant]] = {
			'label': variant_label(names[variant]),
			'lrates': lrs,
			'ious': ious,
			'coef': coef,
			'peak': peak,
			'peak_iou': peak_iou,
			'edge': edge
		}

	return curves,(lo,hi)


def fit_common_lr_curve(vious,lr_wd,names,degree=2):
	'''
	One curve for all variants: a common polynomial (default quadratic) in x = log10(lrate) plus a per-variant
	offset, least squares over every scored run (NaN = unscored, left out). The offsets carry each variant's level,
	so the peak and the shape come from all points. With every variant run at the same lrates it is the same shape
	as one quadratic through the pooled points; the offsets keep it right with missing runs and keep variant
	differences out of the noise. Inputs as from variants_to_ndarray. Returns a dict:
	  coef     polyfit-style coefficients (highest power first) of the common curve, intercept = mean offset
	  offsets  {variant: its intercept}
	  peak, peak_iou, edge   curve_peak of the common curve within the searched range (edge = still rising there)
	  range    (lowest, highest) lrate run
	  noise, df  residual sd = sqrt(RSS / df), df = n points - n variants - degree
	  n        number of points
	'''
	K = len(names)
	X,y = [],[]
	for j in range(K):
		for lr,v in zip(lr_wd[:,0],vious[:,j]):
			if np.isnan(v):
				continue
			x = math.log10(lr)
			X.append([1.0 if i == j else 0.0 for i in range(K)] + [x**d for d in range(1,degree+1)])
			y.append(v)
	X,y = np.array(X),np.array(y)
	assert len(y) > K + degree, f'{len(y)} scored runs: too few for {K} offsets and a degree-{degree} curve'
	b,*_ = np.linalg.lstsq(X,y,rcond=None)
	r    = y - X @ b
	df   = len(y) - K - degree

	offsets = {names[j]: float(b[j]) for j in range(K)}
	coef    = np.array([*b[K:][::-1],float(np.mean(b[:K]))])   # highest power first, as np.polyfit
	lo,hi   = float(np.nanmin(lr_wd[:,0])),float(np.nanmax(lr_wd[:,0]))
	peak,peak_iou,edge = curve_peak(coef,lo,hi)
	return {'coef': coef,'offsets': offsets,'peak': peak,'peak_iou': peak_iou,'edge': edge,'range': (lo,hi),
		'noise': math.sqrt((r @ r) / df) if df > 0 else math.nan,'df': df,'n': len(y)}


def f_test_common_curve(vious,lr_wd,names,sweep='',degree=2):
	'''
	Does the lrate curve differ between variants? Nested least-squares models of IoU on x = log10(lrate), all with
	a per-variant offset (variant level never counts as an lrate effect), fit to every scored run (NaN left out):
	  M0 shared       one polynomial (default quadratic) for all variants (= fit_common_lr_curve)
	  M1 per encoder  one polynomial per encoder type (parse_arch_name 'encoder', e.g. cnn / vit)
	  M2 per variant  one polynomial per variant
	Each pair (simple S inside rich R) is an F-test: F = ((RSS_S - RSS_R) / q) / (RSS_R / (n - p_R)), q = the extra
	parameters, p = upper tail of F(q, n - p_R). Prints one row: sweep, RSS M0/M1/M2, and F, p for M0 v M1, M0 v M2,
	M1 v M2; '-' where a test has no extra parameters (one encoder type, or one variant per encoder) or no residual
	df. Assumes independent normal noise of equal variance and a quadratic shape; a split chosen after looking at
	the same sweep makes its p optimistic. Returns {'rss': {model: RSS}, 'df': {model: n - p}, 'tests':
	{'M0 v M1': (F, p, q, df), ...}} (F, p NaN where not testable).
	'''
	K      = len(names)
	encs   = sorted({parse_arch_name(a)['encoder'] for a in names})
	enc_of = [encs.index(parse_arch_name(a)['encoder']) for a in names]
	cols,y = {'M0': [],'M1': [],'M2': []},[]
	for j in range(K):
		for lr,v in zip(lr_wd[:,0],vious[:,j]):
			if np.isnan(v):
				continue
			x   = math.log10(lr)
			off = [1.0 if i == j else 0.0 for i in range(K)]
			pw  = [x**d for d in range(1,degree+1)]
			cols['M0'].append(off + pw)
			cols['M1'].append(off + [t if g == enc_of[j] else 0.0 for g in range(len(encs)) for t in pw])
			cols['M2'].append(off + [t if i == j else 0.0 for i in range(K) for t in pw])
			y.append(v)
	y = np.array(y)
	n = len(y)

	rss,df = {},{}
	for m,X in cols.items():
		X = np.array(X)
		b,*_  = np.linalg.lstsq(X,y,rcond=None)
		r     = y - X @ b
		rss[m],df[m] = float(r @ r),n - X.shape[1]

	tests = {}
	for s,r in (('M0','M1'),('M0','M2'),('M1','M2')):
		q = df[s] - df[r]
		if q > 0 and df[r] > 0 and rss[r] > 0:
			F = ((rss[s] - rss[r]) / q) / (rss[r] / df[r])
			tests[f'{s} v {r}'] = (F,float(stats.f.sf(F,q,df[r])),q,df[r])
		else:
			tests[f'{s} v {r}'] = (math.nan,math.nan,q,df[r])

	cell = lambda t: f'F {t[0]:.2f}, p {t[1]:.3f}' if not math.isnan(t[0]) else '-'
	print(f'\nF-TEST: DOES THE lrate CURVE DIFFER? nested fits, per-variant offsets in all, degree {degree} in log10(lrate)')
	print(f"M0 = one curve (df {df['M0']}), M1 = one per encoder ({'/'.join(encs)}, df {df['M1']}), "
		f"M2 = one per variant (df {df['M2']}); n = {n} runs")
	print(f"F = ((RSS simple - RSS rich) / q) / (RSS rich / df rich), q = extra parameters "
		f"(M0 v M1 {tests['M0 v M1'][2]}, M0 v M2 {tests['M0 v M2'][2]}, M1 v M2 {tests['M1 v M2'][2]})")
	head = ['sweep','RSS M0 / M1 / M2','M0 v M1','M0 v M2','M1 v M2']
	row  = [sweep or '-',f"{rss['M0']:.5f} / {rss['M1']:.5f} / {rss['M2']:.5f}",*(cell(tests[k]) for k in ('M0 v M1','M0 v M2','M1 v M2'))]
	w    = [max(len(h),len(c)) for h,c in zip(head,row)]
	print(' | '.join(h.ljust(x) for h,x in zip(head,w)))
	print(' | '.join(c.ljust(x) for c,x in zip(row,w)))
	return {'rss': rss,'df': df,'tests': tests}


def lr_steps(peak,step=0.5,n_steps=3):
	'''
	2*n_steps+1 lrates around peak: the exact peak in the center, the others round numbers on a linear grid of
	step in the peak's leading digit, k steps from the grid point nearest the peak (step 0.5, peak 3.16e-4:
	1.5, 2.0, 2.5 | 3.16 | 3.5, 4.0, 4.5 e-4). Values <= 0 can occur far below the peak.
	'''
	unit   = step * 10**math.floor(math.log10(peak))   # e.g. 0.5e-4
	center = round(peak / unit)                         # grid index nearest the peak
	lrs    = np.array([float(f'{(center + k) * unit:.2e}') for k in range(-n_steps,n_steps+1)])
	lrs[n_steps] = peak                                 # center: the exact peak
	return lrs


def shared_shape_fit(curves):
	'''
	Common quadratic in log10 lrate plus a per-variant offset (least squares). Returns ({variant: offset},
	(c1, c2) linear and squared coefficients, residual sum of squares, number of parameters).
	'''
	names = sorted(curves)
	K = len(names)
	X,y = [],[]
	for k,a in enumerate(names):
		for lr,v in zip(curves[a]['lrates'],curves[a]['ious']):
			x = math.log10(lr)
			X.append([1.0 if j == k else 0.0 for j in range(K)] + [x,x*x])
			y.append(v)
	X,y = np.array(X),np.array(y)
	b,*_ = np.linalg.lstsq(X,y,rcond=None)
	r = y - X @ b
	return {a: float(b[k]) for k,a in enumerate(names)},(float(b[K]),float(b[K+1])),float(r @ r),K+2


def lr_interaction_test(curves):
	'''
	F-test: does the learning-rate curve differ by variant? Compares a shared quadratic shape (+ per-variant offset)
	with a separate quadratic per variant. Returns (F, d1, d2, p, shared-shape peak lrate within the range).
	'''
	_,(c1,c2),rss_shared,k_shared = shared_shape_fit(curves)
	rss_sep,k_sep,n = 0.0,0,0
	for c in curves.values():
		x = np.log10(c['lrates'])
		r = np.asarray(c['ious']) - np.polyval(c['coef'],x)
		rss_sep += float(r @ r)
		k_sep   += len(c['coef'])
		n       += len(x)
	d1,d2 = k_sep - k_shared,n - k_sep
	F = ((rss_shared - rss_sep)/d1) / (rss_sep/d2)
	lo = min(min(c['lrates']) for c in curves.values())
	hi = max(max(c['lrates']) for c in curves.values())
	peak = curve_peak((c2,c1,0.0),lo,hi)[0]
	return F,d1,d2,float(stats.f.sf(F,d1,d2)),peak


####################################################################################################
# PRINTED SUMMARIES
####################################################################################################
def print_sorted(results):

	#format
	fmt = lambda v: f'{v:.4f}' if isinstance(v,float) and not math.isnan(v) else '-'

	# STATUS COUNTS, AND WHICH IDS ARE NOT FINISHED
	counts = {}
	for r in results:
		counts[r['status']] = counts.get(r['status'],0) + 1
	print('STATUS:',', '.join(f'{k}: {v}' for k,v in sorted(counts.items())))
	unfinished = sorted((r['id'],r['status']) for r in results if r['status'] != 'finished')
	if unfinished:
		print('  not finished:',', '.join(f'{i} ({s})' for i,s in unfinished))

	# BEST RUN PER ARCHITECTURE ('results' already ranked)
	print('\nBEST PER ARCHITECTURE (validation water IoU at the selected epoch):')
	seen = set()
	for r in results:
		arch = arch_name(r)
		if arch in seen or math.isnan(r['best_viou1']):
			continue
		seen.add(arch)
		print(f"  {arch:<22} | id {r['id']:03} | iou {fmt(r['best_viou1'])} @ep{r['best_epoch']:<3} "
			  f"| ema {fmt(r['best_ema_viou1'])} | prec {fmt(r['best_vppv1'])} rec {fmt(r['best_vtpr1'])} "
			  f"| lrate {r['lrate']} decay {r['decay']}")


	# TOP 10 OVERALL
	print('\nSORTED (TOP 10):')
	for r in results[:10]:
		print(f"  id {r['id']:03} | iou {fmt(r['best_viou1'])} @ep{r['best_epoch']:<3} "
			  f"| ema {fmt(r['best_ema_viou1'])} | last {fmt(r['last_viou1'])} | {arch_name(r)} "
			  f"| lrate {r['lrate']} decay {r['decay']} | {r['checkpoint']}")


def significance_k(n,alpha=0.05):
	'''
	k such that a run x out of n is significantly above the others at level alpha (one-sided, Bonferroni over the n
	runs) when x > mean + k*sd, with mean and sd (ddof=1) over all n runs, x included.
	The test is leave-one-out: t = (x - mean of the other n-1) / (sd of the other n-1 * sqrt(1 + 1/(n-1))), df n-2,
	i.e. x compared with a new draw from the other runs' distribution. Written with the full-sample mean and sd,
	that t corresponds to r = (x - mean) / sd crossing r_crit = sqrt(1-1/n) * t*sqrt((n-1)/(n-2+t^2)).
	'''
	t = stats.t.isf(alpha/n,n-2)
	return math.sqrt(1 - 1/n) * t * math.sqrt((n-1)/(n-2+t*t))


def best_run_t(vious,alpha=0.05):
	'''
	How far each column's best run stands above that column's other runs. vious is (n runs, n variants).
	Leave-one-out t per column: t = (best - mean of the other n-1) / (sd of the other n-1 * sqrt(1 + 1/(n-1))),
	df n-2, i.e. the best run compared with a new draw from the other runs' distribution.
	Returns (t per column, one-sided p per column Bonferroni-corrected over the n runs (capped at 1),
	critical t at alpha with that correction).
	'''
	n      = vious.shape[0]
	i_best = vious.argmax(axis=0)
	others = np.array([np.delete(vious[:,j],i_best[j]) for j in range(vious.shape[1])]).T   # (n-1, n variants)
	t      = (vious.max(axis=0) - others.mean(axis=0)) / (others.std(axis=0,ddof=1) * math.sqrt(1 + 1/(n-1)))
	p      = np.minimum(1.0,n * stats.t.sf(t,n-2))
	return t,p,stats.t.isf(alpha/n,n-2)


def print_averages(results,alpha=0.05):
	'''
	ARCHITECTURE, mean over lrate/decay pairs
	t of best run vs the other {n-1}; significant if t > 3.24 (alpha 0.05), Bonferroni over 40, one-sided
    cnn-vit cnn3 vit2      | min 0.9313 | max 0.9372 | mean 0.9348 | sd 0.0012 | t 2.05
    vit-vit cnn2 vit2      | min 0.9320 | max 0.9370 | mean 0.9341 | sd 0.0012 | t 2.71
    vit-cnn cnn3 vit2      | min 0.9317 | max 0.9369 | mean 0.9346 | sd 0.0013 | t 1.91
    vit-cnn cnn3 vit1      | min 0.9327 | max 0.9364 | mean 0.9348 | sd 0.0009 | t 1.97
    vit-vit cnn3 vit2      | min 0.9327 | max 0.9364 | mean 0.9345 | sd 0.0011 | t 1.88
    cnn-vit cnn3 vit1      | min 0.9313 | max 0.9362 | mean 0.9335 | sd 0.0013 | t 2.29
    vit-cnn cnn2 vit2      | min 0.9312 | max 0.9362 | mean 0.9338 | sd 0.0012 | t 2.06
    cnn-vit cnn2 vit2      | min 0.9318 | max 0.9361 | mean 0.9344 | sd 0.0011 | t 1.60
    vit-vit cnn3 vit1      | min 0.9314 | max 0.9361 | mean 0.9343 | sd 0.0010 | t 1.80
    cnn-vit cnn2 vit1      | min 0.9303 | max 0.9361 | mean 0.9333 | sd 0.0015 | t 1.88
    vit-cnn cnn2 vit1      | min 0.9299 | max 0.9360 | mean 0.9338 | sd 0.0015 | t 1.52
    vit-vit cnn2 vit1      | min 0.9313 | max 0.9354 | mean 0.9337 | sd 0.0011 | t 1.73
    cnn-cnn cnn2 vit0      | min 0.9316 | max 0.9352 | mean 0.9332 | sd 0.0009 | t 2.25
    cnn-cnn cnn3 vit0      | min 0.9303 | max 0.9350 | mean 0.9327 | sd 0.0011 | t 2.32
	'''
	vious,lr_wd,names, = variants_to_ndarray(group_by_variant(results))

	n         = vious.shape[0]
	mean_arch = vious.mean(axis=0)
	stdd_arch = vious.std(axis=0,ddof=1)
	best_arch = vious.max(axis=0)
	min_arch  = vious.min(axis=0)

	# t value of alpha 0.05
	t_crit = stats.t.isf(alpha/n,n-2)

	# t of best run against the other n-1 (leave-one-out), df n-2
	i_best = vious.argmax(axis=0)
	others = np.array([np.delete(vious[:,j],i_best[j]) for j in range(vious.shape[1])]).T
	t_best = (best_arch - others.mean(axis=0)) / (others.std(axis=0,ddof=1) * math.sqrt(1 + 1/(n-1)))
	
	print(f'\nARCHITECTURE, mean over lrate/decay pairs')
	print('t of best run vs the other {n-1}')
	print(f'significant if t > {t_crit:.2f} (alpha {alpha}), Bonferroni n={n}, one-sided')

	for i in range(vious.shape[1]):
		print(f"{names[i]:<22} | min {min_arch[i]:.4f} | max {best_arch[i]:.4f}"
			  f" | mean {mean_arch[i]:.4f} | sd {stdd_arch[i]:.4f} | t {t_best[i]:.2f}")


def print_layer_comparison(results,alpha=0.05):
	'''
	Per encoder-decoder pairing. Variation in depth against the pairing's best variant.
	Paired t-test over the n lrate/decay draws: diff = best - variant.

	enc-dec    | enc cnn | enc vit | dec vit | dec cnn | params |   n |   mean |    diff     t     p b wins
	  cnn-cnn    |      10 |       - |       - |      10 |  17.1M |  40 | 0.9332 | best
	             |      15 |       - |       - |      15 |  23.4M |  40 | 0.9327 | +0.0005   2.5 0.018  25/40
	  cnn-vit    |      15 |       - |       6 |       6 |  22.4M |  40 | 0.9348 | best
	*            |      10 |       - |       6 |       4 |  19.2M |  40 | 0.9344 | +0.0004   1.8 0.077  24/40
	             |      15 |       - |       3 |       6 |  18.2M |  40 | 0.9335 | +0.0013   5.9 0.000  32/40
	             |      10 |       - |       3 |       4 |  15.1M |  40 | 0.9333 | +0.0015   6.4 0.000  35/40
	  vit-cnn    |       6 |       3 |       - |      15 |  18.2M |  40 | 0.9348 | best
	*            |       6 |       6 |       - |      15 |  22.4M |  40 | 0.9346 | +0.0002   1.0 0.328  24/40
	             |       4 |       6 |       - |      10 |  19.2M |  40 | 0.9338 | +0.0009   5.4 0.000  33/40
	             |       4 |       3 |       - |      10 |  15.1M |  40 | 0.9338 | +0.0009   4.5 0.000  29/40
	  vit-vit    |       6 |       6 |       6 |       6 |  21.4M |  40 | 0.9345 | best
	*            |       6 |       3 |       3 |       6 |  13.1M |  40 | 0.9343 | +0.0002   0.8 0.422  23/40
	*            |       4 |       6 |       6 |       4 |  21.3M |  40 | 0.9341 | +0.0003   1.6 0.109  25/40
	             |       4 |       3 |       3 |       4 |  13.0M |  40 | 0.9337 | +0.0008   4.2 0.000  29/40	
	'''
	vious,lr_wd,names = variants_to_ndarray(group_by_variant(results))
	n     = vious.shape[0]
	means = vious.mean(axis=0)
	arch  = [parse_arch_name(a) for a in names]
	chan  = results[0]['init_chan']  #one width per sweep (32 in experiments_1)

	t_critical = stats.t.isf(alpha/2,n-1)

	# HEADER
	print(f'\nLAYER VARIANTS PER ENCODER-DECODER PAIRING, mean over lrate/decay pairs')
	print(f'diff=best-variant, paired t-test over {n} draws (two-sided p)')
	print(f'*: not significantly worse than best. i.e.: t<{t_critical:.2f} (alpha={alpha})')
	print(f'wins: draws where best wins over layer variant')
	print(f"{'enc-dec':<10} | {'enc cnn':>7} | {'enc vit':>7} | {'dec vit':>7} | {'dec cnn':>7}"
		  f" | {'params':>6} | {'n':>3} | {'mean':>6} | {'diff':>7} {'t':>5} {'p':>5} {'b wins':>6}")

	final_choices = []

	for enc,dec in sorted({(a['encoder'],a['decoder']) for a in arch}):

		# COLUMNS OF 40x14 ARRAY WITH SAME ENCODER-DECODER COMBINATION, SORTED
		cols = sorted([j for j,a in enumerate(arch) if (a['encoder'],a['decoder']) == (enc,dec)],key=lambda j: -means[j])
		best = cols[0]

		# STRINGS
		layers    = {j: layer_split(enc,dec,arch[j]['cnn_layers'],arch[j]['vit_layers']) for j in cols}
		nn_params = {j: count_parameters(enc,dec,arch[j]['cnn_layers'],arch[j]['vit_layers'],chan) for j in cols}

		# T-TEST
		test   = {j: stats.ttest_rel(vious[:,best],vious[:,j]) for j in cols if j != best}

		# CHOICES: the best and every variant not significantly worse than it
		ok   = [j for j in cols if j == best or test[j].statistic < t_critical]
		size = lambda j: nn_params[j] if nn_params[j] is not None else sum(layers[j])
		pick = min(ok,key=lambda j: (size(j),-means[j]))   # rule: smallest (parameters, else layer count)
		final_choices += [('^' if j == pick else ' ',names[j],nn_params[j]) for j in ok]

		# PRINT
		for i,j in enumerate(cols):

			#strings
			ec,ev,dv,dc = layers[j]
			name        = f'{enc}-{dec}' if i == 0 else ''
			p_str       = f'{nn_params[j]:.1f}M' if nn_params[j] is not None else '-'

			# difference between best and j layer config
			diff = vious[:,best] - vious[:,j]

			# Print t-test if not best
			if j == best:
				cmp  = 'best'
			else:
				d_bar = diff.mean()
				t = test[j].statistic
				p = test[j].pvalue
				cmp = f"{d_bar:+7.4f} {t:>5.1f} {p:>5.3f} {(diff > 0).sum():>3}/{n:<2}"

			# not significant (as good as best)
			mark = '*' if j != best and test[j].statistic < t_critical else ' '

			# Print row
			print(f"{mark} {name:<10} | {ec:>7} | {ev or '-':>7} | {dv or '-':>7} | {dc or '-':>7} "
				  f"| {p_str:>6} | {n:>3} | {means[j]:.4f} | {cmp}")


	print('\nfinal choices (best and *; ^ = smallest of them per pairing):')
	for mark,a,size in final_choices:
		print(f"{mark} {a:<18} | {f'{size:.1f}M' if size is not None else '-':>6}")

	return [a for _,a,_ in final_choices]


def print_iou_difference(results,variants=EXP1_CHOSEN,step=0.5,n_steps=3):
	'''
	Per variant: the peak of its quadratic in log10 lrate within the searched range (edge = still rising at a range
	end), the lrate and weight decay of its best single run, and the expected loss (loss_at_lr: fitted IoU at the peak minus fitted IoU
	at that lrate) at 2*n_steps+1 lrates. Center column = the exact peak; the others are round numbers on a linear
	grid of step in the peak's leading digit (step 0.5, peak 3.16e-4: 1.5, 2.0, 2.5 | 3.16 | 3.5, 4.0, 4.5 e-4),
	k steps from the grid point nearest the peak (3.0e-4, replaced by the peak itself). '-' = lrate outside the
	searched range (no runs there) or <= 0. The lrates differ per variant, so each row has its own lrate header.
	'''
	# TO NDARRAY
	vious,lr_wd,names = variants_to_ndarray(group_by_variant(results))

	# FIT CURVES
	curves,(lo,hi) = lr_curves(vious,lr_wd,names)

	# HEADER
	print(f'\nIoU LOSS AROUND EACH VARIANT\'S PEAK LR.')
	print('Quadratic fit IoU ~ a*log10(lrate)^2 + b*log10(lrate) + c per variant.')
	print('loss = fitted IoU at peak minus IoU at lrate; best / best wd = lrate / weight decay of the best single run.')
	print(f"peak in the center, other columns in steps of {step} in the peak's leading digit (e.g. 0.5e-4); "
		  f"edge = peak at the range end; '-' = outside the range")
	print(f"{'variant':<18} | {'peak':>15} | {'best':>8} | {'best wd':>8} | loss at lrate")

	for a in variants:
		c    = curves[a]
		best,best_wd = lr_wd[np.argmax(vious[:,names.index(a)])]

		# ROUNDING: grid point nearest the peak, in steps of step x 10^(peak's exponent) (3.16e-4 -> 3.0e-4)
		lrs  = lr_steps(c['peak'],step,n_steps)

		pk    = f"{c['peak']:.2e}" + (' (edge)' if c['edge'] else '')
		cells = loss_cells(c['coef'],lrs,lo,hi)
		print(f"{'':<18} | {'':>15} | {'':>8} | {'':>8} | " + ' '.join(f'{lr:>8.2e}' if lr > 0 else f"{'-':>8}" for lr in lrs))
		print(f"{a:<18} | {pk:>15} | {best:>8.2e} | {best_wd:>8.4f} | " + ' '.join(cells))


def calculate_run_run_noise(results,variants=EXP1_CHOSEN):
	'''
	Run-to-run noise per variant: the residual sd of its runs around a quadratic fitted to one hyperparameter,
	sd = sqrt(sum(residual^2) / (n - 3)) (3 fitted coefficients). lr noise: quadratic in log10 lrate (fit_lr_curve);
	wd noise: quadratic in log10 weight decay (fit_wd_curve). Each fit ignores the other hyperparameter, so its
	effect stays in that column's noise. All runs share one seed: this is not seed-to-seed noise.
	Returns ({variant: lr noise}, {variant: wd noise}).
	'''
	# TO NDARRAY
	vious,lr_wd,names = variants_to_ndarray(group_by_variant(results))
	n = vious.shape[0]

	# LEARNING RATE
	lr_noise = {}
	for a in variants:
		ious  = vious[:,names.index(a)]
		coef  = fit_lr_curve(lr_wd[:,0],ious)
		resid = ious - np.polyval(coef,np.log10(lr_wd[:,0]))
		lr_noise[a] = math.sqrt((resid @ resid) / (n - len(coef)))

	# WEIGHT DECAY
	wd_noise = {}
	for a in variants:
		ious  = vious[:,names.index(a)]
		coef  = fit_wd_curve(lr_wd[:,1],ious)
		resid = ious - np.polyval(coef,np.log10(lr_wd[:,1]))
		wd_noise[a] = math.sqrt((resid @ resid) / (n - len(coef)))

	# PRINT
	print(f'\nRUN-TO-RUN NOISE: residual sd of the {n} runs around a quadratic in log10 of one hyperparameter')
	print(f"{'variant':<18} | {'lr noise':>8} | {'wd noise':>8}")
	for a in variants:
		print(f"{a:<18} | {lr_noise[a]:>8.5f} | {wd_noise[a]:>8.5f}")

	return lr_noise,wd_noise


def print_seed_results(results,alpha=0.05):
	'''
	Seed runs (experiments_1_seeds: each variant at one fixed lrate/decay, one run per seed). One row per variant:
	n finished runs, min, max (best), mean and sd (ddof=1) of the validation water IoU over its seeds, and Welch's
	t-test (scipy.stats.ttest_ind, equal_var=False: different architectures, so unpaired, variances may differ)
	of the best variant (highest mean) against each other variant: t = (mean best - mean variant) / its standard
	error, two-sided p. '*' = significantly worse than the best, p < alpha / (number of variants - 1)
	(Bonferroni over the comparisons with the best). Unfinished runs (no IoU yet) are left out.
	'''
	# GROUP BY VARIANT: ONE IoU PER SEED
	ious = {}
	for r in results:
		if not math.isnan(r['best_viou1']):
			ious.setdefault(arch_name(r),[]).append(r['best_viou1'])
	ious  = {a: np.array(v) for a,v in ious.items()}
	names = sorted(ious,key=lambda a: -ious[a].mean())
	best  = names[0]
	cut   = alpha / max(1,len(names) - 1)

	# HEADER
	print(f'\nSEED RUNS, validation water IoU over the seeds of each variant')
	print(f't, p = best variant vs this one, Welch two-sample t-test (two-sided)')
	print(f'*: significantly worse than the best, p < {cut:.4f} (alpha {alpha}, Bonferroni over {len(names)-1})')
	print(f"  {'variant':<18} | {'n':>3} | {'min':>6} | {'max':>6} | {'mean':>6} | {'sd':>6} | {'t':>5} | {'p':>6}")

	for a in names:
		v = ious[a]
		if a == best:
			cmp,mark = f"{'best':>5} | {'':>6}",' '
		else:
			test = stats.ttest_ind(ious[best],v,equal_var=False)
			cmp  = f'{test.statistic:>5.2f} | {test.pvalue:>6.4f}'
			mark = '*' if test.pvalue < cut else ' '
		sd = v.std(ddof=1) if len(v) > 1 else math.nan
		print(f"{mark} {a:<18} | {len(v):>3} | {v.min():.4f} | {v.max():.4f} | {v.mean():.4f} | {sd:.4f} | {cmp}")


def print_run_grid(vious,lr_wd,names,variants=EXP1_CHOSEN):
	'''
	Validation water IoU of every run of a Sen1Floods11 lr sweep as variant x lrate (one decay, one seed; '-' =
	no score yet). Rows: variants first, then any other variant in names.
	'''
	order = [a for a in variants if a in names] + [a for a in names if a not in variants]
	print(f'\nVALIDATION WATER IoU PER RUN (best epoch from {MIN_EPOCH}; unfinished runs: best so far)')
	print(f"{'variant':<18} | " + ' '.join(f'{lr:>8.2e}' for lr in lr_wd[:,0]))
	for a in order:
		col = vious[:,names.index(a)]
		print(f'{a:<18} | ' + ' '.join(f"{'-':>8}" if np.isnan(v) else f'{v:>8.4f}' for v in col))


def print_common_curve(common):
	'''The common curve from fit_common_lr_curve: equation, runs, range, peak (edge flag), residual noise and df.'''
	c     = common['coef']
	lo,hi = common['range']
	print(f"\nCOMMON LR CURVE: IoU ~ {c[0]:.4f}*x^2 {c[1]:+.4f}*x + offset(variant), x = log10(lrate), "
		f"{common['n']} runs, lrates {lo:.2e}-{hi:.2e}")
	print(f"peak {common['peak']:.2e}" + (' (edge: still rising at a range end, extend the sweep)' if common['edge'] else '')
		+ f" | residual sd (run-to-run noise) {common['noise']:.4f}, df {common['df']}")


def print_common_loss_table(vious,lr_wd,names,common,variants=EXP1_CHOSEN,step=0.5,n_steps=3):
	'''
	Loss table of a Sen1Floods11 lr sweep: columns = 2*n_steps+1 lrates around the common peak (lr_steps, the peak
	in the center), shared by all rows. Row 'common' = loss on the common curve (common peak IoU minus the curve at
	that lrate; the same for every variant, since the offsets cancel). One row per variant = loss on its own
	quadratic (its own peak minus its curve at that lrate), i.e. what that variant gives up at each lrate, plus its
	own peak and its best run. Each own curve has 3 coefficients from ~5 points: rough; compare the losses with the
	common noise. '-' = lrate outside the run range (or <= 0), or < 4 scored runs for an own curve.
	'''
	order  = [a for a in variants if a in names] + [a for a in names if a not in variants]
	lrates = lr_wd[:,0]
	lo,hi  = common['range']
	lrs    = lr_steps(common['peak'],step,n_steps)

	print(f'\nIoU LOSS AT EACH lrate (columns: common peak in the center, steps of {step} in its leading digit)')
	print('common = loss on the common curve; variant rows = loss on the variant\'s own quadratic (own peak - curve at lrate)')
	print(f"{'':<18} | {'own peak':>15} | {'best run':>17} | " + ' '.join(f'{lr:>8.2e}' if lr > 0 else f"{'-':>8}" for lr in lrs))
	print(f"{'common':<18} | {'':>15} | {'':>17} | " + ' '.join(loss_cells(common['coef'],lrs,lo,hi,common['peak_iou'])))
	for a in order:
		col  = vious[:,names.index(a)]
		ok   = ~np.isnan(col)
		ib   = int(np.nanargmax(col)) if ok.any() else None
		best = f'{lrates[ib]:.2e} {col[ib]:.4f}' if ib is not None else '-'
		if ok.sum() < 4:  # A QUADRATIC THROUGH 3 POINTS HAS NO RESIDUAL: NOT A FIT
			print(f"{a:<18} | {'-':>15} | {best:>17} | " + ' '.join(f"{'-':>8}" for _ in lrs))
			continue
		coef = fit_lr_curve(lrates[ok],col[ok])
		peak,_,edge = curve_peak(coef,lo,hi)
		pk   = f'{peak:.2e}' + (' (edge)' if edge else '')
		print(f'{a:<18} | {pk:>15} | {best:>17} | ' + ' '.join(loss_cells(coef,lrs,lo,hi)))


def summarize_s1f11(results,variants=EXP1_CHOSEN,step=0.5,n_steps=3,sweep=''):
	'''
	Sen1Floods11 learning-rate sweeps (hand_labeled, weak_labeled, fine_tune: each variant at a few lrates, one
	seed, one decay): print_sorted, print_run_grid (every run, variant x lrate), print_common_curve
	(fit_common_lr_curve: one quadratic in log10 lrate through all runs, per-variant offsets; peak and residual
	noise), print_common_loss_table (losses at shared lrates around the common peak) and f_test_common_curve
	(shared vs per-encoder vs per-variant curves; sweep = the row label). Unfinished runs count with their best
	epoch so far. Returns the common fit.
	'''
	vious,lr_wd,names = variants_to_ndarray(group_by_variant(results))
	common = fit_common_lr_curve(vious,lr_wd,names)
	print_sorted(results)
	print_run_grid(vious,lr_wd,names,variants)
	print_common_curve(common)
	print_common_loss_table(vious,lr_wd,names,common,variants,step,n_steps)
	f_test_common_curve(vious,lr_wd,names,sweep=sweep)
	return common


def summarize(results,sweep=''):
	print_sorted(results)
	print_averages(results)
	choices = print_layer_comparison(results)
	print_iou_difference(results,variants=EXP1_CHOSEN)
	calculate_run_run_noise(results,variants=EXP1_CHOSEN)
	# F-TEST ON THE EXP1_CHOSEN COLUMNS (decay varies across the draws too and stays in the residual)
	vious,lr_wd,names = variants_to_ndarray(group_by_variant(results))
	chosen = [a for a in EXP1_CHOSEN if a in names]
	f_test_common_curve(vious[:,[names.index(a) for a in chosen]],lr_wd,chosen,sweep=sweep)
	return choices


####################################################################################################
# TEST RESULTS OVER SEEDS: test.py's outputs, one folder per run (<tests dir>/<run>/test_<id>_<set>.tsv and
# chipiou_<id>_<set>.tsv, from local_scripts/test_loop.sh)
####################################################################################################
TEST_ARMS = {'A': 'experiments_1_seeds',"A'": 'refined_seeds','B': 'hand_labeled_seeds','C': 'weak_labeled_seeds',
	'D': 'fine_tune_seeds',"D'": 'fine_tune_refined_seeds'}
TEST_SETS = {'s2dw': 'S2DW (DW)','s2dw_refined': 'S2DW (refined)','s1f11_hand': 'S1F11 test','s1f11_bolivia': 'Bolivia'}
TEST_METRICS = {'pooled': 'pooled over all labeled pixels',
	'tile': 'mean per Sen1Floods11 tile (S2DW: per chip) over the tiles (chips) with labeled water'}
# NEVER SIGNIFICANTLY WORSE THAN THE BEST VARIANT ON ANY ARM'S VALIDATION SET, AND THE SMALLEST (13.1M)
BEST_VARIANT = 'vit-vit cnn3 vit1'


def tile_mean_iou(path):
	'''
	Mean water IoU over the units of a chipiou_<id>_<set>.tsv (Sen1Floods11: 512 px tiles; S2DW: 256 px chips)
	that have labeled water. Units without labeled water are left out even where the model predicts water, so
	every run is averaged over the same units (test.py's chip_mean_iou1 scores those as 0 if it predicts water).
	'''
	with open(path) as fp:
		rows = [{k: int(r[k]) for k in ('fp','fn','tp')} for r in csv.DictReader(fp,delimiter='\t')]
	ious = [r['tp'] / (r['tp'] + r['fp'] + r['fn']) for r in rows if r['tp'] + r['fn'] > 0]
	return sum(ious) / len(ious)


def load_test_scores(tests_dir,arms=TEST_ARMS,sets=TEST_SETS):
	'''
	Test water IoU of every run of every arm, {arm: {variant: {set: {'pooled': [...], 'tile': [...]}}}}, one value
	per run (seed) in id order. 'pooled' is test.py's _iou1, 'tile' is tile_mean_iou. Variants (arch_name) come
	from ./hparams/<run>.json. A set without a test_<id>_<set>.tsv is skipped (B and C have no S2DW tests:
	test.py refuses their normalization there).
	'''
	tests_dir = os.path.expanduser(tests_dir)
	scores = {}
	for arm,run in arms.items():
		with open(f'./hparams/{run}.json') as fp:
			hps = [json.loads(l) for l in fp if l.strip()]
		scores[arm] = {}
		for hp in hps:
			for s in sets:
				path = f"{tests_dir}/{run}/test_{hp['id']:03}_{s}.tsv"
				if not os.path.exists(path):
					continue
				with open(path) as fp:
					pooled = float(next(csv.DictReader(fp,delimiter='\t'))['_iou1'])
				cell = scores[arm].setdefault(arch_name(hp),{}).setdefault(s,{'pooled': [],'tile': []})
				cell['pooled'].append(pooled)
				cell['tile'].append(tile_mean_iou(f"{tests_dir}/{run}/chipiou_{hp['id']:03}_{s}.tsv"))
	return scores


def test_values(scores,arm,variant,s,metric):
	return np.array(scores[arm].get(variant,{}).get(s,{}).get(metric,[]))


def mean_sd(v):
	return f'{v.mean():.4f} ± {v.std(ddof=1):.4f}' if len(v) else f"{'-':^15}"


def max_mean(v):
	return f'{v.max():.4f}   {v.mean():.4f}' if len(v) else f"{'-':^15}"


def print_test_tables(scores,sets=TEST_SETS,variants=EXP1_CHOSEN,cell=mean_sd,subheader=''):
	'''
	One table per metric and arm: rows = variants, columns = test sets, cells = cell(the variant's test IoUs over
	its seeds), by default mean ± sd (ddof=1). '-' = not tested.
	'''
	for metric,desc in TEST_METRICS.items():
		print(f'\nTEST WATER IoU, {desc}')
		for arm in scores:
			print(f"\n  {'arm ' + arm:<19} | " + ' | '.join(f'{sets[s]:^15}' for s in sets))
			if subheader:
				print(f"  {'':<19} | " + ' | '.join(subheader for s in sets))
			for v in variants:
				print(f'  {v:<19} | ' + ' | '.join(cell(test_values(scores,arm,v,s,metric)) for s in sets))


def print_best_variant_table(scores,variant=BEST_VARIANT,sets=TEST_SETS):
	'''
	print_test_tables for one variant (BEST_VARIANT), one table per metric: rows = arms, columns = test sets,
	cells = mean ± sd over its seeds.
	'''
	for metric,desc in TEST_METRICS.items():
		print(f'\nTEST WATER IoU, {variant}, {desc}; mean ± sd over seeds')
		print(f"  {'arm':<5} | " + ' | '.join(f'{sets[s]:^15}' for s in sets))
		for arm in scores:
			print(f'  {arm:<5} | ' + ' | '.join(mean_sd(test_values(scores,arm,variant,s,metric)) for s in sets))


def print_test_tables_max_mean(scores,sets=TEST_SETS,variants=EXP1_CHOSEN):
	'''
	print_test_tables with two columns per test set: the best (max) and the mean test IoU over the variant's
	seeds. The max picks the best of ~30 runs on the test set itself, so it rewards spread, not a better model.
	'''
	print_test_tables(scores,sets,variants,cell=max_mean,subheader=f"{'max':>6}   {'mean':>6}")


####################################################################################################
# PLOTS (matplotlib, imported on use)
####################################################################################################
BLUE_RAMP = ['#cce3fd','#9dc8f7','#6aabf1','#338ced','#2370cd','#1757ac','#0e3d7e']  # sequential, light = low
ORANGE,INK,GRAY = '#f47230','#3d3d3d','#8a8a8a'


def _pyplot():
	try:
		import matplotlib
		matplotlib.use('Agg')
		import matplotlib.pyplot as plt
	except ImportError:
		raise SystemExit('Plots need matplotlib: run with ../.venv/bin/python')
	return plt


def _variant_order(names):
	'''
	arch_names grouped by encoder-decoder pairing, then by layer counts.
	'''
	def key(a):
		r = parse_arch_name(a)
		return r['encoder'],r['decoder'],r['cnn_layers'],r['vit_layers']
	return sorted(names,key=key)


def plot_iou_grid(results,out,title='',sort_by='lrate'):
	'''
	Heatmap of validation IoU: rows = variants, columns = the lrate/decay draws sorted by sort_by ('lrate' or
	'decay'), labeled with that value. Orange outline =
	best run per variant; strip below = each draw's mean over the variants that ran it; right = each variant's
	mean and best; x = missing run.
	'''
	vious,lr_wd,names = variants_to_ndarray(group_by_variant(results))
	plt = _pyplot()
	from matplotlib.colors import LinearSegmentedColormap
	from matplotlib.patches import Rectangle

	variants = _variant_order(names)
	k        = {'lrate': 0,'decay': 1}[sort_by]
	name     = {'lrate': 'learning rate','decay': 'weight decay'}[sort_by]
	other    = {'lrate': 'decay','decay': 'learning rate'}[sort_by]

	# M = variants (rows, grouped by pairing) x draws (columns, sorted by sort_by, then by the other value)
	order = np.lexsort((lr_wd[:,1-k],lr_wd[:,k]))
	pairs = lr_wd[order]
	M     = vious[order][:,[names.index(a) for a in variants]].T
	pairing = [(parse_arch_name(a)['encoder'],parse_arch_name(a)['decoder']) for a in variants]
	means,bests = np.nanmean(M,axis=1),np.nanmax(M,axis=1)
	col_means   = np.nanmean(M,axis=0)

	cmap = LinearSegmentedColormap.from_list('blue',BLUE_RAMP)
	cmap.set_bad('#ffffff')
	vmin,vmax = np.nanpercentile(M,1),np.nanmax(M)

	fig = plt.figure(figsize=(13,6.6))
	gs  = fig.add_gridspec(2,2,height_ratios=[len(variants),1.3],width_ratios=[40,1.0],hspace=0.08,wspace=0.40)
	ax,axc,cax = fig.add_subplot(gs[0,0]),None,fig.add_subplot(gs[:,1])
	axc = fig.add_subplot(gs[1,0],sharex=ax)
	im  = ax.imshow(M,cmap=cmap,vmin=vmin,vmax=vmax,aspect='auto',interpolation='nearest')
	axc.imshow(col_means[None,:],cmap=cmap,vmin=vmin,vmax=vmax,aspect='auto',interpolation='nearest')

	for a_ in (ax,axc):
		a_.set_xticks(np.arange(-.5,len(pairs)),minor=True)
		a_.grid(which='minor',axis='x',color='white',linewidth=1.2)
		a_.tick_params(which='both',length=0)
		for sp in a_.spines.values():
			sp.set_visible(False)
	ax.set_yticks(np.arange(-.5,len(variants)),minor=True)
	ax.grid(which='minor',axis='y',color='white',linewidth=1.2)

	for i,j in zip(*np.where(np.isnan(M))):
		ax.text(j,i,'×',ha='center',va='center',fontsize=9,color='#6b6b6b')
	for i in range(len(variants)):
		j = int(np.nanargmax(M[i]))
		ax.add_patch(Rectangle((j-.5+.06,i-.5+.06),.88,.88,fill=False,edgecolor=ORANGE,linewidth=2.2,zorder=3))
	for i in range(1,len(variants)):
		if pairing[i] != pairing[i-1]:
			ax.axhline(i-.5,color=INK,linewidth=1.2)

	ax.set_yticks(range(len(variants)))
	ax.set_yticklabels([variant_label(a) for a in variants],fontsize=8.5,family='monospace')
	plt.setp(ax.get_xticklabels(),visible=False)
	axc.set_yticks([0])
	axc.set_yticklabels(['mean over variants'],fontsize=8.5,family='monospace')
	axc.set_xticks(range(len(pairs)))
	axc.set_xticklabels([f'{float(p[k]):.1e}'.replace('e-0','e-') for p in pairs],rotation=90,fontsize=7.5)
	axc.set_xlabel(f'{name} (draws sorted; {other} varies independently)',fontsize=9)

	x0,x1 = len(pairs)-.5+0.4,len(pairs)-.5+3.0
	for i in range(len(variants)):
		ax.text(x0,i,f'{means[i]:.4f}',va='center',fontsize=8,color=INK)
		ax.text(x1,i,f'{bests[i]:.4f}',va='center',fontsize=8,color=INK)
	ax.text(x0,-0.85,'mean',va='center',fontsize=8,color=INK)
	ax.text(x1,-0.85,'best',va='center',fontsize=8,color=INK)

	cb = fig.colorbar(im,cax=cax)
	cb.set_label('validation water IoU (selected epoch)',fontsize=9)
	cb.outline.set_visible(False)
	cb.ax.tick_params(labelsize=8)
	ax.set_title(f'{title}validation water IoU by variant and {name}\n'
		'c = conv layers, v = ViT layers; orange outline = best run per variant' + ('; × = run missing' if np.isnan(M).any() else ''),
		fontsize=9.5,loc='left',pad=16)
	fig.subplots_adjust(left=0.2,right=0.93,top=0.86,bottom=0.15)
	fig.savefig(out,dpi=200)
	plt.close(fig)
	print(f'Plot written to {out}')


def plot_lr_curves(results,out,title='',variants=EXP1_CHOSEN):
	'''
	One panel per variant (2 columns, default: the 4 chosen variants): runs as dots, the variant's own quadratic in
	log10 lrate (blue), its peak within the searched range (orange; open = at the range edge, still rising) and its
	best single run (black ring), with both lrates written in the panel.
	'''
	# TO NDARRAY, FIT CURVES
	vious,lr_wd,names = variants_to_ndarray(group_by_variant(results))
	curves,(lo,hi)    = lr_curves(vious,lr_wd,names)

	plt   = _pyplot()
	grid  = np.linspace(math.log10(lo),math.log10(hi),CURVE_POINTS)
	ticks = [t for t in (5e-5,1e-4,2e-4,3e-4,5e-4,1e-3) if lo/1.2 <= t <= hi*1.2]
	ncols = min(2,len(variants))
	nrows = math.ceil(len(variants)/ncols)
	fig,axes = plt.subplots(nrows,ncols,figsize=(4.6*ncols,3.4*nrows),sharex=True,sharey=True,squeeze=False)

	for k,ax in enumerate(axes.flat):
		if k >= len(variants):
			ax.axis('off')
			continue
		a    = variants[k]
		c    = curves[a]
		ious = vious[:,names.index(a)]
		i    = int(np.argmax(ious))                      # best single run

		ax.scatter(np.log10(c['lrates']),c['ious'],s=16,color='#84b9f3',edgecolor='white',linewidth=0.5,zorder=2)
		ax.plot(grid,np.polyval(c['coef'],grid),color='#2370cd',linewidth=2.0,zorder=3)
		ax.scatter(math.log10(lr_wd[i,0]),ious[i],s=90,facecolor='none',edgecolor='#1f1f1f',linewidth=1.6,zorder=4)
		ax.plot(math.log10(c['peak']),c['peak_iou'],'o',ms=8,mfc='white' if c['edge'] else ORANGE,mec=ORANGE,mew=2,zorder=5)

		pk  = f"peak ≥ {c['peak']:.2e} (edge)" if c['edge'] else f"peak {c['peak']:.2e}"
		ax.text(0.03,0.04,f"{pk}\nbest run {lr_wd[i,0]:.2e}",transform=ax.transAxes,fontsize=8,color=INK,va='bottom')
		ax.set_title(f'{a}   ({c["label"]})',fontsize=9,loc='left',color=INK)
		ax.grid(axis='y',color='#ececec',linewidth=0.8)
		for s_ in ('top','right'):
			ax.spines[s_].set_visible(False)
		ax.tick_params(labelsize=8,colors=INK,labelbottom=True)
		ax.set_xticks([math.log10(t) for t in ticks])
		ax.set_xticklabels([f'{t:.0e}'.replace('e-0','e-') for t in ticks])
		if k % ncols == 0:
			ax.set_ylabel('validation water IoU',fontsize=9)
		ax.set_xlabel('learning rate (log scale)',fontsize=8)

	fig.suptitle(f'{title}IoU vs learning rate, quadratic fit in log10(lrate)\n'
		"dots = runs (decay varies); blue = fit; orange = peak (open = at the range edge); black ring = best run",
		fontsize=10,x=0.01,ha='left')
	fig.tight_layout(rect=(0,0,1,0.93))
	fig.savefig(out,dpi=200)
	plt.close(fig)
	print(f'Plot written to {out}')


def plot_wd_curves(results,out,title='',variants=EXP1_CHOSEN):
	'''
	Like plot_lr_curves, for weight decay: one panel per variant (2 columns, default: the 4 chosen variants): runs as
	dots, the variant's own quadratic in log10 weight decay (fit_wd_curve, blue), its peak within the searched range
	(orange; open = at the range edge) and its best single run (black ring), with both decays written in the panel.
	Lrate varies along each panel and is ignored by the fit.
	'''
	# TO NDARRAY
	vious,lr_wd,names = variants_to_ndarray(group_by_variant(results))
	wds   = lr_wd[:,1]
	lo,hi = wds.min(),wds.max()

	plt   = _pyplot()
	grid  = np.linspace(math.log10(lo),math.log10(hi),CURVE_POINTS)
	ticks = [t for t in (1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,3e-1) if lo/1.5 <= t <= hi*1.5]
	ncols = min(2,len(variants))
	nrows = math.ceil(len(variants)/ncols)
	fig,axes = plt.subplots(nrows,ncols,figsize=(4.6*ncols,3.4*nrows),sharex=True,sharey=True,squeeze=False)

	for k,ax in enumerate(axes.flat):
		if k >= len(variants):
			ax.axis('off')
			continue
		a    = variants[k]
		ious = vious[:,names.index(a)]
		i    = int(np.argmax(ious))                      # best single run

		# FIT CURVE
		coef = fit_wd_curve(wds,ious)
		peak,peak_iou,edge = curve_peak(coef,lo,hi)

		ax.scatter(np.log10(wds),ious,s=16,color='#84b9f3',edgecolor='white',linewidth=0.5,zorder=2)
		ax.plot(grid,np.polyval(coef,grid),color='#2370cd',linewidth=2.0,zorder=3)
		ax.scatter(math.log10(wds[i]),ious[i],s=90,facecolor='none',edgecolor='#1f1f1f',linewidth=1.6,zorder=4)
		ax.plot(math.log10(peak),peak_iou,'o',ms=8,mfc='white' if edge else ORANGE,mec=ORANGE,mew=2,zorder=5)

		pk  = f"peak at edge {peak:.2e}" if edge else f"peak {peak:.2e}"
		ax.text(0.03,0.04,f"{pk}\nbest run {wds[i]:.2e}",transform=ax.transAxes,fontsize=8,color=INK,va='bottom')
		ax.set_title(f'{a}   ({variant_label(a)})',fontsize=9,loc='left',color=INK)
		ax.grid(axis='y',color='#ececec',linewidth=0.8)
		for s_ in ('top','right'):
			ax.spines[s_].set_visible(False)
		ax.tick_params(labelsize=8,colors=INK,labelbottom=True)
		ax.set_xticks([math.log10(t) for t in ticks])
		ax.set_xticklabels([f'{t:g}' for t in ticks])
		if k % ncols == 0:
			ax.set_ylabel('validation water IoU',fontsize=9)
		ax.set_xlabel('weight decay (log scale)',fontsize=8)

	fig.suptitle(f'{title}IoU vs weight decay, quadratic fit in log10(decay)\n'
		"dots = runs (lrate varies); blue = fit; orange = peak (open = at the range edge); black ring = best run",
		fontsize=10,x=0.01,ha='left')
	fig.tight_layout(rect=(0,0,1,0.93))
	fig.savefig(out,dpi=200)
	plt.close(fig)
	print(f'Plot written to {out}')


def plot_lr_decay(results,out,n_bins=4,title=''):
	'''
	Learning rate x weight decay. Left: the draws binned into n_bins equal-count bins of lrate (columns) and of decay
	(rows); a cell = mean IoU over all runs in it (every variant x its draws), with the number of draws; margins =
	row and column means. Right: each draw at its (lrate, decay), colored by its mean IoU over the variants.
	Compare cells within a column: row means also carry whatever lrates their draws happen to have.
	'''
	vious,lr_wd,_ = variants_to_ndarray(group_by_variant(results))
	plt = _pyplot()
	from matplotlib.colors import LinearSegmentedColormap
	from matplotlib.ticker import FixedLocator,NullFormatter

	lr,dc = lr_wd[:,0],lr_wd[:,1]
	iou   = vious.mean(axis=1)                               # each draw's mean over the variants
	rank  = lambda v: np.argsort(np.argsort(v))*n_bins//len(v)
	bl,bd = rank(lr),rank(dc)                                 # equal-count bin of each draw
	M = np.full((n_bins,n_bins),np.nan)
	N = np.zeros((n_bins,n_bins),int)
	for i in range(n_bins):          # decay bin = row
		for j in range(n_bins):      # lrate bin = column
			m = (bd == i) & (bl == j)
			N[i,j] = m.sum()
			if N[i,j]:
				M[i,j] = vious[m].mean()                     # all runs of the draws in the cell
	col  = [vious[bl == j].mean() for j in range(n_bins)]
	row  = [vious[bd == i].mean() for i in range(n_bins)]
	span = lambda v,b: [f'{v[b == i].min():.1e}–{v[b == i].max():.1e}'.replace('e-0','e-') for i in range(n_bins)]

	cmap = LinearSegmentedColormap.from_list('blue',BLUE_RAMP)
	vmin,vmax = float(iou.min()),float(iou.max())
	fig,(ax,ax2) = plt.subplots(1,2,figsize=(13,5.6),gridspec_kw={'width_ratios': [1,1.05],'wspace': 0.45})

	ax.imshow(M,cmap=cmap,vmin=vmin,vmax=vmax,origin='lower',aspect='auto')
	from matplotlib.patches import Rectangle
	bi,bj = np.unravel_index(np.nanargmax(M),M.shape)   # highest cell: black frame
	ax.add_patch(Rectangle((bj-.5+.03,bi-.5+.03),.94,.94,fill=False,edgecolor='#1f1f1f',linewidth=2.5,zorder=5))
	for i in range(n_bins):
		for j in range(n_bins):
			if N[i,j]:
				dark = (M[i,j]-vmin)/(vmax-vmin) > 0.6
				ax.text(j,i,f'{M[i,j]:.4f}\n{N[i,j]} draw' + ('s' if N[i,j] > 1 else ''),ha='center',va='center',
					fontsize=9,color='white' if dark else INK)
	for j in range(n_bins):
		ax.text(j,-0.85,f'{col[j]:.4f}',ha='center',va='center',fontsize=9,color=INK,fontweight='bold')
	for i in range(n_bins):
		ax.text(n_bins-.25,i,f'{row[i]:.4f}',ha='left',va='center',fontsize=9,color=INK,fontweight='bold')
	ax.text(n_bins-.25,n_bins-.25,'row mean',ha='left',va='center',fontsize=8,color=INK)
	ax.text(-0.75,-0.85,'col\nmean',ha='center',va='center',fontsize=8,color=INK)
	ax.set_xticks(range(n_bins))
	ax.set_xticklabels(span(lr,bl),fontsize=8)
	ax.set_yticks(range(n_bins))
	ax.set_yticklabels(span(dc,bd),fontsize=8)
	ax.set_xlabel('learning rate (equal-count bins)',fontsize=9,labelpad=22)
	ax.set_ylabel('weight decay (equal-count bins)',fontsize=9)
	ax.set_xticks(np.arange(-.5,n_bins),minor=True)
	ax.set_yticks(np.arange(-.5,n_bins),minor=True)
	ax.grid(which='minor',color='white',linewidth=2)
	ax.tick_params(which='both',length=0)
	for sp in ax.spines.values():
		sp.set_visible(False)
	ax.set_title('mean IoU over all runs in each cell (compare within a column)\nblack frame = highest cell',fontsize=9.5,loc='left',color=INK)

	sc = ax2.scatter(lr,dc,c=iou,cmap=cmap,vmin=vmin,vmax=vmax,s=110,edgecolor=INK,linewidth=0.6)
	k = int(np.argmax(iou))                                # highest draw: black ring and label
	ax2.scatter(lr[k],dc[k],s=330,facecolor='none',edgecolor='#1f1f1f',linewidth=2.0,zorder=5)
	ax2.annotate(f'max {iou[k]:.4f}\nlrate {lr[k]:.2e}\ndecay {dc[k]:.3g}',(lr[k],dc[k]),xytext=(14,-4),
		textcoords='offset points',fontsize=8,color=INK,va='top')
	ax2.set_xscale('log')
	ax2.set_yscale('log')
	for axis,ticks,fmt in ((ax2.xaxis,(5e-5,1e-4,2e-4,3e-4,5e-4,1e-3),lambda t: f'{t:.0e}'.replace('e-0','e-')),
						   (ax2.yaxis,(1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,3e-1),lambda t: f'{t:g}')):
		lo,hi = (lr.min(),lr.max()) if axis is ax2.xaxis else (dc.min(),dc.max())
		t = [v for v in ticks if lo/1.5 <= v <= hi*1.5]
		axis.set_major_locator(FixedLocator(t))
		axis.set_minor_formatter(NullFormatter())
		axis.set_ticklabels([fmt(v) for v in t])
	ax2.set_xlabel('learning rate',fontsize=9)
	ax2.set_ylabel('weight decay',fontsize=9)
	for sp in ('top','right'):
		ax2.spines[sp].set_visible(False)
	ax2.tick_params(labelsize=8,colors=INK)
	corr = np.corrcoef(np.log10(lr),np.log10(dc))[0,1]
	ax2.set_title(f'each draw, colored by its mean over the variants; black ring = highest\n(correlation of log lrate and log decay over '
		f'the draws: {corr:.2f})',fontsize=9.5,loc='left',color=INK)
	cb = fig.colorbar(sc,ax=ax2,fraction=0.05,pad=0.03)
	cb.set_label('validation water IoU',fontsize=9)
	cb.outline.set_visible(False)
	cb.ax.tick_params(labelsize=8)
	fig.suptitle(f'{title}learning rate vs weight decay',fontsize=11,x=0.06,ha='left')
	fig.subplots_adjust(left=0.13,right=0.95,top=0.83,bottom=0.16)
	fig.savefig(out,dpi=200)
	plt.close(fig)
	print(f'Plot written to {out}')


####################################################################################################
# MAIN
####################################################################################################
if __name__ == '__main__':
	parser = argparse.ArgumentParser(description='Summarize per-run epoch logs and plot the learning-rate response.')
	parser.add_argument('--log-dir',required=True,help='directory containing epochs_<id>.tsv files')
	parser.add_argument('--params',help='hparams file (default: ./hparams/<log dir name>.json)')
	parser.add_argument('--plot-dir',help='write <run>_iou_grid.png, <run>_lr_curves.png, <run>_wd_curves.png and <run>_lr_decay.png here (needs matplotlib)')
	args = parser.parse_args()

	log_dir = os.path.expanduser(args.log_dir).rstrip('/')
	assert os.path.isdir(log_dir), f'No log dir at {log_dir}'
	if not any(f.startswith('epochs_') and f.endswith('.tsv') for f in os.listdir(log_dir)):
		subdirs = sorted(d for d in os.listdir(log_dir) if os.path.isdir(f'{log_dir}/{d}')
			and any(f.startswith('epochs_') for f in os.listdir(f'{log_dir}/{d}')))
		hint = f"; did you mean {', '.join(f'{log_dir}/{d}' for d in subdirs)}?" if subdirs else ''
		raise SystemExit(f'No epochs_<id>.tsv files in {log_dir}{hint}')
	run     = os.path.basename(log_dir)
	params  = args.params or f"./hparams/{run.removesuffix('_refined')}.json"
	assert os.path.isfile(params), f'No params file at {params}; pass --params'

	results = load_runs(params,log_dir)

	# SEED RUNS (ONE lrate/decay PAIR FOR EVERY RUN, e.g. experiments_1_seeds) GET THEIR OWN TABLE; THE
	# SWEEP TABLES AND PLOTS NEED THE 40 lrate/decay DRAWS
	# SEN1FLOODS11 SWEEPS (rows with train_set: hand_labeled, weak_labeled, fine_tune; a few lrates per variant)
	# GET summarize_s1f11; NO PLOTS FOR THEM YET
	seed_runs = len({(r['lrate'],r['decay']) for r in results}) == 1
	s1f11     = any(r.get('train_set') for r in results)
	if seed_runs:
		print_sorted(results)
		print_seed_results(results)
	elif s1f11:
		summarize_s1f11(results,sweep=run)
	else:
		summarize(results,sweep=run)

	# PLOTS -- SAVED TO ./figures
	if args.plot_dir and not seed_runs and not s1f11:
		plot_dir = os.path.expanduser(args.plot_dir)
		os.makedirs(plot_dir,exist_ok=True)
		plot_iou_grid(results,f'{plot_dir}/{run}_iou_grid.png',title=f'{run}: ')
		plot_lr_curves(results,f'{plot_dir}/{run}_lr_curves.png',title=f'{run}: ',variants=EXP1_CHOSEN)
		plot_wd_curves(results,f'{plot_dir}/{run}_wd_curves.png',title=f'{run}: ',variants=EXP1_CHOSEN)
		plot_lr_decay(results,f'{plot_dir}/{run}_lr_decay.png',title=f'{run}: ')
