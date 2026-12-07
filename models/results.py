'''
Gather per-run epoch logs (epochs_<id>.tsv, written by train.py / train_s1f11.py) into one ranked CSV, summarize
them, and (for a crossed sweep such as experiments_1: every variant x the same lrate/decay draws) test and plot
the learning-rate response.

	../.venv/bin/python results.py --log-dir ~/Desktop/s2dw-logs/experiments_1 [--params hparams/experiments_1.json]
		[--out <csv>] [--lr-candidates 2.4e-4 3.5e-4 4e-4] [--plot-dir ../figures] [--common-lr 3.5e-4]

--params defaults to ./hparams/<log dir name>.json, with a trailing "_refined" dropped (k8s/train_refined.sh
logs to <run>_refined). Writes <log dir>/results.csv by default. --plot-dir (matplotlib, imported on use)
writes <run>_iou_grid.png, <run>_lr_curves.png and <run>_lr_decay.png. Parameter counts in the layer table need torch (.venv).

A run's score is what train.py selects its checkpoint by: the best validation water IoU (viou1) from epoch 10 on.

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

import numpy as np
from scipy import stats

MIN_EPOCH = 10   # train.py saves best_* checkpoints only from this epoch on (end of LR warmup)
EMA_ALPHA = 0.3  # smoothed IoU, to spot runs whose best epoch is a lucky spike
HP_KEYS   = ('id','encoder','decoder','cnn_layers','vit_layers','init_chan','batch','lrate','decay','seed',
	'train_set','mean_stdd','init_checkpoint')
LR_CANDIDATES = (2.4e-4,2.8e-4,3.5e-4,4.0e-4)  # common learning rates scored by print_lr_curves (plus the range top)
CURVE_POINTS  = 300                          # grid on which a fitted curve's peak is searched


####################################################################################################
# LOGS -> ONE ROW PER RUN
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
def paired_t(a,b):
	'''
	Paired t-test (scipy.stats.ttest_rel) of two {key: value} dicts over their shared keys: diff = mean(a - b), its
	standard error, t, two-sided p (df = n - 1), wins = keys where a > b, n = shared keys. NaNs if n < 3.
	'''
	keys = [k for k in a if k in b]
	n    = len(keys)
	if n < 3:
		return {'diff': math.nan,'se': math.nan,'t': math.nan,'p': math.nan,'wins': 0,'n': n}
	x,y  = np.array([a[k] for k in keys]),np.array([b[k] for k in keys])
	test = stats.ttest_rel(x,y)
	d    = x - y
	return {'diff': float(d.mean()),'se': float(stats.sem(d)),'t': float(test.statistic),'p': float(test.pvalue),
		'wins': int((d > 0).sum()),'n': n}


def additive_fit(table):
	'''
	Additive model IoU ~ overall mean + variant effect + pair effect on a crossed {variant: {pair: viou1}} table.
	Returns (overall mean, {variant: mean}, {pair: mean}, noise sd per run = residual sd).
	'''
	vals    = [v for row in table.values() for v in row.values()]
	mu      = statistics.mean(vals)
	var_mu  = {a: statistics.mean(row.values()) for a,row in table.items()}
	by_pair = {}
	for row in table.values():
		for p,v in row.items():
			by_pair.setdefault(p,[]).append(v)
	pair_mu = {p: statistics.mean(v) for p,v in by_pair.items()}
	resid   = [v - (var_mu[a] + pair_mu[p] - mu) for a,row in table.items() for p,v in row.items()]
	dof     = len(vals) - len(var_mu) - len(pair_mu) + 1
	noise   = math.sqrt(sum(e*e for e in resid) / dof) if dof > 0 else math.nan
	return mu,var_mu,pair_mu,noise


####################################################################################################
# LEARNING-RATE CURVES (quadratic in log10 lrate)
####################################################################################################
def fit_lr_curve(lrates,ious,degree=2):
	'''
	Least-squares polynomial (default quadratic) of IoU in x = log10(lrate).
	Returns numpy polyfit coefficients (highest power first). Decay is ignored.
	'''
	return np.polyfit(np.log10(np.asarray(lrates,dtype=float)),np.asarray(ious,dtype=float),degree)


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


def lr_curves(results,degree=2):
	'''
	Per variant: {'label', 'lrates', 'ious', 'coef', 'peak', 'peak_iou', 'edge'} plus searched range
	'''
	
	vious,lr_wd,names, = variants_to_ndarray(group_by_variant(results))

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
def summarize(results,lr_candidates=LR_CANDIDATES):
	print_sorted(results)
	print_averages(results)
	print_layer_comparison(results)
	print_lr_curves(results,lr_candidates)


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


def print_averages(results,n_pairs=10,alpha=0.05):
	'''
	For a crossed sweep: each architecture's mean over its lrate/decay pairs and each pair's mean over the
	architectures, each with a paired t-test against the best one: architectures paired over the pairs both ran,
	pairs paired over the architectures that ran both (diff = best - this, t, two-sided p, wins of the best).
	Single runs carry noise as large as these effects, so the best single run is mostly the luckiest one.
	noise sd is what the additive model (overall + architecture + pair) leaves unexplained per run.
	'''

	vious,lr_wd,names, = variants_to_ndarray(group_by_variant(results))

	# mu,arch_mu,pair_mu,noise = additive_fit(table)
	# by_pair = {}
	# for a,row in table.items():
		# for p,v in row.items():
			# by_pair.setdefault(p,{})[a] = v
	# print(f'\nAVERAGES (noise sd per run {noise:.5f}; standard error of a mean of n runs = noise sd / sqrt(n); '
		  # f'diff/t/p = best minus this, paired):')

	n         = vious.shape[0]
	mean_arch = vious.mean(axis=0)
	stdd_arch = vious.std(axis=0,ddof=1)
	best_arch = vious.max(axis=0)
	min_arch  = vious.min(axis=0)

	t_crit = stats.t.isf(alpha/n,n-2)

	# t of best run against the other n-1 (leave-one-out), df n-2
	i_best = vious.argmax(axis=0)
	others = np.array([np.delete(vious[:,j],i_best[j]) for j in range(vious.shape[1])]).T
	t_best = (best_arch - others.mean(axis=0)) / (others.std(axis=0,ddof=1) * math.sqrt(1 + 1/(n-1)))
	
	print(f'ARCHITECTURE, mean over lrate/decay pairs')
	print('\tt of best run vs the other {n-1}; significant if '
		  f't > {t_crit:.2f} (alpha {alpha}), Bonferroni over {n}, one-sided')

	for i in range(vious.shape[1]):
		print(f"    {names[i]:<22} | min {min_arch[i]:.4f} | max {best_arch[i]:.4f}"
			  f" | mean {mean_arch[i]:.4f} | sd {stdd_arch[i]:.4f} | t {t_best[i]:.2f}")


def print_layer_comparison(results,alpha=0.05):
	'''
	Per encoder-decoder pairing: each layer variant (shown as layers per side) against the pairing's best variant
	(highest mean), paired t-test over the n lrate/decay draws (the rows of vious, the same draw in every column),
	so the learning-rate effect cancels. diff = best - variant, t and two-sided p from scipy.stats.ttest_rel,
	wins = draws where the best is higher. '*' marks the pick: the smallest variant (parameters, else layer count)
	not significantly worse than the best (t below the two-sided critical t at alpha, df n - 1).
	'''
	vious,lr_wd,names, = variants_to_ndarray(group_by_variant(results))
	n     = vious.shape[0]
	means = vious.mean(axis=0)
	arch  = [parse_arch_name(a) for a in names]
	chan  = results[0]['init_chan']  #one width per sweep (32 in experiments_1)

	t_critical = stats.t.isf(alpha/2,n-1)

	# HEADER
	print(f'\nLAYER VARIANTS PER ENCODER-DECODER PAIRING, mean over lrate/decay pairs')
	print(f'diff = best - variant, paired t-test over the {n} draws (two-sided p), wins = draws where the best is higher;'
		  f' * = smallest variant with t < {t_critical:.2f} (alpha {alpha})')
	print(f"  {'enc-dec':<14} | {'enc conv':>8} | {'enc vit':>7} | {'dec vit':>7} | {'dec conv':>8} "
		  f"| {'params':>6} | {'n':>3} | {'mean':>6} | {'diff':>7} {'t':>5} {'p':>5} {'wins':>6}")

	for enc,dec in sorted({(a['encoder'],a['decoder']) for a in arch}):

		# COLUMNS OF 40x14 ARRAY WITH SAME ENCODER-DECODER COMBINATION, SORTED
		cols = sorted([j for j,a in enumerate(arch) if (a['encoder'],a['decoder']) == (enc,dec)],key=lambda j: -means[j])
		best = cols[0]

		# STRINGS
		layers    = {j: layer_split(enc,dec,arch[j]['cnn_layers'],arch[j]['vit_layers']) for j in cols}
		nn_params = {j: count_parameters(enc,dec,arch[j]['cnn_layers'],arch[j]['vit_layers'],chan) for j in cols}

		# T-TEST
		test   = {j: stats.ttest_rel(vious[:,best],vious[:,j]) for j in cols if j != best}

		size   = lambda j: nn_params[j] if nn_params[j] is not None else sum(layers[j])
		ok     = [j for j in cols if j == best or test[j].statistic < t_critical]
		pick   = min(ok,key=lambda j: (size(j),-means[j]))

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

			# significant				
			mark = '*' if j == pick else ' '

			# Print row
			print(f"{mark} {name:<14} | {ec:>8} | {ev or '-':>7} | {dv or '-':>7} | {dc or '-':>8} "
				  f"| {p_str:>6} | {n:>3} | {means[j]:.4f} | {cmp}")


def print_lr_curves(results,lr_candidates=LR_CANDIDATES):
	'''
	Per variant: the quadratic fit's peak within the searched range ('edge' = still rising at a range end) and the
	expected loss (loss_at_lr) at each candidate common lrate and at the top of the range; then the worst-case and
	mean loss per candidate, and the F-test of whether the curve differs by variant. The losses depend on the
	quadratic shape; at 'edge' variants the true optimum lies outside the range, so their losses are lower bounds.
	'''
	curves,rng = lr_curves(results)
	if curves is None:
		return
	lo,hi = rng
	cands = sorted(set(list(lr_candidates) + [hi]))
	F,d1,d2,p,shared_peak = lr_interaction_test(curves)
	print(f'\nLEARNING-RATE CURVES (quadratic in log10 lrate per variant, searched range {lo:.2e}-{hi:.2e}):')
	print(f'  curve differs by variant? F {F:.2f} df ({d1},{d2}) p {p:.4f} | shared-shape peak {shared_peak:.2e}')
	print(f"  {'variant':<32} | {'peak':>17} | loss at: " + ' '.join(f'{c:>8.2e}' for c in cands))
	losses = {c: [] for c in cands}
	for a in sorted(curves,key=lambda a: curves[a]['label']):
		c = curves[a]
		pk = f"{c['peak']:.2e}" + (' (edge)' if c['edge'] else '')
		row = []
		for cand in cands:
			l = max(0.0,loss_at_lr(c['coef'],cand,lo,hi))
			losses[cand].append(l)
			row.append(f'{l:>8.4f}')
		print(f"  {c['label']:<32} | {pk:>17} |          " + ' '.join(row))
	print(f"  {'worst case':<32} | {'':>17} |          " + ' '.join(f'{max(losses[c]):>8.4f}' for c in cands))
	print(f"  {'mean':<32} | {'':>17} |          " + ' '.join(f'{statistics.mean(losses[c]):>8.4f}' for c in cands))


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
	best run per variant; strip below = each draw's mean over the variants that ran it, black frame = the draw
	with the highest such mean; right = each variant's mean and best; x = missing run.
	'''
	table,rep = crossed_table(results)
	if table is None:
		print('plot_iou_grid: not a crossed sweep, skipped')
		return
	plt = _pyplot()
	from matplotlib.colors import LinearSegmentedColormap
	from matplotlib.patches import Rectangle

	variants = _variant_order(rep)
	k        = {'lrate': 0,'decay': 1}[sort_by]
	name     = {'lrate': 'learning rate','decay': 'weight decay'}[sort_by]
	other    = {'lrate': 'decay','decay': 'learning rate'}[sort_by]
	pairs    = sorted({p for row in table.values() for p in row},key=lambda p: (float(p[k]),float(p[1-k])))
	M = np.full((len(variants),len(pairs)),np.nan)
	for i,a in enumerate(variants):
		for j,p in enumerate(pairs):
			M[i,j] = table[a].get(p,np.nan)
	means,bests = np.nanmean(M,axis=1),np.nanmax(M,axis=1)
	col_means   = np.nanmean(M,axis=0)
	best_col    = int(np.nanargmax(col_means))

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
	ax.add_patch(Rectangle((best_col-.5,-.5),1,len(variants),fill=False,edgecolor='#1f1f1f',linewidth=2.0,zorder=5,clip_on=False))
	axc.add_patch(Rectangle((best_col-.5,-.5),1,1,fill=False,edgecolor='#1f1f1f',linewidth=2.0,zorder=5,clip_on=False))
	for i in range(1,len(variants)):
		if (rep[variants[i]]['encoder'],rep[variants[i]]['decoder']) != (rep[variants[i-1]]['encoder'],rep[variants[i-1]]['decoder']):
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
	axc.text(x0,0,f'{col_means[best_col]:.4f}',va='center',fontsize=8,color=INK)

	cb = fig.colorbar(im,cax=cax)
	cb.set_label('validation water IoU (selected epoch)',fontsize=9)
	cb.outline.set_visible(False)
	cb.ax.tick_params(labelsize=8)
	lr,dc = pairs[best_col]
	ax.set_title(f'{title}validation water IoU by variant and {name}\n'
		'c = conv layers, v = ViT layers; orange outline = best run per variant;\n'
		f'black frame = draw with the highest mean over variants (lrate {float(lr):.2e}, decay {dc})' + ('; × = run missing' if np.isnan(M).any() else ''),
		fontsize=9.5,loc='left',pad=16)
	fig.subplots_adjust(left=0.2,right=0.93,top=0.86,bottom=0.15)
	fig.savefig(out,dpi=200)
	plt.close(fig)
	print(f'Plot written to {out}')


def plot_lr_curves(results,out,common_lr=None,title=''):
	'''
	Small multiples, one panel per variant (rows = encoder-decoder pairings): runs as dots, the variant's own
	quadratic (blue), the shared shape at the variant's level (dashed gray), the own peak within the range
	(orange; open = at the range edge), and optionally a common lrate (gray line) with the variant's loss there.
	'''
	curves,rng = lr_curves(results)
	if curves is None:
		print('plot_lr_curves: not a crossed sweep, skipped')
		return
	plt = _pyplot()
	lo,hi = rng
	offsets,(c1,c2),_,_ = shared_shape_fit(curves)
	grid = np.linspace(math.log10(lo),math.log10(hi),CURVE_POINTS)

	pairing  = {a: (parse_arch_name(a)['encoder'],parse_arch_name(a)['decoder']) for a in curves}
	pairings = sorted(set(pairing.values()))
	ncols    = max(list(pairing.values()).count(p) for p in pairings)
	fig,axes = plt.subplots(len(pairings),ncols,figsize=(3.75*ncols,2.9*len(pairings)),sharex=True,sharey=True,squeeze=False)
	ticks = [t for t in (5e-5,1e-4,2e-4,3e-4,5e-4,1e-3) if lo/1.2 <= t <= hi*1.2]

	for r_,pair in enumerate(pairings):
		variants = [a for a in _variant_order(curves) if pairing[a] == pair]
		for c_ in range(ncols):
			ax = axes[r_,c_]
			if c_ >= len(variants):
				ax.axis('off')
				continue
			c = curves[variants[c_]]
			own    = np.polyval(c['coef'],grid)
			shared = offsets[variants[c_]] + c1*grid + c2*grid**2
			if common_lr is not None:
				ax.axvline(math.log10(common_lr),color='#c8c8c8',linewidth=1.0,zorder=0)
			ax.scatter(np.log10(c['lrates']),c['ious'],s=14,color='#84b9f3',edgecolor='white',linewidth=0.5,zorder=2)
			ax.plot(grid,shared,color=GRAY,linewidth=1.3,linestyle='--',zorder=3)
			ax.plot(grid,own,color='#2370cd',linewidth=2.0,zorder=4)
			ax.plot(math.log10(c['peak']),c['peak_iou'],'o',ms=8,mfc='white' if c['edge'] else ORANGE,mec=ORANGE,mew=2,zorder=5)
			txt = f"peak ≥ {c['peak']:.1e} (edge)" if c['edge'] else f"peak {c['peak']:.1e}"
			if common_lr is not None:
				txt += f"\nloss at {common_lr:.1e}: {max(0.0,loss_at_lr(c['coef'],common_lr,lo,hi)):.4f}"
			ax.text(0.03,0.04,txt,transform=ax.transAxes,fontsize=8,color=INK,va='bottom')
			ax.set_title(c['label'],fontsize=9,loc='left',color=INK)
			ax.grid(axis='y',color='#ececec',linewidth=0.8)
			for s in ('top','right'):
				ax.spines[s].set_visible(False)
			ax.tick_params(labelsize=8,colors=INK,labelbottom=True)
			ax.set_xticks([math.log10(t) for t in ticks])
			ax.set_xticklabels([f'{t:.0e}'.replace('e-0','e-') for t in ticks])
			if c_ == 0:
				ax.set_ylabel('validation water IoU',fontsize=9)
			ax.set_xlabel('learning rate (log scale)',fontsize=8)

	common = f'; gray line = common lrate {common_lr:.1e}' if common_lr is not None else ''
	fig.suptitle(f'{title}IoU vs learning rate per variant, quadratic fit in log(lrate)\n'
		"dots = runs (decay varies); blue = variant's own fit; dashed gray = shared shape at the variant's level; "
		f'orange = own peak (open = at the edge of the searched range){common}',fontsize=10,x=0.01,ha='left')
	fig.tight_layout(rect=(0,0,1,0.95))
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
	runs = {}
	for r in scored(results):
		runs.setdefault((float(r['lrate']),float(r['decay'])),[]).append(r['best_viou1'])
	if len(runs) < n_bins:
		print('plot_lr_decay: too few lrate/decay draws, skipped')
		return
	plt = _pyplot()
	from matplotlib.colors import LinearSegmentedColormap
	from matplotlib.ticker import FixedLocator,NullFormatter

	draws = sorted(runs)
	lr,dc = np.array([d[0] for d in draws]),np.array([d[1] for d in draws])
	iou   = np.array([np.mean(runs[d]) for d in draws])
	rank  = lambda v: np.argsort(np.argsort(v))*n_bins//len(v)
	bl,bd = rank(lr),rank(dc)
	pool  = lambda m: [x for k in np.flatnonzero(m) for x in runs[draws[k]]]
	M = np.full((n_bins,n_bins),np.nan)
	N = np.zeros((n_bins,n_bins),int)
	for i in range(n_bins):          # decay bin = row
		for j in range(n_bins):      # lrate bin = column
			m = (bd == i) & (bl == j)
			N[i,j] = m.sum()
			if N[i,j]:
				M[i,j] = np.mean(pool(m))
	col  = [np.mean(pool(bl == j)) for j in range(n_bins)]
	row  = [np.mean(pool(bd == i)) for i in range(n_bins)]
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
	parser = argparse.ArgumentParser(description='Gather per-run epoch logs into a ranked CSV.')
	parser.add_argument('--log-dir',required=True,help='directory containing epochs_<id>.tsv files')
	parser.add_argument('--params',help='hparams file (default: ./hparams/<log dir name>.json)')
	parser.add_argument('--out',help='output CSV (default: <log dir>/results.csv)')
	parser.add_argument('--lr-candidates',type=float,nargs='+',default=list(LR_CANDIDATES),
		help='common learning rates scored in the LEARNING-RATE CURVES table (the range top is always added)')
	parser.add_argument('--plot-dir',help='write <run>_iou_grid.png, <run>_lr_curves.png and <run>_lr_decay.png here (needs matplotlib)')
	parser.add_argument('--common-lr',type=float,help='common lrate marked in the lr-curve plot')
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

	# SAVE TO CSV
	out     = args.out or f'{log_dir}/results.csv'
	write_csv(results,out)
	summarize(results,args.lr_candidates)
	print(f'\nWrote {len(results)} rows to {out}')

	# PLOTS -- SAVED TO ./figures
	if args.plot_dir:
		plot_dir = os.path.expanduser(args.plot_dir)
		os.makedirs(plot_dir,exist_ok=True)
		plot_iou_grid(results,f'{plot_dir}/{run}_iou_grid.png',title=f'{run}: ')
		plot_lr_curves(results,f'{plot_dir}/{run}_lr_curves.png',common_lr=args.common_lr,title=f'{run}: ')
		plot_lr_decay(results,f'{plot_dir}/{run}_lr_decay.png',title=f'{run}: ')
