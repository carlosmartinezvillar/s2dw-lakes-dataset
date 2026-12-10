'''
Sets experiments.
Each experiment is a row with a dictionary of hyperparameters.
'''
import itertools
import json
import argparse
import os
import numpy as np
import random
import copy
import re

HPARAMS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),'hparams') # models/hparams, ANY CWD
CHECKPOINTS_DIR = os.path.join(HPARAMS_DIR,'checkpoints') # LISTINGS OF /model_pvc/<run> (read_checkpoints)
# (epochs, warmup_epochs) PER TRAINING SET, BATCH 32 AS IN experiments_1
# S2DW: 100, 10 = 45,800 STEPS.
# hand 30 STEPS/EPOCH x 1500 = 45,000,
# weak 517 x 100 = 51,700.
# WARMUP IS 10% OF EPOCHS IN ALL THREE.
S1F11_EPOCHS = {
	'hand': (1500,150),
	'weak': (100,10)}
ARCH_KEYS = ('encoder','decoder','init_chan','cnn_layers','vit_layers') # ONE ARCHITECTURE OF THE SWEEP
SEEDS = list(range(476,476+30))
PRETRAIN_STATS = { # PRETRAINING DATA -> NORMALIZATION ITS CHECKPOINTS WERE TRAINED WITH
	's2dw':    's2dw',  # train.py (experiments_1)
	'refined': 's2dw',  # train.py --labels refined (refined): SAME BANDS, SAME STATS
	'weak':    'weak'}  # train_s1f11.py (weak_labeled)


def sample(spec):
    '''
    ('log',lo,hi)   -> log-uniform in [lo,hi]
    ('choice',[..]) -> uniform over the list
    '''
    if spec[0] == 'log':
        _, lo, hi = spec
        return float(np.exp(np.random.uniform(np.log(lo), np.log(hi))))
    return spec[1][np.random.randint(len(spec[1]))]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def read_hp_file(name,hp_dir=HPARAMS_DIR):
	'''Rows of {hp_dir}/{name} (name with or without .json), checked for unique ids.'''
	name = name if name.endswith('.json') else f"{name}.json"
	with open(os.path.join(hp_dir,name),'r') as fp:
		rows = [json.loads(line) for line in fp if line.strip()]
	assert len({r['id'] for r in rows}) == len(rows), f"duplicate ids in {name}"
	return rows


def set_experiments(n=30,seed=476,path='./models/hparams/experiments_1.json'):

	# SAMPLING SPACE
	space = {
		'lrate': ('log', 5e-5, 5e-4),
		'decay': ('log', 1e-3, 1e-1)
	}


	# FIXED PARAMETERS
	batch      = 32
	epochs     = 100

	# SET GRID
	cnn_layers = [2,3]
	block_chan = [32]
	grid = []
	for encoder_type, decoder_type in itertools.product(['cnn', 'vit'], ['cnn', 'vit']):
		vit_layers = [0] if encoder_type == decoder_type == 'cnn' else [1, 2]

		for n_vit,n_cnn,init_chan in itertools.product(vit_layers,cnn_layers,block_chan):
			grid.append((encoder_type,decoder_type,init_chan,n_cnn,n_vit))

	# SHARED DRAWS -- SAME n (lrate,decay) PAIRS FOR EVERY GRID CONFIG
	draws = []
	for _ in range(n):
		d = {k: sample(v) for k, v in space.items()}
		for k in ('lrate', 'decay'):
			d[k] = float(f"{d[k]:.3g}")
		draws.append(d)

	i=0
	with open(path,'w') as fp:

		for encoder_type,decoder_type,init_chan,n_cnn,n_vit in grid:
			for d in draws:

				exp = dict(d)

				exp['batch'] = batch
				exp['encoder'] = encoder_type
				exp['decoder'] = decoder_type
				exp['init_chan'] = init_chan
				exp['cnn_layers'] = n_cnn
				exp['vit_layers'] = n_vit

				exp.update({'id': i, 'seed': seed, 'epochs': epochs})
				fp.write(json.dumps(exp) + '\n')
				i += 1


def set_seed_experiments(source,best_id,name,seeds=SEEDS,template=False):
	'''
	Retrain row best_id of {source} (the run selected on its own validation set) once per
	seed. New ids 0..len(seeds)-1, everything else copied, plus source/source_id to trace
	the selected run. Runs with the same trainer as the source file:
		experiments_1_seeds  train.py               (k8s/train.sh)
		refined_seeds        train.py --labels refined (k8s/train_refined.sh)
		hand/weak_labeled_seeds  train_s1f11.py     (k8s/train_s1f11.sh)
	'''
	by_id = {r['id']: r for r in read_hp_file(source)}
	assert best_id in by_id, f"best_id {best_id} not in {source}"
	assert len(set(seeds)) == len(seeds), f"repeated seeds {seeds}"
	src  = source if source.endswith('.json') else f"{source}.json"
	rows = [{**by_id[best_id],'id': i,'seed': s,'source': src,'source_id': best_id} for i,s in enumerate(seeds)]
	print(f"[{name}] {src} id {best_id} x seeds {list(seeds)}")
	write_hp_file(name,rows,HPARAMS_DIR,template)
	return rows


def set_chosen_seed_experiments(lrate,decay,n_seeds=30,first_seed=476,name='experiments_1_seeds',
		source='experiments_1.json'):
	'''
	Seed runs of the 4 variants chosen from the sweep (hard-coded below; the same as results.EXP1_CHOSEN),
	all at one common (lrate, decay): n_seeds seeds (first_seed, first_seed+1, ...) per
	variant. Architecture fields, batch and epochs are copied from the variant's rows in {source}. Ids 0..
	4*n_seeds-1, variant by variant (ids 0..n_seeds-1 = the first variant). Runs with train.py
	(k8s/train.sh). The seed-476 runs of {source} are not reused: none of its draws is at this (lrate, decay).
	'''
	# CHOSEN VARIANTS (= results.EXP1_CHOSEN): name -> architecture
	variants = {
		'cnn-cnn cnn2 vit0': {'encoder': 'cnn','decoder': 'cnn','cnn_layers': 2,'vit_layers': 0},
		'cnn-vit cnn2 vit2': {'encoder': 'cnn','decoder': 'vit','cnn_layers': 2,'vit_layers': 2},
		'vit-cnn cnn3 vit1': {'encoder': 'vit','decoder': 'cnn','cnn_layers': 3,'vit_layers': 1},
		'vit-vit cnn3 vit1': {'encoder': 'vit','decoder': 'vit','cnn_layers': 3,'vit_layers': 1}}

	base = read_hp_file(source)
	rows = []
	for v,arch in variants.items():
		src  = [r for r in base if all(r[k] == arch[k] for k in arch)]
		assert src, f"no rows of {v} in {source}"
		for k in ('init_chan','batch','epochs'):
			assert len({r[k] for r in src}) == 1, f"{v}: several values of {k} in {source}"
		for seed in range(first_seed,first_seed + n_seeds):
			rows.append({'lrate': lrate,'decay': decay,'batch': src[0]['batch'],
				**{k: src[0][k] for k in ARCH_KEYS},
				'id': len(rows),'seed': seed,'epochs': src[0]['epochs'],'source': source,'variant': v})
		print(f"[{name}] {v}: ids {len(rows)-n_seeds}-{len(rows)-1}, seeds {first_seed}-{first_seed+n_seeds-1}")
	write_hp_file(name,rows,HPARAMS_DIR)
	return rows


def chosen_variants(source='experiments_1_seeds.json'):
	'''
	{variant: architecture (ARCH_KEYS) and batch} of the variants in {source}, in file order
	(experiments_1_seeds: the 4 chosen from experiments_1, = results.EXP1_CHOSEN).
	'''
	out = {}
	for r in read_hp_file(source):
		arch = {k: r[k] for k in (*ARCH_KEYS,'batch')}
		assert out.setdefault(r['variant'],arch) == arch, f"{r['variant']}: several architectures in {source}"
	return out


def s1f11_row(train_set,arch,lrate,decay,seed,row_id,variant,source):
	'''One from-scratch train_s1f11.py row: epochs/warmup from S1F11_EPOCHS, mean_stdd = train_set.'''
	epochs,warmup = S1F11_EPOCHS[train_set]
	return {'lrate': lrate,'decay': decay,**arch,'id': row_id,'seed': seed,'epochs': epochs,
		'warmup_epochs': warmup,'train_set': train_set,'mean_stdd': train_set,'source': source,'variant': variant}


def set_s1f11_lr_sweep(train_set,name,lrates,decay=0.01,seed=476,source='experiments_1_seeds.json'):
	'''
	Arms B (train_set 'hand') and C ('weak'), from scratch: learning-rate sweep of the variants in {source}
	(the 4 of arm A), one seed, fixed decay (experiments_1: decay doesn't matter). Ids variant by variant,
	len(lrates) per variant (ids 0..len(lrates)-1 = the first variant). Select the lrate on Sen1Floods11
	valid, then write the seed runs with set_s1f11_seed_experiments. Runs with train_s1f11.py.
	'''
	rows = []
	for v,arch in chosen_variants(source).items():
		for lr in lrates:
			rows.append(s1f11_row(train_set,arch,lr,decay,seed,len(rows),v,source))
		print(f"[{name}] {v}: ids {len(rows)-len(lrates)}-{len(rows)-1}, lrates {list(lrates)}")
	write_hp_file(name,rows,HPARAMS_DIR)
	return rows


def set_s1f11_seed_experiments(train_set,name,lrate,decay=0.01,n_seeds=30,first_seed=476,
		source='experiments_1_seeds.json'):
	'''
	Seed runs of arms B / C: the variants in {source} x n_seeds seeds (first_seed, ...), from scratch.
	lrate: the sweep's choice, one value for all variants or {variant: lrate}; None writes a template
	(stand-in 2.5e-4, refused by train_s1f11.py). Ids and seeds as in experiments_1_seeds (ids 0..n_seeds-1 =
	the first variant, seeds 476-505), so run i of B, C and A share variant and seed.
	'''
	template = lrate is None
	variants = chosen_variants(source)
	if isinstance(lrate,dict):
		assert set(lrate) == set(variants), f"lrate keys {sorted(lrate)} != variants {sorted(variants)}"
	rows = []
	for v,arch in variants.items():
		lr = 2.5e-4 if template else lrate[v] if isinstance(lrate,dict) else lrate
		for seed in range(first_seed,first_seed + n_seeds):
			rows.append(s1f11_row(train_set,arch,lr,decay,seed,len(rows),v,source))
		print(f"[{name}] {v}: ids {len(rows)-n_seeds}-{len(rows)-1}, seeds {first_seed}-{first_seed+n_seeds-1}, lrate {lr}")
	write_hp_file(name,rows,HPARAMS_DIR,template)
	return rows


def read_checkpoints(run,pvc='/model_pvc'):
	'''
	{id: checkpoint path as the training pod sees it} for the pretraining run {run}: the highest-epoch
	best_{id:03}_e{epoch}.pth.tar of each id (the selected one: runs from before 2026-12-08 kept their last
	3 improvements; epochs compared as numbers). Reads hparams/checkpoints/{run}.txt, one file name per
	line, the listing of {pvc}/{run}. Write or refresh it with
	  kubectl exec s2dw-pod -- ls /model_pvc/<run> > models/hparams/checkpoints/<run>.txt
	'''
	path = os.path.join(CHECKPOINTS_DIR,f'{run}.txt')
	best,other = {},[]
	with open(path,'r') as fp:
		for name in (line.strip() for line in fp if line.strip()):
			m = re.fullmatch(r'best_(\d{3})_e(\d+)\.pth\.tar',name)
			if m is None:
				other.append(name)
				continue
			i,epoch = int(m[1]),int(m[2])
			if epoch > best.get(i,(-1,''))[0]:
				best[i] = (epoch,name)
	assert best, f"no best_XXX_eE.pth.tar in {path}"
	if other:
		print(f"WARNING: {path}: ignored {len(other)} other names, e.g. {other[:3]}")
	return {i: f'{pvc}/{run}/{name}' for i,(epoch,name) in sorted(best.items())}


def finetune_row(arch,lrate,decay,seed,row_id,variant,source,pretrain,init_checkpoint):
	'''
	One arm-D row for train_s1f11.py: a hand row (s1f11_row: same epochs and warmup as B) that starts
	from init_checkpoint and keeps its pretraining's normalization (PRETRAIN_STATS).
	'''
	row = s1f11_row('hand',arch,lrate,decay,seed,row_id,variant,source)
	return {**row,'mean_stdd': PRETRAIN_STATS[pretrain],'pretrain': pretrain,'init_checkpoint': init_checkpoint}


def set_finetune_lr_sweep(pretrain,name,lrates,decay=0.01,seed=476,source='experiments_1_seeds.json',ext_lrates=()):
	'''
	Arm D (pretrain 's2dw', source experiments_1_seeds.json) or D' ('refined', refined_seeds.json):
	learning-rate sweep of fine-tuning on all hand-labeled train chips. For each variant of {source},
	len(lrates) rows that start from the checkpoint of that variant's seed-{seed} run of {source}
	(read_checkpoints) and train with seed {seed}. Ids variant by variant, as in set_s1f11_lr_sweep.
	Epochs and warmup as B (S1F11_EPOCHS['hand']), so D differs from B only in the initial weights
	(and lrate). Select on Sen1Floods11 valid -> FT_LRATE, then set_finetune_seed_experiments.
	ext_lrates: lrates added after the first launch, appended after all rows of lrates (again variant by
	variant), so the ids of the launched rows don't change.
	'''
	assert pretrain in ('s2dw','refined'), f"pretrain must be 's2dw' or 'refined', got {pretrain}"
	ckpts = read_checkpoints(os.path.splitext(source)[0])
	src   = read_hp_file(source)
	rows  = []
	for lrs in (lrates,ext_lrates):
		for v,arch in chosen_variants(source).items():
			if not lrs:
				break
			match = [r for r in src if r['variant'] == v and r['seed'] == seed]
			assert len(match) == 1, f"{source}: {len(match)} rows of {v} with seed {seed}"
			src_id = match[0]['id']
			assert src_id in ckpts, f"no checkpoint of {source} id {src_id} ({v}, seed {seed})"
			for lr in lrs:
				rows.append(finetune_row(arch,lr,decay,seed,len(rows),v,source,pretrain,ckpts[src_id]))
			print(f"[{name}] {v}: ids {len(rows)-len(lrs)}-{len(rows)-1}, lrates {list(lrs)}, from {ckpts[src_id]}")
	write_hp_file(name,rows,HPARAMS_DIR)
	return rows


def set_finetune_seed_experiments(pretrain,name,lrate,decay=0.01,source='experiments_1_seeds.json'):
	'''
	Arm D / D' seed runs, fine-tuned on all hand-labeled train chips: one row per row of {source}, with
	the same id, variant and seed, starting from that run's own checkpoint (read_checkpoints). So D run i
	starts from A run i (D' from A' run i) and shares variant and seed with run i of B and C.
	lrate: fine_tune's choice, one value for all variants or {variant: lrate}; None writes a template
	(stand-in 1e-4, refused by train_s1f11.py). Subsets of k hand-labeled chips are arm E, not here.
	'''
	assert pretrain in ('s2dw','refined'), f"pretrain must be 's2dw' or 'refined', got {pretrain}"
	template = lrate is None
	ckpts    = read_checkpoints(os.path.splitext(source)[0])
	src      = read_hp_file(source)
	variants = chosen_variants(source)
	assert not any(r.get('template') for r in src), f"{source} is a template"
	missing = [r['id'] for r in src if r['id'] not in ckpts]
	assert not missing, f"no checkpoint for {source} ids {missing}"
	if isinstance(lrate,dict):
		assert set(lrate) == set(variants), f"lrate keys {sorted(lrate)} != variants {sorted(variants)}"
	rows = []
	for r in src:
		v  = r['variant']
		lr = 1e-4 if template else lrate[v] if isinstance(lrate,dict) else lrate
		rows.append(finetune_row(variants[v],lr,decay,r['seed'],r['id'],v,source,pretrain,ckpts[r['id']]))
	for v in variants:
		vr = [r for r in rows if r['variant'] == v]
		print(f"[{name}] {v}: ids {min(r['id'] for r in vr)}-{max(r['id'] for r in vr)}, "
			f"seeds {min(r['seed'] for r in vr)}-{max(r['seed'] for r in vr)}, lrate {vr[0]['lrate']}")
	write_hp_file(name,rows,HPARAMS_DIR,template)
	return rows


def set_refined_experiments(arch_id,name='refined',source='experiments_1_seeds.json',template=False):
	'''
	Arm A': the rows of the S2DW sweep (source) that share the architecture of row arch_id,
	unchanged (same ids, (lrate, decay) draws, batch, seed, epochs), for train.py on the
	refined labels. The labels are not a hyperparameter: launch with k8s/train_refined.sh
	(train.py --labels refined). Pick the best on refined validation.
	'''
	by_id = {r['id']: r for r in read_hp_file(source)}
	assert arch_id in by_id, f"arch_id {arch_id} not in {source}"
	arch = tuple(by_id[arch_id][k] for k in ARCH_KEYS)
	rows = [dict(r) for r in by_id.values() if tuple(r[k] for k in ARCH_KEYS) == arch]
	print(f"[{name}] {dict(zip(ARCH_KEYS,arch))}: {len(rows)} rows")
	write_hp_file(name,rows,HPARAMS_DIR,template)
	return rows


def set_refined_seed_experiments(source='experiments_1_seeds.json',name='refined_seeds'):
	'''
	Arm A': the S2DW seed runs (source) on the refined labels, with no parameter search of their own
	(refined.json is not run). Copies every row of source unchanged (same ids, variants, seeds, lrate,
	decay, batch, epochs), so refined run i pairs with S2DW run i. Launch with k8s/train_refined.sh
	(train.py --labels refined): jobs refined-seeds-XXX, outputs /model_pvc/refined_seeds, /log_pvc/refined_seeds.
	'''
	rows = read_hp_file(source)
	assert not any(r.get('template') for r in rows), f"{source} is a template"
	print(f"[{name}] copy of {source}: {len(rows)} rows")
	write_hp_file(name,rows,HPARAMS_DIR)
	return rows


def set_s1f11_experiments(train_set,name,arch_id,source='experiments_1.json',out_dir=HPARAMS_DIR,
		mean_stdd=None,init_checkpoint=None,template=False):
	'''
	Copies the rows of the S2DW sweep (source, in hparams/) that share the architecture
	(ARCH_KEYS) of row arch_id -- the n (lrate, decay) draws of that architecture, 40 in
	experiments_1 -- to {out_dir}/{name}.json for train_s1f11.py: same id, architecture,
	(lrate, decay) draw, batch and seed, plus train_set and mean_stdd (from scratch, the
	training set's own stats). Each dataset gets the same search (same draws, same budget)
	and picks its own best on its own validation set.
	arch_id: the best experiments_1 id (selected on S2DW validation, like arm A), or a
	list of ids to keep several architectures (e.g. the best of each encoder-decoder family).
	mean_stdd, init_checkpoint: for fine-tuning (set_pretrained_experiments); by default
	the rows train from scratch with mean_stdd = train_set.
	epochs and warmup_epochs come from S1F11_EPOCHS: hand 1500 (150 warmup), weak 100
	(10 warmup), vs S2DW 100 (10).
	No 'k' (train_s1f11.py rejects it) and no init_checkpoint (models train from scratch).
	Ids repeat across files: write each file's checkpoints/logs to their own directory.
	'''
	assert train_set in ('hand','weak'), f"train_set must be 'hand' or 'weak', got {train_set}"
	assert (mean_stdd is None) == (init_checkpoint is None), "mean_stdd and init_checkpoint go together (fine-tuning)"
	mean_stdd = mean_stdd or train_set
	base  = read_hp_file(source)
	by_id = {r['id']: r for r in base}

	# ARCHITECTURES TO KEEP
	arch_ids = [arch_id] if isinstance(arch_id,int) else list(arch_id)
	assert arch_ids, "arch_id is empty"
	for i in arch_ids:
		assert i in by_id, f"arch_id {i} not in {source}"
	archs = {tuple(by_id[i][k] for k in ARCH_KEYS) for i in arch_ids}

	rows = []
	for r in base:
		if tuple(r[k] for k in ARCH_KEYS) not in archs:
			continue
		assert 'train_set' not in r and 'mean_stdd' not in r, f"{source} id {r['id']} is not an S2DW (train.py) row"
		epochs,warmup = S1F11_EPOCHS[train_set]
		row = {**r,'epochs': epochs,'warmup_epochs': warmup,'train_set': train_set,'mean_stdd': mean_stdd}
		if init_checkpoint is not None:
			row['init_checkpoint'] = init_checkpoint
		rows.append(row)

	for a in sorted(archs):
		n = sum(tuple(r[k] for k in ARCH_KEYS) == a for r in rows)
		print(f"[{name}] {dict(zip(ARCH_KEYS,a))}: {n} rows")
	write_hp_file(name,rows,out_dir,template)
	return rows


def set_s2weak_experiments(arch_id,name='weak_labeled',source='experiments_1.json',template=False):
	'''
	Train UNet models on the 'S2 weakly labeled' data of Sen1Floods11 (arm C: S2Weak +
	S2IndexLabelWeak, Bolivia removed), from scratch: the architecture of source row
	arch_id with its (lrate, decay) draws from the S2DW sweep.
	'''
	return set_s1f11_experiments('weak',name,arch_id,source,template=template)


def set_s2hand_experiments(arch_id,name='hand_labeled',source='experiments_1.json',template=False):
	'''
	Train UNet models on the hand-labeled training data of Sen1Floods11 (arm B, all
	252 'train' chips), from scratch: the architecture of source row arch_id with its
	(lrate, decay) draws from the S2DW sweep. k-chip subsets are trained by a separate
	loop in train_s1f11.py.
	'''
	return set_s1f11_experiments('hand',name,arch_id,source,template=template)


def set_pretrained_experiments(arch_id,pretrain,init_checkpoint,finetune='hand',name=None,source='experiments_1.json',template=False):
	'''
	Fine tune on hand-labeled data (or weakly-labeled S2) starting from
	a previously trained S2DW or S2Weak checkpoint.

	Pre    -> Fine-tune    -> Test
	--------------------------------------
	S2DW   -> Hand-labeled -> Hand-labeled   arm D:          pretrain='s2dw', finetune='hand'
	S2DW refined -> Hand   -> Hand-labeled   arm D':         pretrain='refined', finetune='hand'
	S2Weak -> Hand-labeled -> Hand-labeled   C, fine-tuned:  pretrain='weak', finetune='hand'
	S2DW   -> S2Weak       -> Hand-labeled   (optional)      pretrain='s2dw', finetune='weak'

	Same rows as the from-scratch sweep on the fine-tuning data (set_s2hand_experiments /
	set_s2weak_experiments with the same arch_id): same ids, architecture, (lrate, decay)
	draws, epochs, batch and seed, so fine-tuned and from-scratch runs differ only in
	the initial weights. Adds init_checkpoint and mean_stdd = the pretraining's stats
	(train_s1f11.py checks them against the checkpoint).
	arch_id         : the architecture (an experiments_1 id), as in the other sweeps.
	init_checkpoint : the pretrained best_{id:03}_e{epoch:02}.pth.tar as the training pod sees
	                  it (e.g. /model_pvc/experiments_1/best_007_e42.pth.tar). Its id must
	                  have arch_id's architecture.
	                  For 'refined', the checkpoint of a refined.json run (same ids as experiments_1).
	name            : default experiments_{s2dw|refined|s2weak}_{s2hand|s2weak}.
	'''
	assert pretrain in PRETRAIN_STATS, f"pretrain must be one of {list(PRETRAIN_STATS)}, got {pretrain}"
	assert finetune in ('hand','weak'), f"finetune must be 'hand' or 'weak', got {finetune}"
	assert pretrain != finetune, f"pretrain and finetune are both '{pretrain}'"
	assert isinstance(arch_id,int), "one architecture: the pretrained checkpoint has a single one"
	assert init_checkpoint, "init_checkpoint is required"

	# THE CHECKPOINT'S RUN (ID IN ITS NAME, SAME IDS IN ALL SWEEP FILES) MUST HAVE arch_id's ARCHITECTURE
	with open(os.path.join(HPARAMS_DIR,source),'r') as fp:
		by_id = {r['id']: r for r in (json.loads(line) for line in fp if line.strip())}
	assert arch_id in by_id, f"arch_id {arch_id} not in {source}"
	try:
		ckpt_id = int(os.path.basename(init_checkpoint).split('_')[1]) # best_007_e42.pth.tar -> 7
	except (IndexError,ValueError):
		ckpt_id = None
		print(f"WARNING: no run id in {init_checkpoint} (expected best_{{id:03}}_e{{epoch:02}}.pth.tar); architecture not checked")
	if ckpt_id is not None:
		assert ckpt_id in by_id, f"{init_checkpoint}: id {ckpt_id} not in {source}"
		arch = lambda i: {k: by_id[i][k] for k in ARCH_KEYS}
		assert arch(ckpt_id) == arch(arch_id), \
			f"{init_checkpoint} (id {ckpt_id}) is {arch(ckpt_id)}, arch_id {arch_id} is {arch(arch_id)}"

	short = {'s2dw': 's2dw','refined': 'refined','hand': 's2hand','weak': 's2weak'}
	name  = name or f"experiments_{short[pretrain]}_{short[finetune]}"
	return set_s1f11_experiments(finetune,name,arch_id,source,
		mean_stdd=PRETRAIN_STATS[pretrain],init_checkpoint=init_checkpoint,template=template)


def write_hp_file(name,rows,hp_dir=HPARAMS_DIR,template=False):
	'''
	One JSON row per run. template=True marks every row "template": true -- written with
	stand-in ids before the selections exist; train.py and train_s1f11.py refuse such rows.
	'''
	out_file_path = f"{hp_dir}/{name}.json"
	with open(out_file_path,'w') as fp:
		for line in rows:
			json.dump({**line,'template': True} if template else line,fp)
			fp.write('\n')
	print(f"Parameter file written to {out_file_path}" + (" (TEMPLATE)" if template else ""))


if __name__ == '__main__':

	# A.
	# S2DW SWEEP (experiments_1.json). ITS DRAWS ARE NOT SEEDED (set_seed ABOVE IS
	# COMMENTED OUT): RERUNNING IT OVERWRITES THE BASELINE WITH DIFFERENT (lrate, decay)
	# set_experiments(n=40,seed=476)

	# PIPELINE. EACH FILE NEEDS A SELECTION FROM THE STEP BEFORE. A FILE WHOSE SELECTION IS STILL None
	# IS WRITTEN AS A TEMPLATE: STAND-IN ID 0 / CHECKPOINT best_000_e00, EVERY ROW "template": true,
	# WHICH train.py AND train_s1f11.py REFUSE. FILL IN EACH SELECTION AS IT COMES AND RERUN.
	#
	#   1. experiments_1        560 runs, DW masks           -> EXP1_CHOSEN (results.py, S2DW validation)
	#      experiments_1_seeds  EXP1_CHOSEN x 30 seeds, lr 2.5e-4, decay 0.01   train.py   k8s/train.sh
	#   2. refined              NOT RUN: NO PARAMETER SEARCH FOR A'
	#      refined_seeds        COPY OF experiments_1_seeds   train.py --labels refined  k8s/train_refined.sh
	#   3. hand_labeled         4 variants x 5 lrates, seed 476, decay 0.01, S1F11 hand train -> HAND_LRATE (S1F11 valid)
	#      weak_labeled         4 variants x 5 lrates, seed 476, decay 0.01, S1F11 weak       -> WEAK_LRATE (S1F11 valid)
	#      hand/weak_labeled_seeds  4 variants x 30 seeds (476-505), ids as experiments_1_seeds  train_s1f11.py
	#   4. fine_tune            ARM D: 4 variants x FT_LRATES (+ FT_LRATES_EXT, ids 16-23), seed 476, all hand train chips, each variant
	#                           from its seed-476 experiments_1_seeds checkpoint -> FT_LRATE (S1F11 valid)
	#      fine_tune_seeds          D:  4 variants x 30 seeds, run i from experiments_1_seeds run i
	#      fine_tune_refined_seeds  D': 4 variants x 30 seeds, run i from refined_seeds run i; NO SWEEP OF
	#                               ITS OWN (AS A'): USES FT_LRATE, SO D' RUN i DIFFERS FROM D RUN i ONLY IN ITS
	#                               STARTING WEIGHTS. ALL train_s1f11.py, k8s/train_s1f11.sh, EPOCHS AS B.
	#   5. ARM E (k-CHIP SUBSETS OF THE HAND TRAIN SET): NOT WRITTEN, DEPENDS ON D's RESULTS.
	#
	# FINE-TUNING CHECKPOINTS COME FROM THE LISTINGS hparams/checkpoints/<run>.txt (read_checkpoints):
	#   kubectl exec s2dw-pod -- ls /model_pvc/<run> > models/hparams/checkpoints/<run>.txt
	S1F11_LRATES = [5e-5,1e-4,2.5e-4,5e-4,1e-3] # B AND C SWEEP, ~2x STEPS AROUND A's 2.5e-4
	# hand_labeled (2026-12-10): ONE CURVE PER ENCODER TYPE FITS BETTER THAN A SHARED ONE (F 7.5, p 0.008).
	# ViT ENCODERS PEAK AT ~2.9e-4; CNN ENCODERS STILL RISE AT THE SWEEP'S EDGE (1e-3), OPTIMUM MAY BE HIGHER.
	HAND_LRATE   = {'cnn-cnn cnn2 vit0': 1e-3,'cnn-vit cnn2 vit2': 1e-3,
	                'vit-cnn cnn3 vit1': 2.5e-4,'vit-vit cnn3 vit1': 2.5e-4}
	# weak_labeled (2026-12-10): NO ENCODER OR VARIANT DIFFERENCE (p 0.24 / 0.41); COMMON PEAK 1.43e-4.
	WEAK_LRATE   = 1e-4
	FT_LRATES    = [2.5e-5,5e-5,1e-4,2.5e-4] # D SWEEP: ~2x STEPS UP TO A's 2.5e-4 (ids 0-15)
	# fine_tune (2026-12-10): EVERY VARIANT BEST AT 2.5e-4, STILL RISING -> EXTEND UP TO B's TOP (ids 16-23)
	FT_LRATES_EXT = [5e-4,1e-3]
	FT_LRATE     = None # fine_tune's choice: one lrate, or {variant: lrate}

	# B. SEED RUNS OF THE 4 VARIANTS CHOSEN FROM experiments_1 (results.EXP1_CHOSEN), COMMON lrate/decay
	set_chosen_seed_experiments(lrate=2.5e-4,decay=0.01,n_seeds=30)

	# STEP 2-4 SWEEPS
	# set_refined_experiments(<experiments_1 id>) # NOT RUN: NO PARAMETER SEARCH FOR A'
	set_s1f11_lr_sweep('hand','hand_labeled',S1F11_LRATES) # B
	set_s1f11_lr_sweep('weak','weak_labeled',S1F11_LRATES) # C
	set_finetune_lr_sweep('s2dw','fine_tune',FT_LRATES,ext_lrates=FT_LRATES_EXT) # D

	# SEEDS OF EACH SWEEP: NEED ITS OWN CHOICE
	set_refined_seed_experiments() # A': experiments_1_seeds ON THE REFINED LABELS
	set_s1f11_seed_experiments('hand','hand_labeled_seeds',HAND_LRATE) # B
	set_s1f11_seed_experiments('weak','weak_labeled_seeds',WEAK_LRATE) # C
	set_finetune_seed_experiments('s2dw','fine_tune_seeds',FT_LRATE)   # D, TEMPLATE UNTIL FT_LRATE IS SET
	set_finetune_seed_experiments('refined','fine_tune_refined_seeds',FT_LRATE,source='refined_seeds.json') # D'
