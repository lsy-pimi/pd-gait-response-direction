import numpy as np, pickle, os
import train_p1 as base

d = np.load(os.path.join(base.PROC, 'PD-GaM.npz'))
subj, sev, walk = d['subject'], d['severity'], d['walk']
print('subj dtype', subj.dtype, 'n_uniq', len(np.unique(subj)), 'n_win', len(subj))
f = pickle.load(open(base.fold_file('PD-GaM', '6fold'), 'rb'))
print('fold keys', list(f.keys())[:8])
s = f[1]
print({k: (type(v).__name__, len(v), list(v[:3])) for k, v in s.items()})
tr = np.isin(subj, np.array(s['train'], dtype=str))
te = np.isin(subj, np.array(s['eval'], dtype=str))
print('win tr/te', tr.sum(), te.sum(), 'overlap', (tr & te).sum())
print('subj overlap', len(set(np.unique(subj[tr])) & set(np.unique(subj[te]))))
print('tr sev', np.bincount(sev[tr], minlength=4), 'te sev', np.bincount(sev[te], minlength=4))
wtr, wte = set(np.unique(walk[tr])), set(np.unique(walk[te]))
print('walk tr/te', len(wtr), len(wte), 'overlap', len(wtr & wte))
for k in range(1, 7):
    s2 = f[k]
    tr2 = np.isin(subj, np.array(s2['train'], dtype=str))
    te2 = np.isin(subj, np.array(s2['eval'], dtype=str))
    print(f'fold{k}: tr {tr2.sum()} te {te2.sum()} sev_te {np.bincount(sev[te2], minlength=4).tolist()} subj_te {len(np.unique(subj[te2]))}')
