"""Train SignNet on PopSign ASL v1.0 landmarks (CC BY 4.0).

Splits are PopSign's own and share no signers: 31 train, 8 val, 8 test.
Epoch and model choice use val only. Test predictions are saved, not printed.

The app sees signs in a row, often with a bit of the previous or next sign attached. So a third
of the training clips get such leftovers, and "no sign" also covers a hand that is only starting
to move. (Clips are also cut to the visible hand, but these landmarks already come cut that way,
so "val_cut" equals "val_whole".)
"""
import glob, json, math, os, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F

SMOKE = os.environ.get('SMOKE') == '1'
EPOCHS, BS, LR = (2, 32, 2e-3) if SMOKE else (60, 512, 2e-3)
RUNS = [(224, .2, 1), (320, .25, 2)]      # width, dropout, seed; build.sh can replace this line
# Width / height of each signer's phone video, read from the raw files. x is stored as a
# fraction of the width, so without this body shapes are stretched by a third between signers.
# Not checked, assumed 3:4 like the rest: val signers 4a.8005, 4a.8018, 4a.8047.
WIDE = dict.fromkeys(['4a.8902', '4a.8031', '4a.8032', '4a.8037', '4a.8038', '4a.8039'], 1080 / 1920)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

lm = glob.glob(os.environ.get('DATA', '/kaggle/input') + '/**/landmarks.npy', recursive=True)[0]
meta = pd.read_csv(os.path.join(os.path.dirname(lm), 'meta.csv'))
A = np.load(lm, mmap_mode='r')
print(A.shape, A.dtype, dev, flush=True)
meta['aspect'] = meta.participant_id.map(WIDE).fillna(1944 / 2592)
names = meta[['label', 'sign']].drop_duplicates().sort_values('label').sign.tolist()
NONE = len(names)
part = {k: set(g.participant_id) for k, g in meta.groupby('split')}
assert not (part['train'] & part['test'] or part['train'] & part['val'] or part['val'] & part['test'])

# Whole dataset as float16 in GPU memory: no loader bottleneck.
t0 = time.time()
X = torch.empty(A.shape[0], 144, 2, dtype=torch.float16, device=dev)
for i in range(0, len(A), 400_000):
    X[i:i + 400_000] = torch.from_numpy(np.array(A[i:i + 400_000, :, :2])).to(dev).half()
print('loaded', round(time.time() - t0), 's', flush=True)
# First and last frame with a visible hand: what the app would cut each clip to.
up = (~torch.isnan(X[:, 95, 0]) | ~torch.isnan(X[:, 116, 0])).cpu().numpy()
ix = np.arange(len(up))
nxt = np.minimum.accumulate(np.where(up, ix, len(up))[::-1])[::-1]
prv = np.maximum.accumulate(np.where(up, ix, -1))
first, last = nxt[meta.offset.values], prv[(meta.offset + meta.length - 1).values]
ok = last - first + 1 >= 4
ok &= (first >= meta.offset.values) & (last < (meta.offset + meta.length).values)
meta['off2'] = np.where(ok, first, meta.offset); meta['len2'] = np.where(ok, last - first + 1, meta.length)
print('visible-hand share of clip, median', float((meta.len2 / meta.length).median()), flush=True)


def split(name, cut=False):
    m = meta[meta.split == name]
    return [torch.tensor(m[c].values, device=dev) for c in (('off2', 'len2') if cut else ('offset', 'length')) + ('label',)] + [torch.tensor(m.aspect.values, device=dev).float()]


def gather(off, ln, asp, pos):
    """pos (B,T) in [0,1] along each clip -> nearest frames (B,T,144,2)."""
    idx = (off[:, None] + (pos * (ln[:, None] - 1)).round().long())
    x = X[idx].float()
    x[..., 0] *= asp[:, None, None]
    return x


def eval_batch(off, ln, asp):
    n = ln.clamp(max=MAX_LEN)
    T = int(n.max())
    i = torch.arange(T, device=dev)[None]
    return gather(off, ln, asp, (i / (n[:, None] - 1).clamp(min=1)).clamp(max=1)), i < n[:, None]


def rnd(*s, lo=0., hi=1.):
    return torch.rand(*s, device=dev) * (hi - lo) + lo


def train_batch(i):
    B = len(i)
    trim = rnd(B) < .5
    off, ln = torch.where(trim, tr_off2[i], tr_off[i]), torch.where(trim, tr_len2[i], tr_len[i])
    y, asp = tr_y[i].clone(), tr_asp[i]
    # Another sign by the same person, used for leftovers and for "no sign".
    s = tr_who[i]
    o = who_order[who_start[s] + (rnd(B) * who_count[s]).long().clamp(max=who_count[s] - 1)]
    # Speed change and lower camera frame rates: 0.4x to 1.4x of the original frame count.
    n = (ln * rnd(B, lo=.4, hi=1.4)).round().long().clamp(5, MAX_LEN)
    T = int(n.max())
    u = (torch.arange(T, device=dev)[None] / (n[:, None] - 1)).clamp(max=1)
    # Loose cuts: more room on whole clips, which carry idle frames at both ends.
    room = torch.where(trim, .06, .12)
    a, b = rnd(B) * room, 1 - rnd(B) * room
    # Leftovers: up to a quarter of the clip is the tail of one sign or the start of another.
    has = rnd(B) < .35
    pre, suf = rnd(B, hi=.25) * has, rnd(B, hi=.2) * has
    v = ((u - pre[:, None]) / (1 - pre - suf)[:, None]).clamp(0, 1)
    pos = a[:, None] + (b - a)[:, None] * v
    head, tail = u < pre[:, None], u > 1 - suf[:, None]
    pos2 = torch.where(head, 1 - (pre[:, None] - u), (u - 1 + suf[:, None])).clamp(0, 1)
    other = (head | tail) & has[:, None]
    # "No sign": two half signs joined, a held pose, or a hand that has only started to move.
    kind = rnd(B)
    j = kind < .05; h = (kind >= .05) & (kind < .07); r = (kind >= .07) & (kind < .11)
    half = u < .5
    pos = torch.where(j[:, None], (.72 + .56 * u).clamp(max=1), pos)
    pos2 = torch.where(j[:, None], ((u - .5) * .56).clamp(min=0), pos2)
    other = torch.where(j[:, None], ~half, other)
    pos = torch.where(h[:, None], rnd(B, 1).expand(-1, T), pos)
    off, ln = torch.where(r, tr_off2[i], off), torch.where(r, tr_len2[i], ln)
    pos = torch.where(r[:, None], u * rnd(B, 1, lo=.06, hi=.22), pos)
    other = other & ~(h | r)[:, None]
    y[j | h | r] = NONE
    x = torch.where(other[..., None, None], gather(tr_off2[o], tr_len2[o], asp, pos2), gather(off, ln, asp, pos))
    i = torch.arange(T, device=dev)[None]
    mask = i < n[:, None]
    # Camera changes: rotation, stretch, shear, shift.
    th = rnd(B, lo=-.26, hi=.26); sx, sy = rnd(B, lo=.85, hi=1.18), rnd(B, lo=.85, hi=1.18); sh = rnd(B, lo=-.12, hi=.12)
    M = torch.stack([torch.stack([sx * th.cos(), -sy * th.sin() + sh], -1), torch.stack([sx * th.sin(), sy * th.cos()], -1)], 1)
    c = torch.tensor([.375, .5], device=dev)
    x = (x - c) @ M.transpose(1, 2)[:, None] + c
    # Hand moved and resized relative to the body; small point noise.
    s = rnd(B, 1, 1, 1, lo=.88, hi=1.14); w = x[:, :, 116:117]
    x[:, :, 116:137] = (x[:, :, 116:137] - w) * s + w + torch.randn(B, 1, 1, 2, device=dev) * .012
    x = x + torch.randn_like(x) * .0015
    # Missed detections.
    nan = float('nan')
    x[:, :, 116:137] = x[:, :, 116:137].masked_fill((rnd(B, T) < rnd(B, 1, hi=.35))[..., None, None], nan)
    x[:, :, :95] = x[:, :, :95].masked_fill((rnd(B) < .12)[:, None, None, None], nan)
    x[:, :, 95:116] = x[:, :, 95:116].masked_fill((rnd(B) < .3)[:, None, None, None], nan)
    return x, mask, y


@torch.no_grad()
def predict(net, name, cut=False):
    off, ln, y, asp = split(name, cut); out = []
    for i in range(0, len(off), 1024):
        with torch.autocast(dev, torch.float16, enabled=dev == 'cuda'):
            out.append(net(*eval_batch(off[i:i + 1024], ln[i:i + 1024], asp[i:i + 1024])).float().softmax(-1))
    return torch.cat(out), y


m = meta[meta.split == 'train']
tr_off, tr_len, tr_y, tr_asp = split('train')
tr_off2, tr_len2, _, _ = split('train', cut=True)
codes = torch.tensor(pd.factorize(m.participant_id)[0], device=dev)
tr_who, who_order, who_count = codes, codes.argsort(), codes.bincount()
who_start = who_count.cumsum(0) - who_count
N = 128 if SMOKE else len(tr_off)
steps = N // BS


def score(p, t):
    """Right sign first, with "no sign" counted as wrong, as in the app."""
    return (p.argmax(1) == t).float().mean().item()


def fit(tag, width, drop, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    net = SignNet(NONE + 1, d=width, drop=drop).to(dev)
    print(tag, 'params', sum(p.numel() for p in net.parameters()), flush=True)
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(.999), use_buffers=True)
    opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * steps, pct_start=.1)
    scaler = torch.amp.GradScaler(dev, enabled=dev == 'cuda')
    best, log = -1, []
    for ep in range(EPOCHS):
        net.train(); t0 = time.time(); tot = 0
        perm = torch.randperm(N, device=dev)
        for s in range(steps):
            xb, mb, yb = train_batch(perm[s * BS:(s + 1) * BS])
            with torch.autocast(dev, torch.float16, enabled=dev == 'cuda'):
                loss = F.cross_entropy(net(xb, mb).float(), yb, label_smoothing=.1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            scaler.step(opt); scaler.update(); sched.step(); ema.update_parameters(net); tot += loss.detach()
        ema.eval()
        whole, cut = score(*predict(ema, 'val')), score(*predict(ema, 'val', cut=True))
        log.append(dict(epoch=ep + 1, loss=float(tot / steps), val_whole=whole, val_cut=cut, sec=round(time.time() - t0, 1)))
        print(tag, log[-1], flush=True)
        if whole + cut > best:
            best = whole + cut; torch.save(ema.module.state_dict(), f'{tag}.pt')
        pd.DataFrame(log).to_csv(f'{tag}_log.csv', index=False)
    ema.module.load_state_dict(torch.load(f'{tag}.pt')); ema.eval()
    for name in ('val', 'test'):
        for cut in (False, True):
            p, t = predict(ema, name, cut)
            np.savez_compressed(f'{tag}_{name}_{"cut" if cut else "whole"}.npz', prob=p.half().cpu().numpy(), label=t.cpu().numpy(),
                                who=meta[meta.split == name].participant_id.values.astype(str))
            if name == 'val':
                hit = pd.Series((p.argmax(1) == t).cpu().numpy())
                print(tag, 'val', 'cut' if cut else 'whole', hit.mean(), hit.groupby(meta[meta.split == name].participant_id.values).mean().round(4).to_dict(), flush=True)
    # Which video shape fits the three validation people whose raw files I could not open?
    for shape in (1944 / 2592, 1080 / 1920):
        keep = meta.aspect.copy()
        meta.loc[meta.participant_id.isin(['4a.8005', '4a.8018', '4a.8047']), 'aspect'] = shape
        p, t = predict(ema, 'val'); meta['aspect'] = keep
        hit = pd.Series((p.argmax(1) == t).cpu().numpy()).groupby(meta[meta.split == 'val'].participant_id.values).mean()
        print(tag, 'shape', round(shape, 3), hit.reindex(['4a.8005', '4a.8018', '4a.8047']).round(4).to_dict(), flush=True)
    cpu = ema.module.cpu().eval()
    xb = torch.randn(1, MAX_LEN, 144, 2); mb = torch.ones(1, MAX_LEN, dtype=torch.bool)
    torch.onnx.export(cpu, (xb, mb), f'{tag}.onnx', input_names=['xy', 'mask'], output_names=['logits'], opset_version=17, dynamo=False)
    print('exported', os.path.getsize(f'{tag}.onnx'), flush=True)


json.dump(names, open('labels.json', 'w'))
# Validation clips for setting the app's splitting rules away from the test people.
v = meta[meta.split == 'val'].groupby('participant_id').sample(1 if SMOKE else 125, random_state=0)
np.savez_compressed('val_clips.npz', pts=np.concatenate([np.array(A[a:a + n, :, :2]) for a, n in zip(v.offset, v.length)]).astype('f4'),
                    length=v.length.values, label=v.label.values, who=v.participant_id.values.astype(str), aspect=v.aspect.values)
for width, drop, seed in RUNS:
    fit(f'w{width}_s{seed}', width, drop, seed)
