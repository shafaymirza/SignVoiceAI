"""Train SignNet on PopSign ASL v1.0 landmarks (CC BY 4.0).

Splits are PopSign's own and share no signers: 31 train, 8 val, 8 test.
Epoch choice uses val only. Test is scored once, at the end.
"""
import glob, json, math, os, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F

SMOKE = os.environ.get('SMOKE') == '1'
EPOCHS, BS, LR = (2, 32, 2e-3) if SMOKE else (90, 512, 2e-3)
# Width / height of each signer's phone video, read from the raw files. x is stored as a
# fraction of the width, so without this body shapes are stretched by a third between signers.
# Not checked, assumed 3:4 like the rest: val signers 4a.8005, 4a.8018, 4a.8047.
WIDE = dict.fromkeys(['4a.8902', '4a.8031', '4a.8032', '4a.8037', '4a.8038', '4a.8039'], 1080 / 1920)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0); np.random.seed(0)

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


def split(name):
    m = meta[meta.split == name]
    return [torch.tensor(m[c].values, device=dev) for c in ('offset', 'length', 'label')] + [torch.tensor(m.aspect.values, device=dev).float()]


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


def train_batch(off, ln, y, asp):
    B = len(off)
    # Speed change and lower camera frame rates: 0.4x to 1.4x of the original frame count.
    n = (ln * rnd(B, lo=.4, hi=1.4)).round().long().clamp(6, MAX_LEN)
    T = int(n.max())
    i = torch.arange(T, device=dev)[None]
    a, b = rnd(B, hi=.12), 1 - rnd(B, hi=.12)                       # loose start / end cuts
    u = i / (n[:, None] - 1)
    pos = (a[:, None] + (b - a)[:, None] * u).clamp(0, 1)
    y = y.clone()
    # "No sign" examples: the end of one sign joined to the start of another, or a held pose.
    k = int(B * .07)
    j = torch.randperm(B, device=dev)[:k]
    half = u[j] < .5
    joined = torch.where(half, .72 + .56 * u[j], (u[j] - .5) * .56).clamp(0, 1)
    held = rnd(k, 1).expand(-1, T)
    pos[j] = torch.where(rnd(k, 1) < .7, joined, held)
    x = gather(off, ln, asp, pos)
    o = torch.randint(B, (k,), device=dev)
    second = gather(off[o], ln[o], asp[j], pos[j])
    x[j] = torch.where(half[..., None, None], x[j], second)
    y[j] = NONE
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
    x[:, :, 116:137] = x[:, :, 116:137].masked_fill((rnd(B, T) < rnd(B, 1, hi=.25))[..., None, None], nan)
    x[:, :, :95] = x[:, :, :95].masked_fill((rnd(B) < .12)[:, None, None, None], nan)
    x[:, :, 95:116] = x[:, :, 95:116].masked_fill((rnd(B) < .3)[:, None, None, None], nan)
    return x, mask, y


@torch.no_grad()
def predict(net, name):
    off, ln, y, asp = split(name); out = []
    for i in range(0, len(off), 1024):
        with torch.autocast(dev, torch.float16, enabled=dev == 'cuda'):
            out.append(net(*eval_batch(off[i:i + 1024], ln[i:i + 1024], asp[i:i + 1024])).float().softmax(-1))
    return torch.cat(out), y


net = SignNet(NONE + 1).to(dev)
print('params', sum(p.numel() for p in net.parameters()), flush=True)
ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(.999), use_buffers=True)
off, ln, y, asp = split('train')
if SMOKE: off, ln, y, asp = off[:128], ln[:128], y[:128], asp[:128]
steps = len(off) // BS
opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=.05)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * steps, pct_start=.1)
scaler = torch.amp.GradScaler(dev, enabled=dev == 'cuda')
best, log = 0, []
for ep in range(EPOCHS):
    net.train(); t0 = time.time(); tot = 0
    perm = torch.randperm(len(off), device=dev)
    for s in range(steps):
        i = perm[s * BS:(s + 1) * BS]
        xb, mb, yb = train_batch(off[i], ln[i], y[i], asp[i])
        with torch.autocast(dev, torch.float16, enabled=dev == 'cuda'):
            loss = F.cross_entropy(net(xb, mb).float(), yb, label_smoothing=.1)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        scaler.step(opt); scaler.update(); sched.step(); ema.update_parameters(net); tot += loss.detach()
    ema.eval()
    p, t = predict(ema, 'val')
    acc = (p[:, :NONE].argmax(1) == t).float().mean().item()
    log.append(dict(epoch=ep + 1, loss=float(tot / steps), val_top1=acc, sec=time.time() - t0))
    print(log[-1], flush=True)
    if acc > best:
        best = acc; torch.save(ema.module.state_dict(), 'signnet.pt')
pd.DataFrame(log).to_csv('train_log.csv', index=False)

ema.module.load_state_dict(torch.load('signnet.pt')); ema.eval()
res = {}
for name in ('val', 'test'):
    p, t = predict(ema, name)
    q = p[:, :NONE]
    top = q.topk(5).indices
    m = meta[meta.split == name]
    hit = (top[:, 0] == t).cpu().numpy()
    res[name] = dict(clips=len(t), top1=float(hit.mean()), top5=float((top == t[:, None]).any(1).float().mean()),
                     macro_top1=float(pd.Series(hit).groupby(t.cpu().numpy()).mean().mean()),
                     called_none=float((p.argmax(1) == NONE).float().mean()),
                     by_signer=pd.Series(hit).groupby(m.participant_id.values).mean().round(4).to_dict())
    np.savez_compressed(f'pred_{name}.npz', prob=p.half().cpu().numpy(), label=t.cpu().numpy())
    print(name, res[name], flush=True)
json.dump(res, open('results.json', 'w'), indent=1)
json.dump(names, open('labels.json', 'w'))

cpu = ema.module.cpu().eval()
xb = torch.randn(1, MAX_LEN, 144, 2); mb = torch.ones(1, MAX_LEN, dtype=torch.bool)
torch.onnx.export(cpu, (xb, mb), 'signnet.onnx', input_names=['xy', 'mask'], output_names=['logits'],
                  opset_version=17, dynamo=False)
print('exported', os.path.getsize('signnet.onnx'))
