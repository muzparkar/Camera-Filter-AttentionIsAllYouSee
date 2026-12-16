import os, numpy as np, torch, torch.nn as nn, time
HERE = os.path.dirname(os.path.abspath(__file__))
torch.manual_seed(0); torch.set_num_threads(8)
tr = np.load(os.path.join(HERE, "train.npz")); va = np.load(os.path.join(HERE, "val.npz"))
def T(X): return torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255
Xt, yt = T(tr["X"]), torch.from_numpy(tr["y"]).float()
Xv, yv = T(va["X"]), torch.from_numpy(va["y"]).float()
class Net(nn.Module):
    def __init__(s):
        super().__init__()
        c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        s.f = nn.Sequential(c(3, 24), c(24, 24), nn.MaxPool2d(2), c(24, 48), c(48, 48), nn.MaxPool2d(2), c(48, 64), nn.MaxPool2d(2), c(64, 96), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(96, 1))
    def forward(s, x): return s.f(x).squeeze(1)
net = Net(); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
E = 8; sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=E * (len(Xt) // 256 + 1))
lossf = nn.BCEWithLogitsLoss()
for ep in range(E):
    net.train(); perm = torch.randperm(len(Xt)); t = time.time()
    for i in range(0, len(Xt), 256):
        b = perm[i:i + 256]; x = Xt[b]
        if True:  # augment: flips/rot90 and brightness
            if np.random.rand() < .5: x = x.flip(3)
            if np.random.rand() < .5: x = x.flip(2)
            x = (x * (0.9 + 0.2 * torch.rand(len(x), 3, 1, 1))).clamp(0, 1)
        loss = lossf(net(x), yt[b]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    with torch.no_grad(): pv = torch.cat([torch.sigmoid(net(Xv[i:i + 2048])) for i in range(0, len(Xv), 2048)])
    best = max((2 * ((pv > th) & (yv > 0)).sum().item() / ((pv > th).sum().item() + yv.sum().item()), th) for th in np.arange(0.1, 0.95, 0.05))
    print(ep, round(loss.item(), 4), "val F1 %.4f @ %.2f" % best, "%.0fs" % (time.time() - t), flush=True)
torch.save(net.state_dict(), os.path.join(HERE, "anomaly.pt"))
net.eval()
torch.onnx.export(net, torch.zeros(24, 3, 40, 40), os.path.join(HERE, "anomaly.onnx"), input_names=["x"], output_names=["logit"], dynamic_axes={"x": {0: "n"}, "logit": {0: "n"}}, dynamo=False)
print("exported")
