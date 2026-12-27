"""Photo-real room (3D Gaussian splats) from tracked frames. Every 8th frame is held out."""

import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from gsplat import MCMCStrategy, rasterization
from PIL import Image

STEPS, CAP = int(sys.argv[1]), int(sys.argv[2])
D = "cuda"
torch.manual_seed(0)
T = time.time()
z = np.load("scene.npz")
names = list(z["names"])
w2c = z["w2c"].astype(np.float64)
xyz = z["xyz"].astype(np.float64)
c2w = np.linalg.inv(w2c)
mid = c2w[:, :3, 3].mean(0)
s = 1 / np.linalg.norm(c2w[:, :3, 3] - mid, axis=1).max()
c2w[:, :3, 3] = (c2w[:, :3, 3] - mid) * s
w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=D)
xyz = (xyz - mid) * s
ok = np.linalg.norm(xyz, axis=1) < 12
xyz = torch.tensor(xyz[ok], dtype=torch.float32, device=D)
rgb = torch.tensor(z["rgb"][ok] / 255, dtype=torch.float32, device=D)
K = torch.tensor(z["K"], dtype=torch.float32, device=D)
I = torch.stack(  # noqa: E741
    [torch.from_numpy(np.array(Image.open(f"images/{n}").convert("RGB"))) for n in names]
)
H, W = I.shape[1:3]
test = list(range(4, len(names), 8))
train = [i for i in range(len(names)) if i not in test]
print(len(train), "train", len(test), "held out", W, H, len(xyz), "points", flush=True)
extra = 100_000
lo, hi = xyz.quantile(0.02, 0), xyz.quantile(0.98, 0)
xyz = torch.cat([xyz, lo + torch.rand(extra, 3, device=D) * (hi - lo)])
rgb = torch.cat([rgb, torch.full((extra, 3), 0.5, device=D)])
d = torch.cat(
    [torch.cdist(c, xyz).topk(4, largest=False).values[:, 1:].mean(1) for c in xyz.split(2000)]
).clamp(1e-4)
sh = torch.zeros(len(xyz), 16, 3, device=D)
sh[:, 0] = (rgb - 0.5) / 0.28209479
P = torch.nn.ParameterDict(
    {
        k: torch.nn.Parameter(v)
        for k, v in dict(
            means=xyz,
            scales=torch.log(d * 0.3)[:, None].repeat(1, 3),
            quats=F.normalize(torch.randn(len(xyz), 4, device=D)),
            opacities=torch.logit(torch.full((len(xyz),), 0.4, device=D)),
            sh0=sh[:, :1],
            shN=sh[:, 1:],
        ).items()
    }
)
lr = dict(means=1.6e-4, scales=5e-3, quats=1e-3, opacities=5e-2, sh0=2.5e-3, shN=1.25e-4)
opt = {k: torch.optim.Adam([{"params": P[k], "lr": lr[k], "name": k}], eps=1e-15) for k in P}
sched = torch.optim.lr_scheduler.ExponentialLR(opt["means"], 0.01 ** (1 / STEPS))
expo = torch.nn.Parameter(torch.eye(3, 4, device=D).repeat(len(names), 1, 1))
pose = torch.nn.Parameter(torch.zeros(len(names), 6, device=D))
oe = torch.optim.Adam([expo], 1e-3)
op = torch.optim.Adam([pose], float(os.environ.get("POSE_LR", 5e-5)))
st = MCMCStrategy(cap_max=CAP, refine_stop_iter=int(STEPS * 0.83), verbose=False)
st.check_sanity(P, opt)
state = st.initialize_state()


def cam(i):
    a = pose[i]
    O = torch.zeros((), device=D)  # noqa: E741
    g = torch.stack(
        [
            torch.stack([O, -a[2], a[1], a[3]]),
            torch.stack([a[2], O, -a[0], a[4]]),
            torch.stack([-a[1], a[0], O, a[5]]),
            torch.zeros(4, device=D),
        ]
    )
    return torch.matrix_exp(g) @ w2c[i]


def render(V, k, deg=3, w=W, h=H):
    return rasterization(
        P["means"],
        P["quats"],
        torch.exp(P["scales"]),
        torch.sigmoid(P["opacities"]),
        torch.cat([P["sh0"], P["shN"]], 1),
        V[None],
        k[None],
        w,
        h,
        sh_degree=deg,
        packed=False,
        rasterize_mode="antialiased",
    )


g = torch.exp(-((torch.arange(11, device=D) - 5.0) ** 2) / 4.5)
g = g / g.sum()
win = (g[:, None] * g[None]).expand(3, 1, 11, 11)


def ssim(a, b):
    a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    f = lambda x: F.conv2d(x, win, groups=3)  # noqa: E731
    ma, mb = f(a), f(b)
    va, vb, c = f(a * a) - ma**2, f(b * b) - mb**2, f(a * b) - ma * mb
    return (
        ((2 * ma * mb + 1e-4) * (2 * c + 9e-4)) / ((ma**2 + mb**2 + 1e-4) * (va + vb + 9e-4))
    ).mean()


def evaluate(save=False):
    r = []
    with torch.no_grad():
        for n, i in enumerate(test):
            a = render(w2c[i], K[i])[0][0].clamp(0, 1)
            b = I[i].to(D).float() / 255
            X = torch.cat([a.reshape(-1, 3), torch.ones(H * W, 1, device=D)], 1)
            cc = (
                (X @ torch.linalg.lstsq(X, b.reshape(-1, 3)).solution).reshape(H, W, 3).clamp(0, 1)
            )  # phones change brightness per shot
            r.append((-10 * math.log10(F.mse_loss(cc, b).item()), ssim(cc, b).item()))
            if save:
                Image.fromarray((torch.cat([b, cc], 1) * 255).byte().cpu().numpy()).save(
                    f"out/test_{n:02d}.jpg", quality=90
                )
    return np.array(r)


def save():
    np.savez_compressed(
        "out/splats.npz",
        **{
            k: v.detach().half().cpu().numpy() if k not in ("means",) else v.detach().cpu().numpy()
            for k, v in P.items()
        },
        mid=mid,
        s=s,
        w2c=w2c.cpu().numpy(),
        K=K.cpu().numpy(),
        names=names,
        wh=[W, H],
    )


import os  # noqa: E402

os.makedirs("out", exist_ok=True)
order = []
for step in range(STEPS):
    if not order:
        order = [train[j] for j in torch.randperm(len(train))]
    i = order.pop()
    im, _, info = render(cam(i), K[i], min(step // 1000, 3))
    st.step_pre_backward(P, opt, state, step, info)
    im = im[0] @ expo[i, :, :3].T + expo[i, :, 3]
    gt = I[i].to(D).float() / 255
    loss = (
        0.8 * (im - gt).abs().mean()
        + 0.2 * (1 - ssim(im, gt))
        + 0.01 * torch.sigmoid(P["opacities"]).mean()
        + 0.01 * torch.exp(P["scales"]).mean()
    )
    loss.backward()
    for o in [*opt.values(), oe, op]:
        o.step()
        o.zero_grad(set_to_none=True)
    sched.step()
    st.step_post_backward(P, opt, state, step, info, lr=sched.get_last_lr()[0])
    if step % 4000 == 3999:
        save()
        evaluate(True)
        open("out/ready", "w").close()
    if step % 1000 == 999:
        r = evaluate() if step % 3000 == 2999 else None
        print(
            step + 1,
            "loss",
            round(loss.item(), 4),
            "splats",
            len(P["means"]),
            "" if r is None else f"held-out PSNR {r[:, 0].mean():.2f} SSIM {r[:, 1].mean():.3f}",
            round(time.time() - T),
            "s",
            flush=True,
        )


def align():
    for i in test:
        q = torch.nn.Parameter(torch.zeros(6, device=D))
        a = torch.optim.Adam([q], 1e-3)
        base = w2c[i].clone()
        b = I[i].to(D).float() / 255
        for _ in range(80):
            pose.data[i] = 0
            O = torch.zeros((), device=D)  # noqa: E741
            G = torch.stack(
                [
                    torch.stack([O, -q[2], q[1], q[3]]),
                    torch.stack([q[2], O, -q[0], q[4]]),
                    torch.stack([-q[1], q[0], O, q[5]]),
                    torch.zeros(4, device=D),
                ]
            )
            im = render(torch.matrix_exp(G) @ base, K[i])[0][0]
            m = b.mean((0, 1)) / im.detach().mean((0, 1))
            (im * m - b).abs().mean().backward()
            a.step()
            a.zero_grad()
            for x in opt.values():
                x.zero_grad(set_to_none=True)
        with torch.no_grad():
            w2c[i] = torch.matrix_exp(G.detach()) @ base


r = evaluate()
print(
    "plain PSNR",
    r[:, 0].mean().round(2),
    "SSIM",
    r[:, 1].mean().round(3),
    "largest pose nudge",
    pose.abs().max(0).values.detach().cpu().numpy().round(4).tolist(),
    flush=True,
)
align()
r = evaluate(True)
print(
    "FINAL aligned held-out PSNR",
    np.round(r[:, 0], 1).tolist(),
    "mean",
    r[:, 0].mean().round(2),
    "SSIM",
    r[:, 1].mean().round(3),
    round(time.time() - T),
    "s",
    flush=True,
)
save()
json.dump(
    dict(
        psnr=float(r[:, 0].mean()),
        ssim=float(r[:, 1].mean()),
        test=[names[i] for i in test],
        seconds=time.time() - T,
    ),
    open("out/score.json", "w"),
)
