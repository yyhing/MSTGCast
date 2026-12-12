import os, os.path as osp, argparse, logging, sys, math
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import torch.nn.functional as F
import random
from datasets.get_datasets import get_dataset
from model.Rainformer import Net
# === NEW: for loss curve ===
import matplotlib as mpl
mpl.use("Agg")                 # 无显卡/服务器上也能画
import matplotlib.pyplot as plt
import csv

# ========= 随机种子工具（新增） =========
def set_seed(seed: int = 3407, deterministic: bool = True):
    """
    固定 Python / NumPy / PyTorch / CUDA 的随机性。
    deterministic=True 时使用确定性算子（可能略降速）。
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True if deterministic else False
    torch.backends.cudnn.benchmark = False if deterministic else True

    try:
        # 某些环境可能不支持，忽略异常即可
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass

def _seed_worker(worker_id):
    """DataLoader worker 的随机种子（新增）"""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

# ------------------ 常量 ------------------
THR = (16, 74, 133, 160, 181, 219)        # SEVIR 阈值（像素 0..255）
PIX_MAX_U8 = 255.0

# ------------------ 日志配置 ------------------
def setup_logger(save_dir: str, filename: str = "train.log"):
    os.makedirs(save_dir, exist_ok=True)
    log_path = osp.join(save_dir, filename)
    logger = logging.getLogger("MSTGCast")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    sh.setFormatter(fmt)

    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)

    logger.addHandler(sh)
    logger.addHandler(fh)
    logger.propagate = False
    logger.info(f"*************** Logging to {log_path} (append) ***************")
    return logger

# ------------------ 数据包装：把 [T,1,H,W] 切成 Fin/Fout 并把时间当通道 ------------------
class SevirToRainformer(Dataset):
    def __init__(self, base_ds, frames_in: int, frames_out: int):
        self.ds = base_ds
        self.fi = int(frames_in)
        self.fo = int(frames_out)
        assert getattr(self.ds, "seq_len", self.fi + self.fo) >= (self.fi + self.fo)

    def __len__(self): return len(self.ds)

    def __getitem__(self, idx):
        imgs = self.ds[idx]  # numpy [T,1,H,W], 0..1
        import torch as _torch
        x = _torch.from_numpy(imgs[:self.fi]).float().squeeze(1)                 # [Fi,H,W]
        y = _torch.from_numpy(imgs[self.fi:self.fi+self.fo]).float().squeeze(1)  # [Fo,H,W]
        return x, y

# ------------------ 损失：分段加权 MAE（BMAE） ------------------
class BMAEloss(nn.Module):
    """
    分段加权 MAE（BMAE）。输入 pred/y 为 0..1，会放大到 0..255 再计算。

        当前设计（按你的最新口径）：
        - 分段阈值为 [16, 74, 133, 160, 181, 219]
        - m < 16：权重固定为 1
        - 16 <= m < 219：权重按幂函数随 m 单调增大
        - m >= 219：权重固定为 10（即 w(219)=10 且之后不再增大）

        幂函数使用两个锚点求解：w = a * m^b
            (m0, w0) = (16, 1)
            (m1, w1) = (219, 10)
        其中 b = ln(w1/w0) / ln(m1/m0), a = w0 / m0^b。
    """
    def __init__(
        self,
        scale: float = 255.0,
        thr=(16.0, 74.0, 133.0, 160.0, 181.0, 219.0),
        m0: float = 16.0,
        w0: float = 1.0,
        m1: float = 219.0,
        w1: float = 10.0,
    ):
        super().__init__()
        self.scale = float(scale)
        self.thr = tuple(float(t) for t in thr)
        self.m0 = float(m0)
        self.w0 = float(w0)
        self.m1 = float(m1)
        self.w1 = float(w1)

        if len(self.thr) != 6:
            raise ValueError(f"thr must have 6 thresholds (16,74,133,160,181,219), got {self.thr}")
        if not all(self.thr[i] < self.thr[i + 1] for i in range(5)):
            raise ValueError(f"thr must be strictly increasing, got {self.thr}")
        if not (self.m0 > 0 and self.m1 > 0 and self.m0 != self.m1):
            raise ValueError(f"Require m0,m1>0 and m0!=m1, got m0={self.m0}, m1={self.m1}")
        if not (self.w0 > 0 and self.w1 > 0 and self.w0 != self.w1):
            raise ValueError(f"Require w0,w1>0 and w0!=w1, got w0={self.w0}, w1={self.w1}")

        # Solve a,b from anchors: w = a * m^b
        self.b = math.log(self.w1 / self.w0) / math.log(self.m1 / self.m0)
        self.a = self.w0 / (self.m0 ** self.b)
        if not (self.b > 0):
            raise ValueError(f"Power-law must be increasing (b>0). Got b={self.b}")

    def weights(self, y255: torch.Tensor) -> torch.Tensor:
        """按分段阈值输出权重：<16 固定 1；16..219 用幂函数；>=219 固定 10。"""
        t0, _, _, _, _, t5 = self.thr  # 16,74,133,160,181,219
        y = y255.clamp(min=0.0, max=255.0)

        # 连续幂函数（中间段使用）
        # 为避免 m=0 的数值问题：最小 clamp 到 m0（并不影响 16..219）
        w_pow = self.a * torch.pow(y.clamp(min=self.m0), self.b)

        # 按你的口径做“硬钳制”
        w = torch.where(y < t0, torch.full_like(y, self.w0), w_pow)
        w = torch.where(y >= t5, torch.full_like(y, self.w1), w)
        return w

    def forward(self, pred: torch.Tensor, y: torch.Tensor):
        # pred,y ∈ 0..1
        pred255 = pred * self.scale
        y255    = y    * self.scale
        w = self.weights(y255).to(y.device)
        return torch.mean(w * torch.abs(y255 - pred255))

# ------------------ 二分类计数工具 ------------------
def _bin_counts(pb: np.ndarray, gb: np.ndarray):
    TP = int((pb & gb).sum())
    FP = int((pb & (1 - gb)).sum())
    FN = int(((1 - pb) & gb).sum())
    TN = int(((1 - pb) & (1 - gb)).sum())
    return TP, FP, FN, TN

def _acc_counts_per_frame_u8(pred_u8: np.ndarray, gt_u8: np.ndarray, out_len: int, thr=THR):
    """原始分辨率：先阈值（二值），直接统计。"""
    counts = {t: [dict(TP=0,FP=0,FN=0,TN=0) for _ in range(out_len)] for t in thr}
    B, F, H, W = pred_u8.shape
    for b in range(B):
        for f in range(F):
            P = pred_u8[b, f]; G = gt_u8[b, f]
            for t in thr:
                pb = (P >= t).astype(np.uint8)
                gb = (G >= t).astype(np.uint8)
                TP, FP, FN, TN = _bin_counts(pb, gb)
                c = counts[t][f]
                c["TP"] += TP; c["FP"] += FP; c["FN"] += FN; c["TN"] += TN
    return counts

def _acc_counts_pool_binary_standard(pred_u8: np.ndarray, gt_u8: np.ndarray, out_len: int, pool_ks: int, thr=THR):
    """
    ★ 标准化 CSI_POOL ★
    先阈值得到二值(0/1) → MaxPool2d(kernel=pool_ks, stride=pool_ks) 作为 OR 池化 → 统计。
    """
    counts = {t: [dict(TP=0,FP=0,FN=0,TN=0) for _ in range(out_len)] for t in thr}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # (B,Fo,H,W)
    B, Fo, H, W = pred_u8.shape
    assert H % pool_ks == 0 and W % pool_ks == 0, f"H/W 必须能被 pool_ks={pool_ks} 整除，当前({H},{W})"

    P = torch.from_numpy(pred_u8).to(device=device, dtype=torch.uint8)
    G = torch.from_numpy(gt_u8).to(device=device, dtype=torch.uint8)

    for t in thr:
        # 二值化
        pb = (P >= t).to(torch.float32)   # [B,Fo,H,W]
        gb = (G >= t).to(torch.float32)

        # 展平批次与帧 → [B*Fo,1,H,W]；用 reshape 避免非连续张量报错
        pb_nchw = pb.reshape(-1, 1, H, W)
        gb_nchw = gb.reshape(-1, 1, H, W)

        # OR 池化（MaxPool）
        pooled_pb = F.max_pool2d(pb_nchw, kernel_size=pool_ks, stride=pool_ks)
        pooled_gb = F.max_pool2d(gb_nchw, kernel_size=pool_ks, stride=pool_ks)

        # 还原回 [B,Fo,H//ks,W//ks] —— 用 reshape 而不是 view
        Hp, Wp = H // pool_ks, W // pool_ks
        pb2 = pooled_pb.reshape(B, Fo, Hp, Wp)
        gb2 = pooled_gb.reshape(B, Fo, Hp, Wp)

        # 回 numpy uint8
        pb2 = (pb2 > 0).to(torch.uint8).cpu().numpy()
        gb2 = (gb2 > 0).to(torch.uint8).cpu().numpy()

        for b in range(B):
            for f in range(Fo):
                TP, FP, FN, TN = _bin_counts(pb2[b, f], gb2[b, f])
                c = counts[t][f]
                c["TP"] += TP; c["FP"] += FP; c["FN"] += FN; c["TN"] += TN

    return counts


def _counts_to_metrics_seq(counts, thr=THR):
    eps = 1e-9
    CSI = {t: [] for t in thr}
    FAR = {t: [] for t in thr}
    POD = {t: [] for t in thr}
    HSS = {t: [] for t in thr}
    for t in thr:
        for f_stat in counts[t]:
            TP, FP, FN, TN = f_stat["TP"], f_stat["FP"], f_stat["FN"], f_stat["TN"]
            CSI[t].append(TP / (TP + FN + FP + eps))
            FAR[t].append(FP / (TP + FP + eps))
            POD[t].append(TP / (TP + FN + eps))
            a = TP * TN - FN * FP
            b = (TP + FN) * (FN + TN) + (TP + FP) * (FP + TN) + eps
            HSS[t].append(max(0.0, a / b))
    return CSI, FAR, POD, HSS

# ------------------ 全局指标 ------------------
def _psnr_from_mse(mse, max_val=1.0):
    if mse <= 1e-12:
        return 99.0
    return 20.0 * math.log10(max_val) - 10.0 * math.log10(mse)

def _gaussian_window_11(device):
    x = torch.arange(11, dtype=torch.float32, device=device) - 5
    g1d = torch.exp(-(x**2)/(2*1.5**2))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    return g2d.view(1,1,11,11)

@torch.no_grad()
def ssim_torch(pred: torch.Tensor, gt: torch.Tensor):
    device = pred.device
    win = _gaussian_window_11(device)
    C1 = 0.01**2
    C2 = 0.03**2

    def _ssim_single(x, y):
        mu_x = F.conv2d(x, win, padding=5)
        mu_y = F.conv2d(y, win, padding=5)
        sigma_x = F.conv2d(x*x, win, padding=5) - mu_x*mu_x
        sigma_y = F.conv2d(y*y, win, padding=5) - mu_y*mu_y
        sigma_xy= F.conv2d(x*y, win, padding=5) - mu_x*mu_y
        ssim_map = ((2*mu_x*mu_y + C1)*(2*sigma_xy + C2)) / ((mu_x**2 + mu_y**2 + C1)*(sigma_x + sigma_y + C2))
        return ssim_map.mean()

    B, Fo, H, W = pred.shape   # ← 不要用 F
    pred = pred.clamp(0,1); gt = gt.clamp(0,1)
    ssim_sum, n = 0.0, 0
    for b in range(B):
        for f in range(Fo):
            x = pred[b,f].view(1,1,H,W)
            y = gt[b,f].view(1,1,H,W)
            ssim_sum += float(_ssim_single(x, y))
            n += 1
    return ssim_sum / max(n,1)

# ------------------ 验证（官方风格打印 + 全局指标） ------------------
@torch.no_grad()
def validate_official_style(logger, net, loader, device, frames_out:int, criterion=None):
    net.eval()

    # ---- 累计量初始化 ----
    n_pix = 0                       # 用于全局像素级 MSE/MAE 归一化
    mse_sum_01 = 0.0                # 累计 MSE(0..1) * 像素数
    mae_sum_u8 = 0.0                # 累计 MAE(0..255) * 像素数
    ssim_sum   = 0.0                # 累计 SSIM（按 batch 求均值再累加）
    crps_sum   = 0.0                # 这里用 L1(0..1) 近似 CRPS
    n_sample   = 0                  # 用于按“批/序列”做平均（SSIM/CRPS）
    bmae_sum   = 0.0                # 验证 BMAE 累计（按样本数加权）

    total_counts_raw    = None      # 阈值计数：原始分辨率
    total_counts_pool4  = None      # 阈值计数：4x4（二值→MaxPool 标准化）
    total_counts_pool16 = None      # 阈值计数：16x16（二值→MaxPool 标准化）

    for x, y in tqdm(loader, ncols=120, desc="[valid|official]"):
        x = x.to(device); y = y.to(device)                  # x:[B,Fin,H,W], y:[B,Fo,H,W]
        pred = net(x).clamp(0,1)                            # pred:[B,Fo,H,W]

        B, Fo, H, W = pred.shape
        # ------- 全局像素级指标累计 -------
        diff = (pred - y)
        mse_sum_01 += float((diff ** 2).sum().item())
        mae_sum_u8 += float((diff.abs() * PIX_MAX_U8).sum().item())
        n_pix      += B * Fo * H * W

        # SSIM：逐帧求 SSIM 的均值（函数内部已做逐帧平均），再按 batch 累计
        ssim_sum += ssim_torch(pred, y)
        # CRPS ~ L1(0..1) 的 batch 均值
        crps_sum += float(F.l1_loss(pred, y, reduction="mean").item())
        n_sample += 1

        # BMAE（验证损失，用于调度/早停）：按样本加权
        if criterion is not None:
            bmae_sum += float(criterion(pred, y).item()) * B

        # ------- 阈值计数（逐帧 + 标准化池化） -------
        p_u8 = (pred * PIX_MAX_U8).round().byte().cpu().numpy()   # [B,Fo,H,W] uint8
        g_u8 = (y    * PIX_MAX_U8).round().byte().cpu().numpy()

        # 原始分辨率（直接二值统计）
        counts_raw = _acc_counts_per_frame_u8(p_u8, g_u8, frames_out, thr=THR)

        # ★ 标准化 CSI_POOL（先二值，再 MaxPool）
        counts_p4  = _acc_counts_pool_binary_standard(p_u8, g_u8, frames_out, pool_ks=4,  thr=THR)
        counts_p16 = _acc_counts_pool_binary_standard(p_u8, g_u8, frames_out, pool_ks=16, thr=THR)

        # 累加字典
        def _accumulate(dst, src):
            if dst is None:
                return {t: [dict(**d) for d in src[t]] for t in THR}
            for t in THR:
                for f in range(frames_out):
                    for k in ("TP","FP","FN","TN"):
                        dst[t][f][k] += src[t][f][k]
            return dst

        total_counts_raw    = _accumulate(total_counts_raw,    counts_raw)
        total_counts_pool4  = _accumulate(total_counts_pool4,  counts_p4)
        total_counts_pool16 = _accumulate(total_counts_pool16, counts_p16)

    # -------- 逐帧阈值指标 --------
    CSI_raw, FAR_raw, POD_raw, HSS_raw = _counts_to_metrics_seq(total_counts_raw,    thr=THR)
    CSI_p4,  FAR_p4,  POD_p4,  HSS_p4  = _counts_to_metrics_seq(total_counts_pool4,  thr=THR)
    CSI_p16, FAR_p16, POD_p16, HSS_p16 = _counts_to_metrics_seq(total_counts_pool16, thr=THR)

    # -------- 官方风格打印 --------
    logger.info("**************************** < Evaluation Results: > ****************************")
    tot_seq = sum([len(v) for v in total_counts_raw.values()]) // len(THR)
    logger.info(f"Total {tot_seq} samples with {len(total_counts_raw[THR[0]])} seq_len.")
    logger.info(f"[Evaluator] value_scale={PIX_MAX_U8}, thresholds={list(THR)}")
    logger.info("[ Note ] CSI_POOL uses the standard pipeline: threshold -> binary -> MaxPool (OR) -> counts.")
    logger.info("*******************************************************************************")

    def _fmt_avg_and_frames(seq):
        """先输出均值，再输出逐帧值（用全角【】括起来）"""
        avg = float(np.mean(seq))
        frames = " ".join([f"{v:.8f}" for v in seq])
        return f"{avg:.8f} [{frames}]"

    for t in THR:
        logger.info(f"=================Threshold: {t} with method 1=================")
        logger.info(f"<CSI> : {_fmt_avg_and_frames(CSI_raw[t])}")
        logger.info(f"<FAR> : {_fmt_avg_and_frames(FAR_raw[t])}")
        logger.info(f"<POD> : {_fmt_avg_and_frames(POD_raw[t])}")
        logger.info(f"<HSS> : {_fmt_avg_and_frames(HSS_raw[t])}")
        # 池化结果（标准化）
        logger.info(f"< CSI_POOL 4x4 > : {np.mean(CSI_p4[t]):.12f};  CSI_POOL 16x16: {np.mean(CSI_p16[t]):.12f}")
    # -------- 全局（不分阈值） --------
    mse_01  = mse_sum_01 / max(n_pix, 1)               # 0..1 标度 MSE（用于 PSNR）
    mse_u8  = (PIX_MAX_U8 ** 2) * mse_01               # 0..255 标度 MSE
    rmse_u8 = math.sqrt(mse_u8)                        # 0..255 标度 RMSE
    psnr_01 = _psnr_from_mse(mse_01, max_val=1.0)      # PSNR(0..1)
    mae_u8  = mae_sum_u8 / max(n_pix, 1)               # 0..255 标度 MAE
    ssim    = ssim_sum / max(n_sample, 1)              # SSIM(0..1)
    crps    = crps_sum / max(n_sample, 1)              # CRPS(≈L1, 0..1)

    avg_csi = float(np.mean([np.mean(CSI_raw[t]) for t in THR]))
    avg_far = float(np.mean([np.mean(FAR_raw[t]) for t in THR]))
    avg_pod = float(np.mean([np.mean(POD_raw[t]) for t in THR]))
    avg_hss = float(np.mean([np.mean(HSS_raw[t]) for t in THR]))
    avg_csi_pool_4  = float(np.mean([np.mean(CSI_p4[t])  for t in THR]))
    avg_csi_pool_16 = float(np.mean([np.mean(CSI_p16[t]) for t in THR]))

    logger.info("**************** Overall Avg Metrics ****************")
    logger.info(f"[ avg_csi ] : {avg_csi:.12f};  [ avg_far ] : {avg_far:.12f};  [ avg_pod ] : {avg_pod:.12f};  [ avg_hss ] : {avg_hss:.12f}")
    logger.info(f"[ avg_csi_pool 4x4 ] : {avg_csi_pool_4:.12f};  [ avg_csi_pool 16x16 ]: {avg_csi_pool_16:.12f}")
    logger.info("==================== Global losses (mixed scales) ====================")
    logger.info(f"<MSE(0..255)> : {mse_u8:.12f}")
    logger.info(f"<MAE(0..255)> : {mae_u8:.12f}")
    logger.info(f"<RMSE(0..255)>: {rmse_u8:.12f}")
    logger.info(f"<PSNR(0..1)>  : {psnr_01:.12f}")
    logger.info(f"<SSIM(0..1)>  : {ssim:.12f}")
    logger.info(f"<CRPS(0..1)>  : {crps:.12f}")

    # 返回验证 BMAE（用于调度与早停）
    val_bmae = bmae_sum / max(len(loader.dataset), 1) if hasattr(loader, "dataset") else (bmae_sum / max(n_sample, 1))
    return val_bmae

# === NEW: 保存损失 CSV 与曲线 ===
def save_loss_curves(save_dir: str, train_hist, val_hist, title: str = "Train/Valid Loss vs. Epoch"):
    os.makedirs(save_dir, exist_ok=True)
    # CSV
    csv_path = osp.join(save_dir, "loss_history.csv")
    tmp_csv = csv_path + ".tmp"
    with open(tmp_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "val_loss"])
        for i, (tr, va) in enumerate(zip(train_hist, val_hist), start=1):
            w.writerow([i, f"{tr:.8f}", f"{va:.8f}"])
    os.replace(tmp_csv, csv_path)

    # PNG
    png_path = osp.join(save_dir, "loss_curve.png")
    tmp_png = png_path + ".tmp.png"
    plt.figure(figsize=(10, 6))
    ep = range(1, len(train_hist) + 1)
    plt.plot(ep, train_hist, label="Train Loss")
    plt.plot(ep, val_hist,   label="Valid Loss")
    plt.title(title)
    plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(tmp_png, dpi=120); plt.close()
    os.replace(tmp_png, png_path)

# ------------------ CLI ------------------
def build_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="sevir")
    p.add_argument("--img_size", type=int, default=128)
    p.add_argument("--frames_in", type=int, default=13)
    p.add_argument("--frames_out", type=int, default=12)
    p.add_argument("--hidden_dim", type=int, default=96)
    p.add_argument("--layers", type=int, nargs=4, default=[2,2,2,2])
    p.add_argument("--heads",  type=int, nargs=4, default=[3,6,12,24])
    p.add_argument("--head_dim", type=int, default=32)
    p.add_argument("--window_size", type=int, default=4)
    p.add_argument("--rel_pos", action="store_true", default=True)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)          # 初始学习率 1e-3
    p.add_argument("--cuda", type=int, default=0)
    p.add_argument("--save_dir", default="./exp_mstgcast")
    p.add_argument("--early_stop", action="store_true", default=True)
    p.add_argument("--patience", type=int, default=20)        # 早停
    # 新增：随机种子
    p.add_argument("--seed", type=int, default=3407)
    return p.parse_args()

def main():
    args = build_args()
    # 设置随机种子（新增）
    set_seed(args.seed, deterministic=True)

    logger = setup_logger(args.save_dir)
    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")
    logger.info(f"Use device: {device}; seed={args.seed}")

    # 数据：固定长度 T = Fin + Fout = 25
    seq_len = args.frames_in + args.frames_out
    train_raw, val_raw, _, _, _, _ = get_dataset(args.dataset, img_size=args.img_size, seq_len=seq_len)
    train_ds = SevirToRainformer(train_raw, args.frames_in, args.frames_out)
    val_ds   = SevirToRainformer(val_raw,   args.frames_in, args.frames_out)

    # DataLoader：传入 generator 与 worker_init_fn（新增）
    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=8, pin_memory=True,
        worker_init_fn=_seed_worker, generator=g
    )
    val_loader   = DataLoader(
        val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=8, pin_memory=True,
        worker_init_fn=_seed_worker, generator=g
    )

    net = Net(
        input_channel=args.frames_in,
        output_channel=args.frames_out,
        hidden_dim=args.hidden_dim,
        downscaling_factors=(4,2,2,2),
        layers=tuple(args.layers),
        heads=tuple(args.heads),
        head_dim=args.head_dim,
        window_size=args.window_size,
        relative_pos_embedding=args.rel_pos,
    ).to(device)

    # 打印模型参数量
    n_params = sum(p.numel() for p in net.parameters())
    logger.info(f"Main Model Parameters: {n_params/1e6:.2f}M ({n_params} params)")

    # 损失/优化/调度（按 BMAE 进行调度）
    criterion = BMAEloss(scale=255.0).to(device)
    opt = optim.Adam(net.parameters(), lr=args.lr, betas=(0.9, 0.999))
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.1, patience=5, verbose=True)

    os.makedirs(args.save_dir, exist_ok=True)
    best = float("inf")
    ckpt_best = osp.join(args.save_dir, "best.pt")
    ckpt_every10 = osp.join(args.save_dir, "checkpoints.pt")

    logger.info(f"Total {len(train_ds)} train / {len(val_ds)} val samples. seq_len={seq_len}.")
    logger.info(f"Start training for {args.epochs} epochs. EarlyStopping patience={args.patience}")

    no_improve = 0
    train_hist, val_hist = [], []
    for epoch in range(1, args.epochs + 1):
        # ---------- Train ----------
        net.train()
        tr_sum, n = 0.0, 0
        pbar = tqdm(train_loader, ncols=120, desc=f"Epoch {epoch}/{args.epochs} [train]")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            pred = net(x)
            loss = criterion(pred, y)

            opt.zero_grad()
            loss.backward()
            opt.step()  # 无梯度裁剪

            tr_sum += loss.item() * x.size(0); n += x.size(0)
            pbar.set_postfix(loss=f"{loss.item():.5f}", lr=f"{opt.param_groups[0]['lr']:.2e}")
        tr_loss = tr_sum / max(n, 1)

        # ---------- Validation（按 BMAE 调度/早停） ----------
        val_bmae = validate_official_style(logger, net, val_loader, device, frames_out=args.frames_out, criterion=criterion)

        # 调度器按 验证BMAE 调整 LR
        sched.step(val_bmae)

        logger.info(f"Epoch {epoch:03d}/{args.epochs} | TrainLoss(BMAE)={tr_loss:.6f} | ValLoss(BMAE)={val_bmae:.6f} | lr={opt.param_groups[0]['lr']:.4e}")
        # 记录历史 + 保存曲线/CSV
        train_hist.append(tr_loss)
        val_hist.append(val_bmae)
        save_loss_curves(args.save_dir, train_hist, val_hist)

        # 保存最优（以 BMAE 为准）
        if val_bmae < best:
            best = val_bmae
            torch.save(net.state_dict(), ckpt_best)
            logger.info(f"  >>> saved BEST: {ckpt_best}; best_val_bmae={best:.6f}")
            no_improve = 0
        else:
            no_improve += 1

        # 每10轮保存一次
        if epoch % 10 == 0:
            torch.save(net.state_dict(), ckpt_every10)
            logger.info(f"  >>> saved periodic checkpoint (every 10): {ckpt_every10}")

        # 早停
        if args.early_stop and no_improve >= args.patience:
            logger.info(f"Early stopping triggered (no improvement for {args.patience} epochs).")
            break

    logger.info("Training finished.")

if __name__ == "__main__":
    main()
