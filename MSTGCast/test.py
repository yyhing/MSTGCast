# test.py —— 测试入口：官方风格验证打印（逐帧 + 标准化 4x4/16x16 池化）+ 全局指标（追加日志）
import os, os.path as osp, argparse, logging, sys, math
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import scipy.ndimage

from datasets.get_datasets import get_dataset
from model.Rainformer import Net

# 可视化依赖（与其它 test_*.py 保持一致的离屏绘图配置）
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

# ------------------ 常量 ------------------
THR = (16, 74, 133, 160, 181, 219)        # SEVIR 阈值（像素 0..255）
PIX_MAX_U8 = 255.0

# ------------------ 新增指标：FSS & ETS ------------------
def compute_fss(pred, gt, thr=THR, window=8):
    """Fraction Skill Score（与 test_dsse_gru_smtssb_must1.py 保持一致）。"""
    B, Fo, H, W = pred.shape
    kernel = np.ones((window, window), dtype=np.float32) / (window * window)
    fss_scores = {t: [] for t in thr}
    for t in thr:
        pred_bin = (pred >= t).astype(np.float32)
        gt_bin = (gt >= t).astype(np.float32)
        for b in range(B):
            for f in range(Fo):
                p = pred_bin[b, f]
                g = gt_bin[b, f]
                p_smooth = scipy.ndimage.convolve(p, kernel, mode="constant", cval=0.0)
                g_smooth = scipy.ndimage.convolve(g, kernel, mode="constant", cval=0.0)
                mse = np.mean((p_smooth - g_smooth) ** 2)
                ref = np.mean(p_smooth ** 2 + g_smooth ** 2)
                fss = 1.0 - mse / (ref + 1e-9)
                fss_scores[t].append(fss)
    return {t: float(np.mean(fss_scores[t])) for t in thr}


def compute_ets(tp, fp, fn, tn):
    total = tp + fp + fn + tn
    hits_random = ((tp + fp) * (tp + fn)) / (total + 1e-9)
    denom = tp + fp + fn - hits_random
    if denom <= 0:
        return 0.0
    return (tp - hits_random) / denom

# ------------------ 日志配置 ------------------
def setup_logger(save_dir: str, filename: str = "test.log"):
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

# ------------------ 随机种子（与 train.py 一致） ------------------
def set_seed(seed: int = 3407, deterministic: bool = True):
    import random, os
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True if deterministic else False
    torch.backends.cudnn.benchmark = False if deterministic else True
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass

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

# ------------------ 计算二分类计数（逐帧 / 可池化） ------------------
def _bin_counts(pb: np.ndarray, gb: np.ndarray):
    TP = int((pb & gb).sum())
    FP = int((pb & (1 - gb)).sum())
    FN = int(((1 - pb) & gb).sum())
    TN = int(((1 - pb) & (1 - gb)).sum())
    return TP, FP, FN, TN

def _acc_counts_per_frame_u8(pred_u8: np.ndarray, gt_u8: np.ndarray, out_len: int, thr=THR):
    """原始分辨率：先阈值（二值），直接统计。"""
    counts = {t: [dict(TP=0,FP=0,FN=0,TN=0) for _ in range(out_len)] for t in thr}
    B, F_, H, W = pred_u8.shape
    for b in range(B):
        for f in range(F_):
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
    流程：先在原始分辨率做阈值→二值化（0/1），再用 MaxPool2d(kernel=stride=pool_ks) 做 OR 池化，最后统计。
    避免“先平均再阈值”在高阈值下被抹平的问题，能更好容忍小位移误差。
    """
    counts = {t: [dict(TP=0,FP=0,FN=0,TN=0) for _ in range(out_len)] for t in thr}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    B, F_, H, W = pred_u8.shape
    P = torch.from_numpy(pred_u8).to(device=device, dtype=torch.uint8)
    G = torch.from_numpy(gt_u8).to(device=device, dtype=torch.uint8)

    for t in thr:
        pb = (P >= t).to(torch.float32)   # [B,F,H,W] 0/1
        gb = (G >= t).to(torch.float32)

        # ---- 关键修改：view -> reshape，避免非连续张量报错 ----
        pb2 = F.max_pool2d(
            pb.reshape(-1, 1, H, W), kernel_size=pool_ks, stride=pool_ks
        ).reshape(B, F_, H // pool_ks, W // pool_ks)

        gb2 = F.max_pool2d(
            gb.reshape(-1, 1, H, W), kernel_size=pool_ks, stride=pool_ks
        ).reshape(B, F_, H // pool_ks, W // pool_ks)

        pb2 = (pb2 > 0).to(torch.uint8).cpu().numpy()
        gb2 = (gb2 > 0).to(torch.uint8).cpu().numpy()

        for b in range(B):
            for f in range(F_):
                TP, FP, FN, TN = _bin_counts(pb2[b,f], gb2[b,f])
                c = counts[t][f]
                c["TP"] += TP; c["FP"] += FP; c["FN"] += FN; c["TN"] += TN
    return counts

def _counts_to_metrics_seq(counts, thr=THR):
    eps = 1e-9
    CSI = {t: [] for t in thr}
    FAR = {t: [] for t in thr}
    POD = {t: [] for t in thr}
    HSS = {t: [] for t in thr}
    BIAS = {t: [] for t in thr}
    for t in thr:
        for f_stat in counts[t]:
            TP, FP, FN, TN = f_stat["TP"], f_stat["FP"], f_stat["FN"], f_stat["TN"]
            CSI[t].append(TP / (TP + FN + FP + eps))
            FAR[t].append(FP / (TP + FP + eps))
            POD[t].append(TP / (TP + FN + eps))
            # Bias = (TP + FP) / (TP + FN)
            BIAS[t].append((TP + FP) / (TP + FN + eps))
            # --- Heidke Skill Score (标准公式，可为负) ---
            num = 2.0 * (TP * TN - FP * FN)
            den = (TP + FN) * (FN + TN) + (TP + FP) * (FP + TN) + eps
            HSS[t].append(num / den)   # 若想非负展示可加 max(0, ·)
    return CSI, FAR, POD, HSS, BIAS


def _sum_counts(counts, thr=THR):
    total = {t: dict(TP=0, FP=0, FN=0, TN=0) for t in thr}
    for t in thr:
        for f_stat in counts[t]:
            for k in ("TP", "FP", "FN", "TN"):
                total[t][k] += f_stat[k]
    return total


def _metrics_from_totals(total_counts, thr=THR):
    eps = 1e-9
    metrics = {t: {} for t in thr}
    for t in thr:
        TP = total_counts[t]["TP"]
        FP = total_counts[t]["FP"]
        FN = total_counts[t]["FN"]
        TN = total_counts[t]["TN"]
        denom_csi = TP + FN + FP + eps
        denom_pod = TP + FN + eps
        denom_far = TP + FP + eps
        denom_bias = TP + FN + eps
        denom_hss = (TP + FN) * (FN + TN) + (TP + FP) * (FP + TN) + eps
        metrics[t] = dict(
            CSI=TP / denom_csi,
            POD=TP / denom_pod,
            FAR=FP / denom_far,
            Bias=(TP + FP) / denom_bias,
            HSS=(2.0 * (TP * TN - FP * FN)) / denom_hss,
            TP=TP,
            FP=FP,
            FN=FN,
            TN=TN,
        )
    return metrics

# ------------------ 全局指标 ------------------
def _psnr_from_mse(mse, max_val=1.0):
    if mse <= 1e-12:
        return 99.0
    return 20.0 * math.log10(max_val) - 10.0 * math.log10(mse)

def _gaussian_window_11(device):
    x = torch.arange(11, dtype=torch.float32, device=device) - 5
    g1d = torch.exp(-(x**2)/(2*1.5**2)); g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    return g2d.reshape(1,1,11,11)  # 稳妥：reshape

@torch.no_grad()
def ssim_torch(pred: torch.Tensor, gt: torch.Tensor):
    device = pred.device
    win = _gaussian_window_11(device)
    C1 = 0.01**2; C2 = 0.03**2

    def _ssim_single(x, y):
        mu_x = F.conv2d(x, win, padding=5)
        mu_y = F.conv2d(y, win, padding=5)
        sigma_x = F.conv2d(x*x, win, padding=5) - mu_x*mu_x
        sigma_y = F.conv2d(y*y, win, padding=5) - mu_y*mu_y
        sigma_xy= F.conv2d(x*y, win, padding=5) - mu_x*mu_y
        ssim_map = ((2*mu_x*mu_y + C1)*(2*sigma_xy + C2)) / ((mu_x**2 + mu_y**2 + C1)*(sigma_x + sigma_y + C2))
        return ssim_map.mean()

    B, Fo, H, W = pred.shape
    pred = pred.clamp(0,1); gt = gt.clamp(0,1)
    ssim_sum, n = 0.0, 0
    for b in range(B):
        for f in range(Fo):
            # ---- 关键修改：view -> unsqueeze(保持稳健) ----
            x = pred[b, f].unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
            y = gt[b, f].unsqueeze(0).unsqueeze(0)
            ssim_sum += float(_ssim_single(x, y))
            n += 1
    return ssim_sum / max(n,1)

# ------------------ 评估（与 train.py 的 validate_official_style 对齐） ------------------
@torch.no_grad()
def evaluate_like_train(logger, net, loader, device, frames_out:int):
    net.eval()

    # ---- 累计量初始化 ----
    n_pix = 0
    mse_sum_01 = 0.0
    mae_sum_u8 = 0.0
    ssim_sum   = 0.0
    crps_sum   = 0.0
    n_sample   = 0

    total_counts_raw    = None
    total_counts_pool4  = None
    total_counts_pool16 = None
    fss_sum   = {t: 0.0 for t in THR}
    fss_count = {t: 0 for t in THR}

    for x, y in tqdm(loader, ncols=120, desc="[test|official]"):
        x = x.to(device); y = y.to(device)          # x:[B,Fin,H,W], y:[B,Fo,H,W]
        pred = net(x).clamp(0,1)                    # [B,Fo,H,W]

        B, Fo, H, W = pred.shape
        # ------- 全局像素级指标累计 -------
        diff = (pred - y)
        mse_sum_01 += float((diff ** 2).sum().item())
        mae_sum_u8 += float((diff.abs() * PIX_MAX_U8).sum().item())
        n_pix      += B * Fo * H * W

        ssim_sum += ssim_torch(pred, y)
        crps_sum += float(F.l1_loss(pred, y, reduction="mean").item())
        n_sample += 1

        # ------- 阈值计数（逐帧 + 标准化池化） -------
        p_u8 = (pred * PIX_MAX_U8).round().byte().cpu().numpy()
        g_u8 = (y    * PIX_MAX_U8).round().byte().cpu().numpy()

        # FSS（滑窗 8x8）
        fss_batch = compute_fss(p_u8, g_u8, thr=THR, window=8)
        for t in THR:
            fss_sum[t] += fss_batch[t]
            fss_count[t] += 1

        # 原始分辨率（直接二值统计）
        counts_raw = _acc_counts_per_frame_u8(p_u8, g_u8, frames_out, thr=THR)

        # ★ 标准化 CSI_POOL（先二值，再 MaxPool）
        counts_p4  = _acc_counts_pool_binary_standard(p_u8, g_u8, frames_out, pool_ks=4,  thr=THR)
        counts_p16 = _acc_counts_pool_binary_standard(p_u8, g_u8, frames_out, pool_ks=16, thr=THR)

        # 累加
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
    CSI_raw, FAR_raw, POD_raw, HSS_raw, BIAS_raw = _counts_to_metrics_seq(total_counts_raw,    thr=THR)
    CSI_p4,  FAR_p4,  POD_p4,  HSS_p4,  _        = _counts_to_metrics_seq(total_counts_pool4,  thr=THR)
    CSI_p16, FAR_p16, POD_p16, HSS_p16, _        = _counts_to_metrics_seq(total_counts_pool16, thr=THR)

    totals_raw = _sum_counts(total_counts_raw, thr=THR)
    global_metrics_raw = _metrics_from_totals(totals_raw, thr=THR)
    fss_avg_per_thr = {t: fss_sum[t] / max(fss_count[t], 1) for t in THR}
    ets_per_thr = {
        t: compute_ets(global_metrics_raw[t]["TP"], global_metrics_raw[t]["FP"], global_metrics_raw[t]["FN"], global_metrics_raw[t]["TN"])
        for t in THR
    }

    # -------- 官方风格打印 --------
    logger.info("**************************** < Evaluation Results: > ****************************")
    tot_seq = sum([len(v) for v in total_counts_raw.values()]) // len(THR)
    logger.info(f"Total {tot_seq} samples with {len(total_counts_raw[THR[0]])} seq_len.")
    logger.info(f"[Evaluator] value_scale={PIX_MAX_U8}, thresholds={list(THR)}")
    logger.info("[ Note ] CSI_POOL uses the standard pipeline: threshold -> binary -> MaxPool (OR) -> counts.")
    logger.info("*******************************************************************************")

    def _fmt_avg_and_frames(seq):
        avg = float(np.mean(seq))
        frames = " ".join([f"{v:.8f}" for v in seq])
        return f"{avg:.8f} [{frames}]"

    for t in THR:
        logger.info(f"=================Threshold: {t} with method 1=================")
        logger.info(f"<CSI> : {_fmt_avg_and_frames(CSI_raw[t])}")
        logger.info(f"<FAR> : {_fmt_avg_and_frames(FAR_raw[t])}")
        logger.info(f"<POD> : {_fmt_avg_and_frames(POD_raw[t])}")
        logger.info(f"<HSS> : {_fmt_avg_and_frames(HSS_raw[t])}")
        logger.info(f"<Bias> : {_fmt_avg_and_frames(BIAS_raw[t])}")
        logger.info(f"<FSS (8x8)> : {fss_avg_per_thr[t]:.12f}")
        logger.info(f"<ETS> : {ets_per_thr[t]:.12f}")
        logger.info(f"< CSI_POOL 4x4 > : {np.mean(CSI_p4[t]):.12f};  CSI_POOL 16x16: {np.mean(CSI_p16[t]):.12f}")

    logger.info("******** Frame-aggregated (mutually derivable) metrics ********")
    for t in THR:
        gm = global_metrics_raw[t]
        logger.info(
            f"Threshold {t}: CSI={gm['CSI']:.8f}, POD={gm['POD']:.8f}, FAR={gm['FAR']:.8f}, "
            f"HSS={gm['HSS']:.8f}, Bias={gm['Bias']:.8f} | TP={gm['TP']}, FP={gm['FP']}, FN={gm['FN']}, TN={gm['TN']}"
        )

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
    avg_bias= float(np.mean([np.mean(BIAS_raw[t]) for t in THR]))
    avg_csi_pool_4  = float(np.mean([np.mean(CSI_p4[t])  for t in THR]))
    avg_csi_pool_16 = float(np.mean([np.mean(CSI_p16[t]) for t in THR]))

    logger.info("**************** Overall Avg Metrics ****************")
    logger.info(f"[ avg_csi ] : {avg_csi:.12f};  [ avg_far ] : {avg_far:.12f};  [ avg_pod ] : {avg_pod:.12f};  [ avg_hss ] : {avg_hss:.12f};  [ avg_bias ] : {avg_bias:.12f}")
    logger.info(f"[ avg_csi_pool 4x4 ] : {avg_csi_pool_4:.12f};  [ avg_csi_pool 16x16 ]: {avg_csi_pool_16:.12f}")
    logger.info("==================== Global losses (mixed scales) ====================")
    logger.info(f"<MSE(0..255)> : {mse_u8:.12f}")
    logger.info(f"<MAE(0..255)> : {mae_u8:.12f}")
    logger.info(f"<RMSE(0..255)>: {rmse_u8:.12f}")
    logger.info(f"<PSNR(0..1)>  : {psnr_01:.12f}")
    logger.info(f"<SSIM(0..1)>  : {ssim:.12f}")
    logger.info(f"<CRPS(0..1)>  : {crps:.12f}")

    # avg_fss = float(np.mean([fss_avg_per_thr[t] for t in THR]))
    # avg_ets = float(np.mean([ets_per_thr[t] for t in THR]))
    # logger.info(f"<FSS(8x8,avg)> : {avg_fss:.12f}")
    # logger.info(f"<ETS(avg)>     : {avg_ets:.12f}")
    # -------- FSS 和 ETS 全局平均值只用指定阈值 133,160,181,219 --------
    FSS_ET_THRESH = [133, 160, 181, 219]
    avg_fss = float(np.mean([fss_avg_per_thr[t] for t in FSS_ET_THRESH]))
    avg_ets = float(np.mean([ets_per_thr[t] for t in FSS_ET_THRESH]))

    logger.info(f"<FSS(8x8,avg,selected)> : {avg_fss:.12f}")
    logger.info(f"<ETS(avg,selected)>     : {avg_ets:.12f}")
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
    p.add_argument("--cuda", type=int, default=0)
    p.add_argument("--ckpt", default="./exp_mstgcast/best.pt")
    p.add_argument("--save_dir", default="./exp_mstgcast")
    p.add_argument("--seed", type=int, default=3407)
    # 可视化参数（与 test_earthformer.py 对齐）
    p.add_argument('--n_vis', type=int, default=8)
    p.add_argument('--save_vis_dir', type=str, default='./exp_mstgcast/vis')
    p.add_argument('--time_step_min', type=int, default=5)
    p.add_argument('--vis_index', type=int, default=None)
    return p.parse_args()

def main():
    args = build_args()
    set_seed(args.seed, deterministic=True)

    logger = setup_logger(args.save_dir)
    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")
    logger.info(f"Use device: {device}; seed={args.seed}")

    # 数据（仅用 test split）
    seq_len = args.frames_in + args.frames_out
    _, _, test_raw, _, _, _ = get_dataset(args.dataset, img_size=args.img_size, seq_len=seq_len)
    test_ds = SevirToRainformer(test_raw, args.frames_in, args.frames_out)
    loader  = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=10, pin_memory=True)

    # 模型 & 权重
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

    assert osp.isfile(args.ckpt), f"ckpt not found: {args.ckpt}"
    net.load_state_dict(torch.load(args.ckpt, map_location=device))
    logger.info(f"Loaded checkpoint: {args.ckpt}")

    # 评估（与 train 的 validate_official_style 完全一致的打印）
    evaluate_like_train(logger, net, loader, device, frames_out=args.frames_out)

    # -------- 质化面板保存（与 test_earthformer.py 保持一致格式） --------
    def _make_discrete_vil_cmap():
        bounds = [0,16,31,59,74,100,133,160,181,219,255]
        colors = ['#ffffff','#e0f3db','#c8e6c9','#a5d6a7','#66bb6a','#388e3c','#fdd835','#f9a825','#ef6c00','#b71c1c']
        cmap = ListedColormap(colors)
        norm = BoundaryNorm(bounds, cmap.N)
        return cmap, norm, bounds

    @torch.no_grad()
    def save_qualitative_panels(net, loader, device, args, max_panels=8, out_dir='./vis', vis_index=None, label='MSTGCast'):
        net.eval()
        cmap, norm, bounds = _make_discrete_vil_cmap()
        step = int(args.time_step_min)
        os.makedirs(out_dir, exist_ok=True)

        def _render(xi, yi, pi, out_path, label=label):
            Fi, Fo = xi.shape[0], yi.shape[0]
            ncols = max(Fi, Fo)
            fig_h = 7.5
            fig_w = max(14.0, ncols*1.25 + 2.0)
            fig = plt.figure(figsize=(fig_w, fig_h), constrained_layout=True)
            gs = fig.add_gridspec(nrows=3, ncols=ncols+2, width_ratios=[0.14] + [1]*ncols + [0.06], height_ratios=[1,1,1])
            row_labels = ['Input Context', 'Ground Truth', label]
            for r, lab in enumerate(row_labels):
                lax = fig.add_subplot(gs[r,0]); lax.axis('off'); lax.text(0.98, 0.5, lab, ha='right', va='center', fontsize=11, fontweight='bold')
            axes = [[None for _ in range(ncols)] for _ in range(3)]
            for r in range(3):
                for c in range(ncols):
                    ax = fig.add_subplot(gs[r, c+1]); ax.axis('off'); axes[r][c] = ax
            # 输入行右对齐
            for i in range(Fi):
                col = ncols - Fi + i
                axes[0][col].imshow(xi[i], cmap=cmap, norm=norm)
                tmin = -(Fi-1-i) * step
                axes[0][col].set_title(f'{tmin:+d} Min.', fontsize=9)
            for j in range(Fo):
                axes[1][j].imshow(yi[j], cmap=cmap, norm=norm)
                tmin = (j+1) * step
                axes[1][j].set_title(f'+{tmin} Min.', fontsize=9)
            for j in range(Fo):
                axes[2][j].imshow(pi[j], cmap=cmap, norm=norm)
                tmin = (j+1) * step
                axes[2][j].set_title(f'+{tmin} Min.', fontsize=9)
            cax = fig.add_subplot(gs[1:, -1])
            cb = plt.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=bounds)
            cb.set_label('pixel', rotation=90)
            plt.savefig(out_path, dpi=150, bbox_inches='tight')
            plt.close(fig)

        if vis_index is not None:
            ds = loader.dataset
            assert 0 <= vis_index < len(ds), f'vis_index 超出范围: {vis_index}/{len(ds)}'
            x, y = ds[vis_index]
            x = x.to(device).unsqueeze(0); y = y.to(device).unsqueeze(0)
            pred = net(x).clamp(0,1)
            xi = (x[0].detach().cpu().numpy() * 255.0).round().astype(np.uint8)
            yi = (y[0].detach().cpu().numpy() * 255.0).round().astype(np.uint8)
            pi = (pred[0].detach().cpu().numpy() * 255.0).round().astype(np.uint8)
            out_path = osp.join(out_dir, f'panel_idx{vis_index:06d}.png')
            _render(xi, yi, pi, out_path)
            return

        saved = 0
        for x, y in loader:
            x = x.to(device); y = y.to(device)
            pred = net(x).clamp(0,1)
            xi = (x[0].detach().cpu().numpy() * 255.0).round().astype(np.uint8)
            yi = (y[0].detach().cpu().numpy() * 255.0).round().astype(np.uint8)
            pi = (pred[0].detach().cpu().numpy() * 255.0).round().astype(np.uint8)
            out_path = osp.join(out_dir, f'panel_{saved:04d}.png')
            _render(xi, yi, pi, out_path)
            saved += 1
            if saved >= max_panels:
                break

    os.makedirs(args.save_vis_dir, exist_ok=True)
    save_qualitative_panels(net, loader, device, args, max_panels=args.n_vis, out_dir=args.save_vis_dir, vis_index=args.vis_index, label='MSTGCast')

if __name__ == "__main__":
    main()
