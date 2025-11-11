import numpy as np
from numba import njit, prange
import astropy
from astropy.io import fits
import os
from copy import copy
import matplotlib.pyplot as plt
import time
import json
from matplotlib import font_manager

# 设置中文字体
try:
    font_path = "C:/Windows/Fonts/simhei.ttf"
    font_prop = font_manager.FontProperties(fname=font_path)
    plt.rcParams['font.sans-serif'] = font_prop.get_name()
    plt.rcParams['axes.unicode_minus'] = False
except:
    print("警告：中文字体设置失败，将使用默认字体")

#####################
# 全局参数（根据论文优化）
#####################
MAX_PIXELS = 8
p = 1.6  # 尺度衰减系数
m = np.arange(1, MAX_PIXELS)
M = 2 ** (m - 1)
MAD_NORMALIZATION = 1.4826  # MAD标准化系数


@njit
def _sumthreshold(data, mask, window_size, threshold, ds0, ds1):
    """SumThreshold核心操作（返回True表示RFI）"""
    new_mask = mask.copy()
    # 时间方向检测
    for i in range(ds0):
        sum_val = 0.0
        cnt = 0
        for j in range(window_size):
            if not mask[i, j]:
                sum_val += data[i, j]
                cnt += 1

        for j in range(window_size, ds1):
            if cnt > 0 and sum_val > threshold * cnt:
                for k in range(j - window_size, j):
                    new_mask[i, k] = True  # 标记为RFI

            # 更新滑动窗口
            if not mask[i, j]:
                sum_val += data[i, j]
                cnt += 1
            if not mask[i, j - window_size]:
                sum_val -= data[i, j - window_size]
                cnt -= 1

    # 频率方向检测
    for j in range(ds1):
        sum_val = 0.0
        cnt = 0
        for i in range(window_size):
            if not mask[i, j]:
                sum_val += data[i, j]
                cnt += 1

        for i in range(window_size, ds0):
            if cnt > 0 and sum_val > threshold * cnt:
                for k in range(i - window_size, i):
                    new_mask[k, j] = True  # 标记为RFI

            if not mask[i, j]:
                sum_val += data[i, j]
                cnt += 1
            if not mask[i - window_size, j]:
                sum_val -= data[i - window_size, j]
                cnt -= 1

    return new_mask


def _run_sumthreshold(data, init_mask, eta, M, chi_i):
    """多尺度SumThreshold检测（返回True表示RFI）"""
    rfi_mask = init_mask.copy()
    for m, chi in zip(M, chi_i):
        threshold = chi / eta
        if m == 1:
            rfi_mask = rfi_mask | (data > threshold)  # 单点检测
        else:
            rfi_mask = _sumthreshold(data, rfi_mask, m, threshold, *data.shape)
            rfi_mask = _sumthreshold(data.T, rfi_mask.T, m, threshold, *data.T.shape).T
    return rfi_mask


@njit
def _median_1d(arr):
    """快速一维中位数计算"""
    return np.median(arr)


@njit(parallel=True)
def compute_robust_mad(data, axis=0):
    """计算标准化MAD（论文方法）"""
    if axis == 0:
        mad = np.zeros(data.shape[1])
        for j in prange(data.shape[1]):
            med = _median_1d(data[:, j])
            mad[j] = _median_1d(np.abs(data[:, j] - med)) * MAD_NORMALIZATION
    else:
        mad = np.zeros(data.shape[0])
        for i in prange(data.shape[0]):
            med = _median_1d(data[i, :])
            mad[i] = _median_1d(np.abs(data[i, :] - med)) * MAD_NORMALIZATION
    return mad


def mad_sumthreshold(data, chi_1=5.0, p=1.6, eta_i=[0.3, 0.6, 1.0]):
    """
    改进版MAD-SumThreshold检测
    返回：布尔数组（True表示RFI区域）
    """
    # 1. 计算稳健标准差
    sigma_time = compute_robust_mad(data, axis=0)
    sigma_freq = compute_robust_mad(data, axis=1)

    # 2. 生成阈值映射（线性组合）
    threshold_map = chi_1 * (sigma_freq[:, np.newaxis] + sigma_time[np.newaxis, :])

    # 3. 数据标准化
    global_median = np.median(data)
    data_normalized = (data - global_median) / (threshold_map + 1e-6)

    # 4. 多尺度检测
    chi_i = chi_1 / p ** np.log2(m)
    rfi_mask = np.zeros(data.shape, dtype=bool)

    for eta in eta_i:
        rfi_mask = _run_sumthreshold(data_normalized, rfi_mask, eta, M, chi_i)

    return rfi_mask


def load_rfi_mask(json_path, data_shape):
    """从JSON加载RFI标记（True表示RFI区域）"""
    try:
        with open(json_path) as f:
            labelme_data = json.load(f)

        mask = np.zeros(data_shape, dtype=bool)
        if 'shapes' not in labelme_data:
            raise ValueError("Invalid JSON format")

        json_height = labelme_data.get('imageHeight', data_shape[0])
        json_width = labelme_data.get('imageWidth', data_shape[1])

        for shape in labelme_data['shapes']:
            if shape['shape_type'] != 'rectangle':
                continue

            [[x1, y1], [x2, y2]] = shape['points']
            x1, x2 = sorted([x1, x2])
            y1, y2 = sorted([y1, y2])

            # 坐标转换（频率轴反转）
            t_start = int(y1 / json_height * (data_shape[1] - 1))
            t_end = int(y2 / json_height * (data_shape[1] - 1))
            f_start = int((1 - x2 / json_width) * (data_shape[0] - 1))
            f_end = int((1 - x1 / json_width) * (data_shape[0] - 1))

            # 边界检查
            t_start, t_end = sorted([max(0, t_start), min(data_shape[1] - 1, t_end)])
            f_start, f_end = sorted([max(0, f_start), min(data_shape[0] - 1, f_end)])

            if t_end > t_start and f_end > f_start:
                mask[f_start:f_end + 1, t_start:t_end + 1] = True

        print(f"Loaded {np.sum(mask)} RFI pixels from {json_path}")
        return mask
    except Exception as e:
        print(f"Error loading RFI mask: {e}")
        return None


def evaluate_mask(pred_mask, true_mask):
    """评估检测性能（True表示RFI）"""
    if true_mask is None or pred_mask is None:
        return None

    tp = np.sum(pred_mask & true_mask)  # 正确检测的RFI
    fp = np.sum(pred_mask & ~true_mask)  # 误报
    fn = np.sum(~pred_mask & true_mask)  # 漏报
    tn = np.sum(~pred_mask & ~true_mask)  # 正确识别的正常数据

    metrics = {
        'accuracy': (tp + tn) / (tp + tn + fp + fn),
        'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
        'recall': tp / (tp + fn),
        'f1_score': 2 * tp / (2 * tp + fp + fn),
        'true_positives': int(tp),
        'false_positives': int(fp),
        'false_negatives': int(fn),
        'ground_truth_rfi': int(np.sum(true_mask)),
        'detected_rfi': int(np.sum(pred_mask)),
        'false_positive_rate': fp / (fp + tn) if (fp + tn) > 0 else 0,  # 假阳率
        'false_negative_rate': fn / (fn + tp) if (fn + tp) > 0 else 0   # 假阴率
    }
    return metrics


def print_metrics(metrics, algorithm_name):
    """打印评估指标"""
    if not metrics:
        print(f"{algorithm_name} 无有效评估指标")
        return

    print(f"\n{algorithm_name} 性能指标:")
    print(f"准确率: {metrics['accuracy']:.4f}")
    print(f"精确率: {metrics['precision']:.4f}")
    print(f"召回率: {metrics['recall']:.4f}")
    print(f"F1分数: {metrics['f1_score']:.4f}")
    print(f"假阳率 (FPR): {metrics['false_positive_rate']:.4f}")
    print(f"假阴率 (FNR): {metrics['false_negative_rate']:.4f}")
    print(f"正确检测数: {metrics['true_positives']}")
    print(f"误报数: {metrics['false_positives']}")
    print(f"漏报数: {metrics['false_negatives']}")
    print(f"标准RFI总数: {metrics['ground_truth_rfi']}")
    print(f"检测到RFI数: {metrics['detected_rfi']}")


def plot_subint(image, h, title, cmap):
    """绘图函数（与第一个脚本保持一致）"""
    m, n = image.shape
    plt.figure()
    plt.imshow(image, aspect='auto', cmap=cmap)
    plt.xticks(np.arange(0, n, n // 5),
               np.round(np.arange(0, h['TBIN'] * (n + 1), h['TBIN'] * n / 5), decimals=2))
    freq_start = 1600
    freq_end = 0
    num_ticks = 6
    plt.yticks(np.linspace(0, m - 1, num_ticks),
               np.linspace(freq_start, freq_end, num_ticks).astype(int))
    plt.title(title)
    plt.xlabel('Time (s)')
    plt.ylabel('Frequency (MHz)')


def plot_mad_style(data, mask=None, header=None, title=None):
    """可视化（青色区域表示RFI） - 使用第一个脚本的绘图风格"""
    cmap = copy(plt.cm.hot)
    if mask is not None:
        masked_data = np.ma.array(data, mask=mask)
        cmap.set_bad('cyan', 1.0)  # RFI显示为青色
        img = masked_data
    else:
        img = data

    plot_subint(img, header, title, cmap)


if __name__ == '__main__':
    # 文件路径
    data_path = r"F:/111/20220615/M107_swiftcalibration-M01_0001.fits"
    json_path = r"F:/111/20220615/fitsImage/M107_swiftcalibration-M01_0001/M107_swiftcalibration-M01_0001_SubInt0_Pol1.json"

    # 验证文件存在性
    if not os.path.exists(data_path):
        print(f"错误：文件 {data_path} 不存在！")
        exit(1)
    if not os.path.exists(json_path):
        print(f"错误：标记文件 {json_path} 不存在！")
        exit(1)

    # 加载数据
    try:
        with fits.open(data_path) as hdul:
            data = hdul[-1].data[0]['DATA'][:, 0, :, 0].T[::-1].astype(np.float32)
            header = hdul[-1].header
        print(f"数据加载成功，尺寸：{data.shape}")
    except Exception as e:
        print(f"数据加载失败: {e}")
        exit(1)

    # 加载真实RFI标记
    true_mask = load_rfi_mask(json_path, data.shape)
    if true_mask is None:
        print("无法加载RFI标记，退出程序")
        exit(1)

    # 显示真实RFI分布
    plot_mad_style(data, true_mask, header, '真实RFI标记（青色区域）')
    plt.show()

    # 运行改进版检测算法
    print("\n运行改进版MAD-SumThreshold算法...")
    start_time = time.time()
    rfi_mask = mad_sumthreshold(data, chi_1=1.28, p=1.6, eta_i=[0.2, 0.4, 0.6, 0.8, 1.0])
    proc_time = time.time() - start_time
    print(f"处理完成，耗时: {proc_time:.2f}秒")

    # 评估性能
    metrics = evaluate_mask(rfi_mask, true_mask)
    print_metrics(metrics, "改进版MAD-SumThreshold")

    # 显示检测结果
    title = f'MAD-SumThreshold'
    if metrics:
        title += f" (F1={metrics['f1_score']:.2f}, FPR={metrics['false_positive_rate']:.2f})"
    plot_mad_style(data, rfi_mask, header, title)
    plt.show()