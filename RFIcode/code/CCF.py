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
# Global parameters #
#####################
MAX_PIXELS = 8
p = 1.5  # 尺度衰减系数
m = np.arange(1, MAX_PIXELS)
M = 2 ** (m - 1)
MAD_NORMALIZATION = 1.4826  # MAD标准化系数


@njit(parallel=True)
def compute_local_ccf_matrix(data, freq_window=30, time_window=20):
    """计算局部相关系数矩阵(CCF)"""
    n_freq, n_time = data.shape
    ccf_matrix = np.zeros_like(data)

    # 预先计算局部均值和标准差
    local_mean = np.zeros_like(data)
    local_std = np.zeros_like(data)

    # 计算局部统计量
    for i in prange(n_freq):
        for j in range(n_time):
            # 定义局部窗口边界
            i_start = max(0, i - freq_window // 2)
            i_end = min(n_freq, i + freq_window // 2 + 1)
            j_start = max(0, j - time_window // 2)
            j_end = min(n_time, j + time_window // 2 + 1)

            window = data[i_start:i_end, j_start:j_end]
            local_mean[i, j] = np.mean(window)
            local_std[i, j] = np.std(window) if np.std(window) > 0 else 1.0  # 避免除以零

    # 计算CCF矩阵
    for i in prange(n_freq):
        for j in range(n_time):
            i_start = max(0, i - freq_window // 2)
            i_end = min(n_freq, i + freq_window // 2 + 1)
            j_start = max(0, j - time_window // 2)
            j_end = min(n_time, j + time_window // 2 + 1)

            numerator = 0.0
            count = 0

            for ii in range(i_start, i_end):
                for jj in range(j_start, j_end):
                    numerator += (data[ii, jj] - local_mean[ii, jj]) * (data[i, j] - local_mean[i, j])
                    count += 1

            if count > 0 and local_std[i, j] > 0:
                ccf_matrix[i, j] = numerator / (count * local_std[i, j] * local_std[i, j])
            else:
                ccf_matrix[i, j] = 0

    return ccf_matrix


def ccf_sumthreshold_detection(data, chi_1=0.1, eta_i=[0.5, 0.65, 0.8, 1.0]):
    """基于CCF的SumThreshold检测"""
    ccf_matrix = compute_local_ccf_matrix(data)
    chi_i = chi_1 / p ** np.log2(m)
    mask = np.zeros_like(data, dtype=bool)

    for eta in eta_i:
        current_mask = mask.copy()
        for m_val, chi in zip(M, chi_i):
            threshold = chi / eta
            if m_val == 1:
                current_mask = current_mask | (ccf_matrix > threshold)
            else:
                current_mask = _sumthreshold(ccf_matrix, current_mask, m_val, threshold, *data.shape)
                current_mask = _sumthreshold(ccf_matrix.T, current_mask.T, m_val, threshold, *data.T.shape).T
        mask = current_mask

    return mask


@njit
def _sumthreshold(data, mask, window_size, threshold, ds0, ds1):
    """SumThreshold核心操作"""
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
                    new_mask[i, k] = True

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
                    new_mask[k, j] = True

            if not mask[i, j]:
                sum_val += data[i, j]
                cnt += 1
            if not mask[i - window_size, j]:
                sum_val -= data[i - window_size, j]
                cnt -= 1

    return new_mask


def load_rfi_mask(gt_json_path, data_shape):
    """加载LabelMe JSON格式的RFI标记"""
    try:
        with open(gt_json_path) as f:
            labelme_data = json.load(f)

        mask = np.zeros(data_shape, dtype=bool)
        if 'shapes' not in labelme_data:
            print("错误：不是有效的LabelMe JSON格式")
            return None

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
            t_start = max(0, t_start)
            t_end = min(data_shape[1] - 1, t_end)
            f_start = max(0, f_start)
            f_end = min(data_shape[0] - 1, f_end)

            if t_end > t_start and f_end > f_start:
                mask[f_start:f_end + 1, t_start:t_end + 1] = True

        print(f"已加载 {np.sum(mask)} 个RFI标记点")
        return mask
    except Exception as e:
        print(f"加载RFI标记出错: {e}")
        return None


def evaluate_mask(predicted_mask, ground_truth_mask):
    """评估预测掩码与真实掩码的差异（包含FPR和FNR）"""
    if ground_truth_mask is None or predicted_mask is None:
        return None

    tp = np.sum(predicted_mask & ground_truth_mask)  # 真正例
    fp = np.sum(predicted_mask & ~ground_truth_mask)  # 假正例
    fn = np.sum(~predicted_mask & ground_truth_mask)  # 假反例
    tn = np.sum(~predicted_mask & ~ground_truth_mask)  # 真反例

    total = tp + fp + fn + tn
    if total == 0:
        return None

    metrics = {
        'accuracy': (tp + tn) / total,
        'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
        'recall': tp / (tp + fn) if (tp + fn) > 0 else 0,
        'f1_score': 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0,
        'false_positive_rate': fp / (fp + tn) if (fp + tn) > 0 else 0,  # 假阳率
        'false_negative_rate': fn / (fn + tp) if (fn + tp) > 0 else 0,  # 假阴率
        'true_positives': int(tp),
        'false_positives': int(fp),
        'false_negatives': int(fn),
        'true_negatives': int(tn),
        'ground_truth_rfi': int(np.sum(ground_truth_mask)),
        'detected_rfi': int(np.sum(predicted_mask))
    }
    return metrics


def print_metrics(metrics, algorithm_name):
    """打印评估指标（包含FPR和FNR）"""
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
    print(f"正确检测数 (TP): {metrics['true_positives']}")
    print(f"误报数 (FP): {metrics['false_positives']}")
    print(f"漏报数 (FN): {metrics['false_negatives']}")
    print(f"正确排除数 (TN): {metrics['true_negatives']}")
    print(f"标准RFI总数: {metrics['ground_truth_rfi']}")
    print(f"检测到RFI数: {metrics['detected_rfi']}")


def plot_subint(image, h, title, cmap):
    """绘图函数"""
    m, n = image.shape
    plt.figure(figsize=(10, 6))
    plt.imshow(image, aspect='auto', cmap=cmap)

    # 设置x轴刻度
    xticks = np.arange(0, n, n // 5)
    xtick_labels = np.round(np.arange(0, h['TBIN'] * (n + 1), h['TBIN'] * n / 5), decimals=2)
    plt.xticks(xticks, xtick_labels)

    # 设置y轴刻度
    freq_start = 1600
    freq_end = 0
    num_ticks = 6
    yticks = np.linspace(0, m - 1, num_ticks)
    ytick_labels = np.linspace(freq_start, freq_end, num_ticks).astype(int)
    plt.yticks(yticks, ytick_labels)

    plt.title(title, fontproperties=font_prop, fontsize=12)
    plt.xlabel('Time (s)', fontproperties=font_prop)
    plt.ylabel('Frequency (MHz)', fontproperties=font_prop)
    plt.colorbar()


def plot_mad_style(data, mask=None, header=None, title=None):
    """可视化（青色区域表示RFI）"""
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
    fname = r"F:/111/20220615/M107_swiftcalibration-M01_0001.fits"
    gt_json = r"F:/111/20220615/fitsImage/M107_swiftcalibration-M01_0001/M107_swiftcalibration-M01_0001_SubInt0_Pol1.json"

    # 验证文件存在性
    if not os.path.exists(fname):
        print(f"错误：文件 {fname} 不存在！")
        exit(1)
    if not os.path.exists(gt_json):
        print(f"错误：标记文件 {gt_json} 不存在！")
        exit(1)

    # 加载数据
    sub = 0
    try:
        with fits.open(fname) as hdul:
            last_hdu = hdul[-1]
            h = last_hdu.header
            data_table = last_hdu.data[sub]
            data = data_table['DATA'][:, 0, :, 0]
            data = data.T[::-1]
            data = data.astype(np.float32)
        print(f"数据加载成功，形状：{data.shape}")
    except Exception as e:
        print(f"加载FITS文件出错: {e}")
        exit(1)

    # 加载标准RFI标记
    gt_mask = load_rfi_mask(gt_json, data.shape)
    if gt_mask is None:
        print("无法加载标准RFI标记，退出程序")
        exit(1)

    # 显示标准RFI标记
    plot_mad_style(data, gt_mask, h, '真实RFI标记（青色区域）')
    plt.show()

    # 运行CCF-SumThreshold算法
    print('\n正在运行CCF-SumThreshold算法...')
    start = time.time()
    mask = ccf_sumthreshold_detection(data, chi_1=0.1, eta_i=[0.5, 0.65, 0.8, 1.0])
    ccf_time = time.time() - start
    print(f'CCF-SumThreshold 处理完成，耗时: {ccf_time:.2f}秒')

    # 评估结果
    metrics = evaluate_mask(mask, gt_mask)
    print_metrics(metrics, "CCF-SumThreshold")

    # 显示结果
    title = f'CCF-SumThreshold (F1={metrics["f1_score"]:.2f}, FPR={metrics["false_positive_rate"]:.2f})'
    plot_mad_style(data, mask, h, title)
    plt.show()