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
p = 1.5
m = np.arange(1, MAX_PIXELS)
M = 2 ** (m - 1)


@njit(parallel=True)
def compute_local_ccf_matrix(data, freq_window=30, time_window=20):
    """计算局部相关系数矩阵(CCF)"""
    n_freq, n_time = data.shape
    ccf_matrix = np.zeros_like(data)

    # 预先计算局部均值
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

            # 提取局部窗口
            window = data[i_start:i_end, j_start:j_end]

            # 计算局部均值和标准差
            local_mean[i, j] = np.mean(window)
            local_std[i, j] = np.std(window)

    # 计算CCF矩阵
    for i in prange(n_freq):
        for j in range(n_time):
            if local_std[i, j] == 0:
                ccf_matrix[i, j] = 0
                continue

            # 定义局部窗口边界
            i_start = max(0, i - freq_window // 2)
            i_end = min(n_freq, i + freq_window // 2 + 1)
            j_start = max(0, j - time_window // 2)
            j_end = min(n_time, j + time_window // 2 + 1)

            # 计算局部相关系数
            numerator = 0
            count = 0
            for ii in range(i_start, i_end):
                for jj in range(j_start, j_end):
                    if local_std[ii, jj] > 0:
                        numerator += (data[ii, jj] - local_mean[ii, jj]) * (data[i, j] - local_mean[i, j])
                        count += 1

            if count > 0 and local_std[i, j] > 0:
                ccf_matrix[i, j] = numerator / (count * local_std[i, j] * local_std[i, j])
            else:
                ccf_matrix[i, j] = 0

    return ccf_matrix


def ccf_sumthreshold_detection(data, chi_1=0.0, eta_i=[0.5, 0.65, 0.8, 1.0]):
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
def _sumthreshold(data, mask, i, chi, ds0, ds1):
    """SumThreshold核心操作"""
    tmp_mask = mask.copy()
    for x in range(ds0):
        sum_val = 0.0
        cnt = 0
        for ii in range(i):
            if not mask[x, ii]:
                sum_val += data[x, ii]
                cnt += 1
        for y in range(i, ds1):
            if sum_val > chi * cnt and cnt > 0:
                for ii2 in range(i):
                    tmp_mask[x, y - ii2 - 1] = True
            if not mask[x, y]:
                sum_val += data[x, y]
                cnt += 1
            if not mask[x, y - i]:
                sum_val -= data[x, y - i]
                cnt -= 1
    return tmp_mask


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

            x1_norm = x1 / json_width
            x2_norm = x2 / json_width
            y1_norm = y1 / json_height
            y2_norm = y2 / json_height

            t_start = int(y1_norm * (data_shape[1] - 1))
            t_end = int(y2_norm * (data_shape[1] - 1))
            f_start = int((1 - x2_norm) * (data_shape[0] - 1))
            f_end = int((1 - x1_norm) * (data_shape[0] - 1))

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
    """评估预测掩码与真实掩码的差异"""
    if ground_truth_mask is None or predicted_mask is None:
        return None

    true_pos = np.sum(predicted_mask & ground_truth_mask)
    true_neg = np.sum(~predicted_mask & ~ground_truth_mask)
    false_pos = np.sum(predicted_mask & ~ground_truth_mask)
    false_neg = np.sum(~predicted_mask & ground_truth_mask)

    total = true_pos + true_neg + false_pos + false_neg
    if total == 0:
        return None

    return {
        'accuracy': (true_pos + true_neg) / total,
        'precision': true_pos / (true_pos + false_pos) if (true_pos + false_pos) > 0 else 0,
        'recall': true_pos / (true_pos + false_neg),
        'true_positives': int(true_pos),
        'false_positives': int(false_pos),
        'false_negatives': int(false_neg)
    }


def print_metrics(metrics, algorithm_name):
    """打印评估指标"""
    if not metrics:
        print(f"{algorithm_name} 无有效评估指标")
        return

    print(f"\n{algorithm_name} 性能指标:")
    print(f"准确率: {metrics['accuracy']:.4f}")
    print(f"精确率: {metrics['precision']:.4f}")
    print(f"召回率: {metrics['recall']:.4f}")
    print(f"正确检测数: {metrics['true_positives']}")
    print(f"误报数: {metrics['false_positives']}")
    print(f"漏报数: {metrics['false_negatives']}")


def plot_mad_style(data, mask=None, header=None, title=None):
    """修改后的绘图函数，调整图像展示格式"""
    plt.figure(figsize=(10, 4))  # 调整为更紧凑的尺寸 (10x4 inches)

    # 创建自定义颜色映射
    cmap = copy(plt.cm.viridis)  # 改用viridis色系，更清晰
    if mask is not None:
        masked_data = np.ma.array(data, mask=mask)
        cmap.set_bad('cyan', 0.7)  # 调整透明度为0.7
        img = masked_data
    else:
        img = data

    # 计算坐标轴范围
    freq_start = 1600  # MHz
    freq_end = 0
    if header and 'TBIN' in header:
        tbin = header['TBIN']
        time_end = data.shape[1] * tbin
    else:
        time_end = data.shape[1]

    # 绘制图像
    im = plt.imshow(img,
                    aspect='auto',
                    cmap=cmap,
                    interpolation='bilinear',  # 改用双线性插值
                    extent=[0, time_end, freq_end, freq_start])

    # 设置坐标轴和标签
    plt.xlabel('Time (s)', fontsize=10, fontproperties=font_prop)
    plt.ylabel('Frequency (MHz)', fontsize=10, fontproperties=font_prop)

    # 添加颜色条
    cbar = plt.colorbar(im, pad=0.02, shrink=0.8)
    cbar.set_label('Intensity', fontsize=10)

    # 设置标题
    if title:
        plt.title(title, fontsize=11, fontproperties=font_prop, pad=10)

    # 网格线设置
    plt.grid(True, alpha=0.2, linestyle=':', linewidth=0.5)

    # 调整布局
    plt.tight_layout(pad=1.5)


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

    # 显示标准RFI标记 (使用新格式)
    plot_mad_style(data, gt_mask, h, '标准RFI标记 (青色区域为RFI)')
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

    # 显示结果 (使用新格式)
    title = f'CCF-SumThreshold检测结果 (耗时: {ccf_time:.1f}s)'
    if metrics:
        title += f"\n准确率: {metrics['accuracy']:.2f}, 召回率: {metrics['recall']:.2f}"
    plot_mad_style(data, mask, h, title)
    plt.show()