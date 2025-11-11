import astropy
from astropy.io import fits
import numpy as np
import os
from copy import copy
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from mitigation import arpls_mask, st_mask, get_sm_kwargs, get_di_kwargs
import time
import json
from matplotlib import font_manager
from matplotlib.patches import Rectangle

# 设置中文字体
try:
    font_path = "C:/Windows/Fonts/simhei.ttf"
    font_prop = font_manager.FontProperties(fname=font_path)
    plt.rcParams['font.sans-serif'] = font_prop.get_name()
    plt.rcParams['axes.unicode_minus'] = False
except:
    print("警告：中文字体设置失败，将使用默认字体")


def plot_mad_style(data, mask=None, header=None, title=None):
    """统一使用MAD-SumThreshold风格的绘图"""
    plt.figure(figsize=(15, 6))
    cmap = copy(plt.cm.hot)
    if mask is not None:
        masked_data = np.ma.array(data, mask=mask)
        cmap.set_bad('cyan', 1.0)
        img = masked_data
    else:
        img = data

    freq_start = 1600  # MHz
    freq_end = 0
    if header and 'TBIN' in header:
        tbin = header['TBIN']
        time_end = data.shape[1] * tbin
    else:
        time_end = data.shape[1]

    plt.imshow(img,
               aspect='auto',
               cmap=cmap,
               interpolation='nearest',
               extent=[0, time_end, freq_end, freq_start])
    plt.xlabel('Time (s)', fontproperties=font_prop)
    plt.ylabel('Frequency (MHz)', fontproperties=font_prop)
    cbar = plt.colorbar()
    cbar.set_label('Intensity')
    if title:
        plt.title(title, fontproperties=font_prop)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()


def load_rfi_mask(gt_json_path, data_shape):
    """修正后的RFI标记加载函数"""
    try:
        with open(gt_json_path) as f:
            labelme_data = json.load(f)

        mask = np.zeros(data_shape, dtype=bool)

        if 'shapes' not in labelme_data:
            print("错误：不是有效的LabelMe JSON格式")
            return None

        # 获取JSON图像尺寸
        json_height = labelme_data.get('imageHeight', data_shape[0])
        json_width = labelme_data.get('imageWidth', data_shape[1])

        for shape in labelme_data['shapes']:
            if shape['shape_type'] != 'rectangle':
                continue

            [[x1, y1], [x2, y2]] = shape['points']
            x1, x2 = sorted([x1, x2])
            y1, y2 = sorted([y1, y2])

            # 坐标归一化
            x1_norm = x1 / json_width
            x2_norm = x2 / json_width
            y1_norm = y1 / json_height
            y2_norm = y2 / json_height

            # 映射到数据矩阵（频率轴反转）
            t_start = int(y1_norm * (data_shape[1] - 1))
            t_end = int(y2_norm * (data_shape[1] - 1))
            f_start = int((1 - x2_norm) * (data_shape[0] - 1))  # 频率反转
            f_end = int((1 - x1_norm) * (data_shape[0] - 1))

            # 边界检查
            t_start = max(0, t_start)
            t_end = min(data_shape[1] - 1, t_end)
            f_start = max(0, f_start)
            f_end = min(data_shape[0] - 1, f_end)

            # 标记区域
            if t_end > t_start and f_end > f_start:
                mask[f_start:f_end + 1, t_start:t_end + 1] = True

        print(f"已加载 {np.sum(mask)} 个RFI标记点")
        if np.sum(mask) == data_shape[0] * data_shape[1]:
            print("警告：所有点都被标记为RFI，请检查坐标映射！")
        return mask

    except Exception as e:
        print(f"加载RFI标记出错: {e}")
        return None


def evaluate_mask(predicted_mask, ground_truth_mask):
    """评估预测掩码与真实掩码的差异"""
    if ground_truth_mask is None or predicted_mask is None:
        return None

    # 计算各项指标
    true_pos = np.sum(predicted_mask & ground_truth_mask)
    true_neg = np.sum(~predicted_mask & ~ground_truth_mask)
    false_pos = np.sum(predicted_mask & ~ground_truth_mask)
    false_neg = np.sum(~predicted_mask & ground_truth_mask)

    total = true_pos + true_neg + false_pos + false_neg
    if total == 0:
        return None

    metrics = {
        'accuracy': (true_pos + true_neg) / total,
        'false_positive_rate': false_pos / (false_pos + true_neg),
        'false_negative_rate': false_neg / (false_neg + true_pos),
        'precision': true_pos / (true_pos + false_pos) if (true_pos + false_pos) > 0 else 0,
        'recall': true_pos / (true_pos + false_neg),
        'true_positives': int(true_pos),
        'true_negatives': int(true_neg),
        'false_positives': int(false_pos),
        'false_negatives': int(false_neg),
        'ground_truth_rfi': int(np.sum(ground_truth_mask)),
        'detected_rfi': int(np.sum(predicted_mask))
    }
    return metrics


def print_metrics(metrics, algorithm_name):
    """统一格式打印评估指标"""
    if not metrics:
        print(f"{algorithm_name} 无有效评估指标")
        return

    print(f"\n{algorithm_name} 性能指标:")
    print(f"准确率: {metrics['accuracy']:.4f}")
    print(f"精确率: {metrics['precision']:.4f}")
    print(f"召回率: {metrics['recall']:.4f}")
    print(f"假阳率: {metrics['false_positive_rate']:.4f}")
    print(f"假阴率: {metrics['false_negative_rate']:.4f}")
    print(f"标准RFI总数: {metrics['ground_truth_rfi']}")
    print(f"检测到RFI数: {metrics['detected_rfi']}")
    print(f"正确检测数: {metrics['true_positives']}")
    print(f"误报数: {metrics['false_positives']}")
    print(f"漏报数: {metrics['false_negatives']}")


if __name__ == '__main__':
    # 文件路径
    fname = r"F:\111\20220615\M107_swiftcalibration-M01_0001.fits"
    gt_json = r"F:\111\20220615\fitsImage\M107_swiftcalibration-M01_0001\M107_swiftcalibration-M01_0001_SubInt0_Pol1.json"

    # 验证文件存在性
    if not os.path.exists(fname):
        print(f"错误：文件 {fname} 不存在！")
        exit(1)
    if not os.path.exists(gt_json):
        print(f"错误：标记文件 {gt_json} 不存在！")
        exit(1)

    # 加载数据
    try:
        with fits.open(fname) as hdul:
            data = hdul[-1].data[0]['DATA'][:, 0, :, 0].T[::-1]  # 转换为(4096, 1024)
            h = hdul[-1].header
        print(f"数据加载成功，形状：{data.shape}")
    except Exception as e:
        print(f"加载FITS文件出错: {e}")
        exit(1)

    # 加载标准RFI标记
    gt_mask = load_rfi_mask(gt_json, data.shape)
    if gt_mask is None:
        print("无法加载标准RFI标记，退出程序")
        exit(1)

    # 显示标准RFI标记（MAD风格）
    plot_mad_style(data, gt_mask, h, '标准RFI标记 (青色区域为RFI)')
    plt.show()

    # 运行ArPLS-ST算法
    print('\n正在运行ArPLS-ST算法...')
    start = time.time()
    mask1 = arpls_mask(data)
    arpls_time = time.time() - start
    print(f'ArPLS-ST 处理完成，耗时: {arpls_time:.2f}秒')

    # 评估ArPLS-ST结果
    metrics1 = evaluate_mask(mask1, gt_mask)
    print_metrics(metrics1, "ArPLS-ST")

    # 显示ArPLS-ST结果（MAD风格）
    title = f'ArPLS-ST 检测结果 (耗时: {arpls_time:.1f}s)'
    if metrics1:
        title += f"\n准确率: {metrics1['accuracy']:.2f}, 召回率: {metrics1['recall']:.2f}"
    plot_mad_style(data, mask1, h, title)
    plt.show()

    # 运行SumThreshold算法
    print('\n正在运行SumThreshold算法...')
    start = time.time()
    mask2 = st_mask(data, chi_1=100, sm_kwargs=get_sm_kwargs(40, 20, 5, 10), di_kwargs=get_di_kwargs(1, 1))
    sum_time = time.time() - start
    print(f'SumThreshold 处理完成，耗时: {sum_time:.2f}秒')

    # 评估SumThreshold结果
    metrics2 = evaluate_mask(mask2, gt_mask)
    print_metrics(metrics2, "SumThreshold")

    # 显示SumThreshold结果（MAD风格）
    title = f'SumThreshold 检测结果 (耗时: {sum_time:.1f}s)'
    if metrics2:
        title += f"\n准确率: {metrics2['accuracy']:.2f}, 召回率: {metrics2['recall']:.2f}"
    plot_mad_style(data, mask2, h, title)
    plt.show()

    # 算法对比
    if metrics1 and metrics2:
        print("\n算法性能对比:")
        print(f"{'指标':<10} {'ArPLS-ST':<12} {'SumThreshold':<12}")
        print(f"{'准确率':<10} {metrics1['accuracy']:.4f}{'':<8} {metrics2['accuracy']:.4f}")
        print(f"{'精确率':<10} {metrics1['precision']:.4f}{'':<8} {metrics2['precision']:.4f}")
        print(f"{'召回率':<10} {metrics1['recall']:.4f}{'':<8} {metrics2['recall']:.4f}")
        print(f"{'假阳率':<10} {metrics1['false_positive_rate']:.4f}{'':<8} {metrics2['false_positive_rate']:.4f}")
        print(f"{'假阴率':<10} {metrics1['false_negative_rate']:.4f}{'':<8} {metrics2['false_negative_rate']:.4f}")
        print(f"{'耗时(s)':<10} {arpls_time:.4f}{'':<8} {sum_time:.4f}")