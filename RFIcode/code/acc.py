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


def plot_mad_style(data, mask=None, freq_range=(1600, 0), time_range=(0, 1), title=None):
    """MAD-SumThreshold风格绘图"""
    plt.figure(figsize=(15, 6))

    # 创建色图（仿MAD-SumThreshold的热力图样式）
    cmap = copy(plt.cm.hot)
    if mask is not None:
        masked_data = np.ma.array(data, mask=mask)
        cmap.set_bad('cyan', 1.0)  # RFI区域显示为青色
        img = masked_data
    else:
        img = data

    # 绘制图像
    plt.imshow(img,
               aspect='auto',
               cmap=cmap,
               interpolation='nearest',
               extent=[time_range[0], time_range[1], freq_range[0], freq_range[1]])

    # 设置坐标轴
    plt.xlabel('Time (s)', fontproperties=font_prop)
    plt.ylabel('Frequency (MHz)', fontproperties=font_prop)

    # 添加色标
    cbar = plt.colorbar()
    cbar.set_label('Intensity')

    # 标题和网格
    if title:
        plt.title(title, fontproperties=font_prop)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()


def load_rfi_mask(gt_json_path, data_shape, freq_range=(1600, 0), time_range=(0, 1)):
    """加载LabelMe JSON格式的RFI标记，处理矩形标注"""
    try:
        with open(gt_json_path) as f:
            labelme_data = json.load(f)

        # 创建全False的掩码
        mask = np.zeros(data_shape, dtype=bool)

        # 检查是否为LabelMe格式
        if 'shapes' not in labelme_data:
            print("错误：不是有效的LabelMe JSON格式")
            return None

        # 计算坐标转换参数
        freq_start, freq_end = freq_range
        time_start, time_end = time_range
        y_scale = data_shape[0] / (freq_start - freq_end)
        x_scale = data_shape[1] / (time_end - time_start)

        # 遍历所有标注形状
        for shape in labelme_data['shapes']:
            if shape['shape_type'] != 'rectangle':
                continue  # 只处理矩形标注

            # 获取矩形坐标 (LabelMe使用左上和右下坐标)
            [[x1, y1], [x2, y2]] = shape['points']
            x1, x2 = sorted([x1, x2])
            y1, y2 = sorted([y1, y2])

            # 将物理坐标转换为像素索引
            t_start_px = int((x1 - time_start) * x_scale)
            t_end_px = int((x2 - time_start) * x_scale)
            f_start_px = int((freq_start - y2) * y_scale)  # y轴反向
            f_end_px = int((freq_start - y1) * y_scale)  # y轴反向

            # 确保坐标不越界
            t_start_px = max(0, t_start_px)
            t_end_px = min(data_shape[1], t_end_px)
            f_start_px = max(0, f_start_px)
            f_end_px = min(data_shape[0], f_end_px)

            # 标记矩形区域内的所有点为True
            mask[f_start_px:f_end_px, t_start_px:t_end_px] = True

        print(f"已加载 {np.sum(mask)} 个RFI标记点")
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

        # 设置频率和时间范围
        fcenter = h['FCENTER']  # MHz
        bandwidth = h['BW']  # MHz
        freq_start = fcenter + bandwidth / 2
        freq_end = fcenter - bandwidth / 2

        if 'TBIN' in h:
            tbin = h['TBIN']  # 秒
            time_end = data.shape[1] * tbin
        else:
            time_end = data.shape[1]

        print(f"数据加载成功，形状：{data.shape}")
        print(f"频率范围: {freq_start:.2f} - {freq_end:.2f} MHz")
        print(f"时间范围: 0 - {time_end:.2f} s")
    except Exception as e:
        print(f"加载FITS文件出错: {e}")
        exit(1)

    # 加载标准RFI标记
    gt_mask = load_rfi_mask(gt_json, data.shape,
                            freq_range=(freq_start, freq_end),
                            time_range=(0, time_end))
    if gt_mask is None:
        print("无法加载标准RFI标记，退出程序")
        exit(1)

    # 显示标准RFI标记（MAD风格）
    plot_mad_style(data, gt_mask,
                   freq_range=(freq_start, freq_end),
                   time_range=(0, time_end),
                   title='标准RFI标记 (青色区域为RFI)')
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
    plot_mad_style(data, mask1,
                   freq_range=(freq_start, freq_end),
                   time_range=(0, time_end),
                   title=title)
    plt.show()

    # 运行SumThreshold算法
    print('\n正在运行SumThreshold算法...')
    start = time.time()
    mask2 = st_mask(data, chi_1=160, sm_kwargs=get_sm_kwargs(40, 20, 5, 10), di_kwargs=get_di_kwargs(1, 1))
    sum_time = time.time() - start
    print(f'SumThreshold 处理完成，耗时: {sum_time:.2f}秒')

    # 评估SumThreshold结果
    metrics2 = evaluate_mask(mask2, gt_mask)
    print_metrics(metrics2, "SumThreshold")

    # 显示SumThreshold结果（MAD风格）
    title = f'SumThreshold 检测结果 (耗时: {sum_time:.1f}s)'
    if metrics2:
        title += f"\n准确率: {metrics2['accuracy']:.2f}, 召回率: {metrics2['recall']:.2f}"
    plot_mad_style(data, mask2,
                   freq_range=(freq_start, freq_end),
                   time_range=(0, time_end),
                   title=title)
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