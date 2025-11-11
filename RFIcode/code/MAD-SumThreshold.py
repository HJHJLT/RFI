import numpy as np
from numba import njit, prange
import astropy
from astropy.io import fits
import os
from copy import copy
import matplotlib.pyplot as plt
import time

#####################
# Global parameters #
#####################
MAX_PIXELS = 8
p = 1.5
m = np.arange(1, MAX_PIXELS)
M = 2 ** (m - 1)


@njit
def _sumthreshold(data, mask, i, chi, ds0, ds1):
    """SumThreshold核心操作"""
    tmp_mask = mask[:]
    for x in range(ds0):
        sum_val = 0.0
        cnt = 0
        for ii in range(0, i):
            if not mask[x, ii]:
                sum_val += data[x, ii]
                cnt += 1
        for y in range(i, ds1):
            if sum_val > chi * cnt:
                for ii2 in range(0, i):
                    tmp_mask[x, y - ii2 - 1] = True
            if not mask[x, y]:
                sum_val += data[x, y]
                cnt += 1
            if not mask[x, y - i]:
                sum_val -= data[x, y - i]
                cnt -= 1
    return tmp_mask


def _run_sumthreshold(data, init_mask, eta, M, chi_i):
    """应用SumThreshold"""
    st_mask = init_mask.copy()
    for m, chi in zip(M, chi_i):
        chi = chi / eta
        if m == 1:
            st_mask = st_mask | (chi <= data)
        else:
            st_mask = _sumthreshold(data, st_mask, m, chi, *data.shape)
            st_mask = _sumthreshold(data.T, st_mask.T, m, chi, *data.T.shape).T
    return st_mask


@njit
def _median_1d(arr):
    """一维数组的中位数计算（Numba兼容）"""
    n = len(arr)
    sorted_arr = np.sort(arr)
    if n % 2 == 0:
        return (sorted_arr[n // 2 - 1] + sorted_arr[n // 2]) / 2
    else:
        return sorted_arr[n // 2]


@njit(parallel=True)
def compute_mad(data, axis=0):
    """手动实现按轴计算MAD（兼容Numba）"""
    if axis == 0:
        # 沿时间轴计算（每列）
        mad = np.zeros(data.shape[1])
        for j in prange(data.shape[1]):
            col = data[:, j]
            med = _median_1d(col)
            mad[j] = _median_1d(np.abs(col - med))
    else:
        # 沿频率轴计算（每行）
        mad = np.zeros(data.shape[0])
        for i in prange(data.shape[0]):
            row = data[i, :]
            med = _median_1d(row)
            mad[i] = _median_1d(np.abs(row - med))
    return mad


def mad_sumthreshold(data, chi_1=3.0, eta_i=[0.5, 0.65, 0.8, 1.0]):
    """
    MAD-SumThreshold实现：
    1. 手动计算时间和频率方向的MAD
    2. 动态生成基于MAD的阈值
    3. 应用SumThreshold迭代
    """
    # 计算时间和频率方向的MAD
    mad_time = compute_mad(data, axis=0)  # 时间轴MAD (shape: 1024,)
    mad_freq = compute_mad(data, axis=1)  # 频率轴MAD (shape: 4096,)

    # 动态阈值生成（基于MAD）
    # 修正：确保mad_freq和mad_time的维度正确
    threshold_map = chi_1 * (mad_freq[:, np.newaxis] * mad_time[np.newaxis, :]) / np.median(
        mad_freq[:, np.newaxis] * mad_time[np.newaxis, :])

    # 归一化数据并应用SumThreshold
    data_normalized = data / threshold_map
    chi_i = chi_1 / p ** np.log2(m)
    mask = np.full(data.shape, False)
    for eta in eta_i:
        mask = _run_sumthreshold(data_normalized, mask, eta, M, chi_i)
    return mask


def plot_subint(image, h, title, cmap):
    """绘图函数"""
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


if __name__ == '__main__':
    # 数据加载
    fname = r"F:/111/20220615/M107_swiftcalibration-M01_0001.fits"
    if not os.path.exists(fname):
        print(f"错误：文件 {fname} 不存在！")
        exit(1)

    sub = 0
    try:
        with fits.open(fname) as hdul:
            last_hdu = hdul[-1]
            h = last_hdu.header
            data_table = last_hdu.data[sub]
    except Exception as e:
        print(f"打开文件时出错：{e}")
        exit(1)

    data = data_table['DATA'][:, 0, :, 0]
    data = data.T[::-1]
    data = data.astype(np.float32)  # 转换为float32避免数值问题
    print(f"数据形状：{data.shape}")

    # 绘制原始图像
    plot_subint(data, h, 'Original Image', 'hot')

    # 运行MAD-SumThreshold
    print("Running MAD-SumThreshold...")
    start_time = time.time()
    mask = mad_sumthreshold(data, chi_1=20.85, eta_i=[0.5, 0.65, 0.8, 1.0])
    end_time = time.time()
    print(f"耗时: {end_time - start_time:.2f} 秒")

    # 绘制结果
    palette = copy(plt.cm.hot)
    palette.set_bad('cyan', 1.0)
    plot_subint(np.ma.array(data, mask=mask), h,
                'MAD-SumThreshold', palette)
    plt.show()