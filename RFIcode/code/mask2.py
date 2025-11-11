import astropy
from astropy.io import fits
import numpy as np
import os
from copy import copy
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from mitigation import arpls_mask, st_mask, get_sm_kwargs, get_di_kwargs
import time  # 新增计时模块

def plot_subint(image, h, title, cmap):
    m, n = image.data.shape
    plt.figure()
    plt.imshow(image, aspect='auto', cmap=cmap)

    # 设置X轴（时间）
    plt.xticks(np.arange(0, n, n // 5),
               np.round(np.arange(0, h['TBIN'] * (n + 1), h['TBIN'] * n / 5), decimals=2))

    # 设置Y轴（频率）：动态匹配刻度和标签数量
    freq_start = 1600
    freq_end = 0
    num_ticks = 6  # 自定义刻度数量

    # 确保标签数量与刻度数量一致
    plt.yticks(np.linspace(0, m - 1, num_ticks),
               np.linspace(freq_start, freq_end, num_ticks).astype(int))

    plt.title(title)
    plt.xlabel('Time (s)')
    plt.ylabel('Frequency (MHz)')

if __name__ == '__main__':
    fname = r"F:\111\20220615\M107_swiftcalibration-M01_0001.fits"

    # 验证文件存在性
    if not os.path.exists(fname):
        print(f"错误：文件 {fname} 不存在，请检查路径！")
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

    # 提取数据
    data = data_table['DATA'][:, 0, :, 0]
    data = data.T[::-1]

    # 打印数据形状用于调试
    print(f"数据形状：{data.shape}")

    plot_subint(data, h, 'Original image', 'hot')

    # 测量ArPLS-ST算法执行时间
    print('RFI flagging based on ArPLS-ST...')
    start_time = time.time()  # 开始计时
    mask1 = arpls_mask(data)
    end_time = time.time()    # 结束计时
    arpls_time = end_time - start_time
    print(f'ArPLS-ST 耗时: {arpls_time:.4f} 秒')

    palette = copy(plt.cm.hot)
    palette.set_bad('cyan', 1.0)
    plot_subint(np.ma.array(data, mask=mask1), h, f'ArPLS-ST', palette)

    # 测量SumThreshold算法执行时间
    print('RFI flagging based on SumThreshold...')
    start_time = time.time()  # 开始计时
    mask2 = st_mask(data, chi_1=170, sm_kwargs=get_sm_kwargs(40, 20, 5, 10), di_kwargs=get_di_kwargs(1, 1))
    end_time = time.time()    # 结束计时
    sum_time = end_time - start_time
    print(f'SumThreshold 耗时: {sum_time:.4f} 秒')

    plot_subint(np.ma.array(data, mask=mask2), h, f'SumThreshold', palette)

    # 打印总耗时对比
    print(f"\n对比:")
    print(f"ArPLS-ST 耗时: {arpls_time:.4f} 秒")
    print(f"SumThreshold 耗时: {sum_time:.4f} 秒")
    print(f"ArPLS-ST 比 SumThreshold {'慢' if arpls_time > sum_time else '快'}: {abs(arpls_time - sum_time):.4f} 秒")

    plt.show()