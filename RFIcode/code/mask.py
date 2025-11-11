import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from copy import copy


def load_labelme_data(json_path):
    """加载LabelMe标注数据和图像"""
    with open(json_path, 'r') as f:
        data = json.load(f)

    # 尝试加载图像（支持PNG/JPG）
    for ext in ['.png', '.jpg', '.jpeg']:
        image_path = json_path.replace('.json', ext)
        try:
            image = np.array(Image.open(image_path))
            break
        except FileNotFoundError:
            continue
    else:
        print(f"警告：未找到图像文件，将创建空白画布")
        if 'imageHeight' in data and 'imageWidth' in data:
            image = np.zeros((data['imageHeight'], data['imageWidth'], 3), dtype=np.uint8)
        else:
            raise ValueError("JSON中缺少imageHeight/imageWidth信息")

    # 提取矩形标注
    rectangles = []
    for shape in data['shapes']:
        if shape['shape_type'] == 'rectangle':
            x1, y1 = shape['points'][0]
            x2, y2 = shape['points'][1]
            rectangles.append({
                'label': shape['label'],
                'xmin': min(x1, x2),
                'ymin': min(y1, y2),
                'xmax': max(x1, x2),
                'ymax': max(y1, y2)
            })

    return image, rectangles


def create_rfi_mask(image_shape, rectangles):
    """根据标注创建RFI二值掩码"""
    mask = np.zeros(image_shape[:2], dtype=bool)
    for rect in rectangles:
        if 'rfi' in rect['label'].lower():  # 只处理RFI标注
            xmin, ymin = int(rect['xmin']), int(rect['ymin'])
            xmax, ymax = int(rect['xmax']), int(rect['ymax'])
            mask[ymin:ymax, xmin:xmax] = True
    return mask


def plot_mad_style(image, mask=None, freq_range=(1600, 0), time_range=(0, 1)):
    """MAD-SumThreshold风格绘图"""
    plt.figure(figsize=(15, 6))

    # 创建色图（仿MAD-SumThreshold的热力图样式）
    cmap = copy(plt.cm.hot)
    if mask is not None:
        cmap.set_bad('cyan', 1.0)  # RFI区域显示为青色
        image = np.ma.array(image, mask=mask)

    # 绘制图像
    plt.imshow(image,
               aspect='auto',
               cmap=cmap,
               interpolation='nearest',
               extent=[time_range[0], time_range[1], freq_range[0], freq_range[1]])

    # 设置坐标轴（仿射电望远镜数据格式）
    plt.xlabel('Time (s)')
    plt.ylabel('Frequency (MHz)')

    # 添加色标
    cbar = plt.colorbar()
    cbar.set_label('Intensity (RFI marked)')

    # 标题和网格
    plt.title('RFI Detection (MAD-SumThreshold Style)')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()


if __name__ == '__main__':
    # 输入文件路径
    json_path = r"F:\111\20220615\fitsImage\M107_swiftcalibration-M01_0001\M107_swiftcalibration-M01_0001_SubInt0_Pol1.json"

    try:
        # 加载数据
        print(f"正在处理: {json_path}")
        image, rectangles = load_labelme_data(json_path)
        rfi_mask = create_rfi_mask(image.shape, rectangles)

        # 打印标注信息
        print(f"\n图像尺寸: {image.shape}")
        print(f"发现 {len(rectangles)} 个标注（其中RFI: {np.sum(rfi_mask)} 像素）")

        # 设置频率和时间范围（根据实际情况调整）
        freq_range = (1600, 0)  # 假设频率从1600MHz到0MHz
        time_range = (0, image.shape[1] * 0.1)  # 假设每个像素0.1秒

        # MAD-SumThreshold风格绘图
        plot_mad_style(image, rfi_mask, freq_range, time_range)
        plt.show()

    except Exception as e:
        print(f"错误: {str(e)}")
        print("请检查：")
        print("1. 文件路径是否正确")
        print("2. JSON文件格式是否符合LabelMe标准")
        print("3. 图像文件是否存在（PNG/JPG格式）")