import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from IPython import display
import typing as t
import pandas as pd
from collections.abc import Sequence
from PIL import Image
import math



def use_svg_display():  #@save
    """使用svg格式在Jupyter中显示绘图"""
    from matplotlib_inline import backend_inline
    backend_inline.set_matplotlib_formats('svg')


def set_figsize(figsize=(3.5, 2.5)):
    """设置matplotlib的图表大小"""
    use_svg_display()
    plt.rcParams['figure.figsize'] = figsize
    

def set_axes(axes, xlabel, ylabel, xlim, ylim, xscale, yscale, legend):
    """设置matplotlib的轴"""
    axes.set_xlabel(xlabel)
    axes.set_ylabel(ylabel)
    axes.set_xscale(xscale)
    axes.set_yscale(yscale)
    axes.set_xlim(xlim)
    axes.set_ylim(ylim)
    if legend:
        axes.legend(legend)
    axes.grid()


def plot(X, Y=None, xlabel=None, ylabel=None, legend=None, xlim=None,
         ylim=None, xscale='linear', yscale='linear',
         fmts=('-', 'm--', 'g-.', 'r:'), figsize=(3.5, 2.5), axes=None):
    """绘制数据点"""
    if legend is None:
        legend = []

    set_figsize(figsize)
    axes = axes if axes else plt.gca()

    # 如果X有一个轴，输出True
    def has_one_axis(X):
        return (hasattr(X, "ndim") and X.ndim == 1 or isinstance(X, list)
                and not hasattr(X[0], "__len__"))

    if has_one_axis(X):
        X = [X]
    if Y is None:
        X, Y = [[]] * len(X), X
    elif has_one_axis(Y):
        Y = [Y]
    if len(X) != len(Y):
        X = X * len(Y)
    axes.cla()
    for x, y, fmt in zip(X, Y, fmts):
        if len(x):
            axes.plot(x, y, fmt)
        else:
            axes.plot(y, fmt)
    set_axes(axes, xlabel, ylabel, xlim, ylim, xscale, yscale, legend)


class Animator:  #@save
    """在动画中绘制数据"""
    def __init__(self, xlabel=None, ylabel=None, legend=None, xlim=None,
                 ylim=None, xscale='linear', yscale='linear',
                 fmts=('-', 'm--', 'g-.', 'r:'), nrows=1, ncols=1,
                 figsize=(3.5, 2.5)):
        # 增量地绘制多条线
        if legend is None:
            legend = []
        use_svg_display()
        self.fig, self.axes = plt.subplots(nrows, ncols, figsize=figsize)
        if nrows * ncols == 1:
            self.axes = [self.axes, ]
        # 使用lambda函数捕获参数
        self.config_axes = lambda: set_axes(
            self.axes[0], xlabel, ylabel, xlim, ylim, xscale, yscale, legend)
        self.X, self.Y, self.fmts = None, None, fmts

    def add(self, x, y):
        # 向图表中添加多个数据点
        if not hasattr(y, "__len__"):
            y = [y]
        n = len(y)
        if not hasattr(x, "__len__"):
            x = [x] * n
        if not self.X:
            self.X = [[] for _ in range(n)]
        if not self.Y:
            self.Y = [[] for _ in range(n)]
        for i, (a, b) in enumerate(zip(x, y)):
            if a is not None and b is not None:
                self.X[i].append(a)
                self.Y[i].append(b)
        self.axes[0].cla()
        for x, y, fmt in zip(self.X, self.Y, self.fmts):
            self.axes[0].plot(x, y, fmt)
        self.config_axes()
        display.display(self.fig)
        display.clear_output(wait=True)


def show_heatmaps(matrices, xlabel, ylabel, titles=None, figsize=(2.5, 2.5), cmap='Reds'):
    """Show heatmaps of matrices."""
    use_svg_display()
    num_rows, num_cols = matrices.shape[0], matrices.shape[1]
    fig, axes = plt.subplots(num_rows, num_cols, figsize=figsize, sharex=True, sharey=True, squeeze=False)
    for i, (row_axes, row_matrices) in enumerate(zip(axes, matrices)):
        for j, (ax, matrix) in enumerate(zip(row_axes, row_matrices)):
            pcm = ax.imshow(matrix.detach().numpy(), cmap=cmap)
            if i == num_rows - 1:
                ax.set_xlabel(xlabel)
            if j == 0:
                ax.set_ylabel(ylabel)
            if titles:
                ax.set_title(titles[j])
    fig.colorbar(pcm, ax=axes, shrink=0.6)


def show_images(
    images: torch.Tensor | np.ndarray | Sequence,
    labels: Sequence | torch.Tensor | np.ndarray | pd.DataFrame | None = None,
    grid: tuple[int, int] | None = None,
    *,
    scale: float = 3.0,
    fontsize: float = 8,
    show: bool = True,
) -> tuple[Figure, np.ndarray]:
    """
    以网格形式展示一批图像及其对应的标签。

    Args:
        images:
            待展示的图像，支持以下输入格式：

            - torch.Tensor: (N, C, H, W) 或 (N, H, W)
            - np.ndarray: (N, H, W, C) 或 (N, H, W)
            - Sequence: 由 torch.Tensor、np.ndarray 或 PIL.Image 组成的序列

            单张 Tensor 图像采用 (C, H, W) 或 (H, W) 格式。
            单张 NumPy 图像采用 (H, W, C) 或 (H, W) 格式。
            PIL 输入交由 NumPy 转换。

            支持的通道数为 1、3、4，分别对应灰度图、RGB 和 RGBA。

            像素值范围应为：
                - 浮点数：[0, 1] 或 [0, 255]
                - 整数：[0, 255]

        labels:
            每张图像对应的标签，长度必须与图像数量一致。

            - Sequence: 每个元素作为对应图像的标题
            - torch.Tensor: shape 为 (N,) 或 (N, ...)
            - np.ndarray: shape 为 (N,) 或 (N, ...)
            - pd.DataFrame: shape 为 (N, num_labels)，列名作为标签名
            - None: 使用从 1 开始的图像序号作为标题

        grid:
            网格布局 (num_rows, num_cols)。
            为 None 时自动计算接近正方形的布局。
            如果网格容量小于图像数量，仅展示前 num_rows * num_cols 张。

        scale:
            每个子图的尺寸系数，单位为英寸。

        fontsize:
            子图标题的字体大小。

        show:
            是否立即调用 plt.show()。

    Returns:
        fig:
            Matplotlib Figure 对象。

        axes:
            一维 NumPy 数组，包含所有实际展示图像的 Axes 对象。

    Raises:
        ValueError:
            图像为空、形状错误、标签长度不匹配或布局参数不合法。

        TypeError:
            输入图像类型不受支持。
    """

    # -------------------- 1. 检查输入: images类型必须是 tensor/ndarray 或 Sequence(非str/bytes) --------------------
    if isinstance(images, (torch.Tensor, np.ndarray)):
        if images.ndim not in (3, 4):
            raise ValueError(
                f"Expected a 3D or 4D image batch, "
                f"but got shape {tuple(images.shape)}."
            )
    elif not isinstance(images, Sequence) or isinstance(images, (str, bytes)):
        raise TypeError(
            f"Unsupported images type: {type(images).__name__}."
        )

    n = len(images)

    if n == 0:
        raise ValueError("images must not be empty.")

    if labels is not None and len(labels) != n:
        raise ValueError(
            f"The number of labels ({len(labels)}) "
            f"must match the number of images ({n})."
        )

    if scale <= 0:
        raise ValueError("scale must be positive.")

    # -------------------- 2. 计算网格布局 --------------------
    if grid is None:
        num_cols = math.ceil(math.sqrt(n))
        num_rows = math.ceil(n / num_cols)
    else:
        num_rows, num_cols = grid

        if (
            not isinstance(num_rows, int)
            or not isinstance(num_cols, int)
            or num_rows <= 0
            or num_cols <= 0
        ):
            raise ValueError(
                "grid must contain two positive integers."
            )

    capacity = num_rows * num_cols
    num_images = min(n, capacity)

    # -------------------- 3. 转换 Tensor --------------------
    # 对于 batch Tensor，提前将需要展示的图像一次性转移到 CPU，避免在循环中产生多次小规模 GPU -> CPU 传输。
    if isinstance(images, torch.Tensor):
        images = images[:num_images].detach().cpu()

    if isinstance(labels, torch.Tensor):
        labels = labels[:num_images].detach().cpu().tolist()

    # -------------------- 4. 创建画布 --------------------
    fig, axes = plt.subplots(
        num_rows,
        num_cols,
        figsize=(num_cols * scale, num_rows * scale),
        squeeze=False,
    )

    axes = axes.ravel()

    # -------------------- 5. 绘制图像 --------------------
    for i in range(num_images):
        ax = axes[i]
        img = images[i]

        # 对于单张 png/jpg 格式的图像数据, 不同库有不同的惯例:
        # torchvision图像解码/torchvision.transforms.toTensor  --> (C, H, W)
        # PIL/OpenCV.imread/Matplotlib.imshow  -->  (H, W, C)
        # ----> 统一转换成 (H, W, C) 的 numpy array 再用 imshow 展示

        # Tensor: CHW(torch布局) -> HWC(np布局)
        if isinstance(img, torch.Tensor):
            # 兼容 Sequence[Tensor] 输入（有时候不同图像的分辨率不同，无法成批）
            # 若 images 本身是 batch Tensor，此处 img 已位于 CPU，再次调用 cpu() 不会产生数据复制或设备间传输。
            img = img.detach().cpu()

            # 按 torchvision 图像惯例，将 CHW 转为 HWC。
            # permute 仅调整逻辑维度及 stride，不复制底层数据。
            if img.ndim == 3:
                img = img.permute(1, 2, 0)

            # NumPy 对 bfloat16 的支持有限。
            if img.dtype == torch.bfloat16:
                img = img.float()
            
            img = img.numpy()
        elif isinstance(img, Image.Image):
            # 普通 RGB/RGBA PIL 图像转换后已经是 HWC 布局。
            img = np.asarray(img)

        elif not isinstance(img, np.ndarray):
            raise TypeError(
                f"Unsupported image type at index {i}: "
                f"{type(img).__name__}."
            )

        # 检查图像维度和通道数
        if img.ndim == 3:
            channels = img.shape[-1]

            if channels == 1:
                img = img.squeeze(-1)
            elif channels not in (3, 4):
                raise ValueError(
                    f"Unsupported number of channels at index {i}: "
                    f"{channels}."
                )

        elif img.ndim != 2:
            raise ValueError(
                f"Invalid image shape at index {i}: {img.shape}."
            )

        # 处理像素值范围
        if np.issubdtype(img.dtype, np.floating):
            img = img.astype(np.float32, copy=False)
            if img.max() > 1.0:
                img = img / 255.0
            img = np.clip(img, 0.0, 1.0)
        elif np.issubdtype(img.dtype, np.integer):
            img = np.clip(img, 0, 255).astype(np.uint8)

        # 绘制灰度图或彩色图
        if img.ndim == 2:
            vmax = 255 if img.dtype == np.uint8 else 1.0
            ax.imshow(
                img,
                cmap="gray",
                vmin=0,
                vmax=vmax,
            )
        else:
            ax.imshow(img)

        ax.set_axis_off()

        # -------------------- 6. 设置标题 --------------------
        if isinstance(labels, pd.DataFrame):
            row = labels.iloc[i]
            title = "\n".join(
                f"{name}: {value}"
                for name, value in row.items()
            )
        elif labels is not None:
            title = str(labels[i])
        else:
            title = str(i + 1)

        ax.set_title(title, fontsize=fontsize)

    # -------------------- 7. 清除多余子图 --------------------
    for ax in axes[num_images:]:
        fig.delaxes(ax)

    axes = axes[:num_images]
    fig.tight_layout()
    if show:
        plt.show()

    return fig, axes