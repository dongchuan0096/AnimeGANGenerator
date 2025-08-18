import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch

# --- 1. 全局样式和配置 ---

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 定义颜色映射
COLOR_MAP = {
    'input': '#FFDDC1',
    'conv': '#C1E1FF',
    'activation': '#D4EDDA',
    'bn_act': '#F5C6CB',
    'output': '#FFFACD',
}

# --- 2. 可重用的绘图函数 (无需修改) ---

def draw_network(ax, title, layers_data):
    """
    根据层定义自动绘制一个从左到右的线性网络架构图。
    支持为每个层指定不同的宽度。
    """
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    ax.axis('off')

    # 定义布局参数 (微调以适应更多文字)
    default_box_width = 2.8  # 默认宽度
    box_height = 2.4         # 高度
    h_gap = 0.8              # 水平间距
    y_pos = 3.0
    current_x = 1.0

    for i, layer in enumerate(layers_data):
        box_width = layer.get('width', default_box_width)
        rect = FancyBboxPatch(
            (current_x, y_pos - box_height / 2),
            box_width, box_height,
            boxstyle="round,pad=0.1,rounding_size=0.1",
            facecolor=COLOR_MAP.get(layer['type'], '#E0E0E0'),
            edgecolor='black',
            linewidth=1.5
        )
        ax.add_patch(rect)
        ax.text(current_x + box_width / 2, y_pos, layer['name'],
                ha='center', va='center', fontsize=9.5, fontweight='bold',
                wrap=True, linespacing=1.4)
        if i > 0:
            prev_box_width = layers_data[i-1].get('width', default_box_width)
            prev_center_x = (current_x - h_gap - prev_box_width) + prev_box_width / 2
            ax.annotate('',
                        xy=(current_x, y_pos),
                        xytext=(prev_center_x + prev_box_width/2, y_pos),
                        arrowprops=dict(arrowstyle='-|>', lw=2.5, color='#555555', mutation_scale=20))
        current_x += box_width + h_gap
    ax.set_xlim(0, current_x)
    ax.set_ylim(0, y_pos + box_height)


# --- 3. 定义模型层的数据 (已根据您的要求详细标注) ---

# 已知: nz = 100, ngf = 64
generator_layers = [
    {'name': '噪声输入 Z\n(100 x 1 x 1)', 'type': 'input', 'width': 2.2},
    {'name': 'ConvTranspose\n100 → 512 (ngf*8)\nk4, s1, p0\n输出: 512 x 4 x 4', 'type': 'conv'},
    {'name': 'BatchNorm\nReLU', 'type': 'bn_act', 'width': 2.0},
    {'name': 'ConvTranspose\n512 → 256 (ngf*4)\nk4, s2, p1\n输出: 256 x 8 x 8', 'type': 'conv'},
    {'name': 'BatchNorm\nReLU', 'type': 'bn_act', 'width': 2.0},
    {'name': 'ConvTranspose\n256 → 128 (ngf*2)\nk4, s2, p1\n输出: 128 x 16 x 16', 'type': 'conv'},
    {'name': 'BatchNorm\nReLU', 'type': 'bn_act', 'width': 2.0},
    {'name': 'ConvTranspose\n128 → 64 (ngf)\nk4, s2, p1\n输出: 64 x 32 x 32', 'type': 'conv'},
    {'name': 'BatchNorm\nReLU', 'type': 'bn_act', 'width': 2.0},
    {'name': 'ConvTranspose\n64 → 3\nk5, s3, p1', 'type': 'output'},
    {'name': '生成图像\n(3 x 96 x 96)\n+ Tanh', 'type': 'input', 'width': 2.2}
]

# 已知: ndf = 64
discriminator_layers = [
    {'name': '图像输入\n(3 x 96 x 96)', 'type': 'input', 'width': 2.2},
    {'name': 'Conv2d\n3 → 64 (ndf)\nk5, s3, p1\n输出: 64 x 32 x 32', 'type': 'conv'},
    {'name': 'LeakyReLU(0.2)', 'type': 'activation', 'width': 2.0},
    {'name': 'Conv2d\n64 → 128 (ndf*2)\nk4, s2, p1\n输出: 128 x 16 x 16', 'type': 'conv'},
    {'name': 'BatchNorm\nLeakyReLU(0.2)', 'type': 'bn_act', 'width': 2.2},
    {'name': 'Conv2d\n128 → 256 (ndf*4)\nk4, s2, p1\n输出: 256 x 8 x 8', 'type': 'conv'},
    {'name': 'BatchNorm\nLeakyReLU(0.2)', 'type': 'bn_act', 'width': 2.2},
    {'name': 'Conv2d\n256 → 512 (ndf*8)\nk4, s2, p1\n输出: 512 x 4 x 4', 'type': 'conv'},
    {'name': 'BatchNorm\nLeakyReLU(0.2)', 'type': 'bn_act', 'width': 2.2},
    {'name': 'Conv2d\n512 → 1\nk4, s1, p0', 'type': 'output'},
    {'name': '输出概率\n(1 x 1 x 1)\n+ Sigmoid', 'type': 'input', 'width': 2.2}
]

# --- 4. 主程序：创建图形并调用绘图函数 ---

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(22, 11)) # 增加了画布大小

draw_network(ax1, '生成器 (Generator)', generator_layers)
draw_network(ax2, '判别器 (Discriminator)', discriminator_layers)

legend_elements = [patches.Patch(color=color, label=label) for label, color in [
    ('输入/输出', COLOR_MAP['input']),
    ('卷积/转置卷积', COLOR_MAP['conv']),
    ('激活函数', COLOR_MAP['activation']),
    ('批归一化 + 激活', COLOR_MAP['bn_act']),
    ('最终输出层', COLOR_MAP['output'])
]]
fig.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(0.95, 0.98), fontsize=12, title="图例")

info_text = """关键参数:
• 噪声维度 (nz): 100
• 生成器特征基数 (ngf): 64
• 判别器特征基数 (ndf): 64
• 图像尺寸: 96×96×3
• 优化器: Adam (lr=2e-4, β1=0.5)"""

fig.text(0.05, 0.05, info_text, fontsize=12,
         bbox=dict(boxstyle="round,pad=0.5", facecolor='lightgoldenrodyellow', edgecolor='gray', lw=1))

plt.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])
plt.show()