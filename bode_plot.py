import numpy as np
import matplotlib.pyplot as plt
import control as ct
import math

def bode_plot(tf_dict, xlim=None, maglim=None, phlim=None):
    """
    绘制Bode图的自定义函数，支持多个传递函数叠加
    
    参数:
    tf_dict: 传递函数字典 {'标签': tf, ...} 或单个传递函数
             例如: {'G1': tf1, 'G2': tf2, 'G3': tf3}
    xlim: 频率范围 [fmin, fmax], 单位Hz (默认 [100, 100000])
    maglim: 幅值范围 [magmin, magmax], 单位dB (默认 [-40, 40])
    phlim: 相位范围 [phmin, phmax], 单位deg (默认 [-180, 0])
    
    返回:
    gm: 幅值裕度 (如果只有一个系统)
    pm: 相位裕度
    wcg: 相位穿越频率
    wcp: 增益穿越频率
    """
    # 1. 设置默认值
    if xlim is None:
        xlim = [100, 100000]
    if maglim is None:
        maglim = [-40, 40]
    if phlim is None:
        phlim = [-180, 0]
    
    # 2. 判断输入类型，统一转为字典
    if isinstance(tf_dict, dict):
        # 已经是字典，直接使用
        items = list(tf_dict.items())
    else:
        # 单个传递函数，用默认标签
        items = [('sys', tf_dict)]
    
    # 3. 生成频率点
    f_Hz = np.logspace(np.log10(xlim[0]), np.log10(xlim[1]), 500)
    f_omega = f_Hz * 2 * math.pi
    
    # 4. 绘制Bode图
    for label, tf_i in items:
        ct.bode_plot(tf_i, omega=f_omega, dB=True, deg=True, Hz=True, label=label)
    
    # 5. 设置坐标轴范围
    axes = plt.gcf().axes
    axes[0].set_ylim(maglim)
    axes[1].set_ylim(phlim)
    for ax in axes:
        ax.set_xlim(xlim)
        ax.grid(True)
        ax.legend()
    
    plt.suptitle('Bode')
    plt.show()
    
    # 6. 计算裕度（只返回最后一个系统的）
    if len(items) == 1:
        gm, pm, wcg, wcp = ct.margin(items[0][1])
        print(f"幅值裕度 (GM): {gm:.2f} dB")
        print(f"相位裕度 (PM): {pm:.2f} 度")
        print(f"增益穿越频率 (wcp): {wcp:.2f} rad/s ({wcp/(2*math.pi):.2f} Hz)")
        if not np.isnan(wcg):
            print(f"相位穿越频率 (wcg): {wcg:.2f} rad/s ({wcg/(2*math.pi):.2f} Hz)")
        return gm, pm, wcg, wcp
    else:
        print(f"共绘制 {len(items)} 个系统")
        return None