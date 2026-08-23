import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import control

def fit_tf(excel_file, plot=True, sheet_name=0, order=1):
    """
    从Excel频域数据拟合传递函数
    
    Parameters
    ----------
    excel_file : str
        Excel文件路径，例如 'data.xlsx'
    plot : bool, optional
        是否绘制拟合对比图，默认为 True
    sheet_name : str or int, optional
        Excel工作表名称或索引，默认为 0 (第一个工作表)
    order : int, optional
        系统阶数，目前仅支持 1 (一阶系统)，默认为 1
    
    Returns
    -------
    tf_fit : control.TransferFunction
        拟合得到的传递函数对象
    params : dict
        拟合参数，包含 K, tau, fc 等
    """
    
    # --- 1. 读取Excel数据 ---
    try:
        df = pd.read_excel(excel_file, sheet_name=sheet_name)
        print(f"成功读取文件: {excel_file}")
    except Exception as e:
        print(f"读取文件失败: {e}")
        return None, None
    
    # 提取数据（第一列为频率，第二列为幅值，第三列为相位）
    freq_hz = df.iloc[:, 0].values
    mag_db = df.iloc[:, 1].values
    phase_deg = df.iloc[:, 2].values
    
    # 将幅值从dB转换为线性值
    mag_lin = 10 ** (mag_db / 20)
    
    # 将相位从度转换为弧度
    phase_rad = np.deg2rad(phase_deg)
    
    # 构建复数频率响应
    freq_rad = 2 * np.pi * freq_hz
    H = mag_lin * np.exp(1j * phase_rad)
    
    print(f"成功加载 {len(freq_hz)} 个频率点的数据")
    print(f"频率范围: {freq_hz[0]:.2f} Hz ~ {freq_hz[-1]:.2f} Hz")
    
    # --- 2. 定义一阶系统传递函数模型 ---
    def first_order_response(params, omega):
        K, tau = params
        s = 1j * omega
        H_fit = K / (tau * s + 1)
        return H_fit
    
    def cost_function(params, omega, H_data):
        K, tau = params
        
        if K <= 0 or tau <= 0:
            return 1e10
        
        H_fit = first_order_response(params, omega)
        
        mag_fit = np.abs(H_fit)
        mag_data = np.abs(H_data)
        mag_error = np.mean((np.log(mag_fit + 1e-10) - np.log(mag_data + 1e-10))**2)
        
        phase_fit = np.angle(H_fit)
        phase_data = np.angle(H_data)
        phase_error = np.mean(np.angle(np.exp(1j * (phase_fit - phase_data)))**2)
        
        return mag_error + 0.5 * phase_error
    
    # --- 3. 执行拟合 ---
    K_init = np.abs(H[0])
    
    mag_target_db = mag_db[0] - 3
    idx_cutoff = np.argmin(np.abs(mag_db - mag_target_db))
    if idx_cutoff > 0:
        f_cutoff_guess = freq_hz[idx_cutoff]
    else:
        f_cutoff_guess = freq_hz[len(freq_hz)//2]
    
    tau_init = 1 / (2 * np.pi * f_cutoff_guess)
    initial_guess = [K_init, tau_init]
    print(f"\n初始猜测值: K={K_init:.3f}, tau={tau_init:.6f} s (fc≈{f_cutoff_guess:.2f} Hz)")
    
    bounds = [(0, None), (0, None)]
    
    result = minimize(cost_function, initial_guess, args=(freq_rad, H), 
                      method='L-BFGS-B', bounds=bounds, options={'maxiter': 5000})
    
    if result.success:
        K_fit, tau_fit = result.x
        fc_fit = 1 / (2 * np.pi * tau_fit)
        print(f"\n拟合成功！迭代次数: {result.nit}")
        print(f"拟合结果:")
        print(f"  K = {K_fit:.4f}")
        print(f"  τ = {tau_fit:.6f} s")
        print(f"  截止频率 fc = {fc_fit:.2f} Hz")
    else:
        print(f"拟合失败: {result.message}")
        K_fit, tau_fit = initial_guess
        fc_fit = 1 / (2 * np.pi * tau_fit)
    
    # --- 4. 构建拟合的传递函数 ---
    s = control.TransferFunction.s
    tf_fit = K_fit / (tau_fit * s + 1)
    print(f"\n拟合得到的传递函数:")
    print(tf_fit)
    
    # --- 5. 验证：计算拟合曲线的频响 ---
    H_fit = first_order_response([K_fit, tau_fit], freq_rad)
    mag_fit_db = 20 * np.log10(np.abs(H_fit))
    phase_fit_deg = np.rad2deg(np.angle(H_fit))
    
    # --- 6. 计算拟合误差 ---
    mag_error_db = np.mean((mag_db - mag_fit_db)**2)
    phase_error_deg = np.mean((phase_deg - phase_fit_deg)**2)
    print(f"\n均方误差 (MSE):")
    print(f"  幅值: {mag_error_db:.4f} dB²")
    print(f"  相位: {phase_error_deg:.4f} deg²")
    
    # --- 7. 打印一阶系统的特征参数 ---
    print("\n" + "="*50)
    print("一阶系统特征参数:")
    print("="*50)
    print(f"  直流增益 (DC Gain): {K_fit:.4f}")
    print(f"  时间常数 (Time Constant): {tau_fit*1000:.3f} ms")
    print(f"  截止频率 (Cutoff Frequency): {fc_fit:.2f} Hz")
    print(f"  截止角频率 (Cutoff Angular Freq): {2*np.pi*fc_fit:.2f} rad/s")
    
    # --- 8. 绘图对比 ---
    if plot:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
        
        # 幅值图
        ax1.semilogx(freq_hz, mag_db, 'bo', markersize=4, label='Measured Data')
        ax1.semilogx(freq_hz, mag_fit_db, 'r-', linewidth=2, 
                     label=f'Fitted: G(s)={K_fit:.2f}/({tau_fit:.4f}s+1)')
        ax1.grid(True, which='both', linestyle='--', alpha=0.7)
        ax1.set_xlabel('Frequency (Hz)')
        ax1.set_ylabel('Magnitude (dB)')
        ax1.set_title('Magnitude Response Comparison (1st Order Fitting)')
        ax1.axvline(x=fc_fit, color='g', linestyle='--', alpha=0.5, label=f'fc={fc_fit:.1f}Hz')
        ax1.legend()
        
        # 相位图
        ax2.semilogx(freq_hz, phase_deg, 'bo', markersize=4, label='Measured Data')
        ax2.semilogx(freq_hz, phase_fit_deg, 'r-', linewidth=2, label='Fitted Result')
        ax2.grid(True, which='both', linestyle='--', alpha=0.7)
        ax2.set_xlabel('Frequency (Hz)')
        ax2.set_ylabel('Phase (deg)')
        ax2.set_title('Phase Response Comparison')
        ax2.axhline(y=-45, color='g', linestyle='--', alpha=0.5, label='-45°')
        ax2.axvline(x=fc_fit, color='g', linestyle='--', alpha=0.5)
        ax2.legend()
        
        plt.tight_layout()
        plt.show()
    
    # 返回传递函数和参数
    params = {
        'K': K_fit,
        'tau': tau_fit,
        'fc': fc_fit,
        'wn': 2 * np.pi * fc_fit,
        'mag_error': mag_error_db,
        'phase_error': phase_error_deg
    }
    
    return tf_fit, params