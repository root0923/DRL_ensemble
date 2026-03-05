import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 定义股票列表（3行3列）
stocks = [
    ['600000.SH', '600941.SH', '600938.SH'],  # 第一行
    ['601111.SH', '600845.SH', '600588.SH'],  # 第二行
    ['600803.SH', '600760.SH', '600585.SH']   # 第三行
]

# 设置时间范围
start_date = '2023-01-01'
end_date = '2025-06-30'

# 创建3*3的子图
fig, axes = plt.subplots(
    3, 3,
    figsize=(22, 16),
    gridspec_kw={'hspace': 0.35, 'wspace': 0.25}
)
# fig.suptitle(f'股票收盘价趋势图 ({start_date} 至 {end_date})', fontsize=16, fontweight='bold')

# 颜色列表 - 每行使用不同颜色
row_colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # 蓝色、橙色、绿色

# 遍历每个股票
for i in range(3):
    for j in range(3):
        ax = axes[i, j]
            
        stock_code = stocks[i][j]
        
        try:
            # 读取数据
            file_path = f'dataset/full_data/{stock_code}.csv'
            df = pd.read_csv(file_path)
            
            # 转换日期格式
            df['date'] = pd.to_datetime(df['date'])
            
            # 筛选时间范围
            mask = (df['date'] >= start_date) & (df['date'] <= end_date)
            df_filtered = df.loc[mask]
            
            if len(df_filtered) > 0:
                # 绘制折线图 - 使用行颜色
                ax.plot(df_filtered['date'], df_filtered['close'], 
                       color=row_colors[i], linewidth=1.5, label=stock_code)
                
                # 设置x轴格式
                # ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
                # ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
                # plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

                ax.xaxis.set_major_locator(mdates.YearLocator())
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
                plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha='right')
                
                # 设置网格
                ax.grid(True, alpha=0.3)
                
                # # 设置y轴标签
                # ax.set_ylabel('收盘价', fontsize=12)
                
                # 添加图例
                ax.legend(loc='upper left', fontsize=16)
                
                # 设置y轴格式
                ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.1f}'))

                # 设置刻度字体大小
                ax.tick_params(axis='x', labelsize=16)
                ax.tick_params(axis='y', labelsize=16)

                if j == 0:
                    ax.set_ylabel('收盘价', fontsize=16)
                else:
                    ax.set_ylabel('')
                
            else:
                ax.text(0.5, 0.5, f'{stock_code}\n无数据', 
                       ha='center', va='center', transform=ax.transAxes,
                       fontsize=12, color='red')
                
        except FileNotFoundError:
            ax.text(0.5, 0.5, f'{stock_code}\n文件不存在', 
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=12, color='red')
        except Exception as e:
            ax.text(0.5, 0.5, f'{stock_code}\n读取错误', 
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=12, color='red')


# 调整布局
plt.tight_layout()
plt.subplots_adjust(top=0.95)



# 保存图片
plt.savefig('../figures/stock_price_trends.png', dpi=300, bbox_inches='tight')
print("图片已保存为 stock_price_trends.png")

# 显示图片
plt.show()
