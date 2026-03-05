import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 中文显示
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

data = {
    'Market': ['Up', 'Up', 'Up',
               'Down', 'Down', 'Down',
               'Sideways', 'Sideways', 'Sideways'],
    'Stock': ['600000.SH', '600941.SH', '600938.SH',
              '601111.SH', '600845.SH', '600588.SH',
              '600803.SH', '600760.SH', '600585.SH'],
    'Agent-LSTM': [1, 1, 1, 1, 3, 4, 1, 3, 4],
    'Agent-GRU':  [1, 3, 1, 5, 3, 2, 4, 0, 1],
    'Agent-TE':   [4, 2, 4, 0, 0, 0, 1, 3, 1]
}

df = pd.DataFrame(data)
fig, axes = plt.subplots(1, 3, figsize=(12, 5), sharey=True)

markets = ['Up', 'Down', 'Sideways']
market_titles = ['上涨型市场', '下跌型市场', '震荡型市场']
models = ['Agent-LSTM', 'Agent-GRU', 'Agent-TE']
colors = ['#4ECDC4', '#45B7D1', '#F18F01']

bar_width = 0.15

for ax, market, title in zip(axes, markets, market_titles):
    sub_df = df[df['Market'] == market]
    x = np.arange(len(sub_df))

    for i, model in enumerate(models):
        ax.bar(
            x + i * bar_width,
            sub_df[model],
            width=bar_width,
            label=model,
            color=colors[i]
        )

    ax.set_xticks(x + bar_width)
    ax.set_xticklabels(sub_df['Stock'], fontsize=16, rotation=30)
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)

axes[0].set_ylabel('最高权重的次数', fontsize=16)

axes[0].legend(fontsize=14)

plt.tight_layout()
# plt.show()
plt.savefig(f'/Users/root1/Documents/swufe/graduate_paper/figures/tickers/cnt.png', dpi=500)