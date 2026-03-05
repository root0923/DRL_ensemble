import pandas as pd
from Environment import StockTradingEnv_test
from PPO_LSTM import PPO_LSTM
from PPO_GRU import PPO_GRU
from PPO_transformer import PPO_transformer
import numpy as np
import matplotlib.pyplot as plt
import os
import torch

# 设置matplotlib中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

tic = 'SENSEX'
window = 10

initial_amount = 1000000
short_window = 20
long_window = 55

state_space = (30, 8)
action_dim = 3

lr_rnn = 1e-3
lr_actor = 1e-3
lr_critic = 1e-3
gamma = 0.99
K_epochs = 5
eps_clip = 0.2
device = 'cpu'

# 预处理数据
full_test_data = pd.read_csv(f"./dataset/full_pre_data/{tic}.csv")
full_test_data["date"] = pd.to_datetime(full_test_data["date"], format="%Y-%m-%d")

# 原始数据
full_data = pd.read_csv(f"./dataset/full_data/{tic}.csv")
full_data["date"] = pd.to_datetime(full_data["date"], format="%Y-%m-%d")

models = [PPO_LSTM, PPO_GRU, PPO_transformer]
model_names = ["LSTM", "GRU", "transformer"]

# Buy and Hold策略实现
def buy_and_hold_strategy(data, initial_capital=1000000):
    """
    Buy and Hold策略实现
    :param data: 包含日期和价格数据的DataFrame
    :param initial_capital: 初始资金
    :return: 资金曲线
    """
    data = data.copy()
    
    # 在第一个交易日买入
    first_price = data.iloc[0]['close']
    shares = initial_capital // first_price
    cash = initial_capital - shares * first_price
    
    # 计算每日资产价值
    capital_curve = []
    for i in range(len(data)):
        current_price = data.iloc[i]['close']
        current_value = cash + shares * current_price
        capital_curve.append(current_value)
    
    return capital_curve

# 计算策略评估指标
def calculate_metrics(asset_values, dates):
    """
    计算策略的各项评估指标
    :param asset_values: 资产价值列表或Series
    :param dates: 对应的日期列表或Series
    :return: 收益率、年化收益率、最大回撤、夏普比率
    """
    if not isinstance(dates, list):
        dates = dates.to_list()
    # 转换为numpy数组以便计算
    if isinstance(asset_values, pd.Series):
        asset_values = asset_values.values
    
    # 计算总收益率
    total_return = (asset_values[-1] - asset_values[0]) / asset_values[0] * 100
    
    # 计算年化收益率
    if isinstance(dates[0], pd.Timestamp):
        start_date = dates[0]
        end_date = dates[-1]
    else:
        start_date = pd.to_datetime(dates[0])
        end_date = pd.to_datetime(dates[-1])
    
    years = (end_date - start_date).days / 365.25
    annual_return = ((1 + total_return/100) ** (1/years) - 1) * 100
    
    # 计算最大回撤
    max_drawdown = 0
    peak = asset_values[0]
    
    for value in asset_values:
        if value > peak:
            peak = value
        drawdown = (peak - value) / peak * 100
        if drawdown > max_drawdown:
            max_drawdown = drawdown
    
    # 计算每日收益率
    daily_returns = []
    for i in range(1, len(asset_values)):
        daily_return = (asset_values[i] - asset_values[i-1]) / asset_values[i-1]
        daily_returns.append(daily_return)
    
    # 计算夏普比率 (假设无风险利率为0)
    if len(daily_returns) > 0:
        mean_return = np.mean(daily_returns)
        std_return = np.std(daily_returns)
        if std_return != 0:
            sharpe_ratio = mean_return / std_return * np.sqrt(252)  # 假设一年有252个交易日
        else:
            sharpe_ratio = 0
    else:
        sharpe_ratio = 0
    
    return total_return, annual_return, max_drawdown, sharpe_ratio

# 记录初始资金用于buy and hold策略和turtle策略
start_date = "2023-01-01"
end_date = "2025-06-30"
test_start_date = start_date
test_end_date = end_date

buy_and_hold_data = full_data[(full_data['date'] >= start_date) & (full_data['date'] <= end_date)].copy()

# 计算Buy and Hold策略资金曲线
buy_and_hold_asset = buy_and_hold_strategy(buy_and_hold_data, initial_amount)

# 存储每个模型的资金曲线和日期
model_results = {}
model_dates = {}
model_actions = {}  # 存储每个模型在每个时间点的动作

# 对每个模型进行测试
for i, model in enumerate(models):
    model_name = model_names[i]
    print(f"\n测试模型: {model_name} 在时间段: {test_start_date} 到 {test_end_date}")
    
    # 加载模型
    checkpoint_path = f"./log/{tic}/{model_name}/model_17_22/models/model_final.pth"
    if not os.path.exists(checkpoint_path):
        print(f"模型文件不存在: {checkpoint_path}，跳过此测试")
        continue
    
    print("加载模型: " + checkpoint_path)
    
    # 准备测试数据
    test_start_idx = full_test_data[full_test_data['date'] >= test_start_date].index[0]
    test_data = full_test_data.iloc[test_start_idx-30:full_test_data[full_test_data['date'] <= test_end_date].index[-1] + 1].copy()
    test_data.reset_index(inplace=True, drop=True)
    
    print(f"测试数据范围: {test_data['date'].min()} 到 {test_data['date'].max()}, 共 {len(test_data)} 个交易日")
    print(f"实际测试范围: {test_start_date} 到 {test_end_date}")
    
    # 初始化环境和代理
    env = StockTradingEnv_test(df=test_data, state_space=state_space, initial_amount=initial_amount)
    ppo_agent = model(state_space, action_dim, lr_rnn, lr_actor, lr_critic, gamma, K_epochs, eps_clip)
    ppo_agent.load(checkpoint_path)
    
    # 设置为评估模式，关闭Dropout
    ppo_agent.policy_old.eval()
    ppo_agent.policy.eval()
    
    print("--------------------------------------------------------------------------------------------")
    
    # 测试变量
    balance_list = [initial_amount]  # 初始资金
    period_dates = [test_data.iloc[0]['date']]  # 初始日期
    actions_list = []  # 记录模型的动作
    day = 0
    
    # 运行测试
    while day <= len(test_data) - 2:
        state = env.reset()
        done = False
        
        while not done:
            mask = env.action_mask()
            action = ppo_agent.select_action(state, mask, device, False)
            actions_list.append(action.item() if isinstance(action, torch.Tensor) else action)
            state, trades, done, balance, day = env.step(action)
            
            if day < len(test_data):
                balance_list.append(balance+initial_amount)
                period_dates.append(test_data.iloc[day]['date'])
    
    # 存储结果
    model_results[model_name] = balance_list
    model_dates[model_name] = period_dates
    model_actions[model_name] = actions_list
    
    print(f"模型 {model_name} 测试完成，最终资产: {balance_list[-1]}")
    print("============================================================================================")

# 绘制不同集成模型的资金曲线对比图
plt.figure(figsize=(6, 8))

# 创建两个子图
plt.subplot(2, 1, 1)  # 左边子图
plt.plot(buy_and_hold_data['date'], buy_and_hold_data['close'], label='收盘价', color='blue', linestyle='-', linewidth=1)
plt.xlabel('日期')
plt.ylabel('收盘价')
plt.title(f'{tic}: 收盘价走势 ({start_date} 到 {end_date})')
plt.grid(True)
plt.tick_params(axis='x', rotation=45)
plt.legend()

plt.subplot(2, 1, 2)  # 右边子图
colors = ['#FF6B6B', 'green','#4ECDC4', '#45B7D1', '#96CEB4', '#F18F01']
# colors = ['red', 'green', 'blue', 'orange', 'purple', 'brown']
# linestyles = ['-', '--', '-.', ':', '-', '--']

# 绘制Buy and Hold策略的资金曲线
plt.plot(buy_and_hold_data['date'], buy_and_hold_asset, label='Buy and Hold策略', color=colors[0])

# 绘制各个模型的资金曲线
for i, model_name in enumerate(model_names):
    if model_name in model_results:
        plt.plot(model_dates[model_name], model_results[model_name], label=model_name, color=colors[i+2])

plt.xlabel('日期')
plt.ylabel('资产价值 (元)')
plt.title(f'{tic}: 不同策略资金曲线对比 ({start_date} 到 {end_date})')
plt.legend()
plt.grid(True)
plt.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.show()

# 计算并打印不同策略的评估指标
print(f"\n====== 不同策略结果对比 ({start_date} 到 {end_date}) ======")
print(f"初始资金: {initial_amount}")

# 创建结果表格
strategy_results_table = pd.DataFrame(columns=['Strategy', 'TR(%)', 'MDD(%)', 'SR'])

# 计算buy and hold策略的指标
turtle_return, turtle_annual, turtle_drawdown, turtle_sharpe = calculate_metrics(buy_and_hold_asset, buy_and_hold_data['date'])
strategy_results_table = pd.concat([strategy_results_table, pd.DataFrame({
    'Strategy': ['B&H'],
    'TR(%)': [f"{turtle_return:.2f}"],
    'MDD(%)': [f"{turtle_drawdown:.2f}"],
    'SR': [f"{turtle_sharpe:.2f}"]
})], ignore_index=True)

# 计算各个模型的指标
for model_name in model_names:
    if model_name in model_results:
        model_return, model_annual, model_drawdown, model_sharpe = calculate_metrics(model_results[model_name], model_dates[model_name])
        strategy_results_table = pd.concat([strategy_results_table, pd.DataFrame({
            'Strategy': [model_name],
            'TR(%)': [f"{model_return:.2f}"],
            'MDD(%)': [f"{model_drawdown:.2f}"],
            'SR': [f"{model_sharpe:.2f}"]
        })], ignore_index=True)


# 打印结果表格
print(strategy_results_table.to_string(index=False))
print("============================================================================================")