import pandas as pd
from Environment import StockTradingEnv_test
from PPO_LSTM import PPO_LSTM
from PPO_GRU import PPO_GRU
from PPO_transformer import PPO_transformer
import numpy as np
import matplotlib.pyplot as plt
import mplfinance as mpf
import os
from datetime import datetime
import torch
import random


tic = 'DJI'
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

# Turtle策略实现
def turtle_trading_strategy(data, initial_capital=1000000, short_window=20, long_window=55):
    """
    Turtle交易策略实现
    :param data: 包含日期和价格数据的DataFrame
    :param initial_capital: 初始资金
    :param short_window: 短期窗口
    :param long_window: 长期窗口
    :return: 资金曲线
    """
    data = data.copy()
    
    # 计算短期和长期的移动平均线
    data['short_ma'] = data['close'].rolling(short_window).mean()
    data['long_ma'] = data['close'].rolling(long_window).mean()
    
    # 初始化变量
    capital = initial_capital
    position = 0  # 持仓数量
    capital_curve = [capital]
    
    # 跳过前long_window个数据，确保有足够的历史数据计算均线
    for i in range(long_window, len(data)):
        current_price = data.iloc[i]['close']
        
        # 如果没有持仓
        if position == 0:
            # 如果短期均线大于长期均线，买入
            if data.iloc[i]['short_ma'] > data.iloc[i]['long_ma']:
                # 计算可买入的股票数量
                position = capital // current_price
                capital -= position * current_price
        else:
            # 如果短期均线小于长期均线，卖出
            if data.iloc[i]['short_ma'] < data.iloc[i]['long_ma']:
                capital += position * current_price
                position = 0
        
        # 计算当前资产总值
        current_value = capital + position * current_price
        capital_curve.append(current_value)
    
    # 前long_window个数据的金额为initial_capital
    return [initial_capital] * (long_window-1) + capital_curve

# 记录初始资金用于buy and hold策略和turtle策略
start_date = "2023-01-01"
end_date = "2025-05-01"
test_start_date = start_date
test_end_date = end_date

buy_and_hold_data = full_data[(full_data['date'] >= start_date) & (full_data['date'] <= end_date)].copy()
buy_price = buy_and_hold_data.iloc[0, 2]
shares = initial_amount//buy_price
cash = initial_amount - buy_price*shares
buy_and_hold_asset = cash + shares * buy_and_hold_data['close']

# 计算Turtle策略资金曲线
turtle_asset = turtle_trading_strategy(buy_and_hold_data, initial_amount)

# 存储每个模型的资金曲线和日期
model_results = {}
model_dates = {}
model_actions = {}  # 存储每个模型在每个时间点的动作

# 对每个模型进行测试
for i, model in enumerate(models):
    model_name = model_names[i]
    print(f"\n测试模型: {model_name} 在时间段: {test_start_date} 到 {test_end_date}")
    
    # 加载模型
    checkpoint_path = f"./log/{tic}_{model_name}/model_17_22/models/model_final.pth"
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

# 集成模型测试
print("\n测试集成模型 (投票机制)")

# 准备测试数据
test_start_idx = full_test_data[full_test_data['date'] >= test_start_date].index[0]
test_data = full_test_data.iloc[test_start_idx-30:full_test_data[full_test_data['date'] <= test_end_date].index[-1] + 1].copy()
test_data.reset_index(inplace=True, drop=True)

# 初始化环境
env = StockTradingEnv_test(df=test_data, state_space=state_space, initial_amount=initial_amount)

# 加载所有模型
ppo_agents = []
for i, model in enumerate(models):
    model_name = model_names[i]
    checkpoint_path = f"./log/{tic}_{model_name}/model_17_22/models/model_final.pth"
    if os.path.exists(checkpoint_path):
        ppo_agent = model(state_space, action_dim, lr_rnn, lr_actor, lr_critic, gamma, K_epochs, eps_clip)
        ppo_agent.load(checkpoint_path)
        ppo_agent.policy_old.eval()
        ppo_agent.policy.eval()
        ppo_agents.append(ppo_agent)

# 测试变量
ensemble_balance_list = [initial_amount]  # 初始资金
ensemble_dates = [test_data.iloc[0]['date']]  # 初始日期
ensemble_actions = []  # 记录集成模型的动作
day = 0

# 运行集成模型测试
while day <= len(test_data) - 2:
    state = env.reset()
    done = False
    
    while not done:
        mask = env.action_mask()
        
        # 收集所有模型的动作
        votes = []
        for agent in ppo_agents:
            action = agent.select_action(state, mask, device, False)
            votes.append(action.item() if isinstance(action, torch.Tensor) else action)
        
        # 投票决定最终动作
        final_action = max(set(votes), key=votes.count)  # 选择出现次数最多的动作
        ensemble_actions.append(final_action)
        
        state, trades, done, balance, day = env.step(final_action)
        
        if day < len(test_data):
            ensemble_balance_list.append(balance+initial_amount)
            ensemble_dates.append(test_data.iloc[day]['date'])

print(f"集成模型测试完成，最终资产: {ensemble_balance_list[-1]}")

# 绘制所有模型的资金曲线对比图
plt.figure(figsize=(16, 8))

# 绘制各个策略的资金曲线
plt.figure(figsize=(12, 6))
price_data = full_data[(full_data['date'] >= start_date) & (full_data['date'] <= end_date)]

# 绘制Buy and Hold策略
plt.plot(price_data['date'], buy_and_hold_asset, label='BH', color='blue', linestyle='--')

# 绘制Turtle策略
plt.plot(price_data['date'], turtle_asset, label='Turtle', color='purple', linestyle='-.')

# 绘制每个模型的资金曲线
colors = ['red', 'green', 'orange', 'cyan']
for i, model_name in enumerate(model_names):
    if model_name in model_results:
        plt.plot(model_dates[model_name], model_results[model_name], label=model_name, color=colors[i])

# 绘制集成模型的资金曲线
plt.plot(ensemble_dates, ensemble_balance_list, label='Ensemble', color='black', linewidth=2)

plt.xlabel('date')
plt.ylabel('asset')
plt.title(f'{tic}: ({start_date} to {end_date})')
plt.legend()
plt.grid(True)
plt.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.show()

# 计算并打印每个模型的最终收益率
print(f"\n====== 测试结果汇总 ({start_date} 到 {end_date}) ======")
print(f"初始资金: {initial_amount}")

# Buy and Hold策略收益率
bh_final_return = (buy_and_hold_asset.iloc[-1] - initial_amount) / initial_amount * 100
print(f"buy and hold策略最终资产: {buy_and_hold_asset.iloc[-1]:.2f}, 收益率: {bh_final_return:.2f}%")

# Turtle策略收益率
turtle_final_return = (turtle_asset[-1] - initial_amount) / initial_amount * 100
print(f"turtle策略最终资产: {turtle_asset[-1]:.2f}, 收益率: {turtle_final_return:.2f}%")

# 各模型收益率
for model_name in model_names:
    if model_name in model_results:
        model_final_return = (model_results[model_name][-1] - initial_amount) / initial_amount * 100
        print(f"{model_name}策略最终资产: {model_results[model_name][-1]:.2f}, 收益率: {model_final_return:.2f}%")

# 集成模型收益率
ensemble_final_return = (ensemble_balance_list[-1] - initial_amount) / initial_amount * 100
print(f"集成策略最终资产: {ensemble_balance_list[-1]:.2f}, 收益率: {ensemble_final_return:.2f}%")

print("============================================================================================")