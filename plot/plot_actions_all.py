import pandas as pd
from Environment import StockTradingEnv_test
from PPO_LSTM import PPO_LSTM
from PPO_GRU import PPO_GRU
from PPO_transformer import PPO_transformer
import numpy as np
import matplotlib.pyplot as plt
import mplfinance as mpf
import os
import torch
import random

# 设置matplotlib中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 选择三个指数
indices = ['600941.SH', '601111.SH', '600760.SH']
index_titles = ['(a) 600941.SH', '(b) 601111.SH', '(c) 600760.SH']

fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(14, 16))
plt.subplots_adjust(hspace=0.5, wspace=0.3)
update_freq = 90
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

for idx, tic in enumerate(indices):

    # 预处理数据
    full_test_data = pd.read_csv(f"./dataset/full_pre_data/{tic}.csv")
    full_test_data["date"] = pd.to_datetime(full_test_data["date"], format="%Y-%m-%d")

    # 原始数据
    full_data = pd.read_csv(f"./dataset/full_data/{tic}.csv")
    full_data["date"] = pd.to_datetime(full_data["date"], format="%Y-%m-%d")

    models = [PPO_LSTM, PPO_GRU, PPO_transformer]
    model_names = ["LSTM", "GRU", "transformer"]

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
        period_dates = [test_data.iloc[29]['date']]  # 初始日期
        actions_list = []  # 记录模型的动作
        day = 29
        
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


    # 动态权重计算函数
    def calculate_dynamic_weights(model_results, model_dates, current_date, lookback_months=3):
        """
        根据最近几个月的收益率表现计算动态权重
        :param model_results: 各模型的资金曲线字典
        :param model_dates: 各模型的日期字典
        :param current_date: 当前日期
        :param lookback_months: 回看月数
        :return: 权重列表
        """
        weights = []
        returns = []
        
        # 计算回看期的开始日期
        from datetime import timedelta
        lookback_date = current_date - timedelta(days=lookback_months * 30)
        
        for model_name in model_names:
            if model_name in model_results and model_name in model_dates:
                dates = model_dates[model_name]
                values = model_results[model_name]
                
                # 找到回看期内的数据
                lookback_indices = [i for i, date in enumerate(dates) if date >= lookback_date and date <= current_date]
                
                if len(lookback_indices) >= 2:
                    # 计算期间收益率
                    start_value = values[lookback_indices[0]]
                    end_value = values[lookback_indices[-1]]
                    period_return = (end_value - start_value) / start_value
                    returns.append(max(period_return, 0))  # 负收益率设为0，避免负权重
                else:
                    returns.append(0)
            else:
                returns.append(0)
        
        # 如果所有收益率都为0，使用等权重
        if sum(returns) == 0:
            weights = [1.0] * len(returns)
        else:
            # 根据收益率计算权重，收益率越高权重越大
            total_return = sum(returns)
            weights = [r / total_return for r in returns]
        
        return weights, returns

    # 加载所有模型
    ppo_agents = []
    for i, model in enumerate(models):
        model_name = model_names[i]
        checkpoint_path = f"./log/{tic}/{model_name}/model_17_22/models/model_final.pth"
        if os.path.exists(checkpoint_path):
            ppo_agent = model(state_space, action_dim, lr_rnn, lr_actor, lr_critic, gamma, K_epochs, eps_clip)
            ppo_agent.load(checkpoint_path)
            ppo_agent.policy_old.eval()
            ppo_agent.policy.eval()
            ppo_agents.append(ppo_agent)

    # 准备测试数据
    test_start_idx = full_test_data[full_test_data['date'] >= test_start_date].index[0]
    test_data = full_test_data.iloc[test_start_idx-30:full_test_data[full_test_data['date'] <= test_end_date].index[-1] + 1].copy()
    test_data.reset_index(inplace=True, drop=True)

    # 测试动态权重集成模型
    print(f"\n测试动态权重集成模型 (权重更新频率: {update_freq}天)")

    # 重新初始化环境
    env = StockTradingEnv_test(df=test_data, state_space=state_space, initial_amount=initial_amount)

    # 测试变量
    balance_list = [initial_amount]
    dates_list = [test_data.iloc[29]['date']]
    actions_list = []
    weights_history = []
    day = 29
    model_weights = [1.0/len(model_names)] * len(model_names)  # 初始等权重

    # 运行测试
    while day <= len(test_data) - 2:
        state = env.reset()
        done = False
        
        while not done:
            mask = env.action_mask()
            
            # 获取当前日期
            current_date = test_data.iloc[day+1]['date'] if day < len(test_data) else test_data.iloc[-1]['date']
            
            # 计算动态权重（按指定频率更新）
            if (day-29) % update_freq == 0 or (day-29) == 0:
                model_weights, recent_returns = calculate_dynamic_weights(model_results, model_dates, current_date)
                weights_history.append({
                    'date': current_date,
                    'weights': model_weights.copy(),
                    'returns': recent_returns.copy()
                })
            
            # 收集所有模型的动作概率分布
            all_probs = []
            for agent in ppo_agents:
                action_probs = agent.get_action_probs(state, mask, device)
                all_probs.append(action_probs)
            
            # 计算动态加权平均概率
            if len(all_probs) > 0:
                weighted_probs = torch.zeros_like(all_probs[0])
                total_weight = sum(model_weights[:len(all_probs)])
                
                if total_weight > 0:
                    for i, probs in enumerate(all_probs):
                        if i < len(model_weights):
                            weighted_probs += probs * model_weights[i]
                
                    weighted_probs = weighted_probs / total_weight
                else:
                    # 如果总权重为0，使用等权重
                    for probs in all_probs:
                        weighted_probs += probs
                    weighted_probs = weighted_probs / len(all_probs)
                
                # 根据加权概率选择动作
                final_action = torch.argmax(weighted_probs).item()
            else:
                final_action = 0
                
            actions_list.append(final_action)
            
            state, trades, done, balance, day = env.step(final_action)
            
            if day < len(test_data):
                balance_list.append(balance+initial_amount)
                dates_list.append(test_data.iloc[day]['date'])

    # 存储结果
    ensemble_results = {
        'balance': balance_list,
        'dates': dates_list,
        'actions': actions_list,
        'weights_history': weights_history
    }

    print(f"动态权重集成模型 (权重更新频率{update_freq}天) 测试完成，最终资产: {balance_list[-1]:.2f}")


    # ========== 可视化动态权重集成模型的具体交易动作 ==========
    test_data = pd.read_csv(f"./dataset/{tic}.csv")
    test_data["date"] = pd.to_datetime(test_data["date"], format="%Y-%m-%d")

    # 提取决策结果
    action_dates = ensemble_results['dates'][:-1]
    actions = ensemble_results['actions']

    # 对齐数据
    action_df = pd.DataFrame({'date': action_dates, 'action': actions})
    merged_df = pd.merge(test_data, action_df, on='date', how='right')

    # 买卖点（保持长度一致）
    buy_signals = merged_df['close'].where(merged_df['action'] == 1, None)
    sell_signals = merged_df['close'].where(merged_df['action'] == 2, None)


    ax = axes[idx]
    # colors = ['red', 'green', 'blue', 'orange', 'purple', 'brown']
    # linestyles = ['-', '--', '-.', ':', '-', '--']
    x = range(len(merged_df))
    ax.plot(
    x,
    merged_df['close'],
    label='收盘价',
    color='blue',
    linewidth=1
)
    # 买点
    buy_x = [i for i, v in enumerate(buy_signals) if v is not None]
    buy_y = [v for v in buy_signals if v is not None]

    ax.scatter(buy_x, buy_y, marker='^', s=20, color='hotpink', label='Buy')

    # 卖点
    sell_x = [i for i, v in enumerate(sell_signals) if v is not None]
    sell_y = [v for v in sell_signals if v is not None]

    ax.scatter(sell_x, sell_y, marker='v', s=20, color='orange', label='Sell')

    # 美化
    ax.set_ylabel('价格', fontsize=16)
    ax.set_xlabel("交易天数", fontsize=16)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.tick_params(axis='x', rotation=30, labelsize=16)
    ax.tick_params(axis='y', labelsize=16)
    ax.legend(fontsize=14)
    row_height = 1.0 / 3  # 3行
    y_position = 1.0 - (idx + 1) * row_height + 0.01  # 在每行底部
    ax.text(
    0.5, -0.30,                 # 关键：y < 0，放在 x 轴下面
    index_titles[idx],
    transform=ax.transAxes,     # 使用子图坐标系
    ha='center',
    va='top',
    fontsize=18,
    fontweight='bold'
)

plt.tight_layout()
plt.subplots_adjust(hspace=0.5, wspace=0.3, bottom=0.10, top=0.96)
plt.savefig(f'/Users/root1/Documents/swufe/graduate_paper/figures/actions/actions_all.png', dpi=500)
# plt.show()
